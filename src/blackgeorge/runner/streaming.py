import asyncio
import contextlib
import json
import threading
import warnings
from collections.abc import AsyncIterable, Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, cast

from pydantic import BaseModel, TypeAdapter

from blackgeorge.core.tool_call import ToolCall
from blackgeorge.exceptions import StreamingUnsupportedError
from blackgeorge.utils import new_id, parse_tool_arguments

type StableKey = tuple[str, int | str]
_STREAM_END = object()
_UNSUPPORTED_MARKERS = ("unsupported", "not support", "not implemented", "cannot stream")


def extract_json_text(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = text.partition("\n")[2] if "\n" in text else text.removeprefix("```")
        text = text.rstrip().removesuffix("```").strip()
    starts = [
        (idx, closer)
        for opener, closer in (("{", "}"), ("[", "]"))
        if (idx := text.find(opener)) != -1
    ]
    if not starts:
        return text
    start, closer = min(starts, key=lambda item: item[0])
    end = text.rfind(closer)
    return text if end < start else text[start : end + 1]


def parse_structured_stream_json(response_schema: Any, content: str) -> Any:
    text = extract_json_text(content)
    if isinstance(response_schema, TypeAdapter):
        return response_schema.validate_json(text)
    if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
        return response_schema.model_validate_json(text)
    return TypeAdapter(response_schema).validate_json(text)


def _val(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _join_error(current: str | None, message: str) -> str:
    return message if current is None else f"{current}; {message}"


def is_stream_unsupported_error(exc: Exception) -> bool:
    if isinstance(exc, (NotImplementedError, StreamingUnsupportedError)):
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    return "stream" in msg and any(m in msg for m in _UNSUPPORTED_MARKERS)


def _chunk_usage(chunk: Any) -> dict[str, Any] | None:
    if (usage := _val(chunk, "usage")) is None:
        return None
    dumped: dict[str, Any] | None = None
    if isinstance(usage, dict):
        dumped = usage
    elif callable(dump := getattr(usage, "model_dump", None)):
        cand = dump(mode="json", warnings=False)
        dumped = cand if isinstance(cand, dict) else None
    elif isinstance(raw := getattr(usage, "__dict__", None), dict):
        dumped = {k: v for k, v in raw.items() if not k.startswith("_") and v is not None}
    return dumped if dumped and any(v is not None for v in dumped.values()) else None


def _chunk_tool_deltas(choice: Any) -> tuple[list[Any], bool]:
    for field_name, from_msg in (("delta", False), ("message", True)):
        if (src := _val(choice, field_name)) is not None:
            calls = _val(src, "tool_calls")
            if isinstance(calls, list) and (calls or from_msg):
                return calls, from_msg
    return [], False


@dataclass
class _ToolState:
    id: str | None = None
    name: str = ""
    arguments_parts: list[str] = field(default_factory=list)
    arguments_obj: dict[str, Any] | None = None
    error: str | None = None
    stable_keys: set[StableKey] = field(default_factory=set)

    def to_tool_call(self) -> ToolCall:
        name, error = self.name.strip(), self.error
        if not name:
            error = _join_error(error, "Missing tool name")
        if isinstance(self.arguments_obj, dict):
            args = dict(self.arguments_obj)
        else:
            args, arg_err = parse_tool_arguments("".join(self.arguments_parts))
            if arg_err is not None:
                error = _join_error(error, arg_err)
        return ToolCall(id=self.id or new_id(), name=name, arguments=args, error=error)


class _ToolAccumulator:
    def __init__(self, known_tools: set[str], on_token: Callable[[str, str], None]) -> None:
        self._known = known_tools
        self._on_token = on_token
        self._states: list[_ToolState] = []
        self._keyed: dict[StableKey, _ToolState] = {}

    def _can_reuse(
        self,
        state: _ToolState,
        keys: list[StableKey],
        pos: int,
        name: str,
        args_val: Any,
        from_msg: bool,
    ) -> bool:
        if any(e[0] == inc[0] and e != inc for e in state.stable_keys for inc in keys):
            return False
        if any(inc[0] == "index" and inc[1] != pos for inc in keys):
            return False
        if (
            state.name
            and name
            and not name.startswith(state.name)
            and not state.name.startswith(name)
            and f"{state.name}{name}" not in self._known
        ):
            return False
        existing_args = "".join(state.arguments_parts)
        try:
            complete = isinstance(state.arguments_obj, dict) or (
                bool(existing_args.strip()) and isinstance(json.loads(existing_args), dict)
            )
        except (TypeError, ValueError):
            complete = False
        if not keys or not complete:
            return True
        if not from_msg:
            return False
        if isinstance(args_val, str):
            return args_val == existing_args
        return isinstance(args_val, dict) and args_val == state.arguments_obj

    def _resolve(
        self, keys: list[StableKey], pos: int, name: str, args_val: Any, from_msg: bool
    ) -> _ToolState:
        for key in keys:
            if (matched := self._keyed.get(key)) is not None:
                return matched
        fb = self._keyed.get(("position", pos))
        if fb is not None and self._can_reuse(fb, keys, pos, name, args_val, from_msg):
            return fb
        created = _ToolState()
        self._states.append(created)
        return created

    def consume(self, choice: Any) -> None:
        deltas, from_msg = _chunk_tool_deltas(choice)
        for pos, td in enumerate(deltas):
            idx, cid, fn = _val(td, "index"), _val(td, "id"), _val(td, "function")
            name_raw, args_val = _val(fn, "name"), _val(fn, "arguments")
            name = name_raw.strip() if isinstance(name_raw, str) else ""
            keys: list[StableKey] = []
            if isinstance(idx, int):
                keys.append(("index", idx))
            if isinstance(cid, str) and cid:
                keys.append(("id", cid))
            state = self._resolve(keys, pos, name, args_val, from_msg)
            state.stable_keys.update(keys)
            for key in keys:
                self._keyed[key] = state
            fb_key: StableKey = ("position", pos)
            if self._keyed.get(fb_key) in (None, state) or not keys:
                self._keyed[fb_key] = state
            if isinstance(cid, str) and cid:
                state.id = cid
            if isinstance(name_raw, str) and name:
                if not state.name or name.startswith(state.name):
                    state.name = name
                elif not state.name.startswith(name):
                    state.name = f"{state.name}{name}"
            if isinstance(args_val, str):
                if from_msg:
                    if "".join(state.arguments_parts) != args_val:
                        state.arguments_parts[:] = [args_val]
                        if args_val:
                            self._on_token(args_val, "tool_argument")
                else:
                    state.arguments_parts.append(args_val)
                    if args_val:
                        self._on_token(args_val, "tool_argument")
            elif isinstance(args_val, dict):
                state.arguments_obj = {**(state.arguments_obj or {}), **args_val}
                if serialized := json.dumps(args_val, ensure_ascii=True):
                    self._on_token(serialized, "tool_argument")
            elif args_val is not None:
                state.error = _join_error(
                    state.error, f"Unsupported tool arguments type: {type(args_val).__name__}"
                )

    def build(self) -> list[ToolCall]:
        return [s.to_tool_call() for s in self._states]


async def aconsume_stream(
    stream: Any,
    *,
    is_async: bool,
    known_tools: set[str],
    on_token: Callable[[str, str], None],
) -> tuple[str, str | None, list[dict[str, Any]] | None, list[ToolCall], dict[str, Any]]:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    thinking_blocks: list[dict[str, Any]] = []
    acc = _ToolAccumulator(known_tools, on_token)
    usage: dict[str, Any] = {}

    def process(chunk: Any) -> None:
        nonlocal usage
        if choices := _val(chunk, "choices"):
            choice = choices[0]
            if (delta := _val(choice, "delta")) is not None:
                if isinstance(tok := _val(delta, "content"), str) and tok:
                    content_parts.append(tok)
                    on_token(tok, "content")
                if isinstance(reas := _val(delta, "reasoning_content"), str) and reas:
                    reasoning_parts.append(reas)
                if isinstance(blocks := _val(delta, "thinking_blocks"), dict):
                    thinking_blocks.append(dict(blocks))
                elif isinstance(blocks, list):
                    thinking_blocks.extend(dict(b) for b in blocks if isinstance(b, dict))
            acc.consume(choice)
        if u := _chunk_usage(chunk):
            usage = u

    lock, close_req, in_next = threading.Lock(), False, False
    sync_close = None if is_async else getattr(stream, "close", None)

    def next_safe(it: Iterator[Any]) -> Any:
        nonlocal in_next
        with lock:
            if close_req:
                return _STREAM_END
            in_next = True
        try:
            return next(it, _STREAM_END)
        finally:
            with lock:
                in_next = False
                should_close = close_req
            if should_close and callable(sync_close):
                with contextlib.suppress(Exception):
                    sync_close()

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
        try:
            if is_async:
                async for chunk in cast(AsyncIterable[Any], stream):
                    process(chunk)
            else:
                it = iter(cast(Iterable[Any], stream))
                while (chunk := await asyncio.to_thread(next_safe, it)) is not _STREAM_END:
                    process(chunk)
        finally:
            if callable(aclose := getattr(stream, "aclose", None)):
                await aclose()
            elif callable(sync_close):
                with lock:
                    close_req = True
                    close_now = not in_next
                if close_now:
                    sync_close()
    return (
        "".join(content_parts),
        "".join(reasoning_parts) or None,
        thinking_blocks or None,
        acc.build(),
        usage,
    )
