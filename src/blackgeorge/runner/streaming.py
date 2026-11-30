import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, TypeAdapter

from blackgeorge.core.tool_arguments import parse_tool_arguments
from blackgeorge.core.tool_call import ToolCall
from blackgeorge.exceptions import StreamingUnsupportedError
from blackgeorge.utils import new_id


def extract_json_text(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = text.partition("\n")[2] if "\n" in text else text.removeprefix("```")
        text = text.rstrip().removesuffix("```").strip()
    obj_start = text.find("{")
    arr_start = text.find("[")
    starts = [(idx, "}") for idx in (obj_start,) if idx != -1] + [
        (idx, "]") for idx in (arr_start,) if idx != -1
    ]
    if not starts:
        return text.strip()
    start, closer = min(starts, key=lambda item: item[0])
    end = text.rfind(closer)
    if end < start:
        return text.strip()
    return text[start : end + 1]


def parse_structured_stream_json(response_schema: Any, content: str) -> Any:
    text = extract_json_text(content)
    if isinstance(response_schema, TypeAdapter):
        return response_schema.validate_json(text)
    if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
        return response_schema.model_validate_json(text)
    return TypeAdapter(response_schema).validate_json(text)


def stream_value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def append_tool_error(current: str | None, message: str) -> str:
    return message if current is None else f"{current}; {message}"


def is_stream_unsupported_error(exc: Exception) -> bool:
    if isinstance(exc, (NotImplementedError, StreamingUnsupportedError)):
        return True
    message = f"{type(exc).__name__}: {exc}".lower()
    mentions_stream = "stream" in message or "streaming" in message
    unsupported_markers = (
        "unsupported",
        "not support",
        "not implemented",
        "cannot stream",
    )
    return mentions_stream and any(marker in message for marker in unsupported_markers)


def chunk_tool_call_deltas(chunk: Any) -> tuple[list[Any], bool]:
    choices = stream_value(chunk, "choices", []) or []
    if not choices:
        return [], False
    choice = choices[0]
    delta = stream_value(choice, "delta")
    if delta is not None:
        tool_calls = stream_value(delta, "tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            return tool_calls, False
    message = stream_value(choice, "message")
    if message is None:
        return [], False
    tool_calls = stream_value(message, "tool_calls", []) or []
    if isinstance(tool_calls, list):
        return tool_calls, True
    return [], False


type StableKey = tuple[str, int | str]


@dataclass
class StreamToolState:
    id: str | None = None
    name: str = ""
    arguments_parts: list[str] = field(default_factory=list)
    arguments_obj: dict[str, Any] | None = None
    error: str | None = None
    stable_keys: set[StableKey] = field(default_factory=set)

    def to_tool_call(self) -> ToolCall:
        error = self.error
        name = self.name.strip()
        if not name:
            error = append_tool_error(error, "Missing tool name")

        arguments: dict[str, Any] = {}
        if isinstance(self.arguments_obj, dict):
            arguments = dict(self.arguments_obj)
        else:
            arguments, argument_error = parse_tool_arguments("".join(self.arguments_parts))
            if argument_error is not None:
                error = append_tool_error(error, argument_error)

        call_id = self.id if self.id else new_id()
        return ToolCall(id=call_id, name=name, arguments=arguments, error=error)


def streamed_tool_calls(states: list[dict[str, Any]] | list[StreamToolState]) -> list[ToolCall]:
    parsed: list[ToolCall] = []
    for state in states:
        if isinstance(state, StreamToolState):
            parsed.append(state.to_tool_call())
            continue
        error = state.get("error") if isinstance(state.get("error"), str) else None
        name_raw = state.get("name")
        name = name_raw.strip() if isinstance(name_raw, str) else ""
        if not name:
            error = append_tool_error(error, "Missing tool name")

        arguments: dict[str, Any] = {}
        arguments_obj = state.get("arguments_obj")
        if isinstance(arguments_obj, dict):
            arguments = dict(arguments_obj)
        else:
            argument_parts = state.get("arguments_parts")
            argument_text = "".join(argument_parts) if isinstance(argument_parts, list) else ""
            arguments, argument_error = parse_tool_arguments(argument_text)
            if argument_error is not None:
                error = append_tool_error(error, argument_error)

        call_id_raw = state.get("id")
        call_id = call_id_raw if isinstance(call_id_raw, str) and call_id_raw else new_id()
        parsed.append(ToolCall(id=call_id, name=name, arguments=arguments, error=error))
    return parsed


class StreamToolCallAccumulator:
    def __init__(self, known_tool_names: set[str], on_token: Callable[[str, str], None]) -> None:
        self._known_tool_names = known_tool_names
        self._on_token = on_token
        self._states: list[StreamToolState] = []
        self._keyed: dict[StableKey, StreamToolState] = {}

    def _can_reuse_position(
        self,
        state: StreamToolState,
        stable_keys: list[StableKey],
        position: int,
        name: str,
        arguments_value: Any,
        from_message_payload: bool,
    ) -> bool:
        if any(
            existing[0] == incoming[0] and existing != incoming
            for existing in state.stable_keys
            for incoming in stable_keys
        ):
            return False
        if any(incoming[0] == "index" and incoming[1] != position for incoming in stable_keys):
            return False
        if (
            state.name
            and name
            and not name.startswith(state.name)
            and not state.name.startswith(name)
            and f"{state.name}{name}" not in self._known_tool_names
        ):
            return False
        existing_arguments = "".join(state.arguments_parts)
        try:
            arguments_complete = isinstance(state.arguments_obj, dict) or (
                bool(existing_arguments.strip())
                and isinstance(json.loads(existing_arguments), dict)
            )
        except (TypeError, ValueError):
            arguments_complete = False
        if not stable_keys or not arguments_complete:
            return True
        if not from_message_payload:
            return False
        if isinstance(arguments_value, str):
            return arguments_value == existing_arguments
        if isinstance(arguments_value, dict):
            return arguments_value == state.arguments_obj
        return False

    def _resolve_state(
        self,
        stable_keys: list[StableKey],
        position: int,
        name: str,
        arguments_value: Any,
        from_message_payload: bool,
    ) -> StreamToolState:
        for key in stable_keys:
            matched = self._keyed.get(key)
            if matched is not None:
                return matched
        fallback_key: StableKey = ("position", position)
        fallback = self._keyed.get(fallback_key)
        if fallback is not None and self._can_reuse_position(
            fallback, stable_keys, position, name, arguments_value, from_message_payload
        ):
            return fallback
        created = StreamToolState()
        self._states.append(created)
        return created

    def consume_chunk(self, chunk: Any) -> None:
        tool_deltas, from_message_payload = chunk_tool_call_deltas(chunk)
        for position, tool_delta in enumerate(tool_deltas):
            index_value = stream_value(tool_delta, "index")
            call_id_value = stream_value(tool_delta, "id")
            function = stream_value(tool_delta, "function")
            name_value = stream_value(function, "name")
            name = name_value.strip() if isinstance(name_value, str) else ""
            arguments_value = stream_value(function, "arguments")
            stable_keys: list[StableKey] = []
            if isinstance(index_value, int):
                stable_keys.append(("index", index_value))
            if isinstance(call_id_value, str) and call_id_value:
                stable_keys.append(("id", call_id_value))
            state = self._resolve_state(
                stable_keys, position, name, arguments_value, from_message_payload
            )
            state.stable_keys.update(stable_keys)
            for key in stable_keys:
                self._keyed[key] = state
            fallback_key: StableKey = ("position", position)
            occupant = self._keyed.get(fallback_key)
            if occupant is None or occupant is state or not stable_keys:
                self._keyed[fallback_key] = state
            if isinstance(call_id_value, str) and call_id_value:
                state.id = call_id_value
            if isinstance(name_value, str) and name:
                if not state.name or name.startswith(state.name):
                    state.name = name
                elif not state.name.startswith(name):
                    state.name = f"{state.name}{name}"
            self._append_arguments(state, arguments_value, from_message_payload)

    def _append_arguments(
        self,
        state: StreamToolState,
        arguments_value: Any,
        from_message_payload: bool,
    ) -> None:
        if isinstance(arguments_value, str):
            if from_message_payload:
                if "".join(state.arguments_parts) != arguments_value:
                    state.arguments_parts.clear()
                    state.arguments_parts.append(arguments_value)
                    if arguments_value:
                        self._on_token(arguments_value, "tool_argument")
            else:
                state.arguments_parts.append(arguments_value)
                if arguments_value:
                    self._on_token(arguments_value, "tool_argument")
        elif isinstance(arguments_value, dict):
            merged = dict(state.arguments_obj or {})
            merged.update(arguments_value)
            state.arguments_obj = merged
            serialized = json.dumps(arguments_value, ensure_ascii=True)
            if serialized:
                self._on_token(serialized, "tool_argument")
        elif arguments_value is not None:
            state.error = append_tool_error(
                state.error,
                f"Unsupported tool arguments type: {type(arguments_value).__name__}",
            )

    def build(self) -> list[ToolCall]:
        return [state.to_tool_call() for state in self._states]
