import asyncio
import atexit
import contextlib
import json
import threading
import warnings
from collections.abc import AsyncIterable, AsyncIterator, Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Unpack, cast

import litellm
from pydantic import BaseModel, TypeAdapter

from blackgeorge.adapters.base import (
    BaseModelAdapter,
    CompleteKwargs,
    ModelResponse,
    StructuredKwargs,
    StructuredResponse,
)
from blackgeorge.adapters.cost import model_cost_info
from blackgeorge.adapters.instructor_client import instructor_clients
from blackgeorge.adapters.litellm_callbacks import (
    callback_context,
    emit_llm_completed,
    emit_llm_failed,
    emit_llm_started,
    extract_response_usage,
)
from blackgeorge.core.tool_call import ToolCall
from blackgeorge.core.usage import add_token_usage
from blackgeorge.runner.streaming import extract_json_text
from blackgeorge.utils import new_id, parse_tool_arguments
from blackgeorge.worker_context import is_context_limit_error

_litellm_runtime_configured = False
_litellm_runtime_lock = threading.Lock()
_OPT_KEYS = ("temperature", "max_tokens", "thinking", "drop_params", "extra_body", "num_retries")
_SCHEMA_UNAVAIL = (
    "response_format type is unavailable",
    "json_schema is not supported",
    "json schema is not supported",
    "does not support json_schema",
)
_RF_UNSUP = (
    *_SCHEMA_UNAVAIL,
    "response_format unsupported",
    "unsupported response_format",
    "does not support response_format",
)
_NON_RETRYABLE = (
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "ContextWindowExceededError",
    "RateLimitError",
    "APIConnectionError",
    "Timeout",
    "ServiceUnavailableError",
    "InternalServerError",
    "BudgetExceededError",
)


def _drain_logging_queue(worker: Any) -> None:
    if (queue := getattr(worker, "_queue", None)) is None:
        return
    while not queue.empty():
        try:
            task = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        if isinstance(task, dict) and callable(
            close := getattr(task.get("coroutine"), "close", None)
        ):
            close()


def _configure_litellm_runtime() -> None:
    global _litellm_runtime_configured
    if _litellm_runtime_configured:
        return
    with _litellm_runtime_lock:
        if _litellm_runtime_configured:
            return
        litellm.suppress_debug_info = True
        litellm.disable_streaming_logging = True
        if hasattr(litellm, "_async_client_cleanup_registered"):
            litellm._async_client_cleanup_registered = True

        def shutdown() -> None:
            with contextlib.suppress(Exception):
                from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

                if callable(flush := getattr(GLOBAL_LOGGING_WORKER, "_flush_on_exit", None)):
                    flush()
            try:
                from litellm.llms.custom_httpx.async_client_cleanup import (
                    close_litellm_async_clients,
                )
            except Exception:
                return
            coro: Any = close_litellm_async_clients()
            try:
                loop = asyncio.new_event_loop()
                try:
                    loop.run_until_complete(coro)
                    coro = None
                finally:
                    loop.close()
            except Exception:
                pass
            finally:
                if coro is not None and callable(close := getattr(coro, "close", None)):
                    close()

        with contextlib.suppress(Exception):
            from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

            worker = cast(Any, GLOBAL_LOGGING_WORKER)
            if not getattr(worker, "_blackgeorge_enqueue_patch", False):
                orig = worker.ensure_initialized_and_enqueue

                def patched(async_coroutine: Any) -> None:
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        if callable(close := getattr(async_coroutine, "close", None)):
                            close()
                        return
                    if (
                        getattr(worker, "_queue", None) is not None
                        and getattr(worker, "_bound_loop", None) is not loop
                    ):
                        _drain_logging_queue(worker)
                    orig(async_coroutine)
                    if getattr(worker, "_queue", None) is None and callable(
                        close := getattr(async_coroutine, "close", None)
                    ):
                        close()

                worker.ensure_initialized_and_enqueue = patched
                worker._blackgeorge_enqueue_patch = True

        atexit.register(shutdown)
        _litellm_runtime_configured = True


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _content(response: Any) -> str | None:
    choices = _get(response, "choices", [])
    return _get(_get(choices[0], "message"), "content") if choices else None


def _adapter(schema: Any) -> TypeAdapter[Any]:
    return schema if isinstance(schema, TypeAdapter) else TypeAdapter(schema)


def _json_schema(schema: Any) -> dict[str, Any] | None:
    try:
        return cast(dict[str, Any], _adapter(schema).json_schema())
    except Exception:
        return None


def _response_format(schema: Any) -> dict[str, Any] | None:
    if (js := _json_schema(schema)) is None:
        return None
    name = getattr(schema, "__name__", None) or getattr(
        getattr(schema, "_type", None), "__name__", "response_schema"
    )
    return {"type": "json_schema", "json_schema": {"name": name, "schema": js, "strict": True}}


def _parse_json(schema: Any, content: str) -> Any:
    ta = _adapter(schema)
    try:
        return ta.validate_json(content)
    except Exception:
        if (extracted := extract_json_text(content)) != content:
            return ta.validate_json(extracted)
        raise


def _is_non_retryable(exc: Exception) -> bool:
    ptypes = tuple(
        c
        for n in _NON_RETRYABLE
        if isinstance(c := getattr(litellm, n, None), type) and issubclass(c, BaseException)
    )
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, ptypes) or (isinstance(cur, Exception) and is_context_limit_error(cur)):
            return True
        failed = getattr(cur, "failed_attempts", None)
        last = (
            getattr(failed[-1], "exception", None) if isinstance(failed, list) and failed else None
        )
        stack.extend(
            x for x in (last, cur.__cause__, cur.__context__) if isinstance(x, BaseException)
        )
    return False


type _SCall = tuple[list[dict[str, Any]], dict[str, Any] | None, type[BaseModel] | None]


@dataclass
class _StructuredRunner:
    model: str
    options: dict[str, Any]
    usage: dict[str, Any] = field(default_factory=dict)

    def _call(self, call: _SCall, is_async: bool) -> Any:
        msgs, rf, imodel = call
        if imodel is None:
            params: dict[str, Any] = {"model": self.model, "messages": msgs, **self.options}
            if rf is not None:
                params["response_format"] = rf
            return (litellm.acompletion if is_async else litellm.completion)(**params)
        client = instructor_clients.get(self.model, async_client=is_async)
        opts = {k: v for k, v in self.options.items() if k != "thinking"}
        return client.chat.completions.create_with_completion(
            model=self.model, messages=msgs, response_model=imodel, **opts
        )

    def _done(self, imodel: type[BaseModel] | None, raw: Any) -> Any:
        result, response = (raw, raw) if imodel is None else raw
        add_token_usage(self.usage, extract_response_usage(response))
        emit_llm_completed(self.model, response)
        return result

    def run(self, pipe: Generator[_SCall, Any, Any]) -> Any:
        outcome: Any = None
        try:
            while True:
                call = pipe.send(outcome)
                emit_llm_started(self.model, len(call[0]), 0)
                try:
                    outcome = self._done(call[2], self._call(call, False))
                except Exception as exc:
                    emit_llm_failed(self.model, exc)
                    outcome = exc
        except StopIteration as stop:
            return stop.value

    async def arun(self, pipe: Generator[_SCall, Any, Any]) -> Any:
        outcome: Any = None
        try:
            while True:
                call = pipe.send(outcome)
                emit_llm_started(self.model, len(call[0]), 0)
                try:
                    outcome = self._done(call[2], await self._call(call, True))
                except Exception as exc:
                    emit_llm_failed(self.model, exc)
                    outcome = exc
        except StopIteration as stop:
            return stop.value


def _structured_pipeline(
    payload: list[dict[str, Any]], schema: Any, retries: int
) -> Generator[_SCall, Any, Any]:
    js_failed = False
    if (rf := _response_format(schema)) is not None:
        out = yield (payload, rf, None)
        if isinstance(out, Exception):
            text = str(out).lower()
            if any(m in text for m in _SCHEMA_UNAVAIL):
                js_failed = True
            elif not any(m in text for m in _RF_UNSUP):
                raise out
        elif c := _content(out):
            try:
                return _parse_json(schema, c)
            except Exception:
                js_failed = True
    if js_failed and (js := _json_schema(schema)) is not None:
        prompt = f"Respond with valid JSON matching this schema: {json.dumps(js, indent=2)}"
        out = yield ([*payload, {"role": "user", "content": prompt}], {"type": "json_object"}, None)
        if isinstance(out, Exception):
            if not any(m in str(out).lower() for m in _RF_UNSUP):
                raise out
        elif c := _content(out):
            with contextlib.suppress(Exception):
                return _parse_json(schema, c)
    imodel = schema if isinstance(schema, type) and issubclass(schema, BaseModel) else None
    attempts = 0
    while True:
        out = yield (payload, None, imodel)
        if not isinstance(out, Exception):
            if imodel is not None:
                return out
            try:
                if not (c := _content(out)):
                    raise ValueError("Empty response content")
                return _parse_json(schema, c)
            except Exception as exc:
                out = exc
        elif _is_non_retryable(out):
            raise out
        if attempts >= retries:
            raise out
        payload.append(
            {
                "role": "user",
                "content": (
                    "Fix validation errors and return only JSON that matches the schema. "
                    "Do not output YAML. Do not wrap objects as strings. "
                    "If a field is a list, each item must be a JSON object, not a string. "
                    f"Validation errors: {out}"
                ),
            }
        )
        attempts += 1


def _parse_tool_calls(message: Any) -> list[ToolCall]:
    calls = _get(message, "tool_calls", []) or []
    if not isinstance(calls, list):
        return []
    parsed: list[ToolCall] = []
    for call in calls:
        if not (isinstance(call, dict) or hasattr(call, "function") or hasattr(call, "id")):
            continue
        fn = _get(call, "function", {})
        if not (isinstance(fn, dict) or hasattr(fn, "name") or hasattr(fn, "arguments")):
            fn = {}
        name_raw, cid = _get(fn, "name"), _get(call, "id")
        name = name_raw.strip() if isinstance(name_raw, str) else ""
        args, err = parse_tool_arguments(_get(fn, "arguments"))
        if not name:
            err = "Missing tool name" if err is None else f"Missing tool name; {err}"
        parsed.append(
            ToolCall(
                id=cid if isinstance(cid, str) and cid else new_id(),
                name=name,
                arguments=args,
                error=err,
            )
        )
    return parsed


def _build_params(raw: dict[str, Any]) -> dict[str, Any]:
    model, tools, stream = raw["model"], raw.get("tools"), bool(raw.get("stream", False))
    params: dict[str, Any] = {"model": model, "messages": raw["messages"], "stream": stream}
    if (schema := raw.get("response_schema")) is not None and (rf := _response_format(schema)):
        params["response_format"] = rf
    if tools:
        params["tools"] = tools
        if raw.get("tool_choice") is not None:
            params["tool_choice"] = raw["tool_choice"]
        if (model_cost_info(model) or {}).get("supports_parallel_function_calling") is True:
            params["parallel_tool_calls"] = True
    if stream and raw.get("stream_options") is not None:
        params["stream_options"] = raw["stream_options"]
    params.update({k: v for k in _OPT_KEYS if (v := raw.get(k)) is not None})
    return params


def _fallback_params(params: dict[str, Any], schema: Any, exc: Exception) -> dict[str, Any] | None:
    if schema is None or "response_format" not in params:
        return None
    text = str(exc).lower()
    if any(m in text for m in _SCHEMA_UNAVAIL) and (js := _json_schema(schema)) is not None:
        prompt = f"Respond with valid JSON matching this schema: {json.dumps(js, indent=2)}"
        return {
            **params,
            "messages": [*params["messages"], {"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
    if any(m in text for m in _RF_UNSUP):
        return {k: v for k, v in params.items() if k != "response_format"}
    return None


class _StreamEvents:
    def __init__(self, model: str, stream: Any) -> None:
        self._model, self._stream = model, stream
        self._usage: dict[str, Any] = {}
        self._finished = self._resource_closed = False

    def _capture(self, chunk: Any) -> None:
        if usage := extract_response_usage(chunk):
            self._usage = usage

    def _done(self) -> None:
        if not self._finished:
            self._finished = True
            emit_llm_completed(self._model, {"usage": self._usage})

    def _fail(self, exc: BaseException) -> None:
        if not self._finished:
            self._finished = True
            emit_llm_failed(self._model, exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class _SyncStreamWithEvents(_StreamEvents):
    def __iter__(self) -> Iterator[Any]:
        try:
            for chunk in self._stream:
                self._capture(chunk)
                yield chunk
        except GeneratorExit:
            self._finished = True
            raise
        except BaseException as exc:
            self._fail(exc)
            raise
        self._done()

    def close(self) -> None:
        if self._resource_closed:
            return
        self._resource_closed = True
        try:
            if callable(fn := getattr(self._stream, "close", None)):
                fn()
        except Exception as exc:
            self._fail(exc)
            raise
        self._finished = True


class _AsyncStreamWithEvents(_StreamEvents):
    def __init__(self, model: str, stream: AsyncIterator[Any]) -> None:
        super().__init__(model, stream)
        self._iterator = stream.__aiter__()

    def __aiter__(self) -> "_AsyncStreamWithEvents":
        return self

    async def __anext__(self) -> Any:
        if self._finished:
            raise StopAsyncIteration
        try:
            chunk = await self._iterator.__anext__()
        except StopAsyncIteration:
            self._done()
            raise
        except BaseException as exc:
            self._fail(exc)
            raise
        self._capture(chunk)
        return chunk

    async def aclose(self) -> None:
        if self._resource_closed:
            return
        self._resource_closed = True
        try:
            if callable(aclose := getattr(self._stream, "aclose", None)):
                await aclose()
            elif callable(close := getattr(self._stream, "close", None)):
                close()
        except Exception as exc:
            self._fail(exc)
            raise
        self._finished = True


class LiteLLMAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        _configure_litellm_runtime()

    @contextmanager
    def callback_scope(
        self, run_id: str, emit: Callable[[str, str, dict[str, Any]], None]
    ) -> Iterator[None]:
        token = callback_context.set({"run_id": run_id, "emit": emit})
        try:
            yield
        finally:
            callback_context.reset(token)

    def set_callback_context(
        self, run_id: str, emit: Callable[[str, str, dict[str, Any]], None]
    ) -> None:
        callback_context.set({"run_id": run_id, "emit": emit})

    def clear_callback_context(self) -> None:
        callback_context.set(None)

    def _finish(self, model: str, resp: Any, *, stream: bool, prefer_async: bool) -> Any:
        if stream:
            if prefer_async and hasattr(resp, "__aiter__"):
                return _AsyncStreamWithEvents(model, cast(AsyncIterator[Any], resp))
            if hasattr(resp, "__iter__"):
                return _SyncStreamWithEvents(model, resp)
            if hasattr(resp, "__aiter__"):
                return _AsyncStreamWithEvents(model, cast(AsyncIterator[Any], resp))
            return resp
        emit_llm_completed(model, resp)
        choices = _get(resp, "choices", [])
        msg = _get(choices[0], "message") if choices else None
        return ModelResponse(
            content=_get(msg, "content") if msg else None,
            reasoning_content=_get(msg, "reasoning_content") if msg else None,
            thinking_blocks=_get(msg, "thinking_blocks") if msg else None,
            tool_calls=_parse_tool_calls(msg) if msg else [],
            usage=extract_response_usage(resp),
            raw=resp,
        )

    def complete(self, **kwargs: Unpack[CompleteKwargs]) -> ModelResponse | Iterable[Any]:
        raw = cast(dict[str, Any], kwargs)
        model, stream, schema = (
            raw["model"],
            bool(raw.get("stream", False)),
            raw.get("response_schema"),
        )
        params = _build_params(raw)
        emit_llm_started(model, len(raw["messages"]), len(raw.get("tools") or ()))
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
                try:
                    resp = litellm.completion(**params)
                except Exception as exc:
                    if (fb := _fallback_params(params, schema, exc)) is None:
                        raise
                    resp = litellm.completion(**fb)
            return cast(
                ModelResponse | Iterable[Any],
                self._finish(model, resp, stream=stream, prefer_async=False),
            )
        except Exception as exc:
            emit_llm_failed(model, exc)
            raise

    async def acomplete(
        self, **kwargs: Unpack[CompleteKwargs]
    ) -> ModelResponse | AsyncIterable[Any] | Iterable[Any]:
        raw = cast(dict[str, Any], kwargs)
        model, stream, schema = (
            raw["model"],
            bool(raw.get("stream", False)),
            raw.get("response_schema"),
        )
        params = _build_params(raw)
        emit_llm_started(model, len(raw["messages"]), len(raw.get("tools") or ()))
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
                try:
                    resp = await litellm.acompletion(**params)
                except Exception as exc:
                    if (fb := _fallback_params(params, schema, exc)) is None:
                        raise
                    resp = await litellm.acompletion(**fb)
            return cast(
                ModelResponse | AsyncIterable[Any] | Iterable[Any],
                self._finish(model, resp, stream=stream, prefer_async=True),
            )
        except Exception as exc:
            emit_llm_failed(model, exc)
            raise

    def structured_complete(self, **kwargs: Unpack[StructuredKwargs]) -> StructuredResponse:
        raw = cast(dict[str, Any], kwargs)
        runner = _StructuredRunner(
            raw["model"], {k: v for k in _OPT_KEYS if (v := raw.get(k)) is not None}
        )
        pipe = _structured_pipeline(list(raw["messages"]), raw["response_schema"], raw["retries"])
        return StructuredResponse(runner.run(pipe), runner.usage)

    async def astructured_complete(self, **kwargs: Unpack[StructuredKwargs]) -> StructuredResponse:
        raw = cast(dict[str, Any], kwargs)
        runner = _StructuredRunner(
            raw["model"], {k: v for k in _OPT_KEYS if (v := raw.get(k)) is not None}
        )
        pipe = _structured_pipeline(list(raw["messages"]), raw["response_schema"], raw["retries"])
        return StructuredResponse(await runner.arun(pipe), runner.usage)
