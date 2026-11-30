import contextvars
import time
import warnings
from typing import Any

from blackgeorge.adapters.cost import calculate_cost
from blackgeorge.core.event import EventType

callback_context: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "blackgeorge_callback_context", default=None
)


def extract_response_usage(response: Any) -> dict[str, Any]:
    usage = (
        response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    )
    if isinstance(usage, dict):
        return usage
    if callable(dump := getattr(usage, "model_dump", None)):
        dumped = dump(mode="json", warnings=False)
        if isinstance(dumped, dict):
            return dumped
    return {}


def _active() -> tuple[dict[str, Any], Any] | None:
    ctx = callback_context.get()
    emit = ctx.get("emit") if ctx else None
    return (ctx, emit) if ctx and emit else None


def _latency_ms(ctx: dict[str, Any]) -> int:
    start = ctx.get("start_time")
    return 0 if start is None else max(0, int((time.time() - start) * 1000))


def emit_llm_started(model: str, messages_count: int, tools_count: int) -> None:
    if not (active := _active()):
        return
    ctx, emit = active
    ctx["start_time"] = time.time()
    emit(
        EventType.LLM_STARTED,
        "litellm_adapter",
        {"model": model, "messages_count": messages_count, "tools_count": tools_count},
    )


def emit_llm_completed(model: str, response: Any) -> None:
    if not (active := _active()):
        return
    ctx, emit = active
    usage = extract_response_usage(response)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
        cost = calculate_cost(response, model=model, usage=usage)
    payload: dict[str, Any] = {"model": model, "latency_ms": _latency_ms(ctx)}
    if usage:
        payload.update(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
        )
    if cost is not None:
        payload["cost"] = cost
    emit(EventType.LLM_COMPLETED, "litellm_adapter", payload)


def emit_llm_failed(model: str, exception: BaseException | None) -> None:
    if not (active := _active()):
        return
    ctx, emit = active
    emit(
        EventType.LLM_FAILED,
        "litellm_adapter",
        {
            "model": model,
            "error_type": type(exception).__name__ if exception else "UnknownError",
            "error_message": str(exception) if exception else "Unknown error",
            "latency_ms": _latency_ms(ctx),
        },
    )
