import contextvars
import time
import warnings
from typing import Any

from pydantic import BaseModel

from blackgeorge.adapters.cost import calculate_cost
from blackgeorge.core.event_types import EventType


def _compute_latency_ms(start_time: float | None, end_time: float) -> int:
    if start_time is None:
        return 0
    return max(0, int((end_time - start_time) * 1000))


def extract_response_usage(response: Any) -> dict[str, Any]:
    usage_data = (
        response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    )
    if isinstance(usage_data, dict):
        return usage_data
    if isinstance(usage_data, BaseModel):
        return usage_data.model_dump(mode="json", warnings=False)
    model_dump = getattr(usage_data, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="json", warnings=False)
        if isinstance(dumped, dict):
            return dumped
    return {}


callback_context: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "blackgeorge_callback_context", default=None
)


def emit_llm_started(model: str, messages_count: int, tools_count: int) -> None:
    context = callback_context.get()
    if not context:
        return
    emit = context.get("emit")
    if not emit:
        return
    context["start_time"] = time.time()
    emit(
        EventType.LLM_STARTED,
        "litellm_adapter",
        {
            "model": model,
            "messages_count": messages_count,
            "tools_count": tools_count,
        },
    )


def emit_llm_completed(model: str, response: Any) -> None:
    context = callback_context.get()
    if not context:
        return
    emit = context.get("emit")
    if not emit:
        return

    latency_ms = _compute_latency_ms(context.get("start_time"), time.time())
    usage = extract_response_usage(response)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
        cost = calculate_cost(response, model=model, usage=usage)

    payload: dict[str, Any] = {
        "model": model,
        "latency_ms": latency_ms,
    }
    if usage:
        payload["prompt_tokens"] = usage.get("prompt_tokens", 0)
        payload["completion_tokens"] = usage.get("completion_tokens", 0)
        payload["total_tokens"] = usage.get("total_tokens", 0)
    if cost is not None:
        payload["cost"] = cost

    emit(EventType.LLM_COMPLETED, "litellm_adapter", payload)


def emit_llm_failed(model: str, exception: BaseException | None) -> None:
    context = callback_context.get()
    if not context:
        return
    emit = context.get("emit")
    if not emit:
        return

    latency_ms = _compute_latency_ms(context.get("start_time"), time.time())
    error_type = type(exception).__name__ if exception else "UnknownError"
    error_message = str(exception) if exception else "Unknown error"

    emit(
        EventType.LLM_FAILED,
        "litellm_adapter",
        {
            "model": model,
            "error_type": error_type,
            "error_message": error_message,
            "latency_ms": latency_ms,
        },
    )
