from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from blackgeorge.adapters.base import BaseModelAdapter
from blackgeorge.core.event import Event

EventEmitter = Callable[[str, str, dict[str, Any]], None]

_MIN_LIMITS: dict[str, int] = {
    "max_tokens": 1,
    "structured_output_retries": 0,
    "max_iterations": 1,
    "max_tool_calls": 0,
    "num_retries": 0,
    "max_context_messages": 1,
    "max_cost_usd": 0,
}


def validate_execution_limits(**limits: int | float | None) -> None:
    for name, minimum in _MIN_LIMITS.items():
        value = limits.get(name)
        if value is not None and value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")


@dataclass(frozen=True)
class RunConfig:
    adapter: BaseModelAdapter
    emit: EventEmitter
    run_id: str
    events: list[Event] = field(default_factory=list)
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    structured_output_retries: int = 3
    max_iterations: int = 10
    max_tool_calls: int = 20
    num_retries: int = 0
    respect_context_window: bool = True
    max_context_messages: int | None = None
    max_cost_usd: float | None = None
    default_model: str | None = None
    usage_totals: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_execution_limits(**{k: getattr(self, k) for k in _MIN_LIMITS})

    def with_overrides(self, **kwargs: Any) -> "RunConfig":
        if "stream_options" not in kwargs and self.stream_options is not None:
            kwargs["stream_options"] = dict(self.stream_options)
        return replace(self, **kwargs)

    def model_name(self, worker_model: str | None) -> str:
        return worker_model or self.default_model or ""
