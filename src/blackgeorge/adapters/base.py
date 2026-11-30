from collections.abc import AsyncIterable, Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Required, TypedDict, Unpack

from blackgeorge.core.tool_call import ToolCall


class ModelOptions(TypedDict, total=False):
    temperature: float | None
    max_tokens: int | None
    thinking: dict[str, Any] | None
    drop_params: bool | None
    extra_body: dict[str, Any] | None
    num_retries: int | None


class CompleteKwargs(ModelOptions, total=False):
    model: Required[str]
    messages: Required[list[dict[str, Any]]]
    tools: list[dict[str, Any]] | None
    tool_choice: str | dict[str, Any] | None
    stream: bool
    stream_options: dict[str, Any] | None
    response_schema: Any


class StructuredKwargs(ModelOptions, total=False):
    model: Required[str]
    messages: Required[list[dict[str, Any]]]
    response_schema: Required[Any]
    retries: Required[int]


@dataclass(frozen=True)
class ModelResponse:
    content: str | None
    reasoning_content: str | None = None
    thinking_blocks: list[dict[str, Any]] | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    raw: Any = None


@dataclass(frozen=True)
class StructuredResponse:
    data: Any
    usage: dict[str, Any] = field(default_factory=dict)


class BaseModelAdapter:
    @contextmanager
    def callback_scope(
        self, run_id: str, emit: Callable[[str, str, dict[str, Any]], None]
    ) -> Iterator[None]:
        if callable(set_ctx := getattr(self, "set_callback_context", None)):
            set_ctx(run_id, emit)
        try:
            yield
        finally:
            if callable(clear_ctx := getattr(self, "clear_callback_context", None)):
                clear_ctx()

    def complete(self, **kwargs: Unpack[CompleteKwargs]) -> ModelResponse | Iterable[Any]:
        raise NotImplementedError

    async def acomplete(
        self, **kwargs: Unpack[CompleteKwargs]
    ) -> ModelResponse | AsyncIterable[Any] | Iterable[Any]:
        raise NotImplementedError

    def structured_complete(self, **kwargs: Unpack[StructuredKwargs]) -> Any:
        raise NotImplementedError

    async def astructured_complete(self, **kwargs: Unpack[StructuredKwargs]) -> Any:
        raise NotImplementedError
