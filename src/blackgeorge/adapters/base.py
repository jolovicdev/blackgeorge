from collections.abc import AsyncIterable, Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from blackgeorge.core.tool_call import ToolCall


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
        set_ctx = getattr(self, "set_callback_context", None)
        clear_ctx = getattr(self, "clear_callback_context", None)
        if callable(set_ctx):
            set_ctx(run_id, emit)
        try:
            yield
        finally:
            if callable(clear_ctx):
                clear_ctx()

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
        stream: bool,
        stream_options: dict[str, Any] | None,
        thinking: dict[str, Any] | None = None,
        drop_params: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        num_retries: int | None = None,
        response_schema: Any = None,
    ) -> ModelResponse | Iterable[Any]:
        raise NotImplementedError

    async def acomplete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
        stream: bool,
        stream_options: dict[str, Any] | None,
        thinking: dict[str, Any] | None = None,
        drop_params: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        num_retries: int | None = None,
        response_schema: Any = None,
    ) -> ModelResponse | AsyncIterable[Any] | Iterable[Any]:
        raise NotImplementedError

    def structured_complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        response_schema: Any,
        retries: int,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: dict[str, Any] | None = None,
        drop_params: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        num_retries: int | None = None,
    ) -> Any:
        raise NotImplementedError

    async def astructured_complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        response_schema: Any,
        retries: int,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: dict[str, Any] | None = None,
        drop_params: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        num_retries: int | None = None,
    ) -> Any:
        raise NotImplementedError
