from typing import Any, Unpack

from pydantic import BaseModel, TypeAdapter

from blackgeorge.adapters.base import (
    BaseModelAdapter,
    CompleteKwargs,
    ModelResponse,
    StructuredKwargs,
    StructuredResponse,
)


class ScriptedAdapter(BaseModelAdapter):
    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def _next_response(self, kind: str) -> ModelResponse:
        if not self._responses:
            raise RuntimeError(
                f"ScriptedAdapter received a {kind} call but no scripted responses remain"
            )
        return self._responses.pop(0)

    @staticmethod
    def _structured_value(response: ModelResponse, response_schema: Any) -> StructuredResponse:
        if response.content is None:
            raise RuntimeError("Scripted structured responses must define content")
        if isinstance(response_schema, TypeAdapter):
            return StructuredResponse(
                response_schema.validate_json(response.content), response.usage
            )
        if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
            return StructuredResponse(
                response_schema.model_validate_json(response.content), response.usage
            )
        raise TypeError(f"Unsupported response_schema type: {type(response_schema).__name__}")

    def complete(self, **kwargs: Unpack[CompleteKwargs]) -> ModelResponse:
        self.calls.append(
            {
                "kind": "complete",
                "model": kwargs["model"],
                "messages": kwargs["messages"],
                "tools": kwargs.get("tools"),
                "stream": kwargs.get("stream", False),
                "response_schema": kwargs.get("response_schema"),
            }
        )
        return self._next_response("completion")

    async def acomplete(self, **kwargs: Unpack[CompleteKwargs]) -> ModelResponse:
        return self.complete(**kwargs)

    def structured_complete(self, **kwargs: Unpack[StructuredKwargs]) -> StructuredResponse:
        self.calls.append(
            {
                "kind": "structured",
                "model": kwargs["model"],
                "messages": kwargs["messages"],
                "response_schema": kwargs["response_schema"],
                "thinking": kwargs.get("thinking"),
                "extra_body": kwargs.get("extra_body"),
            }
        )
        return self._structured_value(
            self._next_response("structured completion"), kwargs["response_schema"]
        )

    async def astructured_complete(self, **kwargs: Unpack[StructuredKwargs]) -> StructuredResponse:
        return self.structured_complete(**kwargs)
