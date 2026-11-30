import importlib
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_serializer, field_validator

from blackgeorge.core.message import Message
from blackgeorge.utils import new_id


def _resolve_model(module: str, qualname: str) -> type[BaseModel] | None:
    try:
        target: Any = importlib.import_module(module)
    except Exception:
        return None
    for part in qualname.split("."):
        target = getattr(target, part, None)
        if target is None:
            return None
    return target if isinstance(target, type) and issubclass(target, BaseModel) else None


class Job(BaseModel):
    id: str = Field(default_factory=new_id)
    input: Any
    expected_output: str | None = None
    tools_override: list[Any] | None = None
    response_schema: type[BaseModel] | TypeAdapter[Any] | None = None
    constraints: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    initial_messages: list[Message] | None = None
    thinking: dict[str, Any] | None = None
    structured_stream_mode: Literal["off", "preview"] | None = None
    drop_params: bool | None = None
    extra_body: dict[str, Any] | None = None

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    @field_validator("response_schema", mode="before")
    @classmethod
    def _deserialize_response_schema(cls, value: Any) -> Any:
        if value is None or isinstance(value, (TypeAdapter, type)):
            return value
        if isinstance(value, dict):
            module, qualname = value.get("module"), value.get("qualname")
            if isinstance(module, str) and isinstance(qualname, str):
                model = _resolve_model(module, qualname)
                if model is not None:
                    return TypeAdapter(model) if value.get("kind") == "adapter_model" else model
        elif isinstance(value, str) and value.startswith("<class '") and value.endswith("'>"):
            module, _, qualname = value[8:-2].rpartition(".")
            if module and qualname:
                return _resolve_model(module, qualname)
        return None

    @field_serializer("response_schema", when_used="json")
    def _serialize_response_schema(self, value: Any) -> Any:
        if value is None:
            return None
        kind, target = (
            ("adapter_model", getattr(value, "_type", None))
            if isinstance(value, TypeAdapter)
            else ("model", value)
        )
        if isinstance(target, type) and issubclass(target, BaseModel):
            return {"kind": kind, "module": target.__module__, "qualname": target.__qualname__}
        return str(value)

    @field_serializer("tools_override", when_used="json")
    def _serialize_tools_override(self, value: Any) -> Any:
        return None if value is None else [getattr(t, "name", str(t)) for t in value]
