import inspect
from collections.abc import Callable
from typing import Any, cast, get_type_hints

from pydantic import BaseModel, create_model


def _resolve_hints(fn: Callable[..., Any], signature: inspect.Signature) -> dict[str, Any]:
    try:
        return get_type_hints(fn)
    except NameError:
        pass
    globalns = getattr(fn, "__globals__", {})
    hints: dict[str, Any] = {}
    for name, param in signature.parameters.items():
        annotation = param.annotation
        if annotation is inspect.Parameter.empty:
            continue
        if isinstance(annotation, str):
            try:
                hints[name] = eval(annotation, globalns)
            except Exception:
                hints[name] = Any
        else:
            hints[name] = annotation
    return hints


def build_input_model(fn: Callable[..., Any]) -> type[BaseModel]:
    signature = inspect.signature(fn)
    hints = _resolve_hints(fn, signature)
    fields: dict[str, Any] = {}

    for name, param in signature.parameters.items():
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise TypeError(f"Tool parameter '{name}' must accept keyword arguments")
        if param.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
            continue
        annotation = hints.get(name, Any)
        default = param.default if param.default is not inspect.Parameter.empty else ...
        fields[name] = (annotation, default)

    model_name = f"{fn.__name__.title()}Input"
    model = create_model(model_name, **fields)
    return cast(type[BaseModel], model)


def build_schema(input_model: type[BaseModel]) -> dict[str, Any]:
    return input_model.model_json_schema()
