import json
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from typing import Any, cast
from uuid import uuid4

from pydantic import BaseModel


def new_id() -> str:
    return uuid4().hex


def utc_now() -> datetime:
    return datetime.now(UTC)


def to_json_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", warnings=False)
    if is_dataclass(value) and not isinstance(value, type):
        return to_json_value(asdict(cast(Any, value)))
    if isinstance(value, dict):
        return {k: to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_value(v) for v in value]
    return value


def parse_tool_arguments(value: Any, raw_limit: int = 100) -> tuple[dict[str, Any], str | None]:
    if value is None or value == "":
        return {}, None
    if isinstance(value, dict):
        return dict(value), None
    if not isinstance(value, str):
        return {}, f"Unsupported tool arguments type: {type(value).__name__}"
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        return {}, f"Invalid JSON in tool arguments: {exc}. Raw: {value[:raw_limit]}"
    if not isinstance(parsed, dict):
        return {}, "Tool arguments JSON must decode to an object"
    return parsed, None
