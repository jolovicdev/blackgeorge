import json
from collections.abc import Callable
from typing import Any, cast

from pydantic import BaseModel

from blackgeorge.core.event import EventType
from blackgeorge.core.job import Job
from blackgeorge.core.message import Message
from blackgeorge.core.tool_call import ToolCall
from blackgeorge.tools.base import Tool, ToolResult
from blackgeorge.utils import to_json_value

_MULTIMODAL_FIELDS: dict[str, tuple[str, ...]] = {
    "text": ("text",),
    "image_url": ("image_url",),
    "video_url": ("video_url",),
    "file": ("file",),
    "audio_url": ("audio_url",),
    "input_text": ("text",),
    "input_image": ("image_url", "file_id"),
    "input_audio": ("input_audio",),
}


def _dump_json(value: Any) -> str:
    return json.dumps(to_json_value(value), ensure_ascii=True, default=str)


def _is_multimodal_blocks(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, dict)
            and isinstance(t := item.get("type"), str)
            and (req := _MULTIMODAL_FIELDS.get(t)) is not None
            and any(f in item for f in req)
            for item in value
        )
    )


def render_input(value: Any) -> str | list[dict[str, Any]]:
    if isinstance(value, str):
        return value
    if _is_multimodal_blocks(value) and isinstance(payload := to_json_value(value), list):
        return cast(list[dict[str, Any]], payload)
    return _dump_json(value)


def messages_to_payload(messages: list[Message]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for msg in messages:
        item: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.role == "assistant":
            if msg.reasoning_content is not None:
                item["reasoning_content"] = msg.reasoning_content
            if msg.thinking_blocks is not None:
                item["thinking_blocks"] = msg.thinking_blocks
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": _dump_json(c.arguments)},
                    }
                    for c in msg.tool_calls
                ]
        if msg.role == "tool" and msg.tool_call_id:
            item["tool_call_id"] = msg.tool_call_id
        payload.append(item)
    return payload


def tool_schemas(tools: list[Tool]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.schema},
        }
        for t in tools
    ]


def system_message(instructions: str | None, job: Job) -> str | None:
    parts = [
        p
        for p in (
            instructions,
            f"Expected output: {job.expected_output}" if job.expected_output else None,
            f"Constraints: {_dump_json(job.constraints)}" if job.constraints else None,
        )
        if p
    ]
    return "\n\n".join(parts) if parts else None


def structured_content(value: Any) -> str:
    if isinstance(value, BaseModel):
        return value.model_dump_json(warnings=False)
    return _dump_json(value)


def _dump_raw_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def tool_message(result: ToolResult | dict[str, Any], tool_call: ToolCall) -> Message:
    if isinstance(result, ToolResult):
        if result.content is not None:
            content = result.content
        elif result.data is not None:
            content = _dump_raw_json(result.data)
        else:
            content = result.error or ""
    else:
        content = _dump_raw_json(result)
    return Message(role="tool", content=content, tool_call_id=tool_call.id)


def replace_tool_call(tool_calls: list[ToolCall], updated: ToolCall) -> None:
    for i, call in enumerate(tool_calls):
        if call.id == updated.id:
            tool_calls[i] = updated
            return
    raise ValueError(f"Tool call {updated.id} not found")


def emit_assistant_message(
    emit: Callable[[str, str, dict[str, Any]], None], worker_name: str, message: Message
) -> None:
    payload: dict[str, Any] = {"content": message.content}
    if message.tool_calls:
        payload["tool_calls"] = [
            {"id": c.id, "name": c.name, "arguments": c.arguments} for c in message.tool_calls
        ]
    emit(EventType.ASSISTANT_MESSAGE, worker_name, payload)
