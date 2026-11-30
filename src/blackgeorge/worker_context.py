import asyncio
import contextlib
import json
from typing import TYPE_CHECKING, Any

from blackgeorge.adapters.base import BaseModelAdapter, ModelResponse
from blackgeorge.adapters.cost import model_cost_info, usage_cost
from blackgeorge.core.event import EventType
from blackgeorge.core.message import Message
from blackgeorge.core.usage import record_turn
from blackgeorge.exceptions import ContextLimitError

if TYPE_CHECKING:
    from blackgeorge.config import EventEmitter

CONTEXT_LIMIT_ERRORS = (
    "expected a string with maximum length",
    "maximum context length",
    "context length exceeded",
    "context_length_exceeded",
    "context window full",
    "too many tokens",
    "input is too long",
    "exceeds token limit",
)
SUMMARY_SYSTEM_PROMPT = (
    "You are a summarization assistant. Preserve key facts, decisions, tool results, "
    "names, numbers, and user constraints. Be concise and avoid adding information."
)
SUMMARY_INSTRUCTION = "Summarize the following conversation history:\n\n{content}"
SUMMARY_CHUNK_TOKENS = 2000
SUMMARY_TAIL_MESSAGES = 4
SUMMARY_ATTEMPT_LIMIT = 2
SUMMARY_MAX_OUTPUT_TOKENS = 800
MODEL_REGISTRATION_HINT = (
    "Register the model in LiteLLM with context window and token limits "
    "(register_model or proxy model_info) for accurate context handling."
)


def is_context_limit_error(error: Exception) -> bool:
    return isinstance(error, ContextLimitError) or any(
        phrase in str(error).lower() for phrase in CONTEXT_LIMIT_ERRORS
    )


def litellm_model_registered(model_name: str) -> bool:
    return model_cost_info(model_name) is not None


def _chunk_text(model_name: str, text: str, target_tokens: int) -> list[str]:
    if not text:
        return [""]
    total = max(1, len(text) // 4)
    with contextlib.suppress(Exception):
        import litellm

        count = litellm.token_counter(
            model=model_name, messages=[{"role": "user", "content": text}]
        )
        if isinstance(count, int):
            total = count
    if total <= target_tokens:
        return [text]
    size = max(200, int(len(text) * (target_tokens / total)))
    return [text[i : i + size] for i in range(0, len(text), size)]


def message_summary_text(message: Message) -> str:
    parts: list[str] = []
    if message.content:
        if isinstance(message.content, str):
            parts.append(message.content)
        else:
            texts = [
                t
                for part in message.content
                if isinstance(part, dict)
                and part.get("type") in {"text", "input_text", "output_text"}
                and isinstance(t := part.get("text"), str)
                and t
            ]
            parts.append(" ".join(texts) if texts else "[multimodal message]")
    if message.tool_calls:
        calls = [
            f"{c.name}({json.dumps(c.arguments, ensure_ascii=True, sort_keys=True)})"
            for c in message.tool_calls
        ]
        parts.append(f"tool_calls={'; '.join(calls)}")
    if message.role == "tool" and message.tool_call_id:
        parts.append(f"tool_call_id={message.tool_call_id}")
    return f"{message.role}: {' '.join(parts)}" if parts else ""


def _summary_split(
    messages: list[Message], preserve_recent: bool, message_limit: int | None = None
) -> tuple[list[Message], list[Message], list[Message]]:
    sys_msgs = [m for m in messages if m.role == "system"]
    rest = [m for m in messages if m.role != "system"]
    if not rest:
        return sys_msgs, [], []
    tail = SUMMARY_TAIL_MESSAGES
    if message_limit is not None:
        tail = min(tail, max(0, message_limit - len(sys_msgs) - 1))
    if len(rest) <= tail:
        return (sys_msgs, [], rest) if preserve_recent else (sys_msgs, rest, [])
    boundary = min(max(len(rest) - tail if preserve_recent else len(rest), 0), len(rest))
    while boundary > 0:
        ids = {m.tool_call_id for m in rest[boundary:] if m.role == "tool" and m.tool_call_id}
        if not ids:
            break
        match = next(
            (
                i
                for i in range(boundary - 1, -1, -1)
                if rest[i].role == "assistant"
                and rest[i].tool_calls
                and any(c.id in ids for c in rest[i].tool_calls)
            ),
            None,
        )
        if match is None:
            break
        boundary = match
    return sys_msgs, rest[:boundary], rest[boundary:]


async def aapply_context_summary(
    *,
    adapter: BaseModelAdapter,
    model_name: str,
    messages: list[Message],
    temperature: float | None,
    metrics: dict[str, Any],
    emit: "EventEmitter",
    worker_name: str,
    model_registered: bool,
    preserve_recent: bool = True,
    message_limit: int | None = None,
    run_id: str | None = None,
    usage_totals: dict[str, Any] | None = None,
    num_retries: int | None = None,
    drop_params: bool | None = None,
    extra_body: dict[str, Any] | None = None,
) -> bool:
    sys_msgs, head, tail = _summary_split(messages, preserve_recent, message_limit)
    if not head:
        return False

    base_kwargs: dict[str, Any] = {
        "model": model_name,
        "tools": None,
        "tool_choice": None,
        "temperature": temperature,
        "max_tokens": SUMMARY_MAX_OUTPUT_TOKENS,
        "stream": False,
        "stream_options": None,
    }
    for key, val in (
        ("num_retries", num_retries),
        ("drop_params", drop_params),
        ("extra_body", extra_body),
    ):
        if val is not None:
            base_kwargs[key] = val

    async def summarize_chunk(chunk: str) -> str:
        kw = {
            **base_kwargs,
            "messages": [
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": SUMMARY_INSTRUCTION.format(content=chunk)},
            ],
        }
        scope = (
            adapter.callback_scope(run_id, emit) if run_id is not None else contextlib.nullcontext()
        )
        with scope:
            try:
                resp = await adapter.acomplete(**kw)
            except NotImplementedError:
                resp = await asyncio.to_thread(adapter.complete, **kw)
        if isinstance(resp, ModelResponse):
            if resp.usage and usage_totals is not None:
                record_turn(metrics, usage_totals, resp.usage, usage_cost(model_name, resp.usage))
            return resp.content or ""
        return ""

    lines = [line for msg in head if (line := message_summary_text(msg))]
    summary: str | None = "" if not lines else None
    if lines:
        text, target = "\n".join(lines), SUMMARY_CHUNK_TOKENS
        for _ in range(SUMMARY_ATTEMPT_LIMIT):
            try:
                parts = [
                    s
                    for ch in _chunk_text(model_name, text, target)
                    if (s := await summarize_chunk(ch))
                ]
                if not parts:
                    return False
                merged = "\n".join(parts)
                if len(parts) > 1:
                    merged = await summarize_chunk(merged) or merged
                summary = merged
                break
            except Exception as exc:
                if not is_context_limit_error(exc):
                    return False
                target = max(200, target // 2)
    if summary is None:
        return False

    messages[:] = sys_msgs + [
        Message(
            role="user",
            content=f"Summary of previous context:\n{summary}",
            metadata={"summary": True},
        ),
        *tail,
    ]
    info: dict[str, Any] = {
        "model": model_name,
        "summarized_messages": len(head),
        "kept_messages": len(tail),
    }
    if not model_registered:
        info["unregistered_model"], info["registration_hint"] = True, MODEL_REGISTRATION_HINT
        warnings = metrics.setdefault("warnings", [])
        if isinstance(warnings, list) and MODEL_REGISTRATION_HINT not in warnings:
            warnings.append(MODEL_REGISTRATION_HINT)
    summaries = metrics.setdefault("context_summaries", [])
    if isinstance(summaries, list):
        summaries.append(info)
    emit(EventType.WORKER_CONTEXT_SUMMARIZED, worker_name, info)
    return True


def context_error_message(model_registered: bool, allow_summary: bool) -> str:
    msg = (
        "Context length exceeded after summarization attempts."
        if allow_summary
        else (
            "Context length exceeded. Set Desk(respect_context_window=True) to allow summarization."
        )
    )
    return msg if model_registered else f"{msg} {MODEL_REGISTRATION_HINT}"
