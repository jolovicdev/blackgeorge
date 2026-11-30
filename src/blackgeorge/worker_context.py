import asyncio
import json
from typing import TYPE_CHECKING, Any

from blackgeorge.adapters.base import BaseModelAdapter, ModelResponse
from blackgeorge.adapters.cost import model_cost_info, usage_cost
from blackgeorge.core.event_types import EventType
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
    if isinstance(error, ContextLimitError):
        return True
    message = str(error).lower()
    return any(phrase in message for phrase in CONTEXT_LIMIT_ERRORS)


def litellm_model_registered(model_name: str) -> bool:
    return model_cost_info(model_name) is not None


def token_count(model_name: str, text: str) -> int:
    if not text:
        return 0
    try:
        import litellm

        count = litellm.token_counter(
            model=model_name,
            messages=[{"role": "user", "content": text}],
        )
        if isinstance(count, int):
            return count
    except Exception:
        pass
    return max(1, len(text) // 4)


def chunk_text(model_name: str, text: str, target_tokens: int) -> list[str]:
    if not text:
        return [""]
    total_tokens = token_count(model_name, text)
    if total_tokens <= target_tokens:
        return [text]
    chunk_size = max(200, int(len(text) * (target_tokens / total_tokens)))
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def message_summary_text(message: Message) -> str:
    parts: list[str] = []
    if message.content:
        if isinstance(message.content, str):
            parts.append(message.content)
        else:
            text_parts: list[str] = []
            for part in message.content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") not in {"text", "input_text", "output_text"}:
                    continue
                text_value = part.get("text")
                if isinstance(text_value, str) and text_value:
                    text_parts.append(text_value)
            if text_parts:
                parts.append(" ".join(text_parts))
            else:
                parts.append("[multimodal message]")
    if message.tool_calls:
        calls: list[str] = []
        for call in message.tool_calls:
            args = json.dumps(call.arguments, ensure_ascii=True, sort_keys=True)
            calls.append(f"{call.name}({args})")
        parts.append(f"tool_calls={'; '.join(calls)}")
    if message.role == "tool" and message.tool_call_id:
        parts.append(f"tool_call_id={message.tool_call_id}")
    if not parts:
        return ""
    return f"{message.role}: " + " ".join(parts)


async def asummarize_chunk(
    adapter: BaseModelAdapter,
    model_name: str,
    chunk: str,
    temperature: float | None,
    *,
    run_id: str | None = None,
    emit: "EventEmitter | None" = None,
    metrics: dict[str, Any] | None = None,
    usage_totals: dict[str, Any] | None = None,
    num_retries: int | None = None,
    drop_params: bool | None = None,
    extra_body: dict[str, Any] | None = None,
) -> str:
    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": SUMMARY_INSTRUCTION.format(content=chunk)},
        ],
        "tools": None,
        "tool_choice": None,
        "temperature": temperature,
        "max_tokens": SUMMARY_MAX_OUTPUT_TOKENS,
        "stream": False,
        "stream_options": None,
    }
    if num_retries is not None:
        kwargs["num_retries"] = num_retries
    if drop_params is not None:
        kwargs["drop_params"] = drop_params
    if extra_body is not None:
        kwargs["extra_body"] = extra_body

    async def invoke() -> Any:
        try:
            return await adapter.acomplete(**kwargs)
        except NotImplementedError:
            return await asyncio.to_thread(adapter.complete, **kwargs)

    if run_id is not None and emit is not None:
        with adapter.callback_scope(run_id, emit):
            response = await invoke()
    else:
        response = await invoke()

    if isinstance(response, ModelResponse):
        if response.usage and metrics is not None and usage_totals is not None:
            record_turn(
                metrics,
                usage_totals,
                response.usage,
                usage_cost(model_name, response.usage),
            )
        return response.content or ""
    return ""


def _summary_split(
    messages: list[Message], preserve_recent: bool, message_limit: int | None = None
) -> tuple[list[Message], list[Message], list[Message]]:
    system_messages = [message for message in messages if message.role == "system"]
    non_system = [message for message in messages if message.role != "system"]
    if not non_system:
        return system_messages, [], []
    tail_limit = SUMMARY_TAIL_MESSAGES
    if message_limit is not None:
        tail_limit = min(tail_limit, max(0, message_limit - len(system_messages) - 1))
    if len(non_system) <= tail_limit:
        if preserve_recent:
            return system_messages, [], non_system
        return system_messages, non_system, []
    boundary = len(non_system) - tail_limit if preserve_recent else len(non_system)
    boundary = _preserve_tool_call_boundary(non_system, boundary)
    return system_messages, non_system[:boundary], non_system[boundary:]


def _preserve_tool_call_boundary(messages: list[Message], boundary: int) -> int:
    boundary = min(max(boundary, 0), len(messages))
    while boundary > 0:
        tail_tool_call_ids = {
            message.tool_call_id
            for message in messages[boundary:]
            if message.role == "tool" and message.tool_call_id
        }
        if not tail_tool_call_ids:
            return boundary
        matching_assistant_index: int | None = None
        for index in range(boundary - 1, -1, -1):
            message = messages[index]
            if message.role != "assistant" or not message.tool_calls:
                continue
            if any(call.id in tail_tool_call_ids for call in message.tool_calls):
                matching_assistant_index = index
                break
        if matching_assistant_index is None:
            return boundary
        boundary = matching_assistant_index
    return boundary


async def asummarize_messages(
    adapter: BaseModelAdapter,
    model_name: str,
    messages: list[Message],
    temperature: float | None,
    *,
    run_id: str | None = None,
    emit: "EventEmitter | None" = None,
    metrics: dict[str, Any] | None = None,
    usage_totals: dict[str, Any] | None = None,
    num_retries: int | None = None,
    drop_params: bool | None = None,
    extra_body: dict[str, Any] | None = None,
) -> str | None:
    lines = [message_summary_text(message) for message in messages]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    text = "\n".join(lines)
    target_tokens = SUMMARY_CHUNK_TOKENS
    attempts = 0
    while attempts < SUMMARY_ATTEMPT_LIMIT:
        try:
            chunks = chunk_text(model_name, text, target_tokens)
            summaries: list[str] = []
            for chunk in chunks:
                summary = await asummarize_chunk(
                    adapter,
                    model_name,
                    chunk,
                    temperature,
                    run_id=run_id,
                    emit=emit,
                    metrics=metrics,
                    usage_totals=usage_totals,
                    num_retries=num_retries,
                    drop_params=drop_params,
                    extra_body=extra_body,
                )
                if summary:
                    summaries.append(summary)
            if not summaries:
                return None
            merged = "\n".join(summaries)
            if len(summaries) > 1:
                combined = await asummarize_chunk(
                    adapter,
                    model_name,
                    merged,
                    temperature,
                    run_id=run_id,
                    emit=emit,
                    metrics=metrics,
                    usage_totals=usage_totals,
                    num_retries=num_retries,
                    drop_params=drop_params,
                    extra_body=extra_body,
                )
                merged = combined or merged
            return merged
        except Exception as exc:
            if not is_context_limit_error(exc):
                raise
            attempts += 1
            target_tokens = max(200, target_tokens // 2)
    return None


def _commit_context_summary(
    *,
    model_name: str,
    messages: list[Message],
    system_messages: list[Message],
    head: list[Message],
    tail: list[Message],
    summary: str,
    metrics: dict[str, Any],
    emit: "EventEmitter",
    worker_name: str,
    model_registered: bool,
) -> bool:
    summary_message = Message(
        role="user",
        content=f"Summary of previous context:\n{summary}",
        metadata={"summary": True},
    )
    messages[:] = system_messages + [summary_message] + tail
    info = {
        "model": model_name,
        "summarized_messages": len(head),
        "kept_messages": len(tail),
    }
    if not model_registered:
        info["unregistered_model"] = True
        info["registration_hint"] = MODEL_REGISTRATION_HINT
        warnings = metrics.setdefault("warnings", [])
        if isinstance(warnings, list) and MODEL_REGISTRATION_HINT not in warnings:
            warnings.append(MODEL_REGISTRATION_HINT)
    summaries = metrics.setdefault("context_summaries", [])
    if isinstance(summaries, list):
        summaries.append(info)
    emit(EventType.WORKER_CONTEXT_SUMMARIZED, worker_name, info)
    return True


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
    system_messages, head, tail = _summary_split(messages, preserve_recent, message_limit)
    if not head:
        return False
    try:
        summary = await asummarize_messages(
            adapter,
            model_name,
            head,
            temperature,
            run_id=run_id,
            emit=emit,
            metrics=metrics,
            usage_totals=usage_totals,
            num_retries=num_retries,
            drop_params=drop_params,
            extra_body=extra_body,
        )
    except Exception:
        return False
    if summary is None:
        return False
    return _commit_context_summary(
        model_name=model_name,
        messages=messages,
        system_messages=system_messages,
        head=head,
        tail=tail,
        summary=summary,
        metrics=metrics,
        emit=emit,
        worker_name=worker_name,
        model_registered=model_registered,
    )


def context_error_message(model_registered: bool, allow_summary: bool) -> str:
    if allow_summary:
        message = "Context length exceeded after summarization attempts."
    else:
        message = (
            "Context length exceeded. Set Desk(respect_context_window=True) to allow summarization."
        )
    if not model_registered:
        message = f"{message} {MODEL_REGISTRATION_HINT}"
    return message
