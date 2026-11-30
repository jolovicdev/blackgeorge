import asyncio
import contextlib
import inspect
import threading
import warnings
from collections.abc import AsyncIterable, Callable, Iterable, Iterator
from typing import Any, cast

from blackgeorge.adapters.base import ModelResponse, StructuredResponse
from blackgeorge.adapters.cost import usage_cost
from blackgeorge.async_utils import ensure_not_running_loop
from blackgeorge.config import RunConfig
from blackgeorge.core.event_types import EventType
from blackgeorge.core.job import Job
from blackgeorge.core.message import Message
from blackgeorge.core.report import Report
from blackgeorge.core.usage import record_turn, restore_totals, totals_from_metrics
from blackgeorge.runner.loop_state import CompletionContext, LoopState
from blackgeorge.runner.streaming import (
    StreamToolCallAccumulator,
    is_stream_unsupported_error,
    parse_structured_stream_json,
)
from blackgeorge.store.state import RunState
from blackgeorge.tools.base import Tool, ToolResult
from blackgeorge.tools.execution import aexecute_tool
from blackgeorge.tools.registry import Toolbelt
from blackgeorge.worker_context import (
    aapply_context_summary,
    is_context_limit_error,
    litellm_model_registered,
)
from blackgeorge.worker_messages import (
    chunk_content,
    chunk_reasoning_content,
    chunk_thinking_blocks,
    chunk_usage,
    emit_assistant_message,
    messages_to_payload,
    render_input,
    system_message,
    tool_schemas,
)
from blackgeorge.worker_runner_helpers import (
    aexecute_tool_calls,
    build_error_report,
    build_report,
    plan_tool_calls,
    record_tool_result,
)
from blackgeorge.worker_tools import resume_argument_key, update_arguments

CONFIRMATION_APPROVALS = {
    "1",
    "approve",
    "approved",
    "confirm",
    "confirmed",
    "ok",
    "okay",
    "y",
    "yes",
}
CONFIRMATION_DECLINES = {
    "",
    "0",
    "cancel",
    "cancelled",
    "decline",
    "declined",
    "deny",
    "denied",
    "false",
    "n",
    "no",
    "reject",
    "rejected",
}

_STREAM_END = object()


def _next_chunk(iterator: Iterator[Any]) -> Any:
    return next(iterator, _STREAM_END)


def _confirmation_approved(decision: Any) -> bool:
    if isinstance(decision, bool):
        return decision
    if decision is None:
        return False
    if isinstance(decision, str):
        normalized = decision.strip().lower()
        if normalized in CONFIRMATION_APPROVALS:
            return True
        if normalized in CONFIRMATION_DECLINES:
            return False
        return bool(normalized)
    return bool(decision)


def _supported_kwargs(method: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(method).parameters
    return {key: value for key, value in kwargs.items() if key in parameters}


def _record_usage(ctx: CompletionContext, usage: dict[str, Any]) -> None:
    if not usage:
        return
    record_turn(
        ctx.state.metrics, ctx.config.usage_totals, usage, usage_cost(ctx.model_name, usage)
    )


class WorkerRunner:
    def __init__(self, name: str, toolbelt: Toolbelt, instructions: str | None) -> None:
        self.name = name
        self.toolbelt = toolbelt
        self.instructions = instructions

    def _build_messages(self, job: Job) -> list[Message]:
        messages: list[Message] = []
        if job.initial_messages:
            messages.extend(job.initial_messages)
        system_content = system_message(self.instructions, job)
        if system_content:
            if not messages or messages[0].role != "system":
                messages.insert(0, Message(role="system", content=system_content))
            else:
                messages[0] = messages[0].model_copy(
                    update={"content": f"{messages[0].content}\n\n{system_content}"}
                )
        messages.append(Message(role="user", content=render_input(job.input)))
        return messages

    def _resolve_tools(self, job: Job) -> list[Tool]:
        if job.tools_override is not None:
            resolved: list[Tool] = []
            for item in job.tools_override:
                if isinstance(item, Tool):
                    resolved.append(item)
                    continue
                if isinstance(item, str):
                    tool = self.toolbelt.resolve(item)
                    if tool is not None:
                        resolved.append(tool)
            return resolved
        return self.toolbelt.list()

    def _resolve_resume_tool(self, state: RunState, tool_name: str) -> Tool | None:
        if state.job.tools_override is not None:
            for item in state.job.tools_override:
                if isinstance(item, Tool) and item.name == tool_name:
                    return item
                if isinstance(item, str) and item == tool_name:
                    return self.toolbelt.resolve(item)
            return None
        return self.toolbelt.resolve(tool_name)

    async def _call_adapter(
        self,
        *,
        config: RunConfig,
        model: str,
        messages: list[Message],
        tools: list[Tool],
        stream: bool,
        thinking: dict[str, Any] | None = None,
        drop_params: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        response_schema: Any = None,
    ) -> ModelResponse | AsyncIterable[Any] | Iterable[Any]:
        base_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages_to_payload(messages),
            "tools": tool_schemas(tools) if tools else None,
            "tool_choice": "auto" if tools else None,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "stream": stream,
            "stream_options": config.stream_options,
            "thinking": thinking,
            "drop_params": drop_params,
            "extra_body": extra_body,
            "num_retries": config.num_retries,
        }
        optional_kwargs = (
            {"response_schema": response_schema} if response_schema is not None else {}
        )
        try:
            return await config.adapter.acomplete(
                **base_kwargs,
                **_supported_kwargs(config.adapter.acomplete, optional_kwargs),
            )
        except NotImplementedError:
            return await asyncio.to_thread(
                config.adapter.complete,
                **base_kwargs,
                **_supported_kwargs(config.adapter.complete, optional_kwargs),
            )

    async def _astructured_completion(
        self,
        *,
        ctx: CompletionContext,
        job: Job,
        response_schema: Any,
    ) -> Any:
        config = ctx.config
        payload = messages_to_payload(ctx.state.messages)
        options = {
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "thinking": job.thinking,
            "drop_params": job.drop_params,
            "extra_body": job.extra_body,
            "num_retries": config.num_retries,
        }
        with config.adapter.callback_scope(config.run_id, config.emit):
            try:
                astructured_complete = config.adapter.astructured_complete
                result = await astructured_complete(
                    model=ctx.model_name,
                    messages=payload,
                    response_schema=response_schema,
                    retries=config.structured_output_retries,
                    **_supported_kwargs(astructured_complete, options),
                )
            except NotImplementedError:
                structured_complete = config.adapter.structured_complete
                result = await asyncio.to_thread(
                    structured_complete,
                    model=ctx.model_name,
                    messages=payload,
                    response_schema=response_schema,
                    retries=config.structured_output_retries,
                    **_supported_kwargs(structured_complete, options),
                )
        if isinstance(result, StructuredResponse):
            _record_usage(ctx, result.usage)
            return result.data
        return result

    async def _acompletion(
        self,
        *,
        config: RunConfig,
        model: str,
        messages: list[Message],
        tools: list[Tool],
        thinking: dict[str, Any] | None = None,
        drop_params: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        response_schema: Any = None,
    ) -> ModelResponse:
        with config.adapter.callback_scope(config.run_id, config.emit):
            response = await self._call_adapter(
                config=config,
                model=model,
                messages=messages,
                tools=tools,
                stream=False,
                thinking=thinking,
                drop_params=drop_params,
                extra_body=extra_body,
                response_schema=response_schema,
            )
        if isinstance(response, ModelResponse):
            return response
        return ModelResponse(content=None, tool_calls=[], usage={}, raw=response)

    async def _astream_completion(
        self,
        *,
        config: RunConfig,
        model: str,
        messages: list[Message],
        tools: list[Tool],
        on_token: Callable[[str, str], None],
        thinking: dict[str, Any] | None = None,
        drop_params: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        response_schema: Any = None,
    ) -> ModelResponse:
        with config.adapter.callback_scope(config.run_id, config.emit):
            try:
                stream = await self._call_adapter(
                    config=config,
                    model=model,
                    messages=messages,
                    tools=tools,
                    stream=True,
                    thinking=thinking,
                    drop_params=drop_params,
                    extra_body=extra_body,
                    response_schema=response_schema,
                )
            except Exception as exc:
                if is_stream_unsupported_error(exc):
                    return await self._acompletion(
                        config=config,
                        model=model,
                        messages=messages,
                        tools=tools,
                        thinking=thinking,
                        drop_params=drop_params,
                        extra_body=extra_body,
                        response_schema=response_schema,
                    )
                raise
            if isinstance(stream, ModelResponse):
                return stream
            is_async_stream = hasattr(stream, "__aiter__")
            is_sync_stream = hasattr(stream, "__iter__") and not isinstance(
                stream, (str, bytes, bytearray, dict)
            )
            if not is_async_stream and not is_sync_stream:
                return await self._acompletion(
                    config=config,
                    model=model,
                    messages=messages,
                    tools=tools,
                    thinking=thinking,
                    drop_params=drop_params,
                    extra_body=extra_body,
                    response_schema=response_schema,
                )

            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            thinking_blocks: list[dict[str, Any]] = []
            accumulator = StreamToolCallAccumulator({tool.name for tool in tools}, on_token)
            usage: dict[str, Any] = {}

            def process_chunk(chunk: Any) -> None:
                nonlocal usage
                token = chunk_content(chunk)
                if token:
                    content_parts.append(token)
                    on_token(token, "content")
                accumulator.consume_chunk(chunk)
                reasoning = chunk_reasoning_content(chunk)
                if reasoning:
                    reasoning_parts.append(reasoning)
                blocks = chunk_thinking_blocks(chunk)
                if blocks:
                    thinking_blocks.extend(blocks)
                usage_chunk = chunk_usage(chunk)
                if usage_chunk:
                    usage = usage_chunk

            stream_lock = threading.Lock()
            close_requested = False
            in_next = False
            sync_close = getattr(stream, "close", None) if not is_async_stream else None

            def next_chunk_safe(iterator: Iterator[Any]) -> Any:
                nonlocal in_next
                with stream_lock:
                    if close_requested:
                        return _STREAM_END
                    in_next = True
                try:
                    return _next_chunk(iterator)
                finally:
                    should_close = False
                    with stream_lock:
                        in_next = False
                        should_close = close_requested
                    if should_close and callable(sync_close):
                        with contextlib.suppress(Exception):
                            sync_close()

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
                try:
                    if is_async_stream:
                        async for chunk in cast(AsyncIterable[Any], stream):
                            process_chunk(chunk)
                    else:
                        iterator = iter(cast(Iterable[Any], stream))
                        while True:
                            chunk = await asyncio.to_thread(next_chunk_safe, iterator)
                            if chunk is _STREAM_END:
                                break
                            process_chunk(chunk)
                finally:
                    aclose = getattr(stream, "aclose", None)
                    if callable(aclose):
                        await aclose()
                    elif callable(sync_close):
                        should_close_now = False
                        with stream_lock:
                            close_requested = True
                            should_close_now = not in_next
                        if should_close_now:
                            sync_close()
            return ModelResponse(
                content="".join(content_parts),
                reasoning_content="".join(reasoning_parts) or None,
                thinking_blocks=thinking_blocks or None,
                tool_calls=accumulator.build(),
                usage=usage,
                raw=stream,
            )

    async def _apply_context_summary(
        self,
        ctx: CompletionContext,
        *,
        job: Job | None = None,
        preserve_recent: bool = True,
        message_limit: int | None = None,
    ) -> bool:
        return await aapply_context_summary(
            adapter=ctx.config.adapter,
            model_name=ctx.model_name,
            messages=ctx.state.messages,
            temperature=ctx.config.temperature,
            metrics=ctx.state.metrics,
            emit=ctx.config.emit,
            worker_name=ctx.state.worker_name,
            model_registered=ctx.state.model_registered,
            preserve_recent=preserve_recent,
            message_limit=message_limit,
            run_id=ctx.config.run_id,
            usage_totals=ctx.config.usage_totals,
            num_retries=ctx.config.num_retries,
            drop_params=job.drop_params if job is not None else None,
            extra_body=job.extra_body if job is not None else None,
        )

    async def _retry_context_or_report(
        self, ctx: CompletionContext, job: Job | None = None
    ) -> Report | None:
        return await ctx.handle_context_limit(
            lambda: self._apply_context_summary(ctx, job=job, preserve_recent=False)
        )

    async def _acquire_turn_response(
        self,
        *,
        ctx: CompletionContext,
        job: Job,
        tools: list[Tool],
        response_schema: Any,
        structured_stream_mode: str,
    ) -> tuple[ModelResponse | None, Report | None]:
        on_token = ctx.emit_token
        if ctx.config.stream and response_schema is None:
            try:
                response = await self._astream_completion(
                    config=ctx.config,
                    model=ctx.model_name,
                    messages=ctx.state.messages,
                    tools=tools,
                    on_token=on_token,
                    thinking=job.thinking,
                    drop_params=job.drop_params,
                    extra_body=job.extra_body,
                )
                return response, None
            except Exception as exc:
                if not is_context_limit_error(exc):
                    raise
                report = await self._retry_context_or_report(ctx, job)
                return None, report

        if (
            ctx.config.stream
            and response_schema
            and not tools
            and structured_stream_mode == "preview"
        ):
            try:
                streamed = await self._astream_completion(
                    config=ctx.config,
                    model=ctx.model_name,
                    messages=ctx.state.messages,
                    tools=[],
                    on_token=on_token,
                    thinking=job.thinking,
                    drop_params=job.drop_params,
                    extra_body=job.extra_body,
                    response_schema=response_schema,
                )
            except Exception as exc:
                if not is_context_limit_error(exc):
                    raise
                report = await self._retry_context_or_report(ctx, job)
                return None, report
            _record_usage(ctx, streamed.usage)
            try:
                data = parse_structured_stream_json(response_schema, streamed.content or "")
            except Exception:
                try:
                    data = await self._astructured_completion(
                        ctx=ctx,
                        job=job,
                        response_schema=response_schema,
                    )
                except Exception as exc:
                    if is_context_limit_error(exc):
                        report = await self._retry_context_or_report(ctx, job)
                        return None, report
                    return None, ctx.fail(str(exc))
            return None, ctx.finalize_structured(data)

        if response_schema and not tools:
            try:
                data = await self._astructured_completion(
                    ctx=ctx,
                    job=job,
                    response_schema=response_schema,
                )
            except Exception as exc:
                if is_context_limit_error(exc):
                    report = await self._retry_context_or_report(ctx, job)
                    return None, report
                return None, ctx.fail(str(exc))
            return None, ctx.finalize_structured(data)

        try:
            response = await self._acompletion(
                config=ctx.config,
                model=ctx.model_name,
                messages=ctx.state.messages,
                tools=tools,
                thinking=job.thinking,
                drop_params=job.drop_params,
                extra_body=job.extra_body,
            )
            return response, None
        except Exception as exc:
            if not is_context_limit_error(exc):
                raise
            report = await self._retry_context_or_report(ctx, job)
            return None, report

    async def _process_turn_response(
        self,
        *,
        ctx: CompletionContext,
        job: Job,
        response: ModelResponse,
        response_schema: Any,
        allowed_tools: dict[str, Tool],
    ) -> tuple[Report | None, RunState | None, bool]:
        _record_usage(ctx, response.usage)
        if response.tool_calls:
            assistant_message = Message(
                role="assistant",
                content=response.content or "",
                reasoning_content=response.reasoning_content,
                thinking_blocks=response.thinking_blocks,
                tool_calls=response.tool_calls,
            )
            ctx.state.messages.append(assistant_message)
            emit_assistant_message(ctx.config.emit, self.name, assistant_message)
            plan = plan_tool_calls(
                response=response,
                allowed_tools=allowed_tools,
                tool_calls=ctx.state.tool_calls,
                max_tool_calls=ctx.config.max_tool_calls,
            )
            await aexecute_tool_calls(
                ctx.config,
                plan.ordered_calls,
                plan.executable_calls,
                plan.immediate_results,
                ctx.state.messages,
                ctx.state.tool_calls,
            )
            if plan.max_tool_calls_exceeded:
                return ctx.fail("Max tool calls exceeded"), None, False
            if plan.pending:
                if plan.pending.type == "confirmation":
                    ctx.config.emit(
                        EventType.TOOL_CONFIRMATION_REQUESTED,
                        plan.pending.tool_call.name,
                        {"tool_call_id": plan.pending.tool_call.id},
                    )
                elif plan.pending.type == "user_input":
                    ctx.config.emit(
                        EventType.TOOL_USER_INPUT_REQUESTED,
                        plan.pending.tool_call.name,
                        {"tool_call_id": plan.pending.tool_call.id},
                    )
                ctx.config.emit(
                    EventType.WORKER_PAUSED,
                    self.name,
                    {"pending_action_type": plan.pending.type},
                )
                paused_report, paused_state = ctx.pause(job, plan.pending)
                return paused_report, paused_state, False
            return None, None, True

        if response_schema:
            try:
                data = await self._astructured_completion(
                    ctx=ctx,
                    job=job,
                    response_schema=response_schema,
                )
            except Exception as exc:
                if is_context_limit_error(exc):
                    retry_report = await self._retry_context_or_report(ctx, job)
                    if retry_report:
                        return retry_report, None, False
                    return None, None, True
                return ctx.fail(str(exc)), None, False
            return ctx.finalize_structured(data), None, False

        return ctx.finalize_plain(response), None, False

    async def _arun_loop(
        self, *, ctx: CompletionContext, job: Job
    ) -> tuple[Report, RunState | None]:
        tools = self._resolve_tools(job)
        allowed_tools = {t.name: t for t in tools}
        response_schema = job.response_schema
        structured_stream_mode = job.structured_stream_mode or "off"

        while ctx.state.iteration < ctx.config.max_iterations:
            ctx.state.increment_iteration()
            budget = ctx.config.max_cost_usd
            spent = ctx.config.usage_totals.get("cost_usd", 0.0)
            if budget is not None and spent > budget:
                return ctx.fail(
                    f"Cost budget exceeded: ${spent:.6g} spent, budget is ${budget:.6g}"
                ), None
            if (
                ctx.config.max_context_messages is not None
                and len(ctx.state.messages) > ctx.config.max_context_messages
            ):
                await self._apply_context_summary(
                    ctx, job=job, message_limit=ctx.config.max_context_messages
                )

            response, report = await self._acquire_turn_response(
                ctx=ctx,
                job=job,
                tools=tools,
                response_schema=response_schema,
                structured_stream_mode=structured_stream_mode,
            )
            if report:
                return report, None
            if response is None:
                ctx.state.iteration -= 1
                continue
            report, state, should_continue = await self._process_turn_response(
                ctx=ctx,
                job=job,
                response=response,
                response_schema=response_schema,
                allowed_tools=allowed_tools,
            )
            if report:
                return report, state
            if should_continue:
                continue
        return ctx.fail("Max iterations exceeded"), None

    def run(
        self, config: RunConfig, job: Job, worker_model: str | None = None
    ) -> tuple[Report, RunState | None]:
        ensure_not_running_loop("run", "arun")
        return asyncio.run(self.arun(config, job, worker_model))

    async def arun(
        self, config: RunConfig, job: Job, worker_model: str | None = None
    ) -> tuple[Report, RunState | None]:
        model_name = config.model_name(worker_model)
        messages = self._build_messages(job)
        if not model_name:
            errors = ["Worker model not set"]
            config.emit(EventType.WORKER_FAILED, self.name, {"error": errors[-1]})
            return build_error_report(config.run_id, messages, errors, config.events), None
        state = LoopState(
            run_id=config.run_id,
            worker_name=self.name,
            messages=messages,
            tool_calls=[],
            metrics={},
            errors=[],
            iteration=0,
            context_summaries=0,
            model_registered=litellm_model_registered(model_name),
        )
        ctx = CompletionContext(config=config, model_name=model_name, state=state)
        config.emit(EventType.WORKER_STARTED, self.name, {})
        return await self._arun_loop(ctx=ctx, job=job)

    def resume(
        self,
        config: RunConfig,
        state: RunState,
        decision_or_input: Any,
        worker_model: str | None = None,
    ) -> tuple[Report, RunState | None]:
        ensure_not_running_loop("resume", "aresume")
        return asyncio.run(self.aresume(config, state, decision_or_input, worker_model))

    async def aresume(
        self,
        config: RunConfig,
        state: RunState,
        decision_or_input: Any,
        worker_model: str | None = None,
    ) -> tuple[Report, RunState | None]:
        if config.run_id != state.run_id:
            config = config.with_overrides(run_id=state.run_id)
        restore_totals(config.usage_totals, totals_from_metrics(state.metrics))
        pending = state.pending_action
        if pending is None:
            return build_report(
                config.run_id,
                "failed",
                None,
                None,
                None,
                state.messages,
                state.tool_calls,
                state.metrics,
                config.events,
                None,
                ["No pending action"],
            ), None
        messages = list(state.messages)
        tool_calls = list(state.tool_calls)
        tool = self._resolve_resume_tool(state, pending.tool_call.name)
        if tool is None:
            result = ToolResult(error=f"Tool not found: {pending.tool_call.name}")
            record_tool_result(config, pending.tool_call, result, messages, tool_calls)
        elif pending.type == "confirmation" and not _confirmation_approved(decision_or_input):
            result = ToolResult(error="Tool execution declined")
            record_tool_result(config, pending.tool_call, result, messages, tool_calls)
        else:
            call = pending.tool_call
            if pending.type == "user_input":
                call = update_arguments(call, resume_argument_key(pending), decision_or_input)
            config.emit(EventType.TOOL_STARTED, tool.name, {"tool_call_id": call.id})
            result = await aexecute_tool(tool, call)
            record_tool_result(config, call, result, messages, tool_calls)
        model_name = config.model_name(worker_model)
        if not model_name:
            errors = ["Worker model not set"]
            config.emit(EventType.WORKER_FAILED, self.name, {"error": errors[-1]})
            return build_report(
                config.run_id,
                "failed",
                None,
                None,
                None,
                messages,
                tool_calls,
                dict(state.metrics),
                config.events,
                None,
                errors,
            ), None
        loop_state = LoopState(
            run_id=config.run_id,
            worker_name=self.name,
            messages=messages,
            tool_calls=tool_calls,
            metrics=dict(state.metrics),
            errors=[],
            iteration=state.iteration,
            context_summaries=0,
            model_registered=litellm_model_registered(model_name),
        )
        ctx = CompletionContext(config=config, model_name=model_name, state=loop_state)
        config.emit(EventType.WORKER_STARTED, self.name, {})
        return await self._arun_loop(ctx=ctx, job=state.job)
