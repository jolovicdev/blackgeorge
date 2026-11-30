import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Unpack, get_args, get_origin

from blackgeorge.adapters.base import ModelResponse, StructuredResponse
from blackgeorge.adapters.cost import usage_cost
from blackgeorge.async_utils import ensure_not_running_loop
from blackgeorge.config import RunConfig
from blackgeorge.core import (
    EventType,
    Job,
    Message,
    PendingAction,
    PendingActionType,
    Report,
    RunStatus,
    ToolCall,
)
from blackgeorge.core.usage import record_turn, restore_totals, totals_from_metrics
from blackgeorge.runner.streaming import (
    aconsume_stream,
    is_stream_unsupported_error,
    parse_structured_stream_json,
)
from blackgeorge.store.state import RunState
from blackgeorge.tools.base import Tool, ToolResult
from blackgeorge.tools.execution import aexecute_tool
from blackgeorge.tools.registry import Toolbelt
from blackgeorge.utils import new_id
from blackgeorge.worker_context import (
    SUMMARY_ATTEMPT_LIMIT,
    aapply_context_summary,
    context_error_message,
    is_context_limit_error,
    litellm_model_registered,
)
from blackgeorge.worker_messages import (
    emit_assistant_message,
    messages_to_payload,
    render_input,
    replace_tool_call,
    structured_content,
    system_message,
    tool_message,
    tool_schemas,
)

_DECLINES = {"", "0", "cancel", "cancelled", "decline", "declined", "deny"} | {
    "denied",
    "false",
    "n",
    "no",
    "reject",
    "rejected",
}


def _supported_kwargs(method: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(method).parameters
    supported = set(params)
    for param in params.values():
        if (
            param.kind == inspect.Parameter.VAR_KEYWORD
            and get_origin(param.annotation) is Unpack
            and (args := get_args(param.annotation))
        ):
            supported.update(getattr(args[0], "__required_keys__", ()))
            supported.update(getattr(args[0], "__optional_keys__", ()))
    return {k: v for k, v in kwargs.items() if k in supported}


async def _call_async_or_sync[T](
    async_fn: Callable[..., Awaitable[T]],
    sync_fn: Callable[..., T],
    required: dict[str, Any],
    optional: dict[str, Any],
) -> T:
    try:
        return await async_fn(**required, **_supported_kwargs(async_fn, optional))
    except NotImplementedError:
        return await asyncio.to_thread(sync_fn, **required, **_supported_kwargs(sync_fn, optional))


def _tool_prompt(tool: Tool, action_type: PendingActionType, call: ToolCall) -> str:
    if action_type == "handoff":
        return f"Handoff requested to agent: {call.arguments.get('agent_name', 'unknown')}"
    if action_type == "user_input":
        if isinstance(q := call.arguments.get("question"), str) and q.strip():
            return q
        return tool.user_input_prompt or tool.description or f"Provide input for {tool.name}"
    base = tool.confirmation_prompt or tool.description or f"Confirm {tool.name}"
    path = call.arguments.get("path")
    return f"{base} ({path})" if isinstance(path, str) and path.strip() else base


def _record_tool_result(
    config: RunConfig,
    call: ToolCall,
    result: ToolResult,
    messages: list[Message],
    tool_calls: list[ToolCall],
) -> None:
    if result.error:
        config.emit(
            EventType.TOOL_FAILED, call.name, {"tool_call_id": call.id, "error": result.error}
        )
    else:
        payload: dict[str, Any] = {"tool_call_id": call.id}
        if result.content is not None:
            text: str | None = result.content
        elif result.data is not None:
            try:
                text = json.dumps(result.data, ensure_ascii=True)
            except (TypeError, ValueError):
                text = str(result.data)
        else:
            text = result.error
        if text is not None:
            trunc = len(text) > 200
            payload["result_preview"] = f"{text[:200]}..." if trunc else text
            payload["result_truncated"] = trunc
        if result.timed_out:
            payload["timed_out"] = True
        if result.cancelled:
            payload["cancelled"] = True
        config.emit(EventType.TOOL_COMPLETED, call.name, payload)
    messages.append(tool_message(result, call))
    replace_tool_call(tool_calls, call.model_copy(update={"result": result, "error": result.error}))


@dataclass
class _RunContext:
    config: RunConfig
    model_name: str
    worker_name: str
    messages: list[Message]
    tool_calls: list[ToolCall] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    iteration: int = 0
    context_summaries: int = 0
    model_registered: bool = False

    def record_usage(self, usage: dict[str, Any]) -> None:
        if usage:
            record_turn(
                self.metrics, self.config.usage_totals, usage, usage_cost(self.model_name, usage)
            )

    def report(self, status: RunStatus, **extra: Any) -> Report:
        return Report(
            run_id=self.config.run_id,
            status=status,
            messages=list(self.messages),
            tool_calls=list(self.tool_calls),
            metrics=self.metrics,
            events=list(self.config.events),
            errors=list(self.errors),
            **extra,
        )

    def fail(self, message: str) -> Report:
        self.errors.append(message)
        self.config.emit(EventType.WORKER_FAILED, self.worker_name, {"error": message})
        return self.report("failed")

    def complete(
        self,
        content: str | None,
        *,
        reasoning_content: str | None = None,
        thinking_blocks: list[dict[str, Any]] | None = None,
        data: Any | None = None,
    ) -> Report:
        msg = Message(
            role="assistant",
            content=content or "",
            reasoning_content=reasoning_content,
            thinking_blocks=thinking_blocks,
        )
        self.messages.append(msg)
        emit_assistant_message(self.config.emit, self.worker_name, msg)
        self.config.emit(EventType.WORKER_COMPLETED, self.worker_name, {})
        return self.report(
            "completed", content=content, reasoning_content=reasoning_content, data=data
        )


class WorkerRunner:
    def __init__(self, name: str, toolbelt: Toolbelt, instructions: str | None) -> None:
        self.name, self.toolbelt, self.instructions = name, toolbelt, instructions

    def _resolve_tools(self, job: Job) -> list[Tool]:
        if job.tools_override is None:
            return self.toolbelt.list()
        return [
            t
            for item in job.tools_override
            if (
                t := (
                    item
                    if isinstance(item, Tool)
                    else (self.toolbelt.resolve(item) if isinstance(item, str) else None)
                )
            )
            is not None
        ]

    async def _call_adapter(
        self, ctx: _RunContext, job: Job, tools: list[Tool], *, stream: bool, schema: Any = None
    ) -> Any:
        cfg = ctx.config
        required: dict[str, Any] = {
            "model": ctx.model_name,
            "messages": messages_to_payload(ctx.messages),
            "tools": tool_schemas(tools) if tools else None,
            "tool_choice": "auto" if tools else None,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "stream": stream,
            "stream_options": cfg.stream_options,
            "thinking": job.thinking,
            "drop_params": job.drop_params,
            "extra_body": job.extra_body,
            "num_retries": cfg.num_retries,
        }
        opt = {"response_schema": schema} if schema is not None else {}
        return await _call_async_or_sync(cfg.adapter.acomplete, cfg.adapter.complete, required, opt)

    async def _complete_raw(
        self, ctx: _RunContext, job: Job, tools: list[Tool], *, stream: bool, schema: Any = None
    ) -> ModelResponse:
        with ctx.config.adapter.callback_scope(ctx.config.run_id, ctx.config.emit):
            if stream:
                try:
                    raw = await self._call_adapter(ctx, job, tools, stream=True, schema=schema)
                except Exception as exc:
                    if not is_stream_unsupported_error(exc):
                        raise
                    raw = await self._call_adapter(ctx, job, tools, stream=False, schema=schema)
                else:
                    if isinstance(raw, ModelResponse):
                        return raw
                    is_async = hasattr(raw, "__aiter__")
                    is_sync = hasattr(raw, "__iter__") and not isinstance(
                        raw, (str, bytes, bytearray, dict)
                    )
                    if is_async or is_sync:
                        content, reas, blocks, calls, usage = await aconsume_stream(
                            raw,
                            is_async=is_async,
                            known_tools={t.name for t in tools},
                            on_token=lambda tok, typ: ctx.config.emit(
                                EventType.STREAM_TOKEN, ctx.worker_name, {"token": tok, "type": typ}
                            ),
                        )
                        return ModelResponse(content, reas, blocks, calls, usage, raw)
                    raw = await self._call_adapter(ctx, job, tools, stream=False, schema=schema)
            else:
                raw = await self._call_adapter(ctx, job, tools, stream=False, schema=schema)
        return raw if isinstance(raw, ModelResponse) else ModelResponse(content=None, raw=raw)

    async def _summarize(
        self, ctx: _RunContext, job: Job, *, preserve_recent: bool = True, limit: int | None = None
    ) -> bool:
        cfg = ctx.config
        return await aapply_context_summary(
            adapter=cfg.adapter,
            model_name=ctx.model_name,
            messages=ctx.messages,
            temperature=cfg.temperature,
            metrics=ctx.metrics,
            emit=cfg.emit,
            worker_name=ctx.worker_name,
            model_registered=ctx.model_registered,
            preserve_recent=preserve_recent,
            message_limit=limit,
            run_id=cfg.run_id,
            usage_totals=cfg.usage_totals,
            num_retries=cfg.num_retries,
            drop_params=job.drop_params,
            extra_body=job.extra_body,
        )

    async def _retry_context(self, ctx: _RunContext, job: Job) -> Report | None:
        if not ctx.config.respect_context_window:
            return ctx.fail(context_error_message(ctx.model_registered, False))
        if ctx.context_summaries >= SUMMARY_ATTEMPT_LIMIT or not await self._summarize(
            ctx, job, preserve_recent=False
        ):
            return ctx.fail(context_error_message(ctx.model_registered, True))
        ctx.context_summaries += 1
        return None

    async def _run_structured(self, ctx: _RunContext, job: Job, schema: Any) -> Report | None:
        cfg = ctx.config
        req = {
            "model": ctx.model_name,
            "messages": messages_to_payload(ctx.messages),
            "response_schema": schema,
            "retries": cfg.structured_output_retries,
        }
        opt = {
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "thinking": job.thinking,
            "drop_params": job.drop_params,
            "extra_body": job.extra_body,
            "num_retries": cfg.num_retries,
        }
        try:
            with cfg.adapter.callback_scope(cfg.run_id, cfg.emit):
                res = await _call_async_or_sync(
                    cfg.adapter.astructured_complete, cfg.adapter.structured_complete, req, opt
                )
            if isinstance(res, StructuredResponse):
                ctx.record_usage(res.usage)
                data = res.data
            else:
                data = res
        except Exception as exc:
            return (
                await self._retry_context(ctx, job)
                if is_context_limit_error(exc)
                else ctx.fail(str(exc))
            )
        return ctx.complete(structured_content(data), data=data)

    async def _call_model(
        self, ctx: _RunContext, job: Job, tools: list[Tool], *, stream: bool, schema: Any = None
    ) -> tuple[ModelResponse | None, Report | None]:
        try:
            return await self._complete_raw(ctx, job, tools, stream=stream, schema=schema), None
        except Exception as exc:
            if not is_context_limit_error(exc):
                raise
            return None, await self._retry_context(ctx, job)

    async def _handle_tool_calls(
        self, ctx: _RunContext, job: Job, response: ModelResponse, allowed: dict[str, Tool]
    ) -> tuple[Report | None, RunState | None]:
        msg = Message(
            role="assistant",
            content=response.content or "",
            reasoning_content=response.reasoning_content,
            thinking_blocks=response.thinking_blocks,
            tool_calls=response.tool_calls,
        )
        ctx.messages.append(msg)
        emit_assistant_message(ctx.config.emit, self.name, msg)

        ordered: list[ToolCall] = []
        executable: list[tuple[ToolCall, Tool]] = []
        results: dict[str, ToolResult] = {}
        pending: PendingAction | None = None
        exceeded = False

        for i, call in enumerate(response.tool_calls):
            if len(ctx.tool_calls) >= ctx.config.max_tool_calls:
                exceeded = True
                break
            ctx.tool_calls.append(call)
            if call.error:
                ordered.append(call)
                results[call.id] = ToolResult(error=call.error)
            elif (tool := allowed.get(call.name)) is None:
                ordered.append(call)
                results[call.id] = ToolResult(error=f"Tool not found: {call.name}")
            elif (
                atype := (
                    "handoff"
                    if tool.requires_handoff
                    else (
                        "confirmation"
                        if tool.requires_confirmation
                        else ("user_input" if tool.requires_user_input else None)
                    )
                )
            ) is not None:
                meta = {
                    "tool": tool.name,
                    **({"input_key": tool.input_key} if tool.input_key else {}),
                }
                pending = PendingAction(
                    action_id=new_id(),
                    type=atype,
                    tool_call=call,
                    prompt=_tool_prompt(tool, atype, call),
                    options=["yes", "no"] if atype == "confirmation" else [],
                    metadata=meta,
                )
                for rem in response.tool_calls[i + 1 :]:
                    if len(ctx.tool_calls) >= ctx.config.max_tool_calls:
                        exceeded = True
                        break
                    ctx.tool_calls.append(rem)
                    ordered.append(rem)
                    results[rem.id] = ToolResult(
                        error="Skipped: another tool requires confirmation first"
                    )
                break
            else:
                ordered.append(call)
                executable.append((call, tool))

        if executable:
            for call, tool in executable:
                ctx.config.emit(EventType.TOOL_STARTED, tool.name, {"tool_call_id": call.id})
            exec_res = (
                [await aexecute_tool(executable[0][1], executable[0][0])]
                if len(executable) == 1
                else await asyncio.gather(*(aexecute_tool(t, c) for c, t in executable))
            )
            for (call, _), res in zip(executable, exec_res, strict=True):
                results[call.id] = res

        for call in ordered:
            _record_tool_result(
                ctx.config,
                call,
                results.get(call.id, ToolResult(error="Tool execution failed")),
                ctx.messages,
                ctx.tool_calls,
            )

        if exceeded:
            return ctx.fail("Max tool calls exceeded"), None
        if pending is not None:
            if req_ev := {
                "confirmation": EventType.TOOL_CONFIRMATION_REQUESTED,
                "user_input": EventType.TOOL_USER_INPUT_REQUESTED,
            }.get(pending.type):
                ctx.config.emit(
                    req_ev, pending.tool_call.name, {"tool_call_id": pending.tool_call.id}
                )
            ctx.config.emit(
                EventType.WORKER_PAUSED, self.name, {"pending_action_type": pending.type}
            )
            state = RunState(
                run_id=ctx.config.run_id,
                status="paused",
                runner_type="worker",
                runner_name=ctx.worker_name,
                job=job,
                messages=ctx.messages,
                tool_calls=ctx.tool_calls,
                pending_action=pending,
                metrics=ctx.metrics,
                iteration=ctx.iteration,
            )
            return ctx.report("paused", pending_action=pending), state
        return None, None

    async def _arun_loop(self, ctx: _RunContext, job: Job) -> tuple[Report, RunState | None]:
        tools = self._resolve_tools(job)
        allowed, schema = {t.name: t for t in tools}, job.response_schema
        preview = (job.structured_stream_mode or "off") == "preview"

        while ctx.iteration < ctx.config.max_iterations:
            ctx.iteration += 1
            budget, spent = ctx.config.max_cost_usd, ctx.config.usage_totals.get("cost_usd", 0.0)
            if budget is not None and spent > budget:
                return ctx.fail(
                    f"Cost budget exceeded: ${spent:.6g} spent, budget is ${budget:.6g}"
                ), None
            if (
                ctx.config.max_context_messages is not None
                and len(ctx.messages) > ctx.config.max_context_messages
            ):
                await self._summarize(ctx, job, limit=ctx.config.max_context_messages)

            if schema and not tools:
                if ctx.config.stream and preview:
                    streamed, rep = await self._call_model(ctx, job, [], stream=True, schema=schema)
                    if rep:
                        return rep, None
                    if streamed is None:
                        ctx.iteration -= 1
                        continue
                    ctx.record_usage(streamed.usage)
                    try:
                        data = parse_structured_stream_json(schema, streamed.content or "")
                        return ctx.complete(structured_content(data), data=data), None
                    except Exception:
                        pass
                if rep := await self._run_structured(ctx, job, schema):
                    return rep, None
                ctx.iteration -= 1
                continue

            resp, rep = await self._call_model(
                ctx, job, tools, stream=ctx.config.stream and schema is None
            )
            if rep:
                return rep, None
            if resp is None:
                ctx.iteration -= 1
                continue
            ctx.record_usage(resp.usage)
            if resp.tool_calls:
                rep, state = await self._handle_tool_calls(ctx, job, resp, allowed)
                if rep:
                    return rep, state
                continue
            if schema:
                if rep := await self._run_structured(ctx, job, schema):
                    return rep, None
                continue
            return ctx.complete(
                resp.content,
                reasoning_content=resp.reasoning_content,
                thinking_blocks=resp.thinking_blocks,
            ), None
        return ctx.fail("Max iterations exceeded"), None

    async def _start_loop(
        self,
        config: RunConfig,
        job: Job,
        worker_model: str | None,
        messages: list[Message],
        tool_calls: list[ToolCall],
        metrics: dict[str, Any],
        iteration: int,
    ) -> tuple[Report, RunState | None]:
        model_name = config.model_name(worker_model)
        if not model_name:
            config.emit(EventType.WORKER_FAILED, self.name, {"error": "Worker model not set"})
            return Report(
                run_id=config.run_id,
                status="failed",
                messages=list(messages),
                tool_calls=list(tool_calls),
                metrics=metrics,
                events=list(config.events),
                errors=["Worker model not set"],
            ), None
        ctx = _RunContext(
            config,
            model_name,
            self.name,
            messages,
            tool_calls,
            metrics,
            iteration=iteration,
            model_registered=litellm_model_registered(model_name),
        )
        config.emit(EventType.WORKER_STARTED, self.name, {})
        return await self._arun_loop(ctx, job)

    def run(
        self, config: RunConfig, job: Job, worker_model: str | None = None
    ) -> tuple[Report, RunState | None]:
        ensure_not_running_loop("run", "arun")
        return asyncio.run(self.arun(config, job, worker_model))

    async def arun(
        self, config: RunConfig, job: Job, worker_model: str | None = None
    ) -> tuple[Report, RunState | None]:
        messages = list(job.initial_messages or ())
        if sys_content := system_message(self.instructions, job):
            if not messages or messages[0].role != "system":
                messages.insert(0, Message(role="system", content=sys_content))
            else:
                messages[0] = messages[0].model_copy(
                    update={"content": f"{messages[0].content}\n\n{sys_content}"}
                )
        messages.append(Message(role="user", content=render_input(job.input)))
        return await self._start_loop(config, job, worker_model, messages, [], {}, 0)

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
        if (pending := state.pending_action) is None:
            return Report.failed(
                config.run_id, "No pending action", source=state, events=config.events
            ), None
        messages, tool_calls, call = list(state.messages), list(state.tool_calls), pending.tool_call
        tool = next((t for t in self._resolve_tools(state.job) if t.name == call.name), None)
        approved = (
            decision_or_input.strip().lower() not in _DECLINES
            if isinstance(decision_or_input, str)
            else bool(decision_or_input)
        )
        if tool is None:
            result = ToolResult(error=f"Tool not found: {call.name}")
        elif pending.type == "confirmation" and not approved:
            result = ToolResult(error="Tool execution declined")
        else:
            if pending.type == "user_input":
                raw_key = pending.metadata.get("input_key")
                key = raw_key if isinstance(raw_key, str) else "user_input"
                call = call.model_copy(
                    update={"arguments": {**call.arguments, key: decision_or_input}}
                )
            config.emit(EventType.TOOL_STARTED, tool.name, {"tool_call_id": call.id})
            result = await aexecute_tool(tool, call)
        _record_tool_result(config, call, result, messages, tool_calls)
        return await self._start_loop(
            config,
            state.job,
            worker_model,
            messages,
            tool_calls,
            dict(state.metrics),
            state.iteration,
        )
