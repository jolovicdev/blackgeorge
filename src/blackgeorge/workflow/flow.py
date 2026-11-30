import asyncio
import contextvars
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from blackgeorge.async_utils import ensure_not_running_loop
from blackgeorge.config import RunConfig
from blackgeorge.core.event import Event
from blackgeorge.core.event_types import EventType
from blackgeorge.core.job import Job
from blackgeorge.core.message import Message
from blackgeorge.core.report import Report
from blackgeorge.core.serialization import to_json_value
from blackgeorge.core.tool_call import ToolCall
from blackgeorge.core.usage import restore_totals, with_run_metrics
from blackgeorge.store.state import RunState
from blackgeorge.utils import new_id
from blackgeorge.worker import Worker
from blackgeorge.workflow.context import WorkflowContext
from blackgeorge.workflow.nodes import (
    Executable,
    OutputContinuation,
    Step,
    WorkflowGraph,
    restore_continuations,
    serialize_continuations,
)
from blackgeorge.workflow.result import (
    StepOutput,
    StepResult,
    WorkflowContinuation,
)
from blackgeorge.workforce import Workforce

if TYPE_CHECKING:
    from blackgeorge.desk import Desk


@dataclass
class _FlowRunContext:
    run_id: str
    events: list[Event] = field(default_factory=list)
    usage_totals: dict[str, Any] = field(default_factory=dict)
    stream: bool = False


class Flow:
    def __init__(self, desk: "Desk", steps: list[Executable], name: str | None = None) -> None:
        self.desk = desk
        self.steps = list(steps)
        self.name = name or "flow"
        self._ctx_var: contextvars.ContextVar[_FlowRunContext | None] = contextvars.ContextVar(
            f"blackgeorge_flow_ctx_{id(self)}", default=None
        )

    def _ctx(self) -> _FlowRunContext:
        ctx = self._ctx_var.get()
        if ctx is None:
            raise RuntimeError("Flow has no active run context")
        return ctx

    @property
    def _run_id(self) -> str:
        ctx = self._ctx_var.get()
        return ctx.run_id if ctx is not None else ""

    @property
    def _events(self) -> list[Event]:
        ctx = self._ctx_var.get()
        return ctx.events if ctx is not None else []

    @property
    def _usage_totals(self) -> dict[str, Any]:
        ctx = self._ctx_var.get()
        return ctx.usage_totals if ctx is not None else {}

    @property
    def _stream(self) -> bool:
        ctx = self._ctx_var.get()
        return ctx.stream if ctx is not None else False

    def emit(self, event_type: str, source: str, payload: dict[str, Any]) -> None:
        ctx = self._ctx_var.get()
        if ctx is None or not ctx.run_id:
            return
        self.desk.emit(ctx.events, ctx.run_id, event_type, source, payload)

    def _failed_report(
        self,
        *,
        run_id: str,
        error: str,
        messages: list[Message] | None = None,
        tool_calls: list[ToolCall] | None = None,
        metrics: dict[str, Any] | None = None,
        events: list[Event] | None = None,
    ) -> Report:
        return Report(
            run_id=run_id,
            status="failed",
            content=None,
            data=None,
            messages=list(messages) if messages else [],
            tool_calls=list(tool_calls) if tool_calls else [],
            metrics=metrics or {},
            events=events if events is not None else self._events,
            pending_action=None,
            errors=[error],
        )

    def _make_run_config(self, stream: bool) -> RunConfig:
        ctx = self._ctx()
        return self.desk._make_run_config(ctx.run_id, ctx.events, stream).with_overrides(
            emit=self.emit,
            usage_totals=ctx.usage_totals,
        )

    async def run_runner(
        self,
        runner: Worker | Workforce,
        job: Job,
    ) -> tuple[Report, RunState | None]:
        config = self._make_run_config(self._stream)
        prepared_job = self.desk.prepare_job(runner, job)
        if isinstance(runner, Worker):
            self.desk.register_worker(runner)
            report, state = await runner.arun(config, prepared_job)
        elif isinstance(runner, Workforce):
            self.desk.register_workforce(runner)

            async def drain_handlers() -> None:
                await self.desk.event_bus.await_pending(run_id=config.run_id)

            report, state = await runner.arun(
                config,
                prepared_job,
                drain_async_handlers=drain_handlers,
            )
        else:
            raise TypeError("Runner must be Worker or Workforce")
        self.desk.record_memory(runner, report)
        return report, state

    async def _resume_runner(
        self,
        state: RunState,
        decision_or_input: Any,
        stream: bool,
    ) -> tuple[Report, RunState | None]:
        config = self._make_run_config(stream)
        if state.runner_type == "worker":
            worker = self.desk.get_worker(state.runner_name)
            if worker is None:
                return self._failed_report(
                    run_id=state.run_id,
                    error="Worker not registered",
                    messages=state.messages,
                    tool_calls=state.tool_calls,
                    metrics=state.metrics,
                ), None
            report, updated_state = await worker.aresume(config, state, decision_or_input)
            self.desk.record_memory(worker, report)
            return report, updated_state
        if state.runner_type == "workforce":
            workforce = self.desk.get_workforce(state.runner_name)
            if workforce is None:
                return self._failed_report(
                    run_id=state.run_id,
                    error="Workforce not registered",
                    messages=state.messages,
                    tool_calls=state.tool_calls,
                    metrics=state.metrics,
                ), None
            return await workforce.aresume(config, state, decision_or_input)
        return self._failed_report(
            run_id=state.run_id,
            error="Unknown runner type",
            messages=state.messages,
            tool_calls=state.tool_calls,
            metrics=state.metrics,
        ), None

    def _build_flow_state(
        self,
        job: Job,
        step_index: int,
        reports: list[Report],
        step_state: RunState,
        stream: bool,
        context: WorkflowContext,
        continuations: list[WorkflowContinuation],
    ) -> RunState:
        graph = WorkflowGraph(tuple(self.steps))
        payload = {
            "step_index": step_index,
            "outputs": [report.model_dump(mode="json") for report in reports],
            "step_state": step_state.model_dump(mode="json"),
            "stream": stream,
            "flow_signature": graph.signature,
            "context": context.snapshot(),
            "continuations": serialize_continuations(graph, continuations),
            "usage_totals": dict(self._usage_totals),
        }
        return RunState(
            run_id=self._run_id,
            status="paused",
            runner_type="flow",
            runner_name=self.name,
            job=job,
            messages=step_state.messages,
            tool_calls=step_state.tool_calls,
            pending_action=step_state.pending_action,
            metrics=step_state.metrics,
            iteration=step_state.iteration,
            payload=payload,
        )

    def _restore_outputs(self, payload: object) -> list[Report]:
        if payload is None:
            return []
        if not isinstance(payload, list):
            raise ValueError("Invalid flow outputs")
        return [Report.model_validate(item) for item in payload]

    def _combine_reports(self, reports: list[Report]) -> Report:
        content_parts: list[str] = []
        for idx, report in enumerate(reports, start=1):
            content_parts.append(f"[step {idx}] {report.content or ''}")
        data = [
            {"index": idx, "content": report.content, "data": report.data}
            for idx, report in enumerate(reports, start=1)
        ]
        combined = Report(
            run_id=self._run_id,
            status="completed",
            content="\n\n".join(content_parts),
            data=data,
            messages=[message for report in reports for message in report.messages],
            tool_calls=[call for report in reports for call in report.tool_calls],
            metrics={},
            events=self._events,
            pending_action=None,
            errors=[error for report in reports for error in report.errors],
        )
        return with_run_metrics(combined, self._usage_totals)

    def _normalize_results(self, results: list[StepOutput]) -> list[StepResult]:
        normalized: list[StepResult] = []
        for item in results:
            if isinstance(item, StepResult):
                normalized.append(item)
            elif isinstance(item, Report):
                normalized.append(StepResult(item, None))
            else:
                raise TypeError("Step must return Report or StepResult")
        return normalized

    def _emit_run_failed(self, report: Report) -> None:
        self.desk.emit(self._events, self._run_id, EventType.RUN_FAILED, self.name, {})
        self.desk.run_store.update_run(
            self._run_id,
            "failed",
            report.content,
            to_json_value(report.data),
            None,
        )
        self.desk.unregister_flow_run(self._run_id)

    def _emit_run_completed(self, report: Report) -> None:
        self.desk.emit(self._events, self._run_id, EventType.RUN_COMPLETED, self.name, {})
        self.desk.run_store.update_run(
            self._run_id,
            "completed",
            report.content,
            to_json_value(report.data),
            None,
        )
        self.desk.unregister_flow_run(self._run_id)

    def _pause_flow(
        self,
        report: Report,
        step_state: RunState,
        job: Job,
        step_index: int,
        all_reports: list[Report],
        stream_enabled: bool,
        context: WorkflowContext,
        continuations: list[WorkflowContinuation],
    ) -> Report:
        step_state.payload["stream"] = stream_enabled
        try:
            state = self._build_flow_state(
                job,
                step_index,
                all_reports,
                step_state,
                stream_enabled,
                context,
                continuations,
            )
        except (TypeError, ValueError) as exc:
            failed = report.model_copy(
                update={
                    "status": "failed",
                    "pending_action": None,
                    "errors": [*report.errors, f"Could not persist flow state: {exc}"],
                }
            )
            self._emit_run_failed(failed)
            return failed
        self.desk._remember_runtime_tools_override(self._run_id, step_state)
        self.desk.emit(self._events, self._run_id, EventType.RUN_PAUSED, self.name, {})
        self.desk.run_store.update_run(
            self._run_id,
            "paused",
            report.content,
            None,
            state,
        )
        return report

    async def _execute_step_results(
        self,
        results: list[StepOutput],
        context: WorkflowContext,
        all_reports: list[Report],
        job: Job,
        stream_enabled: bool,
        step_index: int,
        remaining_continuations: list[WorkflowContinuation] | None = None,
    ) -> Report | None:
        normalized = self._normalize_results(results)
        for result_index, result in enumerate(normalized):
            report = result.report
            if report.status == "paused":
                if result.state is None:
                    failed = self._failed_report(
                        run_id=self._run_id,
                        error="Missing runner state",
                        messages=report.messages,
                        tool_calls=report.tool_calls,
                        metrics=report.metrics,
                    )
                    self._emit_run_failed(failed)
                    return failed
                continuations = list(result.continuations)
                tail = normalized[result_index + 1 :]
                if tail:
                    continuations.append(OutputContinuation(tuple(tail)))
                if remaining_continuations:
                    continuations.extend(remaining_continuations)
                return self._pause_flow(
                    report,
                    result.state,
                    job,
                    step_index,
                    all_reports,
                    stream_enabled,
                    context,
                    continuations,
                )
            if report.status == "failed":
                self._emit_run_failed(report)
                return report
            all_reports.append(report)
            context.add_output(report)
        return None

    async def _run_steps(
        self,
        steps: list[Executable],
        context: WorkflowContext,
        all_reports: list[Report],
        job: Job,
        stream_enabled: bool,
        start_index: int = 0,
    ) -> Report | None:
        for step_index, step in enumerate(steps, start=start_index):
            results = await step.execute(self, context)
            report = await self._execute_step_results(
                results, context, all_reports, job, stream_enabled, step_index
            )
            if report is not None:
                return report
        return None

    def _finalize_flow_run(self, all_reports: list[Report]) -> Report:
        if not all_reports:
            empty_report = self._failed_report(
                run_id=self._run_id,
                error="No steps executed",
            )
            self._emit_run_failed(empty_report)
            return empty_report

        if len(all_reports) > 1:
            final_report = self._combine_reports(all_reports)
        else:
            final_report = all_reports[0]
        self._emit_run_completed(final_report)
        return final_report

    async def _run(self, job: Job) -> Report:
        if self.desk.closed:
            raise RuntimeError("Desk is closed")
        run_ctx = _FlowRunContext(run_id=new_id(), stream=self.desk.stream)
        token = self._ctx_var.set(run_ctx)
        try:
            self.desk.run_store.create_run(run_ctx.run_id, job.model_dump(mode="json"))
            self.desk.register_flow_run(run_ctx.run_id, self)
            self.desk.emit(
                run_ctx.events, run_ctx.run_id, EventType.RUN_STARTED, self.name, {"job_id": job.id}
            )
            context = WorkflowContext(job=job)
            all_reports: list[Report] = []
            try:
                report = await self._run_steps(
                    self.steps, context, all_reports, job, run_ctx.stream
                )
                if report is None:
                    report = self._finalize_flow_run(all_reports)
            except (asyncio.CancelledError, Exception) as exc:
                self.desk._record_unexpected_failure(run_ctx.run_id, run_ctx.events, exc)
                self.desk.unregister_flow_run(run_ctx.run_id)
                raise
            await self.desk.event_bus.await_pending(run_id=run_ctx.run_id)
            return report
        finally:
            self._ctx_var.reset(token)

    def _resume_failure(
        self, state: RunState, error: str, *, persist_failure: bool = True
    ) -> Report:
        report = self._failed_report(
            run_id=state.run_id,
            error=error,
            messages=state.messages,
            tool_calls=state.tool_calls,
            metrics=state.metrics,
        )
        if persist_failure:
            self._emit_run_failed(report)
        return report

    async def _resume(
        self,
        state: RunState,
        decision_or_input: Any,
        stream: bool | None = None,
    ) -> Report:
        run_ctx = _FlowRunContext(
            run_id=state.run_id,
            events=self.desk.run_store.get_events(state.run_id),
        )
        token = self._ctx_var.set(run_ctx)
        try:
            payload = state.payload
            step_index = payload.get("step_index")
            step_state_payload = payload.get("step_state")
            if isinstance(step_index, bool) or not isinstance(step_index, int):
                return self._resume_failure(state, "Invalid flow state")
            if step_state_payload is None:
                return self._resume_failure(state, "Invalid flow state")
            if step_index < 0 or step_index >= len(self.steps):
                return self._resume_failure(state, "Invalid step index")

            graph = WorkflowGraph(tuple(self.steps))
            stored_signature = payload.get("flow_signature")
            if stored_signature is not None and stored_signature != graph.signature:
                return self._resume_failure(
                    state,
                    "Flow definition does not match stored state",
                    persist_failure=False,
                )
            if "continuations" not in payload and not isinstance(self.steps[step_index], Step):
                return self._resume_failure(
                    state,
                    "Stored flow state does not include composite continuation data",
                )
            try:
                all_reports = self._restore_outputs(payload.get("outputs"))
                context = WorkflowContext.restore(state.job, all_reports, payload.get("context"))
                continuations = restore_continuations(graph, payload.get("continuations", []))
                step_state = RunState.model_validate(step_state_payload)
            except (TypeError, ValueError) as exc:
                return self._resume_failure(state, f"Invalid flow state: {exc}")

            step_state = self.desk._restore_runtime_tools_override(run_ctx.run_id, step_state)
            restore_totals(run_ctx.usage_totals, payload.get("usage_totals"))
            self.desk.register_flow_run(run_ctx.run_id, self)
            self.desk.emit(run_ctx.events, run_ctx.run_id, EventType.RUN_RESUMED, self.name, {})

            payload_stream = payload.get("stream")
            if stream is None:
                stream_enabled = (
                    payload_stream if isinstance(payload_stream, bool) else self.desk.stream
                )
            else:
                stream_enabled = stream
            run_ctx.stream = stream_enabled

            step_state.payload["stream"] = stream_enabled
            result_report: Report | None = None
            try:
                report, updated_state = await self._resume_runner(
                    step_state,
                    decision_or_input,
                    stream_enabled,
                )
                if report.status == "paused":
                    if updated_state is None:
                        failed = self._failed_report(
                            run_id=run_ctx.run_id,
                            error="Missing runner state",
                            messages=report.messages,
                            tool_calls=report.tool_calls,
                            metrics=report.metrics,
                        )
                        self._emit_run_failed(failed)
                        result_report = failed
                    else:
                        result_report = self._pause_flow(
                            report,
                            updated_state,
                            state.job,
                            step_index,
                            all_reports,
                            stream_enabled,
                            context,
                            continuations,
                        )
                elif report.status == "failed":
                    self._emit_run_failed(report)
                    result_report = report
                else:
                    all_reports.append(report)
                    context.add_output(report)

                    while continuations:
                        continuation = continuations.pop(0)
                        continuation_results = await continuation(self, context)
                        continuation_report = await self._execute_step_results(
                            continuation_results,
                            context,
                            all_reports,
                            state.job,
                            stream_enabled,
                            step_index,
                            continuations,
                        )
                        if continuation_report is not None:
                            result_report = continuation_report
                            break

                    if result_report is None:
                        remaining_report = await self._run_steps(
                            self.steps[step_index + 1 :],
                            context,
                            all_reports,
                            state.job,
                            stream_enabled,
                            start_index=step_index + 1,
                        )
                        if remaining_report is not None:
                            result_report = remaining_report
                        else:
                            result_report = self._finalize_flow_run(all_reports)
            except (asyncio.CancelledError, Exception) as exc:
                self.desk._record_unexpected_failure(run_ctx.run_id, run_ctx.events, exc)
                self.desk.unregister_flow_run(run_ctx.run_id)
                raise
            await self.desk.event_bus.await_pending(run_id=run_ctx.run_id)
            return result_report
        finally:
            self._ctx_var.reset(token)

    async def arun(self, job: Job) -> Report:
        return await self._run(job)

    async def aresume(
        self,
        report: Report,
        decision_or_input: Any,
        *,
        stream: bool | None = None,
    ) -> Report:
        if self.desk.closed:
            raise RuntimeError("Desk is closed")
        record = self.desk.run_store.get_run(report.run_id)
        if record is None or record.state is None:
            return self._failed_report(
                run_id=report.run_id,
                error="No stored state",
                messages=report.messages,
                tool_calls=report.tool_calls,
                metrics=report.metrics,
                events=report.events,
            )
        if record.state.runner_type != "flow":
            return self._failed_report(
                run_id=report.run_id,
                error="Run is not a flow",
                messages=report.messages,
                tool_calls=report.tool_calls,
                metrics=report.metrics,
                events=report.events,
            )
        return await self._resume(record.state, decision_or_input, stream=stream)

    def run(self, job: Job) -> Report:
        ensure_not_running_loop("Flow.run", "Flow.arun")
        return asyncio.run(self._run(job))

    def resume(
        self,
        report: Report,
        decision_or_input: Any,
        *,
        stream: bool | None = None,
    ) -> Report:
        ensure_not_running_loop("Flow.resume", "Flow.aresume")
        return asyncio.run(self.aresume(report, decision_or_input, stream=stream))
