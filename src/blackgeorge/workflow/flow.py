import asyncio
import contextvars
import hashlib
import json
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from inspect import isawaitable
from itertools import count
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from blackgeorge.async_utils import ensure_not_running_loop
from blackgeorge.core import Event, EventType, Job, Report
from blackgeorge.core.usage import restore_totals, with_run_metrics
from blackgeorge.store.state import RunState
from blackgeorge.utils import new_id, to_json_value
from blackgeorge.worker import Worker
from blackgeorge.workflow.context import WorkflowContext
from blackgeorge.workflow.result import StepOutput, StepResult, WorkflowContinuation
from blackgeorge.workforce import Workforce

if TYPE_CHECKING:
    from blackgeorge.desk import Desk

type StepPath = tuple[str | int, ...]


class Executable(Protocol):
    async def execute(self, flow: "Flow", context: WorkflowContext) -> list[StepOutput]: ...


def _report_for(output: StepOutput) -> Report:
    return output.report if isinstance(output, StepResult) else output


async def _resolve[T](value: T | Awaitable[T]) -> T:
    return await cast(Awaitable[T], value) if isawaitable(value) else cast(T, value)


@dataclass(frozen=True)
class SequenceContinuation:
    steps: tuple[Executable, ...]

    async def __call__(self, flow: "Flow", context: WorkflowContext) -> list[StepOutput]:
        return await _execute_sequence(flow, context, self.steps)


@dataclass(frozen=True)
class OutputContinuation:
    outputs: tuple[StepOutput, ...]

    async def __call__(self, flow: "Flow", context: WorkflowContext) -> list[StepOutput]:
        return list(self.outputs)


@dataclass(frozen=True)
class LoopContinuation:
    loop: "Loop"
    start_index: int
    previous_name: str | None = None

    async def __call__(self, flow: "Flow", context: WorkflowContext) -> list[StepOutput]:
        if self.previous_name is not None and self.previous_name != self.loop.name:
            context.set_loop_iteration(self.loop.name, context.loop_iteration(self.previous_name))
        return await self.loop.run_iterations(flow, context, self.start_index, True)


def _defer_after_pause(
    outputs: list[StepOutput], *continuations: WorkflowContinuation
) -> list[StepOutput]:
    if failures := [o for o in outputs if _report_for(o).status == "failed"]:
        return failures
    for i, out in enumerate(outputs):
        if _report_for(out).status != "paused":
            continue
        res = out if isinstance(out, StepResult) else StepResult(out, None)
        tail = (OutputContinuation(tuple(outputs[i + 1 :])),) if outputs[i + 1 :] else ()
        return [
            *outputs[:i],
            StepResult(res.report, res.state, (*res.continuations, *tail, *continuations)),
        ]
    return outputs


async def _execute_sequence(
    flow: "Flow",
    context: WorkflowContext,
    steps: Sequence[Executable],
    *,
    start: int = 0,
    loop: "Loop | None" = None,
) -> list[StepOutput]:
    outputs: list[StepOutput] = []
    for i in range(start, len(steps)):
        step_outputs = await steps[i].execute(flow, context)
        outputs.extend(step_outputs)
        for out in step_outputs:
            if (rep := _report_for(out)).status == "completed":
                context.add_output(rep)
        statuses = {_report_for(o).status for o in step_outputs}
        if "paused" in statuses:
            extra = (
                (LoopContinuation(loop, i + 1),)
                if loop is not None
                else ((SequenceContinuation(tuple(steps[i + 1 :])),) if steps[i + 1 :] else ())
            )
            return _defer_after_pause(outputs, *extra)
        if "failed" in statuses:
            return outputs
    return outputs


class Step:
    def __init__(
        self,
        runner: Worker | Workforce,
        name: str | None = None,
        job_builder: Callable[[WorkflowContext], Job] | None = None,
    ) -> None:
        self.runner, self.name, self.job_builder = runner, name or runner.name, job_builder

    async def execute(self, flow: "Flow", context: WorkflowContext) -> list[StepOutput]:
        job = self.job_builder(context) if self.job_builder else context.job
        flow.emit(EventType.STEP_STARTED, self.name, {})
        report, state = await flow.run_runner(self.runner, job)
        ev = (
            EventType.STEP_PAUSED
            if state is not None and report.status == "paused"
            else EventType.STEP_COMPLETED
        )
        flow.emit(ev, self.name, {"status": report.status})
        return [StepResult(report, state)]


class Parallel:
    def __init__(self, *steps: Executable) -> None:
        if not steps:
            raise ValueError("Parallel requires at least one step")
        self.steps = tuple(steps)

    async def execute(self, flow: "Flow", context: WorkflowContext) -> list[StepOutput]:
        tasks = [asyncio.create_task(s.execute(flow, context)) for s in self.steps]
        try:
            groups = await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return _defer_after_pause([o for g in groups for o in g])


class Condition:
    def __init__(
        self,
        predicate: Callable[[WorkflowContext], bool | Awaitable[bool]],
        if_true: list[Executable],
        if_false: list[Executable] | None = None,
    ) -> None:
        self.predicate, self.if_true, self.if_false = (
            predicate,
            tuple(if_true),
            tuple(if_false or ()),
        )

    async def execute(self, flow: "Flow", context: WorkflowContext) -> list[StepOutput]:
        steps = self.if_true if await _resolve(self.predicate(context)) else self.if_false
        return await _execute_sequence(flow, context, steps)


class AsyncCondition(Condition):
    pass


class Router:
    def __init__(
        self,
        selector: Callable[[WorkflowContext], str | Awaitable[str]],
        routes: dict[str, list[Executable]],
    ) -> None:
        self.selector, self.routes = selector, {k: tuple(v) for k, v in routes.items()}

    async def execute(self, flow: "Flow", context: WorkflowContext) -> list[StepOutput]:
        return await _execute_sequence(
            flow, context, self.routes.get(await _resolve(self.selector(context)), ())
        )


class Loop:
    counter = count(1)
    name_prefix = "loop"

    def __init__(
        self,
        steps: list[Executable],
        stop: Callable[[WorkflowContext], bool | Awaitable[bool]],
        max_iterations: int = 10,
        name: str | None = None,
    ) -> None:
        if not steps:
            raise ValueError("Loop requires at least one step")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if name is not None and not name.strip():
            raise ValueError("Loop name must not be empty")
        self.steps, self.stop, self.max_iterations = tuple(steps), stop, max_iterations
        self._explicit_name = name is not None
        self.name = name if name is not None else f"{self.name_prefix}_{next(self.counter)}"

    async def execute(self, flow: "Flow", context: WorkflowContext) -> list[StepOutput]:
        context.set_loop_iteration(self.name, 0)
        return await self.run_iterations(flow, context, 0, False)

    async def run_iterations(
        self, flow: "Flow", context: WorkflowContext, start_index: int, iteration_started: bool
    ) -> list[StepOutput]:
        outputs: list[StepOutput] = []
        while iteration_started or context.loop_iteration(self.name) < self.max_iterations:
            if not iteration_started:
                context.increment_loop_iteration(self.name)
            iteration_started = True
            batch = await _execute_sequence(flow, context, self.steps, start=start_index, loop=self)
            outputs.extend(batch)
            if any(_report_for(o).status in ("paused", "failed") for o in batch):
                return outputs
            if await _resolve(self.stop(context)):
                break
            start_index, iteration_started = 0, False
        return outputs


class AsyncLoop(Loop):
    counter = count(1)
    name_prefix = "async_loop"


def _qualname(obj: object) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


@dataclass(frozen=True)
class _WorkflowGraph:
    steps: tuple[Executable, ...]

    def _entries(
        self, steps: Sequence[Executable], prefix: StepPath = ()
    ) -> Iterator[tuple[StepPath, Executable]]:
        for i, step in enumerate(steps):
            path = (*prefix, i)
            yield path, step
            if isinstance(step, Parallel):
                yield from self._entries(step.steps, (*path, "parallel"))
            elif isinstance(step, Condition):
                yield from self._entries(step.if_true, (*path, "true"))
                yield from self._entries(step.if_false, (*path, "false"))
            elif isinstance(step, Router):
                for route, rsteps in step.routes.items():
                    yield from self._entries(rsteps, (*path, "route", route))
            elif isinstance(step, Loop):
                yield from self._entries(step.steps, (*path, "loop"))

    def _shape(self, step: Executable) -> dict[str, Any]:
        base: dict[str, Any] = {"type": _qualname(step)}
        if isinstance(step, Step):
            return {
                **base,
                "name": step.name,
                "runner_type": _qualname(step.runner),
                "runner_name": getattr(step.runner, "name", None),
            }
        if isinstance(step, Parallel):
            return {**base, "steps": [self._shape(c) for c in step.steps]}
        if isinstance(step, Condition):
            return {
                **base,
                "true": [self._shape(c) for c in step.if_true],
                "false": [self._shape(c) for c in step.if_false],
            }
        if isinstance(step, Router):
            return {
                **base,
                "routes": {r: [self._shape(c) for c in s] for r, s in step.routes.items()},
            }
        if isinstance(step, Loop):
            return {
                **base,
                "name": step.name if step._explicit_name else None,
                "max_iterations": step.max_iterations,
                "steps": [self._shape(c) for c in step.steps],
            }
        return base

    @property
    def signature(self) -> str:
        raw = json.dumps(
            [self._shape(s) for s in self.steps],
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def _path_for(self, target: Executable) -> StepPath:
        paths = [p for p, s in self._entries(self.steps) if s is target]
        if not paths:
            raise ValueError("Workflow continuation references a step outside the flow")
        if len(paths) > 1:
            raise ValueError("Workflow step instances cannot be reused across continuation paths")
        return paths[0]

    def _resolve(self, raw: object) -> Executable:
        if not isinstance(raw, list) or any(
            isinstance(x, bool) or not isinstance(x, (str, int)) for x in raw
        ):
            raise ValueError("Invalid workflow continuation path")
        path = tuple(raw)
        if (step := next((s for p, s in self._entries(self.steps) if p == path), None)) is None:
            raise ValueError("Workflow continuation path does not exist in this flow")
        return step

    def dump_continuations(self, conts: Sequence[WorkflowContinuation]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for c in conts:
            if isinstance(c, SequenceContinuation):
                out.append(
                    {"kind": "sequence", "paths": [list(self._path_for(s)) for s in c.steps]}
                )
            elif isinstance(c, LoopContinuation):
                out.append(
                    {
                        "kind": "loop",
                        "path": list(self._path_for(c.loop)),
                        "start_index": c.start_index,
                        "loop_name": c.loop.name,
                    }
                )
            elif isinstance(c, OutputContinuation):
                out.append(
                    {
                        "kind": "outputs",
                        "outputs": [
                            {
                                "report": r.report.model_dump(mode="json", warnings=False),
                                "state": r.state.model_dump(mode="json", warnings=False)
                                if r.state is not None
                                else None,
                                "continuations": self.dump_continuations(r.continuations),
                            }
                            for item in c.outputs
                            for r in (
                                item if isinstance(item, StepResult) else StepResult(item, None),
                            )
                        ],
                    }
                )
            else:
                raise TypeError(f"Unsupported workflow continuation: {type(c).__name__}")
        return out

    def load_continuations(self, payload: object) -> list[WorkflowContinuation]:
        if not isinstance(payload, list):
            raise ValueError("Invalid workflow continuations")
        loaded: list[WorkflowContinuation] = []
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError("Invalid workflow continuation")
            kind = item.get("kind")
            if kind == "sequence":
                if not isinstance(paths := item.get("paths"), list):
                    raise ValueError("Invalid sequence continuation")
                loaded.append(SequenceContinuation(tuple(self._resolve(p) for p in paths)))
            elif kind == "loop":
                loop, idx, name = (
                    self._resolve(item.get("path")),
                    item.get("start_index"),
                    item.get("loop_name"),
                )
                if (
                    not isinstance(loop, Loop)
                    or isinstance(idx, bool)
                    or not isinstance(idx, int)
                    or not isinstance(name, str)
                ):
                    raise ValueError("Invalid loop continuation")
                if idx < 0 or idx > len(loop.steps):
                    raise ValueError("Invalid loop continuation index")
                loaded.append(LoopContinuation(loop, idx, name))
            elif kind == "outputs":
                if not isinstance(outs := item.get("outputs"), list):
                    raise ValueError("Invalid output continuation")
                items: list[StepResult] = []
                for raw in outs:
                    if not isinstance(raw, dict):
                        raise ValueError("Invalid workflow continuation output")
                    st = (
                        RunState.model_validate(raw["state"])
                        if raw.get("state") is not None
                        else None
                    )
                    items.append(
                        StepResult(
                            Report.model_validate(raw.get("report")),
                            st,
                            tuple(self.load_continuations(raw.get("continuations", []))),
                        )
                    )
                loaded.append(OutputContinuation(tuple(items)))
            else:
                raise ValueError("Unknown workflow continuation type")
        return loaded


@dataclass
class _FlowRunContext:
    run_id: str
    events: list[Event] = field(default_factory=list)
    usage_totals: dict[str, Any] = field(default_factory=dict)
    stream: bool = False


class Flow:
    def __init__(self, desk: "Desk", steps: list[Executable], name: str | None = None) -> None:
        self.desk, self.steps, self.name = desk, list(steps), name or "flow"
        self._ctx_var: contextvars.ContextVar[_FlowRunContext | None] = contextvars.ContextVar(
            f"blackgeorge_flow_ctx_{id(self)}", default=None
        )

    def _ctx(self) -> _FlowRunContext:
        if (ctx := self._ctx_var.get()) is None:
            raise RuntimeError("Flow has no active run context")
        return ctx

    def emit(self, event_type: str, source: str, payload: dict[str, Any]) -> None:
        if (ctx := self._ctx_var.get()) is not None and ctx.run_id:
            self.desk.emit(ctx.events, ctx.run_id, event_type, source, payload)

    def _config(self) -> Any:
        ctx = self._ctx()
        return self.desk._make_run_config(ctx.run_id, ctx.events, ctx.stream).with_overrides(
            emit=self.emit, usage_totals=ctx.usage_totals
        )

    async def run_runner(
        self, runner: Worker | Workforce, job: Job
    ) -> tuple[Report, RunState | None]:
        report, state = await self.desk._run_target(
            runner, self._config(), self.desk.prepare_job(runner, job)
        )
        self.desk.record_memory(runner, report)
        return report, state

    def _finish_run(self, status: Literal["completed", "failed"], report: Report) -> Report:
        ctx = self._ctx()
        ev = EventType.RUN_COMPLETED if status == "completed" else EventType.RUN_FAILED
        self.desk.emit(ctx.events, ctx.run_id, ev, self.name, {})
        self.desk.run_store.update_run(
            ctx.run_id, status, report.content, to_json_value(report.data), None
        )
        self.desk.unregister_flow_run(ctx.run_id)
        return report

    def _pause_flow(
        self,
        report: Report,
        step_state: RunState,
        step_index: int,
        all_reports: list[Report],
        context: WorkflowContext,
        continuations: list[WorkflowContinuation],
    ) -> Report:
        ctx = self._ctx()
        step_state.payload["stream"] = ctx.stream
        try:
            graph = _WorkflowGraph(tuple(self.steps))
            state = RunState.paused(
                ctx.run_id,
                "flow",
                self.name,
                context.job,
                step_state,
                {
                    "step_index": step_index,
                    "outputs": [r.model_dump(mode="json") for r in all_reports],
                    "step_state": step_state.model_dump(mode="json"),
                    "stream": ctx.stream,
                    "flow_signature": graph.signature,
                    "context": context.snapshot(),
                    "continuations": graph.dump_continuations(continuations),
                    "usage_totals": dict(ctx.usage_totals),
                },
            )
        except (TypeError, ValueError) as exc:
            return self._finish_run(
                "failed",
                report.model_copy(
                    update={
                        "status": "failed",
                        "pending_action": None,
                        "errors": [*report.errors, f"Could not persist flow state: {exc}"],
                    }
                ),
            )
        self.desk._remember_runtime_tools_override(ctx.run_id, step_state)
        self.desk.emit(ctx.events, ctx.run_id, EventType.RUN_PAUSED, self.name, {})
        self.desk.run_store.update_run(ctx.run_id, "paused", report.content, None, state)
        return report

    def _process_results(
        self,
        results: list[StepOutput],
        context: WorkflowContext,
        all_reports: list[Report],
        step_index: int,
        remaining: list[WorkflowContinuation] | None = None,
    ) -> Report | None:
        normalized: list[StepResult] = []
        for item in results:
            if isinstance(item, StepResult):
                normalized.append(item)
            elif isinstance(item, Report):
                normalized.append(StepResult(item, None))
            else:
                raise TypeError("Step must return Report or StepResult")
        ctx = self._ctx()
        for i, res in enumerate(normalized):
            rep = res.report
            if rep.status == "paused":
                if res.state is None:
                    return self._finish_run(
                        "failed",
                        Report.failed(
                            ctx.run_id, "Missing runner state", source=rep, events=ctx.events
                        ),
                    )
                conts = list(res.continuations)
                if tail := normalized[i + 1 :]:
                    conts.append(OutputContinuation(tuple(tail)))
                if remaining:
                    conts.extend(remaining)
                return self._pause_flow(rep, res.state, step_index, all_reports, context, conts)
            if rep.status == "failed":
                return self._finish_run("failed", rep)
            all_reports.append(rep)
            context.add_output(rep)
        return None

    async def _run_steps(
        self, context: WorkflowContext, all_reports: list[Report], start_index: int = 0
    ) -> Report:
        for i, step in enumerate(self.steps[start_index:], start=start_index):
            if (
                rep := self._process_results(
                    await step.execute(self, context), context, all_reports, i
                )
            ) is not None:
                return rep
        ctx = self._ctx()
        if not all_reports:
            return self._finish_run(
                "failed", Report.failed(ctx.run_id, "No steps executed", events=ctx.events)
            )
        if len(all_reports) == 1:
            return self._finish_run("completed", all_reports[0])
        combined = Report(
            run_id=ctx.run_id,
            status="completed",
            content="\n\n".join(
                f"[step {idx}] {r.content or ''}" for idx, r in enumerate(all_reports, 1)
            ),
            data=[
                {"index": idx, "content": r.content, "data": r.data}
                for idx, r in enumerate(all_reports, 1)
            ],
            messages=[m for r in all_reports for m in r.messages],
            tool_calls=[c for r in all_reports for c in r.tool_calls],
            events=ctx.events,
            errors=[e for r in all_reports for e in r.errors],
        )
        return self._finish_run("completed", with_run_metrics(combined, ctx.usage_totals))

    async def arun(self, job: Job) -> Report:
        if self.desk.closed:
            raise RuntimeError("Desk is closed")
        ctx = _FlowRunContext(new_id(), stream=self.desk.stream)
        token = self._ctx_var.set(ctx)
        try:
            self.desk.run_store.create_run(ctx.run_id, job.model_dump(mode="json"))
            self.desk.register_flow_run(ctx.run_id, self)
            self.desk.emit(
                ctx.events, ctx.run_id, EventType.RUN_STARTED, self.name, {"job_id": job.id}
            )
            try:
                report = await self._run_steps(WorkflowContext(job=job), [])
            except (asyncio.CancelledError, Exception) as exc:
                self.desk._record_unexpected_failure(ctx.run_id, ctx.events, exc)
                self.desk.unregister_flow_run(ctx.run_id)
                raise
            await self.desk.event_bus.await_pending(run_id=ctx.run_id)
            return report
        finally:
            self._ctx_var.reset(token)

    async def aresume(
        self, report: Report, decision_or_input: Any, *, stream: bool | None = None
    ) -> Report:
        if self.desk.closed:
            raise RuntimeError("Desk is closed")
        record = self.desk.run_store.get_run(report.run_id)
        if record is None or record.state is None:
            return Report.failed(
                report.run_id, "No stored state", source=report, events=report.events
            )
        if record.state.runner_type != "flow":
            return Report.failed(
                report.run_id, "Run is not a flow", source=report, events=report.events
            )
        state = record.state
        ctx = _FlowRunContext(state.run_id, self.desk.run_store.get_events(state.run_id))
        token = self._ctx_var.set(ctx)
        try:
            payload = state.payload
            step_index, step_state_payload = payload.get("step_index"), payload.get("step_state")
            if (
                isinstance(step_index, bool)
                or not isinstance(step_index, int)
                or step_state_payload is None
            ):
                return self._finish_run(
                    "failed",
                    Report.failed(
                        state.run_id, "Invalid flow state", source=state, events=ctx.events
                    ),
                )
            if step_index < 0 or step_index >= len(self.steps):
                return self._finish_run(
                    "failed",
                    Report.failed(
                        state.run_id, "Invalid step index", source=state, events=ctx.events
                    ),
                )
            graph = _WorkflowGraph(tuple(self.steps))
            if (sig := payload.get("flow_signature")) is not None and sig != graph.signature:
                return Report.failed(
                    state.run_id,
                    "Flow definition does not match stored state",
                    source=state,
                    events=ctx.events,
                )
            if "continuations" not in payload and not isinstance(self.steps[step_index], Step):
                return self._finish_run(
                    "failed",
                    Report.failed(
                        state.run_id,
                        "Stored flow state does not include composite continuation data",
                        source=state,
                        events=ctx.events,
                    ),
                )
            try:
                raw_outputs = payload.get("outputs")
                if raw_outputs is not None and not isinstance(raw_outputs, list):
                    raise ValueError("Invalid flow outputs")
                all_reports = [Report.model_validate(item) for item in (raw_outputs or ())]
                context = WorkflowContext.restore(state.job, all_reports, payload.get("context"))
                continuations = graph.load_continuations(payload.get("continuations", []))
                step_state = RunState.model_validate(step_state_payload)
            except (TypeError, ValueError) as exc:
                return self._finish_run(
                    "failed",
                    Report.failed(
                        state.run_id, f"Invalid flow state: {exc}", source=state, events=ctx.events
                    ),
                )

            step_state = self.desk._restore_runtime_tools_override(ctx.run_id, step_state)
            restore_totals(ctx.usage_totals, payload.get("usage_totals"))
            self.desk.register_flow_run(ctx.run_id, self)
            self.desk.emit(ctx.events, ctx.run_id, EventType.RUN_RESUMED, self.name, {})
            payload_stream = payload.get("stream")
            ctx.stream = (
                stream
                if stream is not None
                else (payload_stream if isinstance(payload_stream, bool) else self.desk.stream)
            )
            step_state.payload["stream"] = ctx.stream
            try:
                active, res, updated_state = await self.desk._resume_target(
                    step_state, self._config(), decision_or_input
                )
                if isinstance(res, str):
                    rep, updated_state = (
                        Report.failed(step_state.run_id, res, source=step_state, events=ctx.events),
                        None,
                    )
                else:
                    if isinstance(active, Worker):
                        self.desk.record_memory(active, res)
                    rep = res
                result = self._process_results(
                    [StepResult(rep, updated_state)],
                    context,
                    all_reports,
                    step_index,
                    continuations,
                )
                while result is None and continuations:
                    result = self._process_results(
                        await continuations.pop(0)(self, context),
                        context,
                        all_reports,
                        step_index,
                        continuations,
                    )
                if result is None:
                    result = await self._run_steps(context, all_reports, step_index + 1)
            except (asyncio.CancelledError, Exception) as exc:
                self.desk._record_unexpected_failure(ctx.run_id, ctx.events, exc)
                self.desk.unregister_flow_run(ctx.run_id)
                raise
            await self.desk.event_bus.await_pending(run_id=ctx.run_id)
            return result
        finally:
            self._ctx_var.reset(token)

    def run(self, job: Job) -> Report:
        ensure_not_running_loop("Flow.run", "Flow.arun")
        return asyncio.run(self.arun(job))

    def resume(
        self, report: Report, decision_or_input: Any, *, stream: bool | None = None
    ) -> Report:
        ensure_not_running_loop("Flow.resume", "Flow.aresume")
        return asyncio.run(self.aresume(report, decision_or_input, stream=stream))
