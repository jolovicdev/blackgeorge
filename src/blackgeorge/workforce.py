import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel

from blackgeorge.async_utils import ensure_not_running_loop
from blackgeorge.collaboration.blackboard import Blackboard
from blackgeorge.collaboration.channel import Channel
from blackgeorge.config import RunConfig
from blackgeorge.core import Event, EventType, Job, Message, Report, RunStatus, WorkforceMode
from blackgeorge.core.usage import restore_totals, with_run_metrics
from blackgeorge.store.state import RunState
from blackgeorge.tools.base import Tool
from blackgeorge.worker import Worker

Reducer = Callable[[list[Report]], Report]


class WorkerDecision(BaseModel):
    worker: str
    reason: str | None = None


def _select_worker(report: Report, workers: list[Worker]) -> Worker:
    by_name = {w.name: w for w in workers}
    if (
        isinstance(report.data, BaseModel)
        and isinstance(cand := getattr(report.data, "worker", None), str)
        and cand in by_name
    ):
        return by_name[cand]
    if report.content:
        return next((w for w in workers if w.name in report.content), workers[0])
    return workers[0]


def _root_job(payload: dict[str, Any], fallback: Job) -> Job:
    if (raw := payload.get("root_job")) is None:
        return fallback
    job = Job.model_validate(raw)
    if fallback.tools_override and job.tools_override:
        by_name = {t.name: t for t in fallback.tools_override if isinstance(t, Tool)}
        if by_name:
            restored = [by_name.get(x, x) if isinstance(x, str) else x for x in job.tools_override]
            job = job.model_copy(update={"tools_override": restored})
    return job


def _msg_sig(msg: Message) -> tuple[Any, ...]:
    content = msg.content if isinstance(msg.content, str) else repr(msg.content)
    return (msg.role, content, msg.tool_call_id, tuple((c.id, c.name) for c in msg.tool_calls))


def _merge_swarm(reports: list[Report], final_report: Report) -> Report:
    if not reports:
        return final_report
    all_reports = [*reports, final_report]
    merged, prev = (
        list(all_reports[0].messages),
        [_msg_sig(m) for m in all_reports[0].messages if m.role != "system"],
    )
    for rep in all_reports[1:]:
        msgs = rep.messages
        sys_end = next((i for i, m in enumerate(msgs) if m.role != "system"), len(msgs))
        pref_end = sys_end + len(prev)
        if prev and pref_end <= len(msgs) and [_msg_sig(m) for m in msgs[sys_end:pref_end]] == prev:
            merged.extend([*msgs[:sys_end], *msgs[pref_end:]])
        else:
            merged.extend(msgs)
        prev = [_msg_sig(m) for m in msgs if m.role != "system"]
    metrics: dict[str, Any] = {}
    for rep in all_reports:
        metrics.update(rep.metrics)
    return final_report.model_copy(
        update={
            "tool_calls": [c for r in all_reports for c in r.tool_calls],
            "errors": [e for r in all_reports for e in r.errors],
            "messages": merged,
            "metrics": metrics,
        }
    )


def _aggregate(
    reports: list[tuple[Worker, Report]], run_id: str, events: list[Event], status: RunStatus
) -> Report:
    data = (
        [{"worker": w.name, "data": r.data, "content": r.content} for w, r in reports]
        if any(r.data is not None for _, r in reports)
        else None
    )
    return Report(
        run_id=run_id,
        status=status,
        content="\n\n".join(f"[{w.name}] {r.content or ''}" for w, r in reports),
        data=data,
        messages=[m for _, r in reports for m in r.messages],
        tool_calls=[c for _, r in reports for c in r.tool_calls],
        events=events,
        errors=[e for _, r in reports for e in r.errors],
    )


class Workforce:
    def __init__(
        self,
        workers: list[Worker],
        mode: WorkforceMode = "managed",
        name: str | None = None,
        manager: Worker | None = None,
        reducer: Reducer | None = None,
        channel: Channel | None = None,
        blackboard: Blackboard | None = None,
    ) -> None:
        if not workers:
            raise ValueError("Workforce requires at least one worker")
        if mode not in ("managed", "collaborate", "swarm"):
            raise ValueError("mode must be 'managed', 'collaborate', or 'swarm'")
        names = [w.name for w in workers]
        if dups := sorted(n for n in set(names) if names.count(n) > 1):
            raise ValueError(f"Worker names must be unique: {', '.join(dups)}")
        if manager is not None and manager.name in names and manager not in workers:
            raise ValueError(f"Manager name conflicts with worker name: {manager.name}")
        self.workers, self.mode, self.name = list(workers), mode, name or "workforce"
        self.manager, self.reducer = manager, reducer
        self.channel, self.blackboard = channel or Channel(), blackboard or Blackboard()
        self._worker_by_name = {w.name: w for w in workers}
        if manager is not None:
            self._worker_by_name[manager.name] = manager

    def _can_parallelize_collaborate(self, job: Job) -> bool:
        return (
            len(job.tools_override) == 0
            if job.tools_override is not None
            else all(not w.tools() for w in self.workers)
        )

    def _paused_state(
        self, config: RunConfig, job: Job, ws: RunState, stage: str, **payload: Any
    ) -> RunState:
        return RunState.paused(
            config.run_id,
            "workforce",
            self.name,
            job,
            ws,
            {
                "stage": stage,
                "worker_state": ws.model_dump(mode="json"),
                "usage_totals": dict(config.usage_totals),
                **payload,
            },
        )

    def _reduce(self, reports: list[tuple[Worker, Report]], config: RunConfig) -> Report:
        if self.reducer:
            return self.reducer([r for _, r in reports])
        status: RunStatus = (
            "failed" if any(r.status == "failed" for _, r in reports) else "completed"
        )
        return _aggregate(reports, config.run_id, config.events, status)

    def _finalize(
        self, config: RunConfig, report: Report, state: RunState | None
    ) -> tuple[Report, RunState | None]:
        if state is None:
            report = with_run_metrics(report, config.usage_totals)
            if report.status == "completed":
                config.emit(EventType.WORKFORCE_COMPLETED, self.name, {})
        return report, state

    async def _arun_collaborate_parallel(
        self,
        config: RunConfig,
        job: Job,
        drain_async_handlers: Callable[[], Awaitable[object]] | None = None,
    ) -> tuple[Report, RunState | None]:
        tasks = [asyncio.create_task(w.arun(config, job)) for w in self.workers]
        try:
            _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            paired: list[tuple[Worker, Report, RunState | None]] = []
            for worker, task in zip(self.workers, tasks, strict=True):
                try:
                    rep, ws = task.result()
                except asyncio.CancelledError:
                    rep, ws = (
                        Report.failed(
                            config.run_id,
                            "Worker cancelled due to sibling failure",
                            events=config.events,
                        ),
                        None,
                    )
                except Exception as exc:
                    rep, ws = Report.failed(config.run_id, str(exc), events=config.events), None
                paired.append((worker, rep, ws))
            if any(rep.status == "failed" for _, rep, _ in paired):
                return _aggregate(
                    [(w, r) for w, r, _ in paired], config.run_id, config.events, "failed"
                ), None
            reports: list[tuple[Worker, Report]] = []
            for worker, rep, ws in paired:
                if ws:
                    return rep, self._paused_state(
                        config,
                        job,
                        ws,
                        "collaborate",
                        root_job=job.model_dump(mode="json"),
                        completed_reports=[r.model_dump(mode="json") for _, r in reports],
                        pending_worker_index=len(reports),
                    )
                reports.append((worker, rep))
            return self._reduce(reports, config), None
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            if drain_async_handlers:
                await drain_async_handlers()

    async def _arun_collaborate_seq(
        self,
        config: RunConfig,
        job: Job,
        workers: list[Worker],
        reports: list[tuple[Worker, Report]],
    ) -> tuple[Report, RunState | None]:
        for worker in workers:
            rep, ws = await worker.arun(config, job)
            if ws:
                return rep, self._paused_state(
                    config,
                    job,
                    ws,
                    "collaborate",
                    root_job=job.model_dump(mode="json"),
                    completed_reports=[r.model_dump(mode="json") for _, r in reports],
                    pending_worker_index=len(reports),
                )
            if rep.status == "failed":
                return _aggregate(
                    [*reports, (worker, rep)], config.run_id, config.events, "failed"
                ), None
            reports.append((worker, rep))
        return self._reduce(reports, config), None

    def _handoff_transition(
        self, report: Report, job: Job, worker: Worker
    ) -> tuple[Worker, Job] | None:
        if (pending := report.pending_action) is None or pending.type != "handoff":
            return None
        target = pending.tool_call.arguments.get("agent_name")
        if not isinstance(target, str) or not target:
            raise ValueError("Handoff target is missing or invalid.")
        tname = pending.tool_call.name
        if job.tools_override is not None:
            tool: Tool | None = None
            for item in reversed(job.tools_override):
                if isinstance(item, Tool) and item.name == tname:
                    tool = item
                    break
                if (
                    isinstance(item, str)
                    and item == tname
                    and (c := worker.toolbelt.resolve(item))
                    and c.name == tname
                ):
                    tool = c
                    break
        else:
            tool = worker.toolbelt.resolve(tname)
        if tool is not None and tool.requires_handoff:
            props = tool.schema.get("properties")
            agent_schema = props.get("agent_name") if isinstance(props, dict) else None
            raw_enum = agent_schema.get("enum") if isinstance(agent_schema, dict) else None
            if isinstance(raw_enum, list) and target not in {
                x for x in raw_enum if isinstance(x, str) and x
            }:
                raise ValueError(
                    f"Handoff target '{target}' is not allowed for worker '{worker.name}'."
                )
        if (next_worker := self._worker_by_name.get(target)) is None:
            raise ValueError(f"Handoff target '{target}' is not in the workforce.")
        msgs = [
            *(m for m in report.messages if m.role != "system"),
            Message(
                role="tool", content=f"Transferred to {target}.", tool_call_id=pending.tool_call.id
            ),
        ]
        return next_worker, job.model_copy(
            update={
                "initial_messages": msgs,
                "input": pending.tool_call.arguments.get("context", "") or job.input,
            }
        )

    async def _acontinue_swarm(
        self,
        config: RunConfig,
        worker: Worker,
        job: Job,
        report: Report,
        ws: RunState | None,
        handoff_count: int = 0,
        history: list[Report] | None = None,
    ) -> tuple[Report, RunState | None]:
        history, budget = (
            list(history or ()),
            max(1, min(config.max_iterations, config.max_tool_calls)),
        )
        while True:
            if ws and report.status == "paused":
                try:
                    handoff = self._handoff_transition(report, job, worker)
                    if handoff is not None and (handoff_count := handoff_count + 1) > budget:
                        raise ValueError("Max handoff transitions exceeded.")
                except ValueError as exc:
                    failed = report.model_copy(
                        update={
                            "status": "failed",
                            "pending_action": None,
                            "errors": [*report.errors, str(exc)],
                        }
                    )
                    return _merge_swarm(history, failed), None
                if handoff is not None:
                    history.append(report.model_copy(update={"pending_action": None}))
                    worker, job = handoff
                    report, ws = await worker.arun(config, job)
                    continue
            if ws:
                return report, self._paused_state(
                    config,
                    job,
                    ws,
                    "swarm",
                    current_worker=worker.name,
                    handoff_count=handoff_count,
                    swarm_history=[r.model_dump(mode="json") for r in history],
                )
            return _merge_swarm(history, report), None

    async def _afinish_managed(
        self, config: RunConfig, job: Job, mrep: Report, mstate: RunState | None
    ) -> tuple[Report, RunState | None]:
        if mstate:
            return mrep, self._paused_state(
                config, job, mstate, "manager", root_job=job.model_dump(mode="json")
            )
        if mrep.status == "failed":
            return mrep, None
        worker = _select_worker(mrep, self.workers)
        rep, ws = await worker.arun(config, job)
        if ws is None:
            return rep, None
        return rep, self._paused_state(
            config,
            job,
            ws,
            "worker",
            root_job=job.model_dump(mode="json"),
            selected_worker=worker.name,
        )

    def run(
        self,
        config: RunConfig,
        job: Job,
        drain_async_handlers: Callable[[], Awaitable[object]] | None = None,
    ) -> tuple[Report, RunState | None]:
        ensure_not_running_loop("run", "arun")
        return asyncio.run(self.arun(config, job, drain_async_handlers))

    async def arun(
        self,
        config: RunConfig,
        job: Job,
        drain_async_handlers: Callable[[], Awaitable[object]] | None = None,
    ) -> tuple[Report, RunState | None]:
        config.emit(EventType.WORKFORCE_STARTED, self.name, {})
        if self.mode == "swarm":
            start = self.manager or self.workers[0]
            rep, ws = await start.arun(config, job)
            report, state = await self._acontinue_swarm(config, start, job, rep, ws)
        elif self.mode == "managed":
            mjob = Job(
                input={"task": job.input, "workers": [w.name for w in self.workers]},
                response_schema=WorkerDecision,
                tools_override=[],
            )
            mrep, mstate = await (self.manager or self.workers[0]).arun(config, mjob)
            report, state = await self._afinish_managed(config, job, mrep, mstate)
        elif self._can_parallelize_collaborate(job):
            report, state = await self._arun_collaborate_parallel(config, job, drain_async_handlers)
        else:
            report, state = await self._arun_collaborate_seq(config, job, self.workers, [])
        return self._finalize(config, report, state)

    def resume(
        self, config: RunConfig, state: RunState, decision_or_input: Any
    ) -> tuple[Report, RunState | None]:
        ensure_not_running_loop("resume", "aresume")
        return asyncio.run(self.aresume(config, state, decision_or_input))

    async def aresume(
        self, config: RunConfig, state: RunState, decision_or_input: Any
    ) -> tuple[Report, RunState | None]:
        if config.run_id != state.run_id:
            config = config.with_overrides(run_id=state.run_id)
        restore_totals(config.usage_totals, state.payload.get("usage_totals"))
        payload, stage = state.payload, state.payload.get("stage")
        if (ws_payload := payload.get("worker_state")) is None:
            return Report.failed(
                state.run_id, "Missing worker state", source=state, events=config.events
            ), None
        stored_ws = RunState.model_validate(ws_payload)
        if state.job.tools_override is not None and stored_ws.job.tools_override is not None:
            stored_ws = stored_ws.model_copy(
                update={
                    "job": stored_ws.job.model_copy(
                        update={"tools_override": state.job.tools_override}
                    )
                }
            )
        if stage == "swarm":
            name = payload.get("current_worker")
            if not isinstance(name, str) or not name:
                name = stored_ws.runner_name
            if not isinstance(name, str) or not name:
                report, next_state = (
                    Report.failed(
                        state.run_id,
                        "Swarm current worker is missing.",
                        source=state,
                        events=config.events,
                    ),
                    None,
                )
            elif (worker := self._worker_by_name.get(name)) is None:
                report, next_state = (
                    Report.failed(
                        state.run_id,
                        f"Swarm current worker '{name}' is not registered.",
                        source=state,
                        events=config.events,
                    ),
                    None,
                )
            else:
                hc = payload.get("handoff_count", 0)
                hc = hc if isinstance(hc, int) and not isinstance(hc, bool) and hc >= 0 else 0
                history = [Report.model_validate(r) for r in payload.get("swarm_history", [])]
                rep, ws = await worker.aresume(config, stored_ws, decision_or_input)
                report, next_state = await self._acontinue_swarm(
                    config, worker, state.job, rep, ws, hc, history
                )
        elif stage == "manager":
            resumed_job = _root_job(payload, state.job)
            mrep, mstate = await (self.manager or self.workers[0]).aresume(
                config, stored_ws, decision_or_input
            )
            report, next_state = await self._afinish_managed(config, resumed_job, mrep, mstate)
        elif stage == "worker":
            resumed_job = _root_job(payload, state.job)
            worker = next(
                (w for w in self.workers if w.name == payload.get("selected_worker")),
                self.workers[0],
            )
            rep, ws = await worker.aresume(config, stored_ws, decision_or_input)
            next_state = (
                self._paused_state(
                    config,
                    resumed_job,
                    ws,
                    "worker",
                    root_job=resumed_job.model_dump(mode="json"),
                    selected_worker=worker.name,
                )
                if ws
                else None
            )
            report = rep
        elif stage == "collaborate":
            resumed_job = _root_job(payload, state.job)
            completed_payload, idx = (
                payload.get("completed_reports", []),
                payload.get("pending_worker_index", 0),
            )
            if not isinstance(idx, int) or idx < 0 or idx >= len(self.workers):
                report, next_state = (
                    Report.failed(
                        state.run_id,
                        "Invalid pending worker index",
                        source=state,
                        events=config.events,
                    ),
                    None,
                )
            else:
                pending_worker = self.workers[idx]
                rep, ws = await pending_worker.aresume(config, stored_ws, decision_or_input)
                if ws:
                    report, next_state = (
                        rep,
                        self._paused_state(
                            config,
                            resumed_job,
                            ws,
                            "collaborate",
                            root_job=resumed_job.model_dump(mode="json"),
                            completed_reports=completed_payload,
                            pending_worker_index=idx,
                        ),
                    )
                elif len(completed := [Report.model_validate(r) for r in completed_payload]) != idx:
                    report, next_state = (
                        Report.failed(
                            state.run_id,
                            "Invalid completed reports state",
                            source=state,
                            events=config.events,
                        ),
                        None,
                    )
                else:
                    prior = [
                        *zip(self.workers[:idx], completed, strict=True),
                        (pending_worker, rep),
                    ]
                    if rep.status == "failed":
                        report, next_state = (
                            _aggregate(prior, state.run_id, config.events, "failed"),
                            None,
                        )
                    else:
                        report, next_state = await self._arun_collaborate_seq(
                            config, resumed_job, self.workers[idx + 1 :], prior
                        )
        else:
            return Report.failed(
                state.run_id, "Unknown workforce stage", source=state, events=config.events
            ), None
        return self._finalize(config, report, next_state)
