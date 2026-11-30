import asyncio
import json
import os
import re
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from blackgeorge.adapters.base import BaseModelAdapter
from blackgeorge.adapters.litellm import LiteLLMAdapter
from blackgeorge.async_utils import ensure_not_running_loop
from blackgeorge.config import RunConfig, validate_execution_limits
from blackgeorge.core import Event, EventType, Job, Message, Report
from blackgeorge.event_bus import EventBus
from blackgeorge.memory.base import InMemoryMemoryStore, MemoryStore
from blackgeorge.store.base import RunStore
from blackgeorge.store.sqlite import SQLiteRunStore
from blackgeorge.store.state import RunState
from blackgeorge.tools.base import Tool
from blackgeorge.utils import new_id, to_json_value, utc_now
from blackgeorge.worker import Worker
from blackgeorge.workflow.flow import Executable, Flow
from blackgeorge.workforce import Workforce

if TYPE_CHECKING:
    from blackgeorge.session import WorkerSession

UNEXPECTED_FAILURE_MESSAGE = "An unexpected error occurred"
SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password|authorization)\s*[=:]\s*)\S+"),
)
ABSOLUTE_PATH_PATTERN = re.compile(r"(?<!\w)/(?:[^\s:/]+/)+[^\s:]+")


def _sanitize_exception_message(exc: BaseException) -> str:
    if isinstance(exc, asyncio.CancelledError):
        return "Run cancelled"
    if not (msg := str(exc).strip()):
        return UNEXPECTED_FAILURE_MESSAGE
    for pat in SECRET_PATTERNS:
        msg = pat.sub(lambda m: f"{m.group(1)}[redacted]" if m.lastindex else "[redacted]", msg)
    return ABSOLUTE_PATH_PATTERN.sub("[path]", msg) or UNEXPECTED_FAILURE_MESSAGE


class Desk:
    def __init__(
        self,
        *,
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        structured_stream_mode: Literal["off", "preview"] = "off",
        structured_output_retries: int = 3,
        max_iterations: int = 10,
        max_tool_calls: int = 20,
        num_retries: int = 0,
        respect_context_window: bool = True,
        max_context_messages: int | None = None,
        max_cost_usd: float | None = None,
        event_bus: EventBus | None = None,
        run_store: RunStore | None = None,
        memory_store: MemoryStore | None = None,
        adapter: BaseModelAdapter | None = None,
        storage_dir: str | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")
        if temperature is not None and temperature < 0:
            raise ValueError("temperature must be non-negative")
        if structured_stream_mode not in ("off", "preview"):
            raise ValueError("structured_stream_mode must be 'off' or 'preview'")
        validate_execution_limits(
            max_tokens=max_tokens,
            structured_output_retries=structured_output_retries,
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
            num_retries=num_retries,
            max_context_messages=max_context_messages,
            max_cost_usd=max_cost_usd,
        )
        self.model, self.temperature, self.max_tokens, self.stream = (
            model,
            temperature,
            max_tokens,
            stream,
        )
        self.structured_stream_mode = structured_stream_mode
        self.structured_output_retries = structured_output_retries
        self.max_iterations, self.max_tool_calls, self.num_retries = (
            max_iterations,
            max_tool_calls,
            num_retries,
        )
        self.respect_context_window = respect_context_window
        self.max_context_messages, self.max_cost_usd = max_context_messages, max_cost_usd
        self.event_bus = event_bus or EventBus()
        self.adapter = adapter or LiteLLMAdapter()
        self.storage_dir = storage_dir or ".blackgeorge"
        self.db_path = os.path.join(self.storage_dir, "blackgeorge.db")
        self._owns_run_store = run_store is None
        if run_store is None:
            os.makedirs(self.storage_dir, exist_ok=True)
            self.run_store: RunStore = SQLiteRunStore(self.db_path)
        else:
            self.run_store = run_store
        self._owns_memory_store = memory_store is None
        self.memory_store: MemoryStore = (
            memory_store if memory_store is not None else InMemoryMemoryStore()
        )
        self._workers: dict[str, Worker] = {}
        self._workforces: dict[str, Workforce] = {}
        self._flow_runs: dict[str, Flow] = {}
        self._runtime_tools_overrides: dict[str, list[Tool]] = {}
        self._closed = False

    def _child(
        self,
        model: str,
        *,
        structured_output_retries: int,
        max_iterations: int,
        max_tool_calls: int,
    ) -> "Desk":
        return Desk(
            model=model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=False,
            structured_stream_mode=self.structured_stream_mode,
            structured_output_retries=structured_output_retries,
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
            num_retries=self.num_retries,
            respect_context_window=self.respect_context_window,
            max_context_messages=self.max_context_messages,
            max_cost_usd=self.max_cost_usd,
            event_bus=self.event_bus,
            run_store=self.run_store,
            memory_store=self.memory_store,
            adapter=self.adapter,
            storage_dir=self.storage_dir,
        )

    def register_worker(self, worker: Worker) -> None:
        self._workers[worker.name] = worker

    def register_workforce(self, workforce: Workforce) -> None:
        self._workforces[workforce.name] = workforce

    def unregister_worker(self, worker: Worker | str) -> None:
        self._workers.pop(worker if isinstance(worker, str) else worker.name, None)

    def unregister_workforce(self, workforce: Workforce | str) -> None:
        self._workforces.pop(workforce if isinstance(workforce, str) else workforce.name, None)

    def get_worker(self, name: str) -> Worker | None:
        return self._workers.get(name)

    def get_workforce(self, name: str) -> Workforce | None:
        return self._workforces.get(name)

    def register_flow_run(self, run_id: str, flow: Flow) -> None:
        self._flow_runs[run_id] = flow

    def unregister_flow_run(self, run_id: str) -> None:
        self._flow_runs.pop(run_id, None)
        self._runtime_tools_overrides.pop(run_id, None)

    def flow(self, steps: list[Executable], name: str | None = None) -> Flow:
        self._ensure_open()
        return Flow(self, steps, name=name)

    def session(
        self,
        worker: Worker,
        *,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        create: bool = True,
    ) -> "WorkerSession | None":
        from blackgeorge.session import WorkerSession

        self._ensure_open()
        if session_id is not None:
            return WorkerSession.open(
                session_id=session_id, worker=worker, desk=self, metadata=metadata, create=create
            )
        if not create:
            raise ValueError("session_id is required when create is False")
        return WorkerSession.start(worker=worker, desk=self, metadata=metadata)

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Desk is closed")

    def emit(
        self,
        events: list[Event],
        run_id: str,
        event_type: str,
        source: str,
        payload: dict[str, Any],
    ) -> None:
        event = Event(
            event_id=new_id(),
            type=event_type,
            timestamp=utc_now(),
            run_id=run_id,
            source=source,
            payload=payload,
        )
        events.append(event)
        self.event_bus.emit(event)
        self.run_store.add_event(event)

    def prepare_job(self, runner: Worker | Workforce, job: Job) -> Job:
        if job.structured_stream_mode is None:
            job = job.model_copy(update={"structured_stream_mode": self.structured_stream_mode})
        if (
            not isinstance(runner, Worker)
            or (mem := self.memory_store.read("context", runner.memory_scope)) is None
        ):
            return job
        text = mem if isinstance(mem, str) else json.dumps(mem, ensure_ascii=True, default=str)
        messages = list(job.initial_messages or ())
        idx = next((i for i, m in enumerate(messages) if m.role != "system"), len(messages))
        messages.insert(idx, Message(role="system", content=f"Memory:\n{text}"))
        return job.model_copy(update={"initial_messages": messages})

    def record_memory(self, runner: Worker | Workforce | None, report: Report) -> None:
        if not isinstance(runner, Worker) or report.status != "completed":
            return
        value: Any = report.data if report.data is not None else report.content
        if value is not None:
            if isinstance(value, BaseModel):
                value = value.model_dump(mode="json", warnings=False)
            self.memory_store.write("last_output", value, runner.memory_scope)

    def _make_run_config(self, run_id: str, events: list[Event], stream_enabled: bool) -> RunConfig:
        return RunConfig(
            adapter=self.adapter,
            emit=lambda et, src, payload: self.emit(events, run_id, et, src, payload),
            run_id=run_id,
            events=events,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=stream_enabled,
            stream_options={"include_usage": True} if stream_enabled else None,
            structured_output_retries=self.structured_output_retries,
            max_iterations=self.max_iterations,
            max_tool_calls=self.max_tool_calls,
            num_retries=self.num_retries,
            respect_context_window=self.respect_context_window,
            max_context_messages=self.max_context_messages,
            max_cost_usd=self.max_cost_usd,
            default_model=self.model,
        )

    def _remember_runtime_tools_override(self, run_id: str, state: RunState) -> None:
        if tools := [t for t in (state.job.tools_override or ()) if isinstance(t, Tool)]:
            self._runtime_tools_overrides[run_id] = tools
        else:
            self._runtime_tools_overrides.pop(run_id, None)

    def _restore_runtime_tools_override(self, run_id: str, state: RunState) -> RunState:
        tools = self._runtime_tools_overrides.pop(run_id, None)
        if not tools or state.job.tools_override is None:
            return state
        by_name = {t.name: t for t in tools}
        restored = [
            by_name.get(x, x) if isinstance(x, str) else x for x in state.job.tools_override
        ]
        return state.model_copy(
            update={"job": state.job.model_copy(update={"tools_override": restored})}
        )

    async def _run_target(
        self, runner: Worker | Workforce, config: RunConfig, job: Job
    ) -> tuple[Report, RunState | None]:
        if isinstance(runner, Worker):
            self.register_worker(runner)
            return await runner.arun(config, job)
        if isinstance(runner, Workforce):
            self.register_workforce(runner)
            return await runner.arun(
                config,
                job,
                drain_async_handlers=lambda: self.event_bus.await_pending(run_id=config.run_id),
            )
        raise TypeError("Runner must be Worker or Workforce")

    async def _resume_target(
        self, state: RunState, config: RunConfig, decision_or_input: Any
    ) -> tuple[Worker | Workforce | None, Report | str, RunState | None]:
        if state.runner_type == "worker":
            if (worker := self.get_worker(state.runner_name)) is None:
                return None, "Worker not registered", None
            rep, upd = await worker.aresume(config, state, decision_or_input)
            return worker, rep, upd
        if state.runner_type == "workforce":
            if (wf := self.get_workforce(state.runner_name)) is None:
                return None, "Workforce not registered", None
            rep, upd = await wf.aresume(config, state, decision_or_input)
            return wf, rep, upd
        return None, "Unknown runner type", None

    def _finalize_run(
        self,
        runner: Worker | Workforce | None,
        report: Report,
        state: RunState | None,
        run_id: str,
        events: list[Event],
        stream_enabled: bool,
    ) -> Report:
        if state is not None and report.status == "paused":
            state.payload["stream"] = stream_enabled
            self._remember_runtime_tools_override(run_id, state)
            self.emit(events, run_id, EventType.RUN_PAUSED, "desk", {})
            self.run_store.update_run(run_id, "paused", report.content, None, state)
            return report
        self._runtime_tools_overrides.pop(run_id, None)
        ok = report.status == "completed"
        self.emit(
            events,
            run_id,
            EventType.RUN_COMPLETED if ok else EventType.RUN_FAILED,
            "desk",
            {} if ok else {"errors": report.errors},
        )
        self.run_store.update_run(
            run_id,
            "completed" if ok else "failed",
            report.content,
            to_json_value(report.data),
            None,
        )
        if ok:
            self.record_memory(runner, report)
        return report

    def _fail_resume(self, report: Report, events: list[Event], message: str) -> Report:
        failed = Report.failed(report.run_id, message, source=report, events=events)
        return self._finalize_run(None, failed, None, report.run_id, events, False)

    def _record_unexpected_failure(
        self, run_id: str, events: list[Event], exc: BaseException
    ) -> None:
        msg, err_type = _sanitize_exception_message(exc), type(exc).__name__
        try:
            self.emit(
                events,
                run_id,
                EventType.RUN_FAILED,
                "desk",
                {"errors": [msg], "error_type": err_type},
            )
        finally:
            self._runtime_tools_overrides.pop(run_id, None)
            self.run_store.update_run(
                run_id, "failed", None, {"error": msg, "error_type": err_type}, None
            )

    def run(
        self,
        runner: Worker | Workforce,
        job: Job,
        *,
        stream: bool | None = None,
        run_id: str | None = None,
    ) -> Report:
        ensure_not_running_loop("Desk.run", "Desk.arun")
        return asyncio.run(self.arun(runner, job, stream=stream, run_id=run_id))

    async def arun(
        self,
        runner: Worker | Workforce,
        job: Job,
        *,
        stream: bool | None = None,
        run_id: str | None = None,
    ) -> Report:
        self._ensure_open()
        run_id = run_id or new_id()
        events: list[Event] = []
        stream_enabled = self.stream if stream is None else stream
        job = self.prepare_job(runner, job)
        self.run_store.create_run(run_id, job.model_dump(mode="json"))
        self.emit(events, run_id, EventType.RUN_STARTED, "desk", {"job_id": job.id})
        try:
            report, state = await self._run_target(
                runner, self._make_run_config(run_id, events, stream_enabled), job
            )
        except (asyncio.CancelledError, Exception) as exc:
            self._record_unexpected_failure(run_id, events, exc)
            raise
        finalized = self._finalize_run(runner, report, state, run_id, events, stream_enabled)
        await self.event_bus.await_pending(run_id=run_id)
        return finalized

    def resume(
        self, report: Report, decision_or_input: Any, *, stream: bool | None = None
    ) -> Report:
        ensure_not_running_loop("Desk.resume", "Desk.aresume")
        return asyncio.run(self.aresume(report, decision_or_input, stream=stream))

    async def aresume(
        self, report: Report, decision_or_input: Any, *, stream: bool | None = None
    ) -> Report:
        self._ensure_open()
        if (record := self.run_store.get_run(report.run_id)) is None:
            return Report.failed(
                report.run_id, "No stored state", source=report, events=report.events
            )
        events = self.run_store.get_events(report.run_id)
        if record.state is None:
            return self._fail_resume(report, events, "No stored state")
        if record.state.runner_type == "flow":
            if (flow := self._flow_runs.get(report.run_id)) is None:
                return self._fail_resume(report, events, "Flow not registered")
            return await flow.aresume(report, decision_or_input, stream=stream)
        state = self._restore_runtime_tools_override(report.run_id, record.state)
        stored_stream = state.payload.get("stream")
        stream_enabled = (
            stream
            if stream is not None
            else (stored_stream if isinstance(stored_stream, bool) else self.stream)
        )
        self.emit(events, report.run_id, EventType.RUN_RESUMED, "desk", {})
        try:
            active, res, updated_state = await self._resume_target(
                state,
                self._make_run_config(report.run_id, events, stream_enabled),
                decision_or_input,
            )
        except (asyncio.CancelledError, Exception) as exc:
            self._record_unexpected_failure(report.run_id, events, exc)
            raise
        if isinstance(res, str):
            return self._fail_resume(report, events, res)
        finalized = self._finalize_run(
            active, res, updated_state, report.run_id, events, stream_enabled
        )
        await self.event_bus.await_pending(run_id=report.run_id)
        return finalized

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._owns_run_store:
                self.run_store.close()
        finally:
            if self._owns_memory_store:
                self.memory_store.close()
            self._closed = True

    def __enter__(self) -> "Desk":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
