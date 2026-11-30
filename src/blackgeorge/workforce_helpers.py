from typing import Any

from pydantic import BaseModel

from blackgeorge.core.event import Event
from blackgeorge.core.job import Job
from blackgeorge.core.message import Message
from blackgeorge.core.report import Report
from blackgeorge.core.types import RunStatus
from blackgeorge.store.state import RunState
from blackgeorge.tools.base import Tool
from blackgeorge.worker import Worker


def build_workforce_state(
    run_id: str,
    status: RunStatus,
    workforce_name: str,
    job: Job,
    worker_state: RunState,
    stage: str,
    payload: dict[str, Any] | None = None,
    usage_totals: dict[str, Any] | None = None,
) -> RunState:
    return RunState(
        run_id=run_id,
        status=status,
        runner_type="workforce",
        runner_name=workforce_name,
        job=job,
        messages=worker_state.messages,
        tool_calls=worker_state.tool_calls,
        pending_action=worker_state.pending_action,
        metrics=worker_state.metrics,
        iteration=worker_state.iteration,
        payload={
            "stage": stage,
            "worker_state": worker_state.model_dump(mode="json"),
            "usage_totals": usage_totals or {},
            **(payload or {}),
        },
    )


def select_worker_name(report: Report, workers: list[Worker]) -> str:
    worker_names = {worker.name for worker in workers}
    if isinstance(report.data, BaseModel) and hasattr(report.data, "worker"):
        candidate = report.data.worker
        if isinstance(candidate, str) and candidate in worker_names:
            return candidate
    if report.content:
        for worker in workers:
            if worker.name in report.content:
                return worker.name
    return workers[0].name


def find_worker(workers: list[Worker], name: str | None) -> Worker:
    if name is None:
        return workers[0]
    for worker in workers:
        if worker.name == name:
            return worker
    return workers[0]


def root_job(payload: dict[str, Any], fallback: Job) -> Job:
    raw = payload.get("root_job")
    if raw is None:
        return fallback
    job = Job.model_validate(raw)
    if fallback.tools_override is not None and job.tools_override is not None:
        runtime_by_name = {
            item.name: item for item in fallback.tools_override if isinstance(item, Tool)
        }
        if runtime_by_name:
            restored = [
                runtime_by_name.get(item, item) if isinstance(item, str) else item
                for item in job.tools_override
            ]
            job = job.model_copy(update={"tools_override": restored})
    return job


def default_reducer(
    reports: list[tuple[Worker, Report]],
    run_id: str,
    events: list[Event],
) -> Report:
    status: RunStatus = "completed"
    if any(report.status == "failed" for _, report in reports):
        status = "failed"
    return aggregate_reports(reports, run_id, events, status)


def _message_signature(message: Message) -> tuple[Any, ...]:
    tool_calls = tuple((call.id, call.name) for call in message.tool_calls)
    content = message.content if isinstance(message.content, str) else repr(message.content)
    return (message.role, content, message.tool_call_id, tool_calls)


def _strip_handed_over_prefix(
    messages: list[Message],
    previous_non_system: list[Message],
) -> list[Message]:
    if not previous_non_system:
        return list(messages)
    system_end = 0
    while system_end < len(messages) and messages[system_end].role == "system":
        system_end += 1
    prefix_end = system_end + len(previous_non_system)
    if prefix_end > len(messages):
        return list(messages)
    candidate = messages[system_end:prefix_end]
    if [_message_signature(msg) for msg in candidate] != [
        _message_signature(msg) for msg in previous_non_system
    ]:
        return list(messages)
    return [*messages[:system_end], *messages[prefix_end:]]


def merge_swarm_reports(
    reports: list[Report],
    final_report: Report,
) -> Report:
    if not reports:
        return final_report
    all_tool_calls = [call for rep in reports for call in rep.tool_calls]
    all_tool_calls.extend(final_report.tool_calls)
    all_errors = [error for rep in reports for error in rep.errors]
    all_errors.extend(final_report.errors)
    all_reports = [*reports, final_report]
    merged_messages: list[Message] = list(all_reports[0].messages)
    previous_non_system = [msg for msg in all_reports[0].messages if msg.role != "system"]
    for rep in all_reports[1:]:
        merged_messages.extend(_strip_handed_over_prefix(rep.messages, previous_non_system))
        previous_non_system = [msg for msg in rep.messages if msg.role != "system"]
    merged_metrics: dict[str, Any] = {}
    for rep in reports:
        merged_metrics.update(rep.metrics)
    merged_metrics.update(final_report.metrics)
    return final_report.model_copy(
        update={
            "tool_calls": all_tool_calls,
            "errors": all_errors,
            "messages": merged_messages,
            "metrics": merged_metrics,
        }
    )


def aggregate_reports(
    reports: list[tuple[Worker, Report]],
    run_id: str,
    events: list[Event],
    status: RunStatus,
) -> Report:
    has_data = any(report.data is not None for _, report in reports)
    content_parts: list[str] = []
    data: Any = None
    if has_data:
        data = []
        for worker, report in reports:
            data.append({"worker": worker.name, "data": report.data, "content": report.content})
    for worker, report in reports:
        content_parts.append(f"[{worker.name}] {report.content or ''}")
    return Report(
        run_id=run_id,
        status=status,
        content="\n\n".join(content_parts),
        data=data,
        messages=[message for _, report in reports for message in report.messages],
        tool_calls=[call for _, report in reports for call in report.tool_calls],
        metrics={},
        events=events,
        pending_action=None,
        errors=[error for _, report in reports for error in report.errors],
    )
