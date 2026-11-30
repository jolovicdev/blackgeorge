import json
from collections.abc import Iterable
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from blackgeorge.core.event import EventType
from blackgeorge.core.job import Job
from blackgeorge.tools.base import Tool, ToolResult
from blackgeorge.tools.registry import Toolbelt
from blackgeorge.utils import new_id
from blackgeorge.worker import Worker

if TYPE_CHECKING:
    from blackgeorge.desk import Desk


class SpawnSubworkerInput(BaseModel):
    name: str = Field(..., description="Name of the subworker.")
    instructions: str = Field(..., description="Instructions for the subworker.")
    task: str = Field(..., description="Task input for the subworker.")
    tools: list[str] = Field(
        default_factory=list, description="Names of tools the subworker is allowed to use."
    )
    model: str | None = Field(
        default=None,
        description="Model override for the subworker. Defaults to configured default.",
    )


def _mark_child_run_failed(desk: "Desk", run_id: str, job: Job, error: str) -> None:
    record = desk.run_store.get_run(run_id)
    if record is None:
        desk.run_store.create_run(run_id, job.model_dump(mode="json"))
    elif record.status != "running":
        return
    events = desk.run_store.get_events(run_id)
    desk.emit(events, run_id, EventType.RUN_FAILED, "desk", {"errors": [error]})
    desk.run_store.update_run(run_id, "failed", None, {"error": error}, None)


def create_subworker_tool(
    *,
    desk: "Desk",
    available_tools: list[Tool] | None = None,
    default_model: str | None = None,
    allowed_models: Iterable[str] | None = None,
    max_subworkers: int = 5,
    max_tools_per_subworker: int = 8,
    max_iterations: int = 10,
    max_tool_calls: int = 10,
    structured_output_retries: int = 1,
    tool_name: str = "spawn_subworker",
) -> Tool:
    for param, val, minimum in (
        ("max_subworkers", max_subworkers, 1),
        ("max_tools_per_subworker", max_tools_per_subworker, 0),
        ("max_iterations", max_iterations, 1),
        ("max_tool_calls", max_tool_calls, 1),
        ("structured_output_retries", structured_output_retries, 0),
    ):
        if val < minimum:
            raise ValueError(f"{param} must be >= {minimum}")

    allowed_model_set = set(allowed_models) if allowed_models is not None else None
    toolbelt = Toolbelt(available_tools or [])
    spawn_count = active_count = 0

    async def spawn_subworker(
        name: str,
        instructions: str,
        task: str,
        tools: list[str] | None = None,
        model: str | None = None,
    ) -> ToolResult:
        nonlocal active_count, spawn_count

        resolved_model = model or default_model or desk.model
        if not resolved_model:
            return ToolResult(error="Subworker model is not configured")
        if allowed_model_set is not None and resolved_model not in allowed_model_set:
            return ToolResult(error=f"Model '{resolved_model}' is not allowed for subworkers")
        requested = list(dict.fromkeys(tools or ()))
        if len(requested) > max_tools_per_subworker:
            return ToolResult(
                error=(
                    "Too many tools requested for subworker: "
                    f"{len(requested)} > {max_tools_per_subworker}"
                )
            )
        resolved = [(t, toolbelt.resolve(t)) for t in requested]
        if missing := [t for t, r in resolved if r is None]:
            return ToolResult(error=f"Requested tools are not available: {', '.join(missing)}")

        subworker = Worker(
            name=name,
            instructions=instructions,
            model=resolved_model,
            tools=[r for _, r in resolved if r is not None],
        )
        child_runner = desk._child(
            resolved_model,
            structured_output_retries=structured_output_retries,
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
        )
        child_job, child_run_id = Job(input=task), new_id()
        if spawn_count + active_count >= max_subworkers:
            return ToolResult(error=f"Subworker budget exceeded: max_subworkers={max_subworkers}")
        active_count += 1
        try:
            try:
                report = await child_runner.arun(
                    subworker, child_job, stream=False, run_id=child_run_id
                )
            except Exception as exc:
                err = str(exc)
                _mark_child_run_failed(child_runner, child_run_id, child_job, err)
                return ToolResult(
                    error=f"Subworker execution failed: {err}",
                    data={
                        "run_id": child_run_id,
                        "status": "failed",
                        "worker": name,
                        "errors": [err],
                    },
                )
            data: dict[str, object] = {
                "run_id": report.run_id,
                "status": report.status,
                "worker": name,
            }
            if report.errors:
                data["errors"] = list(report.errors)
            if report.pending_action is not None:
                data["pending_action_type"] = report.pending_action.type
            if report.status == "paused":
                ptype = "unknown" if report.pending_action is None else report.pending_action.type
                return ToolResult(
                    error=f"Subworker paused and requires {ptype} follow-up", data=data
                )
            if report.status == "failed":
                err = "; ".join(e for e in report.errors if e) or "Subworker failed"
                return ToolResult(error=err, data=data)
            content = (
                report.content
                if report.content is not None
                else (
                    json.dumps(report.data, ensure_ascii=True, default=str)
                    if report.data is not None
                    else ""
                )
            )
            spawn_count += 1
            return ToolResult(content=content, data=data)
        finally:
            active_count -= 1

    return Tool(
        name=tool_name,
        description="Spawn a bounded autonomous subworker for delegated work.",
        schema=SpawnSubworkerInput.model_json_schema(),
        callable=spawn_subworker,
        input_model=SpawnSubworkerInput,
    )


def create_swarm_tool(
    *,
    desk: "Desk",
    available_tools: list[Tool] | None = None,
    default_model: str | None = None,
    allowed_models: Iterable[str] | None = None,
    max_subworkers: int = 5,
    max_tools_per_subworker: int = 8,
    max_iterations: int = 10,
    max_tool_calls: int = 10,
    structured_output_retries: int = 1,
) -> Tool:
    return create_subworker_tool(
        desk=desk,
        available_tools=available_tools,
        default_model=default_model,
        allowed_models=allowed_models,
        max_subworkers=max_subworkers,
        max_tools_per_subworker=max_tools_per_subworker,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        structured_output_retries=structured_output_retries,
        tool_name="spawn_agent",
    )
