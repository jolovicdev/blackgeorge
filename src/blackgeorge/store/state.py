from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from blackgeorge.core import Job, Message, PendingAction, RunStatus, ToolCall


class RunState(BaseModel):
    run_id: str
    status: RunStatus
    runner_type: str
    runner_name: str
    job: Job
    messages: list[Message] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    pending_action: PendingAction | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    iteration: int = 0
    payload: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    def paused(
        cls,
        run_id: str,
        runner_type: str,
        runner_name: str,
        job: Job,
        src: "RunState",
        payload: dict[str, Any],
    ) -> "RunState":
        return cls(
            run_id=run_id,
            status="paused",
            runner_type=runner_type,
            runner_name=runner_name,
            job=job,
            messages=src.messages,
            tool_calls=src.tool_calls,
            pending_action=src.pending_action,
            metrics=src.metrics,
            iteration=src.iteration,
            payload=payload,
        )
