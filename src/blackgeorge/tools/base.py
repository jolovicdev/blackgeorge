from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict, Unpack

from pydantic import BaseModel, Field

from blackgeorge.core.tool_call import ToolCall
from blackgeorge.tools.schema import build_input_model, build_schema

ToolPreHook = Callable[[ToolCall], Any]
ToolPostHook = Callable[[ToolCall, "ToolResult"], Any]
ProgressCallback = Callable[[str], None]


class ToolOptions(TypedDict, total=False):
    requires_confirmation: bool
    requires_user_input: bool
    requires_handoff: bool
    external_execution: bool
    pre: tuple[ToolPreHook, ...]
    post: tuple[ToolPostHook, ...]
    confirmation_prompt: str | None
    user_input_prompt: str | None
    input_key: str | None
    timeout: float | None
    retries: int
    retry_delay: float
    output_type: type[BaseModel] | None


@dataclass(frozen=True)
class ToolResult:
    content: str | None = None
    data: Any | None = None
    error: str | None = None
    timed_out: bool = False
    cancelled: bool = False
    exception_type: str | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    callable: Callable[..., Any]
    input_model: type[BaseModel]
    requires_confirmation: bool = False
    requires_user_input: bool = False
    requires_handoff: bool = False
    external_execution: bool = False
    pre: tuple[ToolPreHook, ...] = ()
    post: tuple[ToolPostHook, ...] = ()
    confirmation_prompt: str | None = None
    user_input_prompt: str | None = None
    input_key: str | None = None
    timeout: float | None = None
    retries: int = 0
    retry_delay: float = 1.0
    output_type: type[BaseModel] | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Tool name must not be empty")
        if sum((self.requires_confirmation, self.requires_user_input, self.requires_handoff)) > 1:
            raise ValueError("A tool can require only one interactive action")
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError("Tool timeout must be greater than zero")
        if self.retries < 0:
            raise ValueError("Tool retries must be non-negative")
        if self.retry_delay < 0:
            raise ValueError("Tool retry_delay must be non-negative")
        object.__setattr__(self, "pre", tuple(self.pre))
        object.__setattr__(self, "post", tuple(self.post))


def tool(
    name: str | None = None,
    description: str | None = None,
    **opts: Unpack[ToolOptions],
) -> Callable[[Callable[..., Any]], Tool]:
    def wrapper(fn: Callable[..., Any]) -> Tool:
        input_model = build_input_model(fn)
        return Tool(
            name=fn.__name__ if name is None else name,
            description=(fn.__doc__ or "") if description is None else description,
            schema=build_schema(input_model),
            callable=fn,
            input_model=input_model,
            **opts,
        )

    return wrapper


class TransferToAgentInput(BaseModel):
    agent_name: str = Field(..., description="The name of the agent to transfer to.")
    context: str = Field(..., description="Context or instructions to pass to the target agent.")


def transfer_to_agent_tool(available_agents: list[str]) -> Tool:
    allowed = tuple(available_agents)
    schema = TransferToAgentInput.model_json_schema()
    schema["properties"]["agent_name"]["enum"] = list(allowed)

    def transfer(agent_name: str, context: str) -> ToolResult:
        if agent_name not in allowed:
            avail = ", ".join(allowed)
            return ToolResult(
                error=f"Agent '{agent_name}' is not available. Available agents: {avail}"
            )
        return ToolResult(
            content=f"Transferred control to {agent_name}.",
            data={"__handoff__": agent_name, "context": context},
        )

    return Tool(
        name="transfer_to_agent",
        description="Transfer control to another agent.",
        schema=schema,
        callable=transfer,
        input_model=TransferToAgentInput,
        requires_handoff=True,
    )
