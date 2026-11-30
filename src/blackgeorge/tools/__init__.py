from typing import TYPE_CHECKING, Any

from blackgeorge.tools.base import Tool, ToolPostHook, ToolPreHook, ToolResult
from blackgeorge.tools.decorators import tool
from blackgeorge.tools.execution import aexecute_tool, execute_tool
from blackgeorge.tools.handoff import transfer_to_agent_tool
from blackgeorge.tools.image_generation import agenerate_image, generate_image
from blackgeorge.tools.mcp import MCPToolProvider
from blackgeorge.tools.registry import Toolbelt

if TYPE_CHECKING:
    from blackgeorge.tools.swarm import create_subworker_tool, create_swarm_tool

Toolkit = Toolbelt


def __getattr__(name: str) -> Any:
    if name in ("create_subworker_tool", "create_swarm_tool"):
        from blackgeorge.tools import swarm

        return getattr(swarm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MCPToolProvider",
    "Tool",
    "ToolPostHook",
    "ToolPreHook",
    "ToolResult",
    "Toolbelt",
    "Toolkit",
    "aexecute_tool",
    "agenerate_image",
    "create_subworker_tool",
    "create_swarm_tool",
    "execute_tool",
    "generate_image",
    "tool",
    "transfer_to_agent_tool",
]
