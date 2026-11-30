import contextlib
import functools
import operator
from typing import Any, ClassVar

from jsonschema.validators import validator_for
from mcp import types as mcp_types
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ConfigDict, create_model, model_validator

from blackgeorge.async_utils import run_coroutine_sync
from blackgeorge.tools.base import Tool, ToolResult

_JSON_TYPES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
    "null": type(None),
}


class _MCPInputModel(BaseModel):
    _exclude_unset: ClassVar[bool] = True


def _json_schema_to_pydantic_field(schema: dict[str, Any]) -> tuple[Any, Any]:
    default, json_type = schema.get("default", ...), schema.get("type")
    if isinstance(json_type, list):
        types = [_JSON_TYPES[t] for t in json_type if isinstance(t, str) and t in _JSON_TYPES]
        return (functools.reduce(operator.or_, types) if types else Any), default
    return (_JSON_TYPES.get(json_type, Any) if isinstance(json_type, str) else Any), default


def _build_input_model_from_schema(tool_name: str, parameters: dict[str, Any]) -> type[BaseModel]:
    validator_cls = validator_for(parameters)
    validator_cls.check_schema(parameters)
    props = parameters.get("properties")
    required = set(parameters.get("required", ()))
    fields: dict[str, Any] = {}
    if isinstance(props, dict):
        for name, prop_schema in props.items():
            if not isinstance(name, str) or not isinstance(prop_schema, dict):
                continue
            py_type, default = _json_schema_to_pydantic_field(prop_schema)
            if name in required:
                fields[name] = (py_type, ...)
            elif default is ...:
                fields[name] = (py_type | None, None)
            else:
                fields[name] = (py_type, default)
    schema_validator = validator_cls(parameters)

    def validate_json_schema(value: Any) -> Any:
        if (err := next(schema_validator.iter_errors(value), None)) is not None:
            raise ValueError(err.message)
        return value

    validators: dict[str, Any] = {
        "validate_json_schema": model_validator(mode="before")(validate_json_schema)
    }
    return create_model(
        f"{tool_name.replace('-', '_').replace('.', '_').title()}Input",
        __base__=_MCPInputModel,
        __config__=ConfigDict(extra="allow"),
        __validators__=validators,
        **fields,
    )


def _format_content_item(item: Any) -> str | None:
    if isinstance(item, mcp_types.TextContent):
        return item.text
    if isinstance(item, mcp_types.ImageContent):
        return f"[Image: {item.mimeType}]"
    if isinstance(item, mcp_types.EmbeddedResource):
        if isinstance(text := getattr(item.resource, "text", None), str) and text:
            return text
        uri = getattr(item.resource, "uri", None)
        return f"[Embedded Resource: {uri}]" if uri else "[Embedded Resource]"
    return None


class MCPToolProvider:
    def __init__(self) -> None:
        self._session: ClientSession | None = None
        self._exit_stack: contextlib.AsyncExitStack | None = None
        self._tools: list[Tool] = []

    async def connect_stdio(
        self, command: str, args: list[str] | None = None, env: dict[str, str] | None = None
    ) -> None:
        await self._connect(
            stdio_client(StdioServerParameters(command=command, args=args or [], env=env))
        )

    async def connect_sse(self, url: str) -> None:
        await self._connect(sse_client(url))

    async def connect_streamable_http(self, url: str, http_client: Any | None = None) -> None:
        await self._connect(streamable_http_client(url, http_client=http_client))

    async def _connect(self, context_manager: Any) -> None:
        await self.close()
        stack = contextlib.AsyncExitStack()
        try:
            streams = await stack.enter_async_context(context_manager)
            session = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
            self._exit_stack, self._session = stack, session
            await session.initialize()
            await self._discover_tools()
        except BaseException:
            self._exit_stack = self._session = None
            self._tools = []
            with contextlib.suppress(Exception):
                await stack.aclose()
            raise

    async def close(self) -> None:
        stack = self._exit_stack
        self._exit_stack = self._session = None
        self._tools = []
        if stack is not None:
            await stack.aclose()

    async def _discover_tools(self) -> None:
        if self._session is None:
            return
        self._tools = [self._convert_mcp_tool(t) for t in (await self._session.list_tools()).tools]

    def _convert_mcp_tool(self, mcp_tool: mcp_types.Tool) -> Tool:
        parameters = mcp_tool.inputSchema or {}

        async def call_mcp_tool(**kwargs: Any) -> ToolResult:
            return await self.acall_tool(mcp_tool.name, kwargs)

        return Tool(
            name=mcp_tool.name,
            description=mcp_tool.description or "",
            schema=parameters,
            callable=call_mcp_tool,
            input_model=_build_input_model_from_schema(mcp_tool.name, parameters),
            external_execution=True,
        )

    def list_tools(self) -> list[Tool]:
        return self._tools.copy()

    async def alist_tools(self) -> list[Tool]:
        if self._session is not None:
            await self._discover_tools()
        return self._tools.copy()

    async def acall_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if self._session is None:
            return ToolResult(error="MCP session not connected")
        try:
            res = await self._session.call_tool(name, arguments=arguments)
            parts = [p for item in res.content if (p := _format_content_item(item)) is not None]
            content = "\n".join(parts) if parts else None
            data = getattr(res, "structuredContent", None)
            err = (
                (content or "MCP tool returned an error")
                if getattr(res, "isError", False) is True
                else None
            )
            return ToolResult(content=content, data=data, error=err)
        except Exception as exc:
            return ToolResult(error=str(exc))

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return run_coroutine_sync(self.acall_tool(name, arguments))

    async def __aenter__(self) -> "MCPToolProvider":
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()
