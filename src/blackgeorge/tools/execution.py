import asyncio
import atexit
import concurrent.futures
import contextlib
import contextvars
import functools
import json
from collections.abc import Sequence
from inspect import isawaitable, iscoroutinefunction
from typing import Any

from pydantic import BaseModel

from blackgeorge.async_utils import run_coroutine_sync
from blackgeorge.core.tool_call import ToolCall
from blackgeorge.exceptions import ToolExecutionError, ToolTimeoutError, ToolValidationError
from blackgeorge.tools.base import ProgressCallback, Tool, ToolResult

_shared_executor: concurrent.futures.ThreadPoolExecutor | None = None


def _get_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _shared_executor
    if _shared_executor is None:
        _shared_executor = concurrent.futures.ThreadPoolExecutor(
            thread_name_prefix="blackgeorge-tool-"
        )
        atexit.register(_shutdown_executor, False)
    return _shared_executor


def _shutdown_executor(wait: bool = True) -> None:
    global _shared_executor
    if _shared_executor is not None:
        _shared_executor.shutdown(wait=wait)
        _shared_executor = None


def _to_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    try:
        return json.dumps(value, ensure_ascii=True, default=str)
    except TypeError:
        return str(value)


def _error_result(tool: Tool, exc: Exception) -> ToolResult:
    if isinstance(exc, (ToolExecutionError, ToolTimeoutError, ToolValidationError)):
        return ToolResult(error=str(exc), exception_type=type(exc).__name__)
    wrapped = ToolExecutionError(tool.name, str(exc), exc)
    return ToolResult(error=str(wrapped), exception_type=type(wrapped).__name__)


def _finalize_result(tool: Tool, result: Any) -> ToolResult:
    if isinstance(result, ToolResult):
        return result
    if tool.output_type is not None and not isinstance(result, tool.output_type):
        try:
            result = tool.output_type.model_validate(result)
        except Exception as exc:
            err = ToolValidationError(tool.name, f"Output validation failed: {exc}")
            return ToolResult(error=str(err), exception_type=type(err).__name__)
    return ToolResult(content=_to_content(result), data=result)


async def _run_hooks(hooks: Sequence[Any], *args: Any) -> None:
    for hook in hooks:
        res = hook(*args)
        if isawaitable(res):
            await res


async def _apply_post_hooks(tool: Tool, call: ToolCall, result: ToolResult) -> ToolResult:
    try:
        await _run_hooks(tool.post, call, result)
        return result
    except Exception as exc:
        hook_res = _error_result(tool, exc)
        err = (
            f"{result.error}. Post-hook error: {hook_res.error}"
            if result.error is not None
            else hook_res.error
        )
        return ToolResult(
            content=result.content,
            data=result.data,
            error=err,
            timed_out=result.timed_out,
            cancelled=result.cancelled,
            exception_type=result.exception_type or hook_res.exception_type,
        )


async def _cancel_task(task: asyncio.Task[Any]) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


async def _execute_once(
    tool: Tool, args: dict[str, Any], timeout: float | None, cancel_event: asyncio.Event | None
) -> ToolResult:
    if cancel_event is not None and cancel_event.is_set():
        return ToolResult(error="Cancelled before execution", cancelled=True)

    async def run_callable() -> Any:
        if iscoroutinefunction(tool.callable):
            return await tool.callable(**args)
        ctx = contextvars.copy_context()
        return await asyncio.get_running_loop().run_in_executor(
            _get_executor(), ctx.run, functools.partial(tool.callable, **args)
        )

    task = asyncio.create_task(run_callable())
    cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    tasks: set[asyncio.Task[Any]] = {task, cancel_task} if cancel_task is not None else {task}
    try:
        done, _ = await asyncio.wait(tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            return _finalize_result(tool, await task)
        await _cancel_task(task)
        if cancel_task is not None and cancel_task in done:
            return ToolResult(error="Tool execution cancelled", cancelled=True)
        exc = ToolTimeoutError(tool.name, timeout or 0)
        return ToolResult(error=str(exc), timed_out=True, exception_type=type(exc).__name__)
    except asyncio.CancelledError:
        await _cancel_task(task)
        raise
    except Exception as exc:
        return _error_result(tool, exc)
    finally:
        if cancel_task is not None and not cancel_task.done():
            await _cancel_task(cancel_task)


async def aexecute_tool(
    tool: Tool,
    call: ToolCall,
    *,
    cancel_event: asyncio.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> ToolResult:
    try:
        await _run_hooks(tool.pre, call)
    except Exception as exc:
        return _error_result(tool, exc)
    try:
        validated = tool.input_model.model_validate(call.arguments)
        args = (
            validated.model_dump(exclude_unset=True)
            if getattr(tool.input_model, "_exclude_unset", False)
            else validated.model_dump()
        )
    except Exception as exc:
        err = ToolValidationError(tool.name, str(exc))
        return await _apply_post_hooks(
            tool, call, ToolResult(error=str(err), exception_type=type(err).__name__)
        )

    last_result: ToolResult | None = None
    for attempt in range(tool.retries + 1):
        if cancel_event is not None and cancel_event.is_set():
            last_result = ToolResult(error="Cancelled", cancelled=True)
            break
        if on_progress is not None and attempt > 0:
            on_progress(f"Retry attempt {attempt}/{tool.retries}")
        last_result = await _execute_once(tool, args, tool.timeout, cancel_event)
        if last_result.error is None or last_result.cancelled:
            break
        if attempt < tool.retries:
            delay = float(tool.retry_delay * (2**attempt))
            if on_progress is not None:
                on_progress(f"Waiting {delay:.1f}s before retry")
            if cancel_event is None:
                await asyncio.sleep(delay)
            else:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=delay)
                except TimeoutError:
                    pass
                else:
                    last_result = ToolResult(error="Cancelled during retry wait", cancelled=True)
                    break
    return await _apply_post_hooks(
        tool, call, last_result or ToolResult(error="No execution result")
    )


def execute_tool(tool: Tool, call: ToolCall) -> ToolResult:
    return run_coroutine_sync(aexecute_tool(tool, call))
