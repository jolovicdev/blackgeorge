import asyncio
import threading
import time
from types import SimpleNamespace

import instructor
import litellm
import pytest
from pydantic import BaseModel, TypeAdapter

from blackgeorge.adapters.instructor_client import InstructorClientPool, instructor_clients
from blackgeorge.adapters.litellm import LiteLLMAdapter, _drain_logging_queue, _parse_tool_calls


class AnswerModel(BaseModel):
    answer: str


class ItemModel(BaseModel):
    value: int


def test_litellm_logging_queue_drain_closes_coroutines() -> None:
    async def pending() -> None:
        return None

    first = pending()
    second = pending()
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    queue.put_nowait({"coroutine": first})
    queue.put_nowait({"coroutine": second})

    _drain_logging_queue(SimpleNamespace(_queue=queue))

    assert queue.empty()
    assert first.cr_frame is None
    assert second.cr_frame is None


def test_parse_tool_calls_with_valid_json() -> None:
    message = {
        "tool_calls": [
            {
                "id": "call_123",
                "function": {
                    "name": "test_tool",
                    "arguments": '{"param1": "value1", "param2": 42}',
                },
            }
        ]
    }

    calls = _parse_tool_calls(message)

    assert len(calls) == 1
    assert calls[0].id == "call_123"
    assert calls[0].name == "test_tool"
    assert calls[0].arguments == {"param1": "value1", "param2": 42}
    assert calls[0].error is None


def test_parse_tool_calls_with_invalid_json() -> None:
    message = {
        "tool_calls": [
            {
                "id": "call_456",
                "function": {
                    "name": "test_tool",
                    "arguments": '{"param1": invalid json here}',
                },
            }
        ]
    }

    calls = _parse_tool_calls(message)

    assert len(calls) == 1
    assert calls[0].id == "call_456"
    assert calls[0].name == "test_tool"
    assert calls[0].arguments == {}
    assert calls[0].error is not None
    assert "Invalid JSON" in calls[0].error
    assert "invalid json" in calls[0].error


def test_parse_tool_calls_with_empty_arguments() -> None:
    message = {
        "tool_calls": [
            {
                "id": "call_789",
                "function": {
                    "name": "test_tool",
                    "arguments": "",
                },
            }
        ]
    }

    calls = _parse_tool_calls(message)

    assert len(calls) == 1
    assert calls[0].arguments == {}
    assert calls[0].error is None


def test_parse_tool_calls_with_dict_arguments() -> None:
    message = {
        "tool_calls": [
            {
                "id": "call_abc",
                "function": {
                    "name": "test_tool",
                    "arguments": {"param1": "value1"},
                },
            }
        ]
    }

    calls = _parse_tool_calls(message)

    assert len(calls) == 1
    assert calls[0].arguments == {"param1": "value1"}
    assert calls[0].error is None


def test_parse_tool_calls_with_attribute_objects() -> None:
    message = SimpleNamespace(
        tool_calls=[
            SimpleNamespace(
                id="call_attr",
                function=SimpleNamespace(
                    name="test_tool",
                    arguments='{"param1":"value1","param2":42}',
                ),
            )
        ]
    )

    calls = _parse_tool_calls(message)

    assert len(calls) == 1
    assert calls[0].id == "call_attr"
    assert calls[0].name == "test_tool"
    assert calls[0].arguments == {"param1": "value1", "param2": 42}
    assert calls[0].error is None


def test_parse_tool_calls_generates_id_if_missing() -> None:
    message = {
        "tool_calls": [
            {
                "function": {
                    "name": "test_tool",
                    "arguments": "{}",
                },
            }
        ]
    }

    calls = _parse_tool_calls(message)

    assert len(calls) == 1
    assert calls[0].id is not None
    assert len(calls[0].id) > 0


def test_parse_tool_calls_missing_name_sets_error() -> None:
    message = {
        "tool_calls": [
            {
                "id": "call_001",
                "function": {
                    "arguments": "{}",
                },
            }
        ]
    }

    calls = _parse_tool_calls(message)

    assert len(calls) == 1
    assert calls[0].name == ""
    assert calls[0].error is not None
    assert "Missing tool name" in calls[0].error


def test_parse_tool_calls_non_list_returns_empty() -> None:
    message = {"tool_calls": {"id": "call_001"}}
    calls = _parse_tool_calls(message)
    assert calls == []


def test_parse_tool_calls_unsupported_arguments_type_sets_error() -> None:
    message = {
        "tool_calls": [
            {
                "id": "call_001",
                "function": {
                    "name": "test_tool",
                    "arguments": 123,
                },
            }
        ]
    }

    calls = _parse_tool_calls(message)

    assert len(calls) == 1
    assert calls[0].name == "test_tool"
    assert calls[0].arguments == {}
    assert calls[0].error is not None
    assert "Unsupported tool arguments type" in calls[0].error


def test_parse_tool_calls_non_object_json_sets_error() -> None:
    message = {
        "tool_calls": [
            {
                "id": "call_002",
                "function": {
                    "name": "test_tool",
                    "arguments": "[]",
                },
            }
        ]
    }

    calls = _parse_tool_calls(message)

    assert len(calls) == 1
    assert calls[0].arguments == {}
    assert calls[0].error == "Tool arguments JSON must decode to an object"


def test_instructor_client_pool_thread_safe(monkeypatch) -> None:
    pool = InstructorClientPool()
    call_count = {"value": 0}
    start_event = threading.Event()
    release_event = threading.Event()
    count_lock = threading.Lock()

    def fake_from_provider(provider: str, async_client: bool = False) -> object:
        with count_lock:
            call_count["value"] += 1
            start_event.set()
        release_event.wait(timeout=1)
        return object()

    monkeypatch.setattr(instructor, "from_provider", fake_from_provider)

    results: list[object] = []
    barrier = threading.Barrier(5)

    def worker() -> None:
        barrier.wait()
        client = pool.get("openai/gpt-5-nano", async_client=False)
        results.append(client)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for thread in threads:
        thread.start()
    start_event.wait(timeout=1)
    time.sleep(0.05)
    release_event.set()
    for thread in threads:
        thread.join()

    assert call_count["value"] == 1
    assert len({id(result) for result in results}) == 1


def test_litellm_parallel_tool_calls_enabled(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    captured: dict[str, object] = {}

    def fake_completion(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"choices": [{"message": {"content": "ok", "tool_calls": []}}], "usage": {}}

    monkeypatch.setattr(
        litellm,
        "model_cost",
        {"openai/gpt-5-nano": {"supports_parallel_function_calling": True}},
    )
    monkeypatch.setattr(litellm, "completion", fake_completion)

    adapter.complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "tool", "parameters": {"type": "object", "properties": {}}},
            }
        ],
        tool_choice="auto",
        temperature=None,
        max_tokens=None,
        stream=False,
        stream_options=None,
    )

    assert captured.get("parallel_tool_calls") is True


def test_litellm_marks_async_cleanup_as_configured(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    events: list[str] = []

    def emit(event_type: str, source: str, payload: dict[str, object]) -> None:
        events.append(event_type)

    def fake_completion(**kwargs: object) -> dict[str, object]:
        return {"choices": [{"message": {"content": "ok", "tool_calls": []}}], "usage": {}}

    monkeypatch.setattr(litellm, "completion", fake_completion)

    adapter.set_callback_context("run-cleanup-check", emit)
    adapter.complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=False,
        stream_options=None,
    )
    adapter.clear_callback_context()

    assert litellm.__dict__.get("_async_client_cleanup_registered") is True
    assert "llm.completed" in events


def test_litellm_omits_tool_params_when_tools_absent(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    captured: dict[str, object] = {}

    def fake_completion(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"choices": [{"message": {"content": "ok", "tool_calls": []}}], "usage": {}}

    monkeypatch.setattr(litellm, "completion", fake_completion)

    adapter.complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice="auto",
        temperature=None,
        max_tokens=None,
        stream=False,
        stream_options={"include_usage": True},
    )

    assert "tools" not in captured
    assert "tool_choice" not in captured
    assert "stream_options" not in captured


def test_litellm_complete_requests_json_schema_for_response_schema(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    captured: dict[str, object] = {}

    def fake_completion(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"choices": [{"message": {"content": '{"answer": "ok"}'}}], "usage": {}}

    monkeypatch.setattr(litellm, "completion", fake_completion)
    adapter.complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=False,
        stream_options=None,
        response_schema=AnswerModel,
    )

    response_format = captured.get("response_format")
    assert isinstance(response_format, dict)
    assert response_format.get("type") == "json_schema"


def test_litellm_complete_falls_back_to_json_object_when_schema_unavailable(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    calls: list[dict[str, object]] = []

    def fake_completion(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("response_format type is unavailable")
        return {"choices": [{"message": {"content": '{"answer": "ok"}'}}], "usage": {}}

    monkeypatch.setattr(litellm, "completion", fake_completion)
    adapter.complete(
        model="deepseek/deepseek-chat",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=True,
        stream_options={"include_usage": True},
        response_schema=AnswerModel,
    )

    assert len(calls) == 2
    assert calls[1]["response_format"] == {"type": "json_object"}
    messages = calls[1]["messages"]
    assert isinstance(messages, list)
    assert len(messages) == 2
    assert "JSON" in messages[-1]["content"]
    assert calls[1]["stream"] is True


def test_litellm_complete_drops_response_format_when_provider_rejects_it(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    calls: list[dict[str, object]] = []

    def fake_completion(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("model does not support response_format")
        return {"choices": [{"message": {"content": "plain text"}}], "usage": {}}

    monkeypatch.setattr(litellm, "completion", fake_completion)
    adapter.complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=True,
        stream_options={"include_usage": True},
        response_schema=AnswerModel,
    )

    assert len(calls) == 2
    assert "response_format" not in calls[1]
    assert calls[1]["messages"] == [{"role": "user", "content": "hi"}]


def test_litellm_stream_emits_completed_after_consumption(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    events: list[str] = []
    payloads: list[dict[str, object]] = []

    def emit(event_type: str, source: str, payload: dict[str, object]) -> None:
        events.append(event_type)
        payloads.append(payload)

    def fake_completion(**kwargs: object) -> object:
        return iter(
            [
                {"choices": [{"delta": {"content": "hello"}}]},
                {"choices": [{"delta": {}}], "usage": {"total_tokens": 7}},
            ]
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    adapter.set_callback_context("run-1", emit)
    stream = adapter.complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=True,
        stream_options={"include_usage": True},
    )
    list(stream)
    adapter.clear_callback_context()

    assert "llm.started" in events
    assert "llm.completed" in events
    completed_payload = payloads[events.index("llm.completed")]
    assert completed_payload.get("total_tokens") == 7


def test_litellm_stream_emits_failed_on_iteration_error(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    events: list[str] = []
    close_calls = 0

    class FailingStream:
        def __init__(self) -> None:
            self.index = 0

        def __iter__(self) -> "FailingStream":
            return self

        def __next__(self) -> dict[str, object]:
            if self.index == 0:
                self.index += 1
                return {"choices": [{"delta": {"content": "hello"}}]}
            raise RuntimeError("stream exploded")

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1

    def emit(event_type: str, source: str, payload: dict[str, object]) -> None:
        events.append(event_type)

    def fake_completion(**kwargs: object) -> object:
        return FailingStream()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    adapter.set_callback_context("run-2", emit)
    stream = adapter.complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=True,
        stream_options={"include_usage": True},
    )
    with pytest.raises(RuntimeError, match="stream exploded"):
        list(stream)
    stream.close()
    adapter.clear_callback_context()

    assert "llm.started" in events
    assert "llm.failed" in events
    assert close_calls == 1


def test_structured_complete_uses_response_format_base_model(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    captured: dict[str, object] = {}

    def fake_completion(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"choices": [{"message": {"content": '{"answer": "ok"}'}}], "usage": {}}

    def fake_get(model: str, async_client: bool) -> object:
        raise AssertionError("Instructor should not be used")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(instructor_clients, "get", fake_get)

    result = adapter.structured_complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        response_schema=AnswerModel,
        retries=0,
    ).data

    assert isinstance(result, AnswerModel)
    assert result.answer == "ok"
    response_format = captured.get("response_format")
    assert isinstance(response_format, dict)
    assert response_format.get("type") == "json_schema"
    json_schema = response_format.get("json_schema")
    assert isinstance(json_schema, dict)
    assert json_schema.get("strict") is True


def test_structured_complete_forwards_model_options(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    captured: dict[str, object] = {}

    def fake_completion(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"choices": [{"message": {"content": '{"answer": "ok"}'}}], "usage": {}}

    monkeypatch.setattr(litellm, "completion", fake_completion)

    adapter.structured_complete(
        model="deepseek/deepseek-chat",
        messages=[{"role": "user", "content": "hi"}],
        response_schema=AnswerModel,
        retries=0,
        temperature=0.2,
        max_tokens=64,
        thinking={"type": "enabled"},
        extra_body={"top_k": 5},
        num_retries=2,
    )

    assert captured.get("temperature") == 0.2
    assert captured.get("max_tokens") == 64
    assert captured.get("thinking") == {"type": "enabled"}
    assert captured.get("extra_body") == {"top_k": 5}
    assert captured.get("num_retries") == 2
    assert "drop_params" not in captured


def test_structured_complete_sums_usage_and_emits_llm_events(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    response_schema = TypeAdapter(list[ItemModel])
    contents = iter(["not json", '[{"value": 1}]'])
    events: list[str] = []

    def fake_completion(**kwargs: object) -> dict[str, object]:
        if "response_format" in kwargs:
            raise RuntimeError("response_format unsupported")
        return {
            "choices": [{"message": {"content": next(contents)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    monkeypatch.setattr(litellm, "completion", fake_completion)
    adapter.set_callback_context(
        "run", lambda event_type, source, payload: events.append(event_type)
    )
    try:
        response = adapter.structured_complete(
            model="openai/gpt-5-nano",
            messages=[{"role": "user", "content": "hi"}],
            response_schema=response_schema,
            retries=1,
        )
    finally:
        adapter.clear_callback_context()

    assert [item.value for item in response.data] == [1]
    assert response.usage == {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
    assert events == [
        "llm.started",
        "llm.failed",
        "llm.started",
        "llm.completed",
        "llm.started",
        "llm.completed",
    ]


def test_structured_complete_instructor_call_omits_thinking(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    instructor_kwargs: dict[str, object] = {}

    class FakeCompletions:
        def create_with_completion(self, **kwargs: object) -> tuple[object, object]:
            instructor_kwargs.update(kwargs)
            return AnswerModel(answer="ok"), {"usage": {"total_tokens": 3}}

    class FakeClient:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    def fake_completion(**kwargs: object) -> dict[str, object]:
        raise RuntimeError("response_format unsupported")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(instructor_clients, "get", lambda model, async_client: FakeClient())

    response = adapter.structured_complete(
        model="anthropic/claude-sonnet-5",
        messages=[{"role": "user", "content": "hi"}],
        response_schema=AnswerModel,
        retries=0,
        thinking={"type": "enabled", "budget_tokens": 1024},
        temperature=0.3,
    )

    assert response.data == AnswerModel(answer="ok")
    assert response.usage == {"total_tokens": 3}
    assert "thinking" not in instructor_kwargs
    assert instructor_kwargs["temperature"] == 0.3


def test_structured_complete_uses_response_format_type_adapter(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    response_schema = TypeAdapter(list[ItemModel])

    def fake_completion(**kwargs: object) -> dict[str, object]:
        return {
            "choices": [
                {
                    "message": {
                        "content": '[{"value": 1}, {"value": 2}]',
                    }
                }
            ],
            "usage": {},
        }

    def fake_get(model: str, async_client: bool) -> object:
        raise AssertionError("Instructor should not be used")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(instructor_clients, "get", fake_get)

    result = adapter.structured_complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        response_schema=response_schema,
        retries=0,
    ).data

    assert isinstance(result, list)
    assert [item.value for item in result] == [1, 2]


def test_structured_complete_type_adapter_manual_fallback(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    response_schema = TypeAdapter(list[ItemModel])
    calls: list[dict[str, object]] = []

    def fake_completion(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("response_format unsupported")
        return {
            "choices": [
                {
                    "message": {
                        "content": '[{"value": 3}]',
                    }
                }
            ],
            "usage": {},
        }

    def fake_get(model: str, async_client: bool) -> object:
        raise AssertionError("Instructor should not be used")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(instructor_clients, "get", fake_get)

    result = adapter.structured_complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        response_schema=response_schema,
        retries=0,
    ).data

    assert [item.value for item in result] == [3]
    assert len(calls) == 2
    assert "response_format" not in calls[1]


@pytest.mark.asyncio
async def test_astructured_complete_type_adapter_manual_fallback(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    response_schema = TypeAdapter(list[ItemModel])
    calls: list[dict[str, object]] = []

    async def fake_acompletion(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("response_format unsupported")
        return {
            "choices": [
                {
                    "message": {
                        "content": '[{"value": 4}]',
                    }
                }
            ],
            "usage": {},
        }

    def fake_get(model: str, async_client: bool) -> object:
        raise AssertionError("Instructor should not be used")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setattr(instructor_clients, "get", fake_get)

    response = await adapter.astructured_complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        response_schema=response_schema,
        retries=0,
    )
    result = response.data

    assert [item.value for item in result] == [4]
    assert len(calls) == 2
    assert "response_format" not in calls[1]


def test_structured_complete_respects_retry_budget(monkeypatch) -> None:
    adapter = LiteLLMAdapter()

    class CallCounter:
        def __init__(self) -> None:
            self.calls = 0

    class FakeCompletions:
        def __init__(self, counter: CallCounter) -> None:
            self._counter = counter

        def create_with_completion(self, **kwargs: object) -> object:
            self._counter.calls += 1
            raise ValueError("bad response")

    class FakeChat:
        def __init__(self, counter: CallCounter) -> None:
            self.completions = FakeCompletions(counter)

    class FakeClient:
        def __init__(self, counter: CallCounter) -> None:
            self.chat = FakeChat(counter)

    counter = CallCounter()

    def fake_completion(**kwargs: object) -> dict[str, object]:
        raise RuntimeError("response_format unsupported")

    def fake_get(model: str, async_client: bool) -> object:
        return FakeClient(counter)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(instructor_clients, "get", fake_get)

    with pytest.raises(ValueError):
        adapter.structured_complete(
            model="openai/gpt-5-nano",
            messages=[{"role": "user", "content": "hi"}],
            response_schema=AnswerModel,
            retries=0,
        )

    assert counter.calls == 1


def test_structured_complete_does_not_retry_provider_failure(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    calls = 0

    def fake_completion(**kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        raise RuntimeError("rate limit exceeded")

    monkeypatch.setattr(litellm, "completion", fake_completion)

    with pytest.raises(RuntimeError, match="rate limit exceeded"):
        adapter.structured_complete(
            model="openai/gpt-5-nano",
            messages=[{"role": "user", "content": "hi"}],
            response_schema=AnswerModel,
            retries=3,
        )

    assert calls == 1


@pytest.mark.asyncio
async def test_litellm_async_omits_tool_params_when_tools_absent(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    captured: dict[str, object] = {}

    async def fake_acompletion(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"choices": [{"message": {"content": "ok", "tool_calls": []}}], "usage": {}}

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    await adapter.acomplete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        tool_choice="required",
        temperature=None,
        max_tokens=None,
        stream=False,
        stream_options={"include_usage": True},
    )

    assert "tools" not in captured
    assert "tool_choice" not in captured
    assert "stream_options" not in captured


@pytest.mark.asyncio
async def test_litellm_async_stream_emits_completed_after_consumption(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    events: list[str] = []
    payloads: list[dict[str, object]] = []

    def emit(event_type: str, source: str, payload: dict[str, object]) -> None:
        events.append(event_type)
        payloads.append(payload)

    async def stream_generator() -> object:
        yield {"choices": [{"delta": {"content": "hello"}}]}
        yield {"choices": [{"delta": {}}], "usage": {"total_tokens": 9}}

    async def fake_acompletion(**kwargs: object) -> object:
        return stream_generator()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    adapter.set_callback_context("run-3", emit)
    stream = await adapter.acomplete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=True,
        stream_options={"include_usage": True},
    )
    async for _ in stream:
        pass
    adapter.clear_callback_context()

    assert "llm.started" in events
    assert "llm.completed" in events
    completed_payload = payloads[events.index("llm.completed")]
    assert completed_payload.get("total_tokens") == 9


@pytest.mark.asyncio
async def test_litellm_async_stream_closes_resource_after_iteration_error(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    events: list[str] = []
    close_calls = 0

    class FailingAsyncStream:
        def __init__(self) -> None:
            self.index = 0

        def __aiter__(self) -> "FailingAsyncStream":
            return self

        async def __anext__(self) -> dict[str, object]:
            if self.index == 0:
                self.index += 1
                return {"choices": [{"delta": {"content": "hello"}}]}
            raise RuntimeError("async stream exploded")

        async def aclose(self) -> None:
            nonlocal close_calls
            close_calls += 1

    def emit(event_type: str, source: str, payload: dict[str, object]) -> None:
        events.append(event_type)

    async def fake_acompletion(**kwargs: object) -> object:
        return FailingAsyncStream()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    adapter.set_callback_context("run-async-error", emit)
    stream = await adapter.acomplete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=True,
        stream_options={"include_usage": True},
    )
    with pytest.raises(RuntimeError, match="async stream exploded"):
        async for _ in stream:
            pass
    await stream.aclose()
    adapter.clear_callback_context()

    assert "llm.failed" in events
    assert close_calls == 1


@pytest.mark.asyncio
async def test_litellm_async_stream_cancelled_does_not_emit_completed(monkeypatch) -> None:
    import asyncio

    adapter = LiteLLMAdapter()
    events: list[str] = []

    class CancellableAsyncStream:
        def __aiter__(self) -> "CancellableAsyncStream":
            return self

        async def __anext__(self) -> dict[str, object]:
            raise asyncio.CancelledError

        async def aclose(self) -> None:
            return None

    async def fake_acompletion(**kwargs: object) -> object:
        return CancellableAsyncStream()

    monkeypatch.setattr("litellm.acompletion", fake_acompletion)
    adapter.set_callback_context(
        "run-cancel", lambda event_type, _source, _payload: events.append(event_type)
    )
    stream = await adapter.acomplete(
        model="gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=True,
        stream_options={"include_usage": True},
    )
    with pytest.raises(asyncio.CancelledError):
        async for _ in stream:
            pass
    await stream.aclose()
    adapter.clear_callback_context()

    assert "llm.completed" not in events
    assert "llm.failed" in events


def test_litellm_sync_stream_early_close_does_not_emit_completed(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    events: list[str] = []

    def fake_completion(**kwargs: object) -> object:
        return iter(
            [
                {"choices": [{"delta": {"content": "a"}}]},
                {"choices": [{"delta": {"content": "b"}}]},
            ]
        )

    monkeypatch.setattr("litellm.completion", fake_completion)
    adapter.set_callback_context(
        "run-early", lambda event_type, _source, _payload: events.append(event_type)
    )
    stream = adapter.complete(
        model="gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        temperature=None,
        max_tokens=None,
        stream=True,
        stream_options={"include_usage": True},
    )
    iterator = iter(stream)
    assert next(iterator)["choices"][0]["delta"]["content"] == "a"
    stream.close()
    adapter.clear_callback_context()

    assert "llm.completed" not in events


def test_structured_complete_does_not_retry_provider_auth_error(monkeypatch) -> None:
    adapter = LiteLLMAdapter()
    instructor_calls = 0

    class FakeCompletions:
        def create_with_completion(self, **kwargs: object) -> tuple[object, object]:
            nonlocal instructor_calls
            instructor_calls += 1
            raise litellm.AuthenticationError(
                message="invalid api key",
                llm_provider="openai",
                model="openai/gpt-5-nano",
            )

    class FakeClient:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    def fake_completion(**kwargs: object) -> dict[str, object]:
        raise RuntimeError("response_format unsupported")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(instructor_clients, "get", lambda model, async_client: FakeClient())

    with pytest.raises(litellm.AuthenticationError):
        adapter.structured_complete(
            model="openai/gpt-5-nano",
            messages=[{"role": "user", "content": "hi"}],
            response_schema=AnswerModel,
            retries=3,
        )

    assert instructor_calls == 1


def test_structured_complete_parses_fenced_json(monkeypatch) -> None:
    adapter = LiteLLMAdapter()

    def fake_completion(**kwargs: object) -> dict[str, object]:
        return {
            "choices": [{"message": {"content": '```json\n{"answer": "wrapped"}\n```'}}],
            "usage": {},
        }

    monkeypatch.setattr(litellm, "completion", fake_completion)
    result = adapter.structured_complete(
        model="openai/gpt-5-nano",
        messages=[{"role": "user", "content": "hi"}],
        response_schema=AnswerModel,
        retries=0,
    ).data
    assert result == AnswerModel(answer="wrapped")


def test_callback_scope_restores_outer_context() -> None:
    from blackgeorge.adapters.litellm_callbacks import callback_context

    adapter = LiteLLMAdapter()

    def outer_emit(*_args: object) -> None:
        return None

    def inner_emit(*_args: object) -> None:
        return None

    with adapter.callback_scope("outer", outer_emit):
        assert callback_context.get() == {"run_id": "outer", "emit": outer_emit}
        with adapter.callback_scope("inner", inner_emit):
            assert callback_context.get() == {"run_id": "inner", "emit": inner_emit}
        assert callback_context.get() == {"run_id": "outer", "emit": outer_emit}
    assert callback_context.get() is None
