from __future__ import annotations

import sys
import time
from types import ModuleType
from typing import Any, Dict, Iterator, List

import pytest
from langchain_core.language_models.llms import LLM, BaseLLM
from pydantic import SecretStr

from langchain_community.llms.volcengine_ark import VolcEngineArkLLM


class _FakeResponses:
    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        index = len(self.requests)
        if kwargs.get("stream") is True:
            return _FakeResponseStream(
                [
                    {"type": "response.output_text.delta", "delta": "stream-"},
                    ResponseTextDeltaEvent(delta=str(index)),
                    ResponseCompletedEvent(response={"id": f"resp-stream-{index}"}),
                ]
            )
        return {
            "id": f"resp-{index}",
            "output": [{"content": [{"text": f"text-{index}"}]}],
        }


class _FakeArkClient:
    def __init__(self) -> None:
        self.responses = _FakeResponses()


class _RecordingArk:
    init_kwargs: List[Dict[str, str]] = []

    def __init__(self, *, base_url: str, api_key: str) -> None:
        self.base_url = base_url
        while hasattr(api_key, "get_secret_value"):
            api_key = api_key.get_secret_value()
        self.api_key = api_key
        self.responses = _FakeResponses()
        self.__class__.init_kwargs.append(
            {"base_url": base_url, "api_key": api_key}
        )


class ResponseTextDeltaEvent:
    type = "response.output_text.delta"

    def __init__(self, *, delta: str) -> None:
        self.delta = delta


class ResponseCompletedEvent:
    type = "response.completed"

    def __init__(self, *, response: Dict[str, Any]) -> None:
        self.response = response


class _FakeResponseStream:
    def __init__(self, events: List[Any]) -> None:
        self.events = events
        self.closed = False

    def __enter__(self) -> _FakeResponseStream:
        return self

    def __exit__(self, *args: Any) -> None:
        self.closed = True

    def __iter__(self) -> Iterator[Any]:
        return iter(self.events)


def _mock_ark_sdk(monkeypatch: pytest.MonkeyPatch) -> type[_RecordingArk]:
    _RecordingArk.init_kwargs = []
    fake_module = ModuleType("volcenginesdkarkruntime")
    fake_module.Ark = _RecordingArk
    monkeypatch.setitem(sys.modules, "volcenginesdkarkruntime", fake_module)
    return _RecordingArk


@pytest.mark.requires("volcenginesdkarkruntime")
def test_volcengine_ark_llm_inheritance() -> None:
    llm = VolcEngineArkLLM(api_key="secret-ark-key")

    assert isinstance(llm, LLM)
    assert isinstance(llm, BaseLLM)


def test_api_key_is_secret_string() -> None:
    llm = VolcEngineArkLLM(
        client=_FakeArkClient(),
        api_key="secret-ark-key",
    )

    assert isinstance(llm.ark_api_key, SecretStr)


def test_base_url_is_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    recording_ark = _mock_ark_sdk(monkeypatch)
    monkeypatch.setenv("ARK_BASE_URL", "https://env.example.com/api/v3")

    llm = VolcEngineArkLLM(api_key="secret-ark-key")

    assert llm.base_url == "https://env.example.com/api/v3"
    assert recording_ark.init_kwargs[0]["base_url"] == "https://env.example.com/api/v3"
    assert len(recording_ark.init_kwargs) == 1


def test_explicit_base_url_takes_precedence_over_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_ark = _mock_ark_sdk(monkeypatch)
    monkeypatch.setenv("ARK_BASE_URL", "https://env.example.com/api/v3")

    llm = VolcEngineArkLLM(
        api_key="secret-ark-key",
        base_url="https://explicit.example.com/api/v3",
    )

    assert llm.base_url == "https://explicit.example.com/api/v3"
    assert (
        recording_ark.init_kwargs[0]["base_url"]
        == "https://explicit.example.com/api/v3"
    )
    assert len(recording_ark.init_kwargs) == 1


def test_call_builds_responses_request() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(
        client=client,
        model="doubao-test",
        instructions="You are concise.",
        max_output_tokens=64,
    )

    output = llm.invoke("Hello")

    assert output == "text-1"
    assert client.responses.requests == [
        {
            "model": "doubao-test",
            "instructions": "You are concise.",
            "max_output_tokens": 64,
            "input": [{"role": "user", "content": "Hello"}],
            "thinking": {"type": "disabled"},
        }
    ]


def test_identifying_params_include_model_name() -> None:
    llm = VolcEngineArkLLM(
        client=_FakeArkClient(),
        model="doubao-test",
        base_url="https://example.com/api/v3",
        temperature=0.2,
        max_output_tokens=32,
    )

    assert llm._identifying_params == {
        "model_name": "doubao-test",
        "base_url": "https://example.com/api/v3",
        "model": "doubao-test",
        "temperature": 0.2,
        "max_output_tokens": 32,
    }


def test_call_uses_documented_optional_responses_parameters() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(
        client=client,
        model="doubao-test",
        instructions="Follow the schema exactly.",
        max_output_tokens=128,
        reasoning={"effort": "low"},
        text={"format": {"type": "json_object"}},
        tools=[
            {
                "type": "function",
                "name": "lookup_weather",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        tool_choice={"type": "function", "name": "lookup_weather"},
        max_tool_calls=2,
    )

    llm.invoke("What is the weather?")

    assert client.responses.requests == [
        {
            "model": "doubao-test",
            "instructions": "Follow the schema exactly.",
            "max_output_tokens": 128,
            "input": [{"role": "user", "content": "What is the weather?"}],
            "thinking": {"type": "disabled"},
            "reasoning": {"effort": "low"},
            "text": {"format": {"type": "json_object"}},
            "tools": [
                {
                    "type": "function",
                    "name": "lookup_weather",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            "tool_choice": {"type": "function", "name": "lookup_weather"},
            "max_tool_calls": 2,
        }
    ]


def test_call_does_not_send_stop_to_ark() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(client=client, model="doubao-test")

    output = llm.invoke("Hello", stop=["-"])

    assert output == "text"
    assert client.responses.requests == [
        {
            "model": "doubao-test",
            "input": [{"role": "user", "content": "Hello"}],
            "thinking": {"type": "disabled"},
        }
    ]


async def test_acall_uses_langchain_fallback() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(client=client, model="doubao-test")

    output = await llm.ainvoke("Hello")

    assert output == "text-1"
    assert client.responses.requests == [
        {
            "model": "doubao-test",
            "input": [{"role": "user", "content": "Hello"}],
            "thinking": {"type": "disabled"},
        }
    ]


def test_stream_uses_responses_stream() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(client=client, model="doubao-test")

    chunks = list(llm.stream("Hello"))

    assert chunks == ["stream-", "1"]
    assert client.responses.requests == [
        {
            "model": "doubao-test",
            "input": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "thinking": {"type": "disabled"},
        }
    ]


def test_stream_does_not_send_stop_to_ark() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(client=client, model="doubao-test")

    chunks = list(llm.stream("Hello", stop=["-"]))

    assert chunks == ["stream"]
    assert client.responses.requests == [
        {
            "model": "doubao-test",
            "input": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "thinking": {"type": "disabled"},
        }
    ]


async def test_astream_uses_langchain_stream_fallback() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(client=client, model="doubao-test")

    chunks = []
    async for chunk in llm.astream("Hello"):
        chunks.append(chunk)

    assert chunks == ["stream-", "1"]
    assert client.responses.requests == [
        {
            "model": "doubao-test",
            "input": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "thinking": {"type": "disabled"},
        }
    ]


def test_stream_with_prefix_cache_enables_prefix_caching() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(
        client=client,
        model="doubao-test",
        prefix_cache=True,
    )

    chunks = list(llm.stream("Hello"))

    assert chunks == ["stream-", "1"]
    assert client.responses.requests == [
        {
            "model": "doubao-test",
            "input": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "thinking": {"type": "disabled"},
            "caching": {"type": "enabled", "prefix": True},
        }
    ]


def test_session_cache_chains_previous_response_id() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(
        client=client,
        model="doubao-test",
        session_cache=True,
    )

    first_output = llm.invoke("first")
    second_output = llm.invoke("second")

    assert first_output == "text-1"
    assert second_output == "text-2"
    assert client.responses.requests[0]["caching"] == {"type": "enabled"}
    assert "previous_response_id" not in client.responses.requests[0]
    assert client.responses.requests[1]["previous_response_id"] == "resp-1"
    assert client.responses.requests[1]["caching"] == {"type": "enabled"}


def test_stream_with_session_cache_chains_completed_response_id() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(
        client=client,
        model="doubao-test",
        session_cache=True,
    )

    first_chunks = list(llm.stream("first"))
    second_output = llm.invoke("second")

    assert first_chunks == ["stream-", "1"]
    assert second_output == "text-2"
    assert client.responses.requests == [
        {
            "model": "doubao-test",
            "input": [{"role": "user", "content": "first"}],
            "stream": True,
            "thinking": {"type": "disabled"},
            "caching": {"type": "enabled"},
        },
        {
            "model": "doubao-test",
            "input": [{"role": "user", "content": "second"}],
            "previous_response_id": "resp-stream-1",
            "thinking": {"type": "disabled"},
            "caching": {"type": "enabled"},
        },
    ]


def test_reset_session_preserves_seed_previous_response_id() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(
        client=client,
        model="doubao-test",
        session_cache=True,
        previous_response_id="seed-response",
    )

    llm.invoke("first")
    llm.reset_session()
    llm.invoke("second")

    assert client.responses.requests[0]["previous_response_id"] == "seed-response"
    assert client.responses.requests[1]["previous_response_id"] == "seed-response"


def test_reset_session_can_clear_seed_previous_response_id() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(
        client=client,
        model="doubao-test",
        session_cache=True,
        previous_response_id="seed-response",
    )

    llm.reset_session(clear_previous_response_id=True)
    llm.invoke("first")

    assert "previous_response_id" not in client.responses.requests[0]


def test_create_prefix_cache_seeds_following_calls() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(client=client, model="doubao-test")

    response_id = llm.create_prefix_cache("long reusable context", expire_at=123456)
    output = llm.invoke("question")

    assert response_id == "resp-1"
    assert output == "text-2"
    assert client.responses.requests[0]["input"] == [
        {"role": "system", "content": "long reusable context"}
    ]
    assert client.responses.requests[0]["caching"] == {
        "type": "enabled",
        "prefix": True,
    }
    assert client.responses.requests[0]["store"] is True
    assert client.responses.requests[0]["expire_at"] == 123456
    assert client.responses.requests[1]["previous_response_id"] == "resp-1"
    assert llm.previous_response_id == "resp-1"


def test_create_prefix_cache_defaults_expire_at_to_one_hour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(client=client, model="doubao-test")
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000)

    llm.create_prefix_cache("long reusable context")

    assert client.responses.requests[0]["store"] is True
    assert client.responses.requests[0]["expire_at"] == 1_700_003_600


def test_create_prefix_cache_requires_store_true() -> None:
    client = _FakeArkClient()
    llm = VolcEngineArkLLM(client=client, model="doubao-test")

    with pytest.raises(
        ValueError, match="Ark prefix cache creation requires `store=True`."
    ):
        llm.create_prefix_cache("long reusable context", store=False)

    assert client.responses.requests == []
