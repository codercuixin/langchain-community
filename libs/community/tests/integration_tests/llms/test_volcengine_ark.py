"""Integration tests for the Volcengine Ark LLM wrapper."""

from __future__ import annotations

import os

import pytest
from langchain_core.outputs import LLMResult

from langchain_community.llms.volcengine_ark import (
    DEFAULT_ARK_BASE_URL,
    DEFAULT_ARK_MODEL,
    VolcEngineArkLLM,
)


def _has_ark_env_vars() -> bool:
    return "ARK_API_KEY" in os.environ


def _create_llm(**kwargs: object) -> VolcEngineArkLLM:
    model = os.environ.get("ARK_MODEL", DEFAULT_ARK_MODEL)
    base_url = os.environ.get("ARK_BASE_URL", DEFAULT_ARK_BASE_URL)
    return VolcEngineArkLLM(model=model, base_url=base_url, **kwargs)


def _long_prefix_context() -> str:
    """Build a prefix long enough for Ark prefix-cache creation."""
    repeated_clause = (
        "You are a concise literary analysis assistant. Reuse this background safely. "
    )
    return repeated_clause * 80


@pytest.mark.requires("volcenginesdkarkruntime")
@pytest.mark.skipif(not _has_ark_env_vars(), reason="Missing Ark env. vars")
def test_volcengine_ark_call() -> None:
    """Test a basic invoke call against the Ark Responses API."""
    llm = _create_llm()
    output = llm.invoke("Say hello in one short sentence.")

    assert isinstance(output, str)
    assert output


@pytest.mark.requires("volcenginesdkarkruntime")
@pytest.mark.skipif(not _has_ark_env_vars(), reason="Missing Ark env. vars")
def test_volcengine_ark_generate() -> None:
    """Test batched generation through the Ark Responses API."""
    llm = _create_llm()
    output = llm.generate(["Say foo in one short sentence."])

    assert isinstance(output, LLMResult)
    assert isinstance(output.generations, list)
    assert len(output.generations) == 1
    assert len(output.generations[0]) == 1
    assert isinstance(output.generations[0][0].text, str)
    assert output.generations[0][0].text


@pytest.mark.requires("volcenginesdkarkruntime")
@pytest.mark.skipif(not _has_ark_env_vars(), reason="Missing Ark env. vars")
def test_volcengine_ark_stream() -> None:
    """Test streaming tokens from the Ark Responses API."""
    llm = _create_llm()
    chunks = list(llm.stream("Count from 1 to 3."))

    assert chunks
    assert all(isinstance(chunk, str) for chunk in chunks)
    assert "".join(chunks).strip()


@pytest.mark.requires("volcenginesdkarkruntime")
@pytest.mark.skipif(not _has_ark_env_vars(), reason="Missing Ark env. vars")
def test_volcengine_ark_create_prefix_cache() -> None:
    """Test creating and reusing an Ark prefix cache through the wrapper."""
    llm = _create_llm()

    response_id = llm.create_prefix_cache(_long_prefix_context())
    output = llm.invoke("Summarize the cached instructions in one short sentence.")

    assert isinstance(response_id, str)
    assert response_id
    assert llm.previous_response_id == response_id
    assert isinstance(output, str)
    assert output


@pytest.mark.requires("volcenginesdkarkruntime")
@pytest.mark.skipif(not _has_ark_env_vars(), reason="Missing Ark env. vars")
def test_volcengine_ark_stream_with_session_cache() -> None:
    """Test that streaming updates the local session cache cursor."""
    llm = _create_llm(session_cache=True)

    streamed_chunks = list(llm.stream("Say hello in a few words."))
    first_response_id = llm._session_response_id
    output = llm.invoke("Now answer with one short follow-up.")

    assert streamed_chunks
    assert all(isinstance(chunk, str) for chunk in streamed_chunks)
    assert "".join(streamed_chunks).strip()
    assert isinstance(first_response_id, str)
    assert first_response_id
    assert isinstance(output, str)
    assert output
    assert isinstance(llm._session_response_id, str)
    assert llm._session_response_id
