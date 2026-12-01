from types import SimpleNamespace

import pytest
from google.genai import types
from pydantic import Field

from agent import Gemini, Ollama, Provider, TokenUsage, ToolArgs, make_tool


class PingArgs(ToolArgs):
    target: str = Field(description="target host")


def ping(args: PingArgs) -> dict:
    """Ping target."""
    return {"target": args.target}


def test_provider_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        Provider()  # type: ignore[abstract]


async def test_gemini_defaults_empty_tools_and_aclose():
    provider = Gemini()
    assert provider.provider_config == {}
    assert provider.get_tools([]) is None

    closed = {"aio": False, "sync": False}

    class FakeAioModels:
        async def generate_content(self, model, contents, config):
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(content=types.Content(role="model", parts=[types.Part(text="ok")]))
                ]
            )

    class FakeAio:
        models = FakeAioModels()

        async def aclose(self):
            closed["aio"] = True

    class FakeClient:
        aio = FakeAio()

        def close(self):
            closed["sync"] = True

    provider._client = FakeClient()
    async with provider:
        resp = await provider.agenerate(None, "sys", "high", [], None)
        assert provider.get_response_text(resp) == "ok"

    assert closed == {"aio": True, "sync": True}
    assert provider._client is None


async def test_ollama_defaults_metadata_health_and_aclose():
    provider = Ollama()
    assert provider.host is None
    assert provider.get_tools([make_tool(ping, PingArgs)])[0]["type"] == "function"

    closed = {"async": False}
    seen = {}

    class FakeAsyncClient:
        async def chat(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(
                message=SimpleNamespace(content="pong", thinking="thought", tool_calls=[]),
                prompt_eval_count=12,
                eval_count=8,
                done_reason="stop",
            )

        async def close(self):
            closed["async"] = True

    provider._async_client = FakeAsyncClient()
    async with provider:
        resp = await provider.agenerate(None, "sys", None, [{"role": "user", "content": "hi"}], [])
        assert provider.get_response_text(resp) == "pong"
        assert provider.get_model_thought(resp) == "thought"
        assert provider.get_response_metadata(resp) == TokenUsage(
            prompt_token_count=12,
            output_token_count=8,
            thoughts_token_count=0,
            total_token_count=20,
        )
        assert provider.is_response_healthy(resp) == (True, None)

    assert seen["stream"] is False
    assert seen["messages"][0] == {"role": "system", "content": "sys"}
    assert closed["async"] is True
    assert provider._async_client is None

    cut_off = SimpleNamespace(done_reason="length")
    assert provider.is_response_healthy(cut_off) == (False, "model stopped: answer was cut off")


async def test_gemini_applies_model_options_and_rejects_unsupported_or_managed():
    seen_configs = []

    class FakeSyncModels:
        def generate_content(self, model, contents, config):
            seen_configs.append(config)
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(content=types.Content(role="model", parts=[types.Part(text="sync")]))
                ]
            )

    class FakeAsyncModels:
        async def generate_content(self, model, contents, config):
            seen_configs.append(config)
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(content=types.Content(role="model", parts=[types.Part(text="async")]))
                ]
            )

    class FakeClient:
        models = FakeSyncModels()
        aio = type("Aio", (), {"models": FakeAsyncModels()})()

    provider = Gemini()
    provider._client = FakeClient()

    provider.generate(
        None,
        "sys",
        "high",
        [],
        None,
        model_options={"temperature": 0, "max_output_tokens": 1},
    )
    await provider.agenerate(
        None,
        "sys",
        "high",
        [],
        None,
        model_options={"temperature": 0, "max_output_tokens": 1},
    )

    assert len(seen_configs) == 2
    for cfg in seen_configs:
        assert cfg.temperature == 0
        assert cfg.max_output_tokens == 1

    with pytest.raises(ValueError, match="agent-managed"):
        provider.generate(None, "sys", None, [], None, model_options={"system_instruction": "override"})

    with pytest.raises(ValueError, match="Unsupported Gemini model_options"):
        provider.generate(None, "sys", None, [], None, model_options={"num_ctx": 4096})


async def test_ollama_honors_ollama_host_env_and_closes_both_clients(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama-remote:11435")

    provider = Ollama()
    assert provider.host is None
    assert str(provider.client._client.base_url) == "http://ollama-remote:11435"
    assert str(provider.async_client._client.base_url) == "http://ollama-remote:11435"

    sync_httpx = provider.client._client
    async_httpx = provider.async_client._client
    assert not sync_httpx.is_closed
    assert not async_httpx.is_closed

    await provider.aclose()
    assert provider._client is None
    assert provider._async_client is None
    assert sync_httpx.is_closed
    assert async_httpx.is_closed

    explicit = Ollama({"host": "http://explicit-ollama:11434"})
    assert str(explicit.client._client.base_url) == "http://explicit-ollama:11434"
    with explicit:
        sync_only = explicit.client._client
        assert not sync_only.is_closed
    assert explicit._client is None
    assert sync_only.is_closed
