import hashlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import Field

from agent import (
    Agent,
    DuplicateToolError,
    Provider,
    TaskDefinitionError,
    TaskOption,
    ToolArgs,
    ToolDescriptionNotFound,
    make_tool,
    tool_map,
    update_tools,
)


class SampleArgs(ToolArgs):
    query: str = Field(description="search query")


def lookup(args: SampleArgs) -> dict:
    """Look up data."""
    return {"query": args.query}


def submit(args: SampleArgs) -> dict:
    """Submit final answer."""
    return {"answer": args.query}


def test_task_option_reads_prompt_file_and_propagates_model_options(tmp_path):
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text("You are a careful analyst.")

    calls = []

    def fake_ollama_generate(self, **kwargs):
        calls.append(kwargs)
        call = SimpleNamespace(function=SimpleNamespace(name="submit", arguments={"query": "ok"}))
        return SimpleNamespace(
            message=SimpleNamespace(tool_calls=[call], content="", thinking=None),
            prompt_eval_count=10,
            eval_count=5,
            done_reason="stop",
        )

    task = TaskOption(
        name="analysis",
        provider="ollama",
        model="bonsai-2:4b",
        system_prompt=prompt_file,
        finish_tool="submit",
        tools=[make_tool(lookup, SampleArgs), make_tool(submit, SampleArgs)],
        model_options={"num_ctx": 65536, "num_gpu": 999},
    )

    with patch("agent.providers.ollama.Ollama.generate", fake_ollama_generate):
        response = Agent(max_iteration=2, force_toolcall=True).execute("Check item 3", task)

    assert len(calls) == 1
    assert (calls[0]["model"], calls[0]["model_options"]) == (
        "bonsai-2:4b",
        {"num_ctx": 65536, "num_gpu": 999},
    )
    assert calls[0]["system_prompt"] == "You are a careful analyst."

    request = response.execution_tracing[0]
    assert request["model"] == "bonsai-2:4b"
    assert request["prompt_hash"] == hashlib.sha256(b"You are a careful analyst.").hexdigest()[:12]
    assert response.status == "success"


def test_task_option_validation_errors(tmp_path):
    tool = make_tool(lookup, SampleArgs)

    with pytest.raises(TaskDefinitionError, match="finish tool 'missing'"):
        TaskOption(name="bad", provider="gemini", tools=[tool], finish_tool="missing")

    with pytest.raises(TaskDefinitionError, match="does not exist"):
        TaskOption(name="bad", provider="gemini", system_prompt=tmp_path / "absent.md")

    with pytest.raises(TaskDefinitionError, match="unknown provider 'anthropic'"):
        TaskOption(name="bad", provider="anthropic")

    class NoDefaultProvider(Provider):
        def get_tools(self, tools):
            return []

        def get_tool_definition(self, tool):
            return {}

        def generate(self, *args, **kwargs):
            return None

        async def agenerate(self, *args, **kwargs):
            return None

        def append_history(self, history, role, content):
            pass

        def append_response_to_history(self, history, role, response):
            pass

        def get_response_text(self, response):
            return None

        def get_model_thought(self, response):
            return None

        def get_function_calls(self, response):
            return []

        def get_function_details(self, function_call):
            return "", {}

        def get_all_function_names(self, function_calls):
            return []

        def get_function_response(self, function_call, response):
            return {}

        def get_response_metadata(self, response):
            raise NotImplementedError

        def is_response_healthy(self, response):
            return True, None

    with pytest.raises(TaskDefinitionError, match="model is not provided"):
        TaskOption(name="bad", provider=NoDefaultProvider())


def test_tool_validation_and_map_helpers():
    with pytest.raises(ToolDescriptionNotFound, match="missing field descriptions"):

        class BadArgs(ToolArgs):
            x: str

    def no_doc(args: SampleArgs) -> dict:
        return {}

    with pytest.raises(ToolDescriptionNotFound, match="missing a description"):
        make_tool(no_doc, SampleArgs)

    t1 = make_tool(lookup, SampleArgs)
    t2 = make_tool(submit, SampleArgs)
    assert list(tool_map([t1, t2])) == ["lookup", "submit"]

    with pytest.raises(DuplicateToolError):
        tool_map([t1, t1])

    with pytest.raises(DuplicateToolError):
        update_tools({"lookup": t1}, [t1])
