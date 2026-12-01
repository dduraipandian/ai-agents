import asyncio
import threading
import time

from google.genai import types
from pydantic import Field

from agent import Agent, Gemini, TaskOption, ToolArgs, make_tool

MODEL = "models/test"


class EchoArgs(ToolArgs):
    value: str = Field(description="value to echo")


def call_tool(name: str, args: dict) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))],
                )
            )
        ]
    )


def text_turn(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))]
    )


class ScriptedAsyncModels:
    def __init__(self, handler):
        self.handler = handler
        self.requests = []

    async def generate_content(self, model, contents, config):
        self.requests.append((model, list(contents), config))
        return await self.handler(list(contents))


class ScriptedAsyncClient:
    def __init__(self, handler):
        self.aio = type("Aio", (), {"models": ScriptedAsyncModels(handler)})()


async def test_concurrent_aexecute_runs_are_isolated_and_non_blocking():
    async def model_handler(contents):
        await asyncio.sleep(0.05)
        prompt = contents[0].parts[0].text
        if len(contents) == 1:
            return call_tool("slow_sync_tool", {"value": prompt})
        tool_out = contents[2].parts[0].function_response.response["untrusted_data"]["echo"]
        return text_turn(f"done:{tool_out}")

    def slow_sync_tool(args: EchoArgs) -> dict:
        """Blocking I/O simulation running in a worker thread."""
        time.sleep(0.05)
        return {"echo": args.value}

    provider = Gemini({"default_model": MODEL})
    provider._client = ScriptedAsyncClient(model_handler)
    task = TaskOption(
        name="concurrent",
        provider=provider,
        model=MODEL,
        system_prompt="be concise",
        tools=[make_tool(slow_sync_tool, EchoArgs)],
    )
    agent = Agent(max_iteration=4)

    queries = [f"q-{i}" for i in range(6)]
    t0 = time.perf_counter()
    results = await asyncio.gather(*(agent.aexecute(q, task) for q in queries))
    elapsed = time.perf_counter() - t0

    # Sequential execution would be 6 * (0.05 + 0.05 + 0.05) = ~0.90s; concurrent runs overlap cleanly.
    assert elapsed < 0.45
    assert [r.status for r in results] == ["success"] * 6
    assert [r.response for r in results] == [f"done:q-{i}" for i in range(6)]

    # Each run maintains its own isolated history and trace.
    for q, r in zip(queries, results, strict=True):
        assert r.history[0].parts[0].text == q
        assert r.execution_tracing[0]["text"] == q
        assert r.execution_tracing[-1]["status"] == "success"


async def test_aexecute_supports_async_tools_and_async_finish_validator():
    async def model_handler(contents):
        if len(contents) == 1:
            return call_tool("async_lookup", {"value": "alpha"})
        return call_tool("submit", {"value": "alpha"})

    async def async_lookup(args: EchoArgs) -> dict:
        """Async tool."""
        await asyncio.sleep(0.01)
        return {"found": args.value}

    async def submit(args: EchoArgs) -> dict:
        """Finish tool."""
        return {"submitted": args.value}

    async def async_validator(tool_results, response):
        await asyncio.sleep(0.01)
        return {**response, "prior_steps": sorted(tool_results)}

    provider = Gemini({"default_model": MODEL})
    provider._client = ScriptedAsyncClient(model_handler)
    task = TaskOption(
        name="async-tools",
        provider=provider,
        model=MODEL,
        tools=[make_tool(async_lookup, EchoArgs), make_tool(submit, EchoArgs)],
        finish_tool="submit",
        finish_validator=async_validator,
    )

    result = await Agent().aexecute("start", task)

    assert result.status == "success"
    assert result.response == {"submitted": "alpha", "prior_steps": [0, 2]}


async def test_aexecute_respects_run_in_thread_flag():
    main_thread = threading.get_ident()
    observed = {}

    async def model_handler(contents):
        if len(contents) == 1:
            return call_tool("threaded", {"value": "1"})
        if len(contents) == 3:
            return call_tool("inline", {"value": "2"})
        return text_turn("ok")

    def threaded(args: EchoArgs) -> dict:
        """Runs in worker thread."""
        observed["threaded"] = threading.get_ident()
        return {"ok": args.value}

    def inline(args: EchoArgs) -> dict:
        """Runs on main event loop thread."""
        observed["inline"] = threading.get_ident()
        return {"ok": args.value}

    provider = Gemini({"default_model": MODEL})
    provider._client = ScriptedAsyncClient(model_handler)
    task = TaskOption(
        name="threads",
        provider=provider,
        model=MODEL,
        tools=[
            make_tool(threaded, EchoArgs, run_in_thread=True),
            make_tool(inline, EchoArgs, run_in_thread=False),
        ],
    )

    result = await Agent().aexecute("check threads", task)

    assert result.status == "success"
    assert observed["threaded"] != main_thread
    assert observed["inline"] == main_thread


async def test_aexecute_preserves_sequential_step_order_within_a_turn():
    call_order = []

    async def model_handler(contents):
        if len(contents) == 1:
            return types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part(
                                    function_call=types.FunctionCall(name="record", args={"value": "a"})
                                ),
                                types.Part(
                                    function_call=types.FunctionCall(name="record", args={"value": "b"})
                                ),
                            ],
                        )
                    )
                ]
            )
        return text_turn("all recorded")

    async def record(args: EchoArgs) -> dict:
        """Record order."""
        await asyncio.sleep(0.02 if args.value == "a" else 0.001)
        call_order.append(args.value)
        return {"v": args.value}

    provider = Gemini({"default_model": MODEL})
    provider._client = ScriptedAsyncClient(model_handler)
    task = TaskOption(
        name="sequential-tools",
        provider=provider,
        model=MODEL,
        tools=[make_tool(record, EchoArgs)],
    )

    result = await Agent().aexecute("go", task)

    assert result.status == "success"
    assert call_order == ["a", "b"]
    tool_events = [e for e in result.execution_tracing if e["type"] == "tool"]
    assert [(e["step"], e["args"]["value"]) for e in tool_events] == [(2, "a"), (3, "b")]


async def test_aexecute_enforces_real_time_deadlines_for_model_tool_and_validator():
    async def slow_model(_contents):
        await asyncio.sleep(0.5)
        return text_turn("too late")

    provider_slow_model = Gemini({"default_model": MODEL})
    provider_slow_model._client = ScriptedAsyncClient(slow_model)
    task_slow_model = TaskOption(name="slow-model", provider=provider_slow_model, model=MODEL)

    t0 = time.perf_counter()
    res_model = await Agent(max_seconds=0.05).aexecute("hi", task_slow_model)
    assert time.perf_counter() - t0 < 0.3
    assert res_model.status == "failed"
    assert "0.05s" in res_model.response

    async def fast_then_slow_tool(contents):
        if len(contents) == 1:
            return call_tool("slow_tool", {"value": "x"})
        return text_turn("unused")

    async def slow_tool(_args: EchoArgs) -> dict:
        """Slow async tool."""
        await asyncio.sleep(0.5)
        return {"ok": True}

    provider_slow_tool = Gemini({"default_model": MODEL})
    provider_slow_tool._client = ScriptedAsyncClient(fast_then_slow_tool)
    task_slow_tool = TaskOption(
        name="slow-tool",
        provider=provider_slow_tool,
        model=MODEL,
        tools=[make_tool(slow_tool, EchoArgs)],
        finish_tool="slow_tool",
    )

    t1 = time.perf_counter()
    res_tool = await Agent(max_seconds=0.05).aexecute("hi", task_slow_tool)
    assert time.perf_counter() - t1 < 0.3
    assert res_tool.status == "failed"
    assert "0.05s" in res_tool.response

    async def fast_tool(_args: EchoArgs) -> dict:
        """Fast tool."""
        return {"ok": True}

    async def slow_validator(_tool_results, response):
        await asyncio.sleep(0.5)
        return response

    provider_slow_val = Gemini({"default_model": MODEL})
    provider_slow_val._client = ScriptedAsyncClient(
        lambda contents: asyncio.sleep(0, result=call_tool("fast_tool", {"value": "x"}))
    )
    task_slow_val = TaskOption(
        name="slow-val",
        provider=provider_slow_val,
        model=MODEL,
        tools=[make_tool(fast_tool, EchoArgs)],
        finish_tool="fast_tool",
        finish_validator=slow_validator,
    )

    t2 = time.perf_counter()
    res_val = await Agent(max_seconds=0.05).aexecute("hi", task_slow_val)
    assert time.perf_counter() - t2 < 0.3
    assert res_val.status == "failed"
    assert "0.05s" in res_val.response


async def test_aexecute_tool_timeout_error_inside_budget_goes_back_to_model():
    async def handler(contents):
        if len(contents) == 1:
            return call_tool("flaky", {"value": "x"})
        return text_turn("handled timeout")

    async def flaky(_args: EchoArgs) -> dict:
        """Raise TimeoutError before agent deadline."""
        raise TimeoutError("upstream timeout")

    provider = Gemini({"default_model": MODEL})
    provider._client = ScriptedAsyncClient(handler)
    task = TaskOption(name="flaky", provider=provider, model=MODEL, tools=[make_tool(flaky, EchoArgs)])

    res = await Agent(max_seconds=5.0).aexecute("go", task)
    assert res.status == "success"
    assert res.response == "handled timeout"
