from itertools import chain, repeat

import pytest
from google.genai import types
from pydantic import Field

from agent import (
    Agent,
    AgentRuntimeError,
    Gemini,
    TaskDefinitionError,
    TaskOption,
    Tool,
    ToolArgs,
    ToolDefinitionError,
    make_tool,
)

HOST = {"host": "build-01", "role": "ci-build-server"}
SYSTEM_PROMPT = "you are a helpful assistant"
MODEL = "models/test"


class HostArgs(ToolArgs):
    host: str = Field(description="hostname, e.g. build-01")


class SubmitArgs(ToolArgs):
    answer: str = Field(description="final answer")
    source_step: int = Field(description="tool_step backing the answer")


class FakeModels:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []  # (contents, config) of every call, as the model saw them

    def generate_content(self, model, contents, config):
        self.requests.append((list(contents), config))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    """Stands in for genai.Client: client.models.generate_content gives the next scripted response."""

    def __init__(self, responses):
        self.models = FakeModels(responses)


def calls(*function_calls: tuple[str, dict]) -> types.GenerateContentResponse:
    parts = [
        types.Part(function_call=types.FunctionCall(name=name, args=args)) for name, args in function_calls
    ]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


def answer(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))]
    )


def with_usage(response: types.GenerateContentResponse, prompt: int, output: int, thoughts: int = 0):
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt,
        candidates_token_count=output,
        thoughts_token_count=thoughts,
        total_token_count=prompt + output + thoughts,
    )
    return response


def make_agent(
    responses,
    get_host=lambda args: HOST,
    max_iteration: int = 3,
    finish_tool: str | None = None,
    extra_tools: dict | None = None,
    finish_validator=None,
    task_trace: bool | None = None,
    **agent_options,
):
    """Build a scripted Gemini agent and a callable run(question, **call_options)."""
    provider = Gemini({"default_model": MODEL})
    provider._client = FakeClient(responses)
    tools = {"get_host": Tool("get_host", "Look up an endpoint by hostname.", HostArgs, get_host)} | (
        extra_tools or {}
    )
    task = TaskOption(
        name="test",
        model=MODEL,
        system_prompt=SYSTEM_PROMPT,
        provider=provider,
        finish_tool=finish_tool,
        tools=tools,
        trace=task_trace,
        finish_validator=finish_validator,
    )
    agent = Agent(max_iteration=max_iteration, **agent_options)
    return (lambda question, **opts: agent.execute(question, task, **opts)), provider._client.models


def function_responses(content: types.Content) -> list[tuple[str, dict]]:
    return [(p.function_response.name, p.function_response.response) for p in content.parts]


def test_tools_are_declared_to_the_model():
    run, models = make_agent([answer("hi")])

    run("hello")

    [(_, config)] = models.requests
    [declaration] = config.tools[0].function_declarations
    assert declaration.name == "get_host"
    assert declaration.model_dump(mode="json")["parameters_json_schema"]["required"] == ["host"]


def test_a_tool_call_is_run_and_its_result_goes_back_to_the_model():
    looked_up = []
    run, models = make_agent(
        [calls(("get_host", {"host": "build-01"})), answer("build-01 is a CI server")],
        get_host=lambda args: looked_up.append(args.host) or HOST,
    )

    result = run("What kind of machine is build-01?")

    assert (result.status, result.response) == ("success", "build-01 is a CI server")
    assert looked_up == ["build-01"]

    contents, _ = models.requests[1]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[0].parts[0].text == "What kind of machine is build-01?"
    assert contents[1].parts[0].function_call.name == "get_host"
    assert function_responses(contents[2]) == [("get_host", {"untrusted_data": HOST, "tool_step": 2})]

    request, *steps, end = result.execution_tracing
    assert (request["seq"], request["type"], request["text"]) == (
        0,
        "request",
        "What kind of machine is build-01?",
    )
    assert [(e["step"], e["type"], e.get("name"), e["error"]) for e in steps] == [
        (1, "model", None, None),
        (2, "tool", "get_host", None),
        (3, "model", None, None),
    ]
    assert (end["type"], end["status"]) == ("result", "success")
    assert steps[0]["tool_calls"] == ["get_host"]

    first_model, tool, last_model = steps
    assert first_model["text"] is None
    assert (tool["args"], tool["result"]) == ({"host": "build-01"}, HOST)
    assert last_model["text"] == "build-01 is a CI server"


def test_the_thinking_summary_is_traced_apart_from_the_message_and_sent_back_to_the_model():
    thinking = types.Part(text="need to look up build-01", thought=True)
    message = types.Part(text="Looking up build-01.")
    call = types.Part(function_call=types.FunctionCall(name="get_host", args={"host": "build-01"}))
    turn = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[thinking, message, call]))]
    )
    run, models = make_agent([turn, answer("build-01 is a CI server")])

    result = run("What kind of machine is build-01?")

    _request, first_model, _tool, last_model, _end = result.execution_tracing
    assert first_model["thought"] == "need to look up build-01"
    assert first_model["text"] == "Looking up build-01."
    assert last_model["thought"] is None

    contents, _ = models.requests[1]
    assert contents[1].parts[0].thought


def test_every_call_in_one_turn_gets_a_response():
    run, models = make_agent(
        [calls(("get_host", {"host": "build-01"}), ("get_host", {"host": "laptop-priya"})), answer("done")]
    )

    run("Compare build-01 and laptop-priya")

    contents, _ = models.requests[1]
    assert [name for name, _ in function_responses(contents[2])] == ["get_host", "get_host"]


def broken_tool(args):
    raise TimeoutError("backend did not answer")


@pytest.mark.parametrize(
    "tool_name, get_host",
    [("get_host", broken_tool), ("delete_host", lambda args: HOST)],
    ids=["tool fails", "unknown tool"],
)
def test_a_tool_error_goes_back_to_the_model_instead_of_ending_the_run(tool_name, get_host):
    run, models = make_agent(
        [calls((tool_name, {"host": "build-01"})), answer("could not look up build-01")],
        get_host=get_host,
    )

    result = run("What kind of machine is build-01?")

    assert (result.status, result.response) == ("success", "could not look up build-01")

    contents, _ = models.requests[1]
    [(name, response)] = function_responses(contents[2])
    assert name == tool_name
    assert "error" in response["untrusted_data"]


def test_the_loop_stops_at_max_iteration():
    run, models = make_agent([calls(("get_host", {"host": "build-01"}))] * 10, max_iteration=3)

    result = run("What kind of machine is build-01?")

    assert result.status == "failed"
    assert len(models.requests) == 3
    end = result.execution_tracing[-1]
    assert (end["type"], end["status"]) == ("result", "failed")


def test_each_run_starts_with_an_empty_history():
    run, models = make_agent([calls(("get_host", {"host": "build-01"})), answer("first"), answer("second")])

    run("query 1")
    run("query 2")

    contents, _ = models.requests[2]
    assert [c.parts[0].text for c in contents] == ["query 2"]


def test_tokens_are_summed_over_every_step_and_thinking_counts_as_output():
    run, _ = make_agent(
        [
            with_usage(calls(("get_host", {"host": "build-01"})), prompt=100, output=10, thoughts=5),
            with_usage(answer("build-01 is a CI server"), prompt=150, output=20),
        ]
    )

    result = run("What kind of machine is build-01?")

    assert (result.prompt_token_count, result.output_token_count) == (250, 35)


def test_a_failed_model_call_ends_the_run_as_failed():
    run, models = make_agent(
        [calls(("get_host", {"host": "build-01"})), RuntimeError("429 RESOURCE_EXHAUSTED")]
    )

    result = run("What kind of machine is build-01?")

    assert result.status == "failed"
    assert len(models.requests) == 2
    *_, failed_call, end = result.execution_tracing
    assert failed_call["error"] == "429 RESOURCE_EXHAUSTED"
    assert (end["type"], end["status"]) == ("result", "failed")


def model_turn(finish_reason: str, *parts: types.Part) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=finish_reason, content=types.Content(role="model", parts=list(parts))
            )
        ]
    )


@pytest.mark.parametrize(
    "response",
    [
        types.GenerateContentResponse(
            prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY")
        ),
        model_turn("SAFETY"),
        model_turn("MAX_TOKENS", types.Part(text="build-01 is")),
        model_turn("STOP"),
    ],
    ids=["prompt blocked", "answer blocked", "cut off", "empty answer"],
)
def test_a_blocked_cut_off_or_empty_answer_fails_the_run(response):
    run, _ = make_agent([response])

    result = run("What kind of machine is build-01?")

    assert result.status == "failed"
    *_, end = result.execution_tracing
    assert (end["type"], end["status"]) == ("result", "failed")


@pytest.mark.parametrize(
    "args, problem",
    [
        ({"host": 42}, "host: Input should be a valid string"),
        ({}, "host: Field required"),
        ({"host": "build-01", "path": "/etc/shadow"}, "path: Extra inputs are not permitted"),
    ],
    ids=["wrong type", "missing", "extra field"],
)
def test_arguments_that_break_the_schema_never_reach_the_tool(args, problem):
    looked_up = []
    run, models = make_agent(
        [calls(("get_host", args)), answer("let me fix that")],
        get_host=lambda a: looked_up.append(a.host) or HOST,
    )

    run("What kind of machine is build-01?")

    assert looked_up == []
    contents, _ = models.requests[1]
    [(_, response)] = function_responses(contents[2])
    assert problem in response["untrusted_data"]["error"]


def test_tool_calls_beyond_the_cap_in_one_turn_are_refused():
    looked_up = []
    run, models = make_agent(
        [calls(*[("get_host", {"host": f"host-{i}"}) for i in range(3)]), answer("done")],
        get_host=lambda a: looked_up.append(a.host) or HOST,
        max_tool_calls_per_turn=2,
    )

    run("Look up three hosts")

    assert looked_up == ["host-0", "host-1"]
    contents, _ = models.requests[1]
    *_, (_, refused) = function_responses(contents[2])
    assert "refused" in refused["untrusted_data"]["error"]


def test_a_text_answer_under_force_toolcall_gets_the_reminder_and_the_run_goes_on():
    run, models = make_agent(
        [answer("it looks ok"), calls(("get_host", {"host": "build-01"}))],
        finish_tool="get_host",
        force_toolcall=True,
        toolcall_reminder_text="Reply only with tool calls. When you are done, call {finish_tool}.",
    )

    result = run("Check build-01")

    assert result.status == "success"
    contents, _ = models.requests[1]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1].parts[0].text == "it looks ok"
    assert contents[2].parts[0].text == "Reply only with tool calls. When you are done, call get_host."
    assert [e["type"] for e in result.execution_tracing][:3] == ["request", "model", "reminder"]


def test_the_run_stops_when_its_time_budget_is_spent():
    clock = chain([0, 1], repeat(301))
    run, models = make_agent(
        [calls(("get_host", {"host": "build-01"})), answer("never asked")],
        clock=lambda: next(clock),
        max_seconds=300,
    )

    result = run("What kind of machine is build-01?")

    assert result.status == "failed"
    assert "300s" in result.response
    assert len(models.requests) == 1
    assert result.execution_tracing[-1]["type"] == "result"


def test_finish_tool_must_be_called_alone():
    def submit_result(args: SubmitArgs) -> dict:
        """Submit the final answer."""
        return args.model_dump()

    submit_tool = make_tool(submit_result, SubmitArgs)
    run, models = make_agent(
        [
            calls(("get_host", {"host": "build-01"}), ("submit_result", {"answer": "ok", "source_step": 0})),
            calls(("submit_result", {"answer": "ci server", "source_step": 2})),
        ],
        finish_tool="submit_result",
        extra_tools={"submit_result": submit_tool},
    )

    result = run("What is build-01?")

    assert result.status == "success"
    assert result.response == {"answer": "ci server", "source_step": 2}
    contents, _ = models.requests[1]
    _, (_, refused) = function_responses(contents[2])
    assert "must be called on its own" in refused["untrusted_data"]["error"]


def test_finish_validator_can_reject_and_enrich_finish_result():
    def submit_result(args: SubmitArgs) -> dict:
        """Submit the final answer."""
        return args.model_dump()

    def validate_finish(tool_results: dict[int, object], result: dict) -> dict:
        if result["source_step"] not in tool_results:
            raise AgentRuntimeError(f"step {result['source_step']} does not exist")
        return {**result, "verified": True}

    submit_tool = make_tool(submit_result, SubmitArgs)
    run, models = make_agent(
        [
            calls(("get_host", {"host": "build-01"})),
            calls(("submit_result", {"answer": "ci", "source_step": 99})),
            calls(("submit_result", {"answer": "ci", "source_step": 2})),
        ],
        max_iteration=5,
        finish_tool="submit_result",
        extra_tools={"submit_result": submit_tool},
        finish_validator=validate_finish,
    )

    result = run("What is build-01?")

    contents, _ = models.requests[2]
    [(_, refused)] = function_responses(contents[-1])
    assert "step 99 does not exist" in refused["untrusted_data"]["error"]
    assert result.status == "success"
    assert result.response == {"answer": "ci", "source_step": 2, "verified": True}


def test_per_call_options_override_defaults_and_reject_unknown_keys():
    run, models = make_agent([calls(("get_host", {"host": "build-01"}))] * 5, max_iteration=5)

    result = run("loop", max_iteration=2)
    assert result.status == "failed"
    assert len(models.requests) == 2

    with pytest.raises(TypeError, match="Unknown agent option"):
        run("bad", bogus_option=True)

    with pytest.raises(TypeError, match="Unknown agent option"):
        Agent(bogus_option=True)


def test_trace_precedence():
    run, _ = make_agent([answer("hi")], trace=False, task_trace=None)
    assert run("hello").execution_tracing == []

    run_task_on, _ = make_agent([answer("hi")], trace=False, task_trace=True)
    assert len(run_task_on("hello").execution_tracing) > 0
    assert run_task_on("hello", trace=False).execution_tracing == []


def test_sync_execute_rejects_async_tool_and_async_validator():
    async def async_host(args: HostArgs) -> dict:
        """Async host lookup."""
        return HOST

    async_tool = make_tool(async_host, HostArgs)
    provider = Gemini({"default_model": MODEL})
    provider._client = FakeClient([answer("unused")])
    task = TaskOption(name="async-tool", provider=provider, model=MODEL, tools=[async_tool])

    with pytest.raises(ToolDefinitionError, match="Agent.aexecute"):
        Agent().execute("hi", task)

    def sync_finish(args: HostArgs) -> dict:
        """Sync finish."""
        return {"host": args.host}

    async def async_validator(_results, res):
        return res

    task2 = TaskOption(
        name="async-validator",
        provider=provider,
        model=MODEL,
        tools=[make_tool(sync_finish, HostArgs)],
        finish_tool="sync_finish",
        finish_validator=async_validator,
    )
    with pytest.raises(ToolDefinitionError, match="Agent.aexecute"):
        Agent().execute("hi", task2)


def test_late_model_or_finish_tool_after_deadline_fails_instead_of_succeeding():
    clock_model = chain([0.0, 0.2], repeat(20.0))
    run_late_model, _ = make_agent(
        [answer("late plain text")],
        clock=lambda: next(clock_model),
        max_seconds=1.0,
    )
    late_model_result = run_late_model("Check deadline")
    assert late_model_result.status == "failed"
    assert "1.0s" in late_model_result.response

    clock_tool = chain([0.0, 0.2, 0.4, 0.5], repeat(20.0))
    run_late_tool, _ = make_agent(
        [calls(("get_host", {"host": "build-01"}))],
        finish_tool="get_host",
        clock=lambda: next(clock_tool),
        max_seconds=1.0,
    )
    late_tool_result = run_late_tool("Check tool deadline")
    assert late_tool_result.status == "failed"
    assert "1.0s" in late_tool_result.response

    clock_validator = chain([0.0, 0.2, 0.4, 0.5, 0.6], repeat(20.0))
    run_late_validator, _ = make_agent(
        [calls(("get_host", {"host": "build-01"}))],
        finish_tool="get_host",
        finish_validator=lambda _r, res: res,
        clock=lambda: next(clock_validator),
        max_seconds=1.0,
    )
    late_val_result = run_late_validator("Check validator deadline")
    assert late_val_result.status == "failed"
    assert "1.0s" in late_val_result.response


def test_force_toolcall_never_accepts_plain_text_even_without_custom_reminder():
    run_text_only, models = make_agent(
        [answer("plain text 1"), answer("plain text 2")],
        max_iteration=2,
        finish_tool="get_host",
        force_toolcall=True,
    )
    result = run_text_only("Must use tool")
    assert result.status == "failed"
    assert len(models.requests) == 2
    assert [e["type"] for e in result.execution_tracing] == [
        "request",
        "model",
        "reminder",
        "model",
        "reminder",
        "result",
    ]

    run_recovers, _ = make_agent(
        [answer("not calling tool yet"), calls(("get_host", {"host": "build-01"}))],
        max_iteration=3,
        finish_tool="get_host",
        force_toolcall=True,
    )
    recovered = run_recovers("Must use tool")
    assert recovered.status == "success"
    assert recovered.response == HOST


def test_force_toolcall_rejects_missing_finish_tool_or_empty_tools():
    provider = Gemini({"default_model": MODEL})
    provider._client = FakeClient([answer("unused")])

    task_no_finish = TaskOption(
        name="no-finish",
        provider=provider,
        model=MODEL,
        tools=[Tool("get_host", "Look up host", HostArgs, lambda _a: HOST)],
        finish_tool=None,
    )
    with pytest.raises(TaskDefinitionError, match="requires finish_tool"):
        Agent(force_toolcall=True).execute("hi", task_no_finish)

    task_no_tools = TaskOption(name="no-tools", provider=provider, model=MODEL, tools=[])
    with pytest.raises(TaskDefinitionError, match="requires at least one tool"):
        Agent(force_toolcall=True).execute("hi", task_no_tools)
