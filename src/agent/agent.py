import asyncio
import hashlib
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from agent.tasks import FinishValidator, TaskDefinitionError, TaskOption
from agent.tools import Tool, ToolDefinitionError
from agent.utils import Timer

log = logging.getLogger("agent")

AGENT_STATUS = Literal["executing", "success", "failed"]

MAX_ITERATION = 5
FORCE_TOOLCALL = False
MAX_TOOL_CALLS_PER_TURN = 5
MAX_SECONDS = 300
DEFAULT_TOOLCALL_REMINDER = "Reply only with tool calls. When you are done, call {finish_tool}."

_SUPPORTED_OPTIONS = frozenset(
    {
        "max_iteration",
        "force_toolcall",
        "max_tool_calls_per_turn",
        "max_seconds",
        "trace",
        "toolcall_reminder_text",
        "finish_validator",
    }
)


class AgentRuntimeError(Exception):
    """Model-recoverable mistake (unknown tool, invalid args, policy refusal); sent back to the model."""


class ProcessDeadlineError(Exception):
    """Raised when an agent execution exceeds its max_seconds deadline."""


@dataclass(slots=True)
class AgentResponse:
    """Result and trace payload returned by a single Agent run."""

    history: list[Any]
    execution_tracing: list[dict[str, Any]]
    response: Any
    status: AGENT_STATUS = "executing"
    prompt_token_count: int = 0
    output_token_count: int = 0
    started_at: float = 0  # wall clock, epoch ms
    duration_ms: float = 0  # monotonic clock, ms


@dataclass(frozen=True, slots=True)
class _RunConfig:
    max_iteration: int
    force_toolcall: bool
    max_tool_calls_per_turn: int
    max_seconds: float
    trace: bool
    toolcall_reminder_text: str | None
    finish_validator: FinishValidator | None


@dataclass(slots=True)
class _RunState:
    task_config: TaskOption
    run_config: _RunConfig
    history: list[Any]
    execution_tracing: list[dict[str, Any]]
    agent_response: AgentResponse
    tools: Any
    system_prompt: str
    started: float
    tool_results: dict[int, Any]
    step: int = 0


def _is_async_callable(fn: Any) -> bool:
    return inspect.iscoroutinefunction(fn) or (
        callable(fn) and not inspect.isclass(fn) and inspect.iscoroutinefunction(type(fn).__call__)
    )


def _close_unexpected_awaitable(value: Any, description: str) -> None:
    if inspect.isawaitable(value):
        if hasattr(value, "close"):
            value.close()
        raise ToolDefinitionError(f"{description} returned an awaitable; use Agent.aexecute()")


class Agent:
    """Stateless-per-run agent supporting concurrent async execution and synchronous execution."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        *,
        max_iteration: int = MAX_ITERATION,
        force_toolcall: bool = FORCE_TOOLCALL,
        max_tool_calls_per_turn: int = MAX_TOOL_CALLS_PER_TURN,
        max_seconds: float = MAX_SECONDS,
        trace: bool = True,
        toolcall_reminder_text: str | None = None,
        finish_validator: FinishValidator | None = None,
        **extra_options: Any,
    ):
        if extra_options:
            raise TypeError(f"Unknown agent option(s): {sorted(extra_options)}")

        self.clock = clock  # monotonic, so wall-clock jumps cannot prematurely end or extend a run
        self.max_iteration = max_iteration
        self.force_toolcall = force_toolcall
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.max_seconds = max_seconds
        self.trace = trace
        self.toolcall_reminder_text = toolcall_reminder_text
        self.finish_validator = finish_validator

    def _resolve_run_config(self, task_config: TaskOption, options: dict[str, Any]) -> _RunConfig:
        unknown = set(options) - _SUPPORTED_OPTIONS
        if unknown:
            raise TypeError(f"Unknown agent option(s): {sorted(unknown)}")

        trace_override = options.get("trace")
        if trace_override is not None:
            trace = bool(trace_override)
        elif task_config.trace is not None:
            trace = bool(task_config.trace)
        else:
            trace = bool(self.trace)

        default_validator = (
            task_config.finish_validator
            if task_config.finish_validator is not None
            else self.finish_validator
        )
        finish_validator = options.get("finish_validator", default_validator)
        force_toolcall = bool(options.get("force_toolcall", self.force_toolcall))
        toolcall_reminder_text = options.get("toolcall_reminder_text", self.toolcall_reminder_text)

        if force_toolcall:
            if not task_config.tools:
                raise TaskDefinitionError(
                    f"{task_config.name}: force_toolcall=True requires at least one tool"
                )
            if task_config.finish_tool is None:
                raise TaskDefinitionError(
                    f"{task_config.name}: force_toolcall=True requires finish_tool to be set"
                )
            if not toolcall_reminder_text:
                toolcall_reminder_text = DEFAULT_TOOLCALL_REMINDER

        return _RunConfig(
            max_iteration=options.get("max_iteration", self.max_iteration),
            force_toolcall=force_toolcall,
            max_tool_calls_per_turn=options.get("max_tool_calls_per_turn", self.max_tool_calls_per_turn),
            max_seconds=options.get("max_seconds", self.max_seconds),
            trace=trace,
            toolcall_reminder_text=toolcall_reminder_text,
            finish_validator=finish_validator,
        )

    def _ensure_sync_compatible(self, state: _RunState) -> None:
        for tool in state.task_config.tools.values():
            if _is_async_callable(tool.function):
                raise ToolDefinitionError(
                    f"Tool {tool.name!r} is async and cannot run with Agent.execute(); use Agent.aexecute()."
                )
        validator = state.run_config.finish_validator
        if validator is not None and _is_async_callable(validator):
            raise ToolDefinitionError(
                "Async finish_validator cannot run with Agent.execute(); use Agent.aexecute()."
            )

    def _validate_tool_args(self, tools: dict[str, Tool], name: str, args: dict | None) -> tuple[Tool, Any]:
        tool = tools.get(name)
        if not tool:
            raise AgentRuntimeError(f"Unknown tool: {name}")

        try:
            valid_args = tool.args_model.model_validate(args or {})
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors()
            )
            raise AgentRuntimeError(f"invalid arguments: {problems}") from None

        return tool, valid_args

    def execute_tool(self, tools: dict[str, Tool], name: str, args: dict | None) -> dict[str, Any]:
        """Validate arguments and execute a synchronous tool."""
        tool, valid_args = self._validate_tool_args(tools, name, args)
        result = tool.function(valid_args)
        _close_unexpected_awaitable(result, f"Tool {name!r}")
        return result  # type: ignore[return-value]

    async def aexecute_tool(self, tools: dict[str, Tool], name: str, args: dict | None) -> dict[str, Any]:
        """Validate arguments and execute either an async or sync tool without blocking the event loop."""
        tool, valid_args = self._validate_tool_args(tools, name, args)
        if _is_async_callable(tool.function):
            return await tool.function(valid_args)  # type: ignore[misc]
        if tool.run_in_thread:
            result = await asyncio.to_thread(tool.function, valid_args)
        else:
            result = tool.function(valid_args)
        if inspect.isawaitable(result):
            return await result
        return result  # type: ignore[return-value]

    def _start_run(
        self, question: str, task_config: TaskOption, role: str, options: dict[str, Any]
    ) -> _RunState:
        run_config = self._resolve_run_config(task_config, options)
        history: list[Any] = []
        execution_tracing: list[dict[str, Any]] = []
        system_prompt = task_config.get_prompt_text() or ""
        tools = task_config.provider.get_tools(list(task_config.tools.values()))
        task_config.provider.append_history(history, role, question)

        agent_response = AgentResponse(
            history=history,
            execution_tracing=execution_tracing,
            response=None,
            started_at=time.time() * 1000,
        )

        state = _RunState(
            task_config=task_config,
            run_config=run_config,
            history=history,
            execution_tracing=execution_tracing,
            agent_response=agent_response,
            tools=tools,
            system_prompt=system_prompt,
            started=self.clock(),
            tool_results={0: question},
        )

        self.add_event(
            state.run_config.trace,
            state.execution_tracing,
            type="request",
            tools={name: t.hash for name, t in task_config.tools.items()},
            model=task_config.model,
            prompt_hash=hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:12],
            reasoning_level=task_config.reasoning_level,
            model_options=task_config.model_options,
            finish_tool=task_config.finish_tool if run_config.force_toolcall else None,
            text=question,
            error=None,
        )
        return state

    def _handle_generate_error(self, state: _RunState, elapsed_ms: float, exc: Exception) -> AgentResponse:
        if isinstance(exc, ProcessDeadlineError):
            return self._finish(
                state,
                "failed",
                f"agent exceeded {state.run_config.max_seconds}s time limit",
            )

        log.exception("failed to call generate content step %s", state.step)
        self.add_event(
            state.run_config.trace,
            state.execution_tracing,
            step=state.step,
            type="model",
            duration_ms=elapsed_ms,
            error=str(exc),
        )
        return self._finish(
            state,
            "failed",
            f"failed to call generate content step {state.step} error {exc!r}",
        )

    def _process_model_response(
        self, state: _RunState, response: Any, role: str, elapsed_ms: float
    ) -> tuple[list[Any] | None, AgentResponse | None]:
        provider = state.task_config.provider
        usage_metadata = provider.get_response_metadata(response)
        function_calls = provider.get_function_calls(response)

        state.agent_response.prompt_token_count += usage_metadata.prompt_token_count
        # https://aistudio.google.com/docs/thinking#pricing
        state.agent_response.output_token_count += (
            usage_metadata.thoughts_token_count + usage_metadata.output_token_count
        )

        healthy, reason = provider.is_response_healthy(response)
        if not healthy:
            self.add_event(
                state.run_config.trace,
                state.execution_tracing,
                step=state.step,
                type="model",
                duration_ms=elapsed_ms,
                prompt_tokens=usage_metadata.prompt_token_count,
                output_tokens=usage_metadata.output_token_count,
                thoughts_tokens=usage_metadata.thoughts_token_count,
                error=reason,
            )
            return None, self._finish(state, "failed", reason)

        response_text = provider.get_response_text(response)
        thought_text = provider.get_model_thought(response)
        self.add_event(
            state.run_config.trace,
            state.execution_tracing,
            step=state.step,
            type="model",
            duration_ms=elapsed_ms,
            prompt_tokens=usage_metadata.prompt_token_count,
            output_tokens=usage_metadata.output_token_count,
            thoughts_tokens=usage_metadata.thoughts_token_count,
            tool_calls=provider.get_all_function_names(function_calls),
            text=response_text,
            thought=thought_text,
            error=None,
        )
        log.info("step %s: model call %.0f ms, %s tool calls", state.step, elapsed_ms, len(function_calls))

        if not function_calls and state.run_config.force_toolcall:
            # Gemini's ANY mode guarantees a tool call; Ollama cannot force one, so remind and continue.
            provider.append_response_to_history(state.history, "model", response)
            reminder_template = state.run_config.toolcall_reminder_text or DEFAULT_TOOLCALL_REMINDER
            reminder = reminder_template.format(finish_tool=state.task_config.finish_tool)
            provider.append_history(state.history, role, reminder)
            self.add_event(
                state.run_config.trace,
                state.execution_tracing,
                step=state.step,
                type="reminder",
                text=response_text,
                thought=thought_text,
                error=None,
            )
            log.info("step %s: answered without a tool call; reminded", state.step)
            return None, None

        if not function_calls:
            if not response_text:
                return None, self._finish(state, "failed", "empty response")
            return None, self._finish(state, "success", response_text)

        provider.append_response_to_history(state.history, "model", response)
        return function_calls, None

    def _check_tool_policy(self, state: _RunState, index: int, total_calls: int, function_name: str) -> None:
        if index >= state.run_config.max_tool_calls_per_turn:
            raise AgentRuntimeError(
                f"refused: more than {state.run_config.max_tool_calls_per_turn} tool calls in one turn"
            )
        finish_tool = state.task_config.finish_tool
        if function_name == finish_tool and total_calls > 1:
            raise AgentRuntimeError(
                f"{finish_tool} must be called on its own. Read the results of your other tool "
                f"calls first, then call {finish_tool} again by itself."
            )

    def _record_tool_step(
        self,
        state: _RunState,
        function_call: Any,
        function_name: str,
        function_args: dict[str, Any],
        function_response: Any,
        error: str | None,
        elapsed_ms: float,
        total_calls: int,
        function_response_parts: list[Any],
    ) -> AgentResponse | None:
        self.add_event(
            state.run_config.trace,
            state.execution_tracing,
            step=state.step,
            type="tool",
            name=function_name,
            args=function_args,
            result=function_response,
            duration_ms=elapsed_ms,
            error=error,
        )
        log.info("step %s: tool %s %.0f ms", state.step, function_name, elapsed_ms)

        if total_calls == 1 and function_name == state.task_config.finish_tool and error is None:
            return self._finish(state, "success", function_response)

        formatted_response = state.task_config.provider.get_function_response(
            function_call, {"untrusted_data": function_response, "tool_step": state.step}
        )
        function_response_parts.append(formatted_response)
        return None

    def _run_sync_finish_hook(self, state: _RunState, function_response: Any) -> Any:
        validator = state.run_config.finish_validator
        if validator is None:
            return function_response
        validated = validator(state.tool_results, function_response)
        _close_unexpected_awaitable(validated, "finish_validator")
        return function_response if validated is None else validated

    async def _run_async_finish_hook(self, state: _RunState, function_response: Any) -> Any:
        validator = state.run_config.finish_validator
        if validator is None:
            return function_response
        validated = validator(state.tool_results, function_response)
        if inspect.isawaitable(validated):
            validated = await validated
        return function_response if validated is None else validated

    def _handle_tool_exception(self, function_name: str, exc: Exception) -> tuple[str, dict[str, str]]:
        if isinstance(exc, AgentRuntimeError):
            log.warning("rejected tool call %s: %s", function_name, exc)
            error = str(exc)
            return error, {"error": f"failed to execute tool {function_name} error: {exc}"}

        log.exception("failed to execute tool %s", function_name)
        error = str(exc)  # real cause for the trace; the model only gets the generic message
        return error, {"error": f"failed to execute tool {function_name}"}

    def execute(
        self, question: str, task_config: TaskOption, role: str = "user", **options: Any
    ) -> AgentResponse:
        """Run a single agent execution synchronously."""
        state = self._start_run(question, task_config, role, options)
        self._ensure_sync_compatible(state)
        provider = task_config.provider

        for _ in range(state.run_config.max_iteration):
            state.step += 1
            t = Timer()
            try:
                self.check_deadline(state.started, state.run_config.max_seconds)
                with t:
                    response = provider.generate(
                        model=task_config.model,
                        system_prompt=state.system_prompt,
                        reasoning_level=task_config.reasoning_level,
                        history=state.history,
                        tools=state.tools,
                        force_toolcall=state.run_config.force_toolcall,
                        model_options=task_config.model_options,
                    )
                self.check_deadline(state.started, state.run_config.max_seconds)
            except Exception as exc:  # noqa: BLE001
                return self._handle_generate_error(state, t.elapsed_ms, exc)

            function_calls, done = self._process_model_response(state, response, role, t.elapsed_ms)
            if done is not None:
                return done
            if function_calls is None:
                continue

            function_response_parts: list[Any] = []
            for index, function_call in enumerate(function_calls):
                function_name, function_args = provider.get_function_details(function_call)
                error: str | None = None
                state.step += 1
                f = Timer()
                try:
                    self.check_deadline(state.started, state.run_config.max_seconds)
                    with f:
                        self._check_tool_policy(state, index, len(function_calls), function_name)
                        function_response = self.execute_tool(task_config.tools, function_name, function_args)
                        self.check_deadline(state.started, state.run_config.max_seconds)
                        if function_name == task_config.finish_tool:
                            function_response = self._run_sync_finish_hook(state, function_response)
                            self.check_deadline(state.started, state.run_config.max_seconds)
                        else:
                            state.tool_results[state.step] = function_response
                except ProcessDeadlineError:
                    return self._finish(
                        state,
                        "failed",
                        f"agent exceeded {state.run_config.max_seconds}s time limit",
                    )
                except ToolDefinitionError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    error, function_response = self._handle_tool_exception(function_name, exc)

                done = self._record_tool_step(
                    state,
                    function_call,
                    function_name,
                    function_args,
                    function_response,
                    error,
                    f.elapsed_ms,
                    len(function_calls),
                    function_response_parts,
                )
                if done is not None:
                    return done

            provider.append_history(state.history, role, function_response_parts)

        return self._finish(state, "failed", "Agent step limit reached.")

    async def _await_with_deadline(self, awaitable: Awaitable[Any], state: _RunState) -> Any:
        remaining = self._remaining_seconds(state.started, state.run_config.max_seconds)
        cm = asyncio.timeout(remaining)
        try:
            async with cm:
                result = await awaitable
        except TimeoutError:
            if cm.expired():
                raise ProcessDeadlineError(
                    f"agent exceeded {state.run_config.max_seconds}s time limit"
                ) from None
            raise
        self.check_deadline(state.started, state.run_config.max_seconds)
        return result

    async def aexecute(
        self, question: str, task_config: TaskOption, role: str = "user", **options: Any
    ) -> AgentResponse:
        """Run a single agent execution asynchronously; safe for concurrent asyncio.gather runs."""
        state = self._start_run(question, task_config, role, options)
        provider = task_config.provider

        for _ in range(state.run_config.max_iteration):
            state.step += 1
            t = Timer()
            try:
                with t:
                    response = await self._await_with_deadline(
                        provider.agenerate(
                            model=task_config.model,
                            system_prompt=state.system_prompt,
                            reasoning_level=task_config.reasoning_level,
                            history=state.history,
                            tools=state.tools,
                            force_toolcall=state.run_config.force_toolcall,
                            model_options=task_config.model_options,
                        ),
                        state,
                    )
            except Exception as exc:  # noqa: BLE001
                return self._handle_generate_error(state, t.elapsed_ms, exc)

            function_calls, done = self._process_model_response(state, response, role, t.elapsed_ms)
            if done is not None:
                return done
            if function_calls is None:
                continue

            function_response_parts: list[Any] = []
            for index, function_call in enumerate(function_calls):
                function_name, function_args = provider.get_function_details(function_call)
                error: str | None = None
                state.step += 1
                f = Timer()
                try:
                    self.check_deadline(state.started, state.run_config.max_seconds)
                    with f:
                        self._check_tool_policy(state, index, len(function_calls), function_name)
                        function_response = await self._await_with_deadline(
                            self.aexecute_tool(task_config.tools, function_name, function_args),
                            state,
                        )
                        if function_name == task_config.finish_tool:
                            function_response = await self._await_with_deadline(
                                self._run_async_finish_hook(state, function_response),
                                state,
                            )
                        else:
                            state.tool_results[state.step] = function_response
                except ProcessDeadlineError:
                    return self._finish(
                        state,
                        "failed",
                        f"agent exceeded {state.run_config.max_seconds}s time limit",
                    )
                except ToolDefinitionError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    error, function_response = self._handle_tool_exception(function_name, exc)

                done = self._record_tool_step(
                    state,
                    function_call,
                    function_name,
                    function_args,
                    function_response,
                    error,
                    f.elapsed_ms,
                    len(function_calls),
                    function_response_parts,
                )
                if done is not None:
                    return done

            provider.append_history(state.history, role, function_response_parts)

        return self._finish(state, "failed", "Agent step limit reached.")

    def add_event(self, trace_enabled: bool, trace: list[dict[str, Any]], **fields: Any) -> None:
        if trace_enabled:
            fields["seq"] = len(trace)
            fields["at"] = time.time() * 1000
            trace.append(fields)

    def _finish(self, state: _RunState, status: AGENT_STATUS, response: Any) -> AgentResponse:
        state.agent_response.status = status
        state.agent_response.response = response
        state.agent_response.duration_ms = (self.clock() - state.started) * 1000
        self.add_event(
            state.run_config.trace,
            state.execution_tracing,
            type="result",
            status=status,
            duration_ms=state.agent_response.duration_ms,
        )
        return state.agent_response

    def _remaining_seconds(self, started: float, max_seconds: float) -> float:
        elapsed = self.clock() - started
        if elapsed > max_seconds:
            raise ProcessDeadlineError(f"agent exceeded {max_seconds}s time limit")
        return max(0.0, max_seconds - elapsed)

    def check_deadline(self, started: float, max_seconds: float | None = None) -> None:
        limit = self.max_seconds if max_seconds is None else max_seconds
        self._remaining_seconds(started, limit)
