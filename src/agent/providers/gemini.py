import logging
from typing import Any

from google import genai
from google.genai import types
from pydantic import ValidationError

from agent.providers.base import DEFAULT_REASONING_LEVEL, Provider, TokenUsage
from agent.tools import Tool

log = logging.getLogger("agent.providers.gemini")

GEMINI_MODEL = "models/gemini-3.5-flash-lite"
_MANAGED_CONFIG_KEYS = frozenset({"system_instruction", "tools", "thinking_config", "tool_config"})

TIMEOUT_MS = 60_000
RETRY_ATTEMPTS = 3  # includes initial attempt; retried on 408, 429 and 5xx with backoff


class Gemini(Provider):
    """Google Gemini provider supporting sync and async content generation."""

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self._client: Any = None

    @property
    def default_model(self) -> str:
        return self.provider_config.get("default_model", GEMINI_MODEL)

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(
                http_options=types.HttpOptions(
                    timeout=self.provider_config.get("timeout_ms", TIMEOUT_MS),
                    retry_options=types.HttpRetryOptions(
                        attempts=self.provider_config.get("retry_attempts", RETRY_ATTEMPTS),
                        http_status_codes=[408, 429, 500, 502, 503, 504],
                    ),
                )
            )
        return self._client

    def get_tools(self, tools: list[Tool]) -> list[types.Tool] | None:
        if not tools:
            return None
        declarations = [types.FunctionDeclaration(**self.get_tool_definition(t)) for t in tools]
        return [types.Tool(function_declarations=declarations)]

    def get_tool_definition(self, tool: Tool) -> dict[str, Any]:
        return {
            "name": tool.name,
            "description": tool.description,
            "parameters_json_schema": tool.parameters,
        }

    def _build_generate_request(
        self,
        model: str | None,
        system_prompt: str | None,
        reasoning_level: str | None,
        tools: list[types.Tool] | None,
        **kwargs: Any,
    ) -> tuple[str, types.GenerateContentConfig]:
        resolved_model = model or self.default_model
        resolved_level = reasoning_level or self.provider_config.get(
            "reasoning_level", DEFAULT_REASONING_LEVEL
        )
        force_toolcall = bool(kwargs.get("force_toolcall", False))
        mode = types.FunctionCallingConfigMode.ANY if force_toolcall else types.FunctionCallingConfigMode.AUTO

        try:
            thinking_level = types.ThinkingLevel[resolved_level.upper()]
        except Exception as exc:  # noqa: BLE001
            log.warning("invalid gemini reasoning level %s: %s", resolved_level, exc)
            thinking_level = types.ThinkingLevel["MEDIUM"]

        tool_config = (
            types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode))
            if tools
            else None
        )
        model_options = dict(kwargs.get("model_options") or {})
        conflicting = _MANAGED_CONFIG_KEYS.intersection(model_options)
        if conflicting:
            raise ValueError(
                f"Gemini model_options cannot override agent-managed key(s): {sorted(conflicting)}"
            )

        try:
            config = types.GenerateContentConfig(
                system_instruction=system_prompt or "",
                tools=tools,
                thinking_config=types.ThinkingConfig(thinking_level=thinking_level, include_thoughts=True),
                tool_config=tool_config,
                **model_options,
            )
        except ValidationError as exc:
            raise ValueError(f"Unsupported Gemini model_options: {exc}") from exc
        return resolved_model, config

    def generate(
        self,
        model: str | None,
        system_prompt: str | None,
        reasoning_level: str | None,
        history: list[Any],
        tools: list[types.Tool] | None,
        **kwargs: Any,
    ) -> types.GenerateContentResponse:
        resolved_model, config = self._build_generate_request(
            model, system_prompt, reasoning_level, tools, **kwargs
        )
        return self.client.models.generate_content(model=resolved_model, contents=history, config=config)

    async def agenerate(
        self,
        model: str | None,
        system_prompt: str | None,
        reasoning_level: str | None,
        history: list[Any],
        tools: list[types.Tool] | None,
        **kwargs: Any,
    ) -> types.GenerateContentResponse:
        resolved_model, config = self._build_generate_request(
            model, system_prompt, reasoning_level, tools, **kwargs
        )
        return await self.client.aio.models.generate_content(
            model=resolved_model, contents=history, config=config
        )

    def get_response_text(self, response: types.GenerateContentResponse) -> str | None:
        if not response.candidates or not response.candidates[0].content:
            return None
        parts = response.candidates[0].content.parts or []
        return "".join(p.text for p in parts if p.text and not p.thought) or None

    def get_model_thought(self, response: types.GenerateContentResponse) -> str | None:
        if not response.candidates or not response.candidates[0].content:
            return None
        parts = response.candidates[0].content.parts or []
        return "".join(p.text for p in parts if p.text and p.thought) or None

    def append_history(self, history: list[Any], role: str, content: Any) -> None:
        if isinstance(content, str):
            content = types.Content(role=role, parts=[types.Part(text=content)])
        elif isinstance(content, list):
            content = types.Content(role=role, parts=content)

        history.append(content)

    def append_response_to_history(
        self, history: list[Any], role: str, response: types.GenerateContentResponse
    ) -> None:
        history.append(response.candidates[0].content)

    def get_function_calls(self, response: types.GenerateContentResponse) -> list[Any]:
        return response.function_calls or []

    def get_function_details(self, function_call: Any) -> tuple[str, dict[str, Any]]:
        return function_call.name or "", dict(function_call.args or {})

    def get_all_function_names(self, function_calls: list[Any]) -> list[str]:
        return [f.name for f in function_calls]

    def get_function_response(self, function_call: Any, response: Any) -> types.Part:
        return types.Part.from_function_response(name=function_call.name, response=response)

    def get_response_metadata(self, response: types.GenerateContentResponse) -> TokenUsage:
        if not response.usage_metadata:
            return TokenUsage()

        usage_metadata = response.usage_metadata
        return TokenUsage(
            prompt_token_count=usage_metadata.prompt_token_count or 0,
            output_token_count=usage_metadata.candidates_token_count or 0,
            thoughts_token_count=usage_metadata.thoughts_token_count or 0,
            total_token_count=usage_metadata.total_token_count or 0,
        )

    def is_response_healthy(self, response: types.GenerateContentResponse) -> tuple[bool, str | None]:
        if response.prompt_feedback and response.prompt_feedback.block_reason:
            return False, f"prompt blocked: {response.prompt_feedback.block_reason}"
        if not response.candidates:
            return False, "no candidates in response"

        finish_reason = response.candidates[0].finish_reason
        if finish_reason not in (None, types.FinishReason.STOP):
            return False, f"model stopped: {finish_reason}"

        return True, None

    def close(self) -> None:
        client, self._client = self._client, None
        if client is not None and hasattr(client, "close"):
            client.close()

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is None:
            return
        aio = getattr(client, "aio", None)
        if aio is not None and hasattr(aio, "aclose"):
            await aio.aclose()
        if hasattr(client, "close"):
            client.close()
