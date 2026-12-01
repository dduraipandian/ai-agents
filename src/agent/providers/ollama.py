import json
import logging
from typing import Any

from ollama import AsyncClient, ChatResponse, Client

from agent.providers.base import Provider, TokenUsage
from agent.tools import Tool

log = logging.getLogger("agent.providers.ollama")

DEFAULT_MODEL = "lfm3:1.7b-q4_K_M"
TIMEOUT_MS = 120_000  # per model call; local models can be slow on first load


class Ollama(Provider):
    """Ollama provider supporting sync and async chat completion."""

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        # Keep host=None when unconfigured so the Ollama SDK honors OLLAMA_HOST and its own default.
        self.host: str | None = self.provider_config.get("host") or None
        self._client: Any = None
        self._async_client: Any = None

    @property
    def default_model(self) -> str:
        return self.provider_config.get("default_model", DEFAULT_MODEL)

    @property
    def _timeout_s(self) -> float:
        return self.provider_config.get("timeout_ms", TIMEOUT_MS) / 1000

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = Client(host=self.host, timeout=self._timeout_s)
        return self._client

    @property
    def async_client(self) -> Any:
        if self._async_client is None:
            self._async_client = AsyncClient(host=self.host, timeout=self._timeout_s)
        return self._async_client

    def get_tools(self, tools: list[Tool]) -> list[dict[str, Any]]:
        return [{"type": "function", "function": self.get_tool_definition(tool)} for tool in tools]

    def get_tool_definition(self, tool: Tool) -> dict[str, Any]:
        return {"name": tool.name, "description": tool.description, "parameters": tool.parameters}

    def _build_chat_kwargs(
        self,
        model: str | None,
        system_prompt: str | None,
        history: list[Any],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        resolved_model = model or self.default_model
        model_options = kwargs.get("model_options") or {}
        messages = [{"role": "system", "content": system_prompt or ""}] + history
        return {
            "model": resolved_model,
            "messages": messages,
            "tools": tools,
            "think": True,
            "options": model_options,
            "stream": False,
        }

    def generate(
        self,
        model: str | None,
        system_prompt: str | None,
        reasoning_level: str | None,
        history: list[Any],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> ChatResponse:
        chat_kwargs = self._build_chat_kwargs(model, system_prompt, history, tools, **kwargs)
        return self.client.chat(**chat_kwargs)

    async def agenerate(
        self,
        model: str | None,
        system_prompt: str | None,
        reasoning_level: str | None,
        history: list[Any],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> ChatResponse:
        chat_kwargs = self._build_chat_kwargs(model, system_prompt, history, tools, **kwargs)
        return await self.async_client.chat(**chat_kwargs)

    def get_response_text(self, response: ChatResponse) -> str | None:
        return response.message.content or None

    def get_model_thought(self, response: ChatResponse) -> str | None:
        return response.message.thinking or None

    def append_history(self, history: list[Any], role: str, content: Any) -> None:
        # Ollama expects one {"role", "content"} dict per message; tool responses are already a list of dicts.
        if isinstance(content, list):
            history.extend(content)
        else:
            history.append({"role": role, "content": content})

    def append_response_to_history(self, history: list[Any], role: str, response: ChatResponse) -> None:
        history.append(response.message)

    def get_function_calls(self, response: ChatResponse) -> list[Any]:
        return response.message.tool_calls or []

    def get_function_details(self, function_call: Any) -> tuple[str, dict[str, Any]]:
        return function_call.function.name, dict(function_call.function.arguments or {})

    def get_all_function_names(self, function_calls: list[Any]) -> list[str]:
        return [f.function.name for f in function_calls]

    def get_function_response(self, function_call: Any, response: Any) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_name": function_call.function.name,
            "content": json.dumps(response, default=str),
        }

    def get_response_metadata(self, response: ChatResponse) -> TokenUsage:
        prompt_tokens = response.prompt_eval_count or 0
        eval_tokens = response.eval_count or 0
        if not prompt_tokens and not eval_tokens:
            return TokenUsage()

        return TokenUsage(
            prompt_token_count=prompt_tokens,
            output_token_count=eval_tokens,
            thoughts_token_count=0,
            total_token_count=prompt_tokens + eval_tokens,
        )

    def is_response_healthy(self, response: ChatResponse) -> tuple[bool, str | None]:
        if response.done_reason == "length":
            return False, "model stopped: answer was cut off"

        return True, None

    def close(self) -> None:
        sync_client, self._client = self._client, None
        if sync_client is not None and hasattr(sync_client, "close"):
            sync_client.close()

    async def aclose(self) -> None:
        async_client, self._async_client = self._async_client, None
        if async_client is not None and hasattr(async_client, "close"):
            await async_client.close()
        self.close()
