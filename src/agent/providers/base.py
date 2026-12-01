from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal, Self

from agent.tools import Tool

REASONING_LEVEL = Literal["HIGH", "LOW", "XHIGH", "MEDIUM"]

DEFAULT_REASONING_LEVEL = "MEDIUM"


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized token accounting returned by a provider for one model turn."""

    prompt_token_count: int = 0
    output_token_count: int = 0
    thoughts_token_count: int = 0
    total_token_count: int = 0


class Provider(ABC):
    """Abstract model provider supporting both synchronous and asynchronous generation."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.provider_config = dict(config or {})

    @property
    def default_model(self) -> str | None:
        """Default model name configured for this provider, if any."""
        return self.provider_config.get("default_model")

    @abstractmethod
    def get_tools(self, tools: list[Tool]) -> Any:
        raise NotImplementedError()

    @abstractmethod
    def get_tool_definition(self, tool: Tool) -> dict[str, Any]:
        raise NotImplementedError()

    @abstractmethod
    def generate(
        self,
        model: str | None,
        system_prompt: str | None,
        reasoning_level: str | None,
        history: list[Any],
        tools: Any,
        **kwargs: Any,
    ) -> Any:
        raise NotImplementedError()

    @abstractmethod
    async def agenerate(
        self,
        model: str | None,
        system_prompt: str | None,
        reasoning_level: str | None,
        history: list[Any],
        tools: Any,
        **kwargs: Any,
    ) -> Any:
        raise NotImplementedError()

    @abstractmethod
    def append_history(self, history: list[Any], role: str, content: Any) -> None:
        raise NotImplementedError()

    @abstractmethod
    def append_response_to_history(self, history: list[Any], role: str, response: Any) -> None:
        raise NotImplementedError()

    @abstractmethod
    def get_response_text(self, response: Any) -> str | None:
        raise NotImplementedError()

    @abstractmethod
    def get_model_thought(self, response: Any) -> str | None:
        raise NotImplementedError()

    @abstractmethod
    def get_function_calls(self, response: Any) -> list[Any]:
        raise NotImplementedError()

    @abstractmethod
    def get_function_details(self, function_call: Any) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError()

    @abstractmethod
    def get_all_function_names(self, function_calls: list[Any]) -> list[str]:
        raise NotImplementedError()

    @abstractmethod
    def get_function_response(self, function_call: Any, response: Any) -> Any:
        raise NotImplementedError()

    @abstractmethod
    def get_response_metadata(self, response: Any) -> TokenUsage:
        raise NotImplementedError()

    @abstractmethod
    def is_response_healthy(self, response: Any) -> tuple[bool, str | None]:
        raise NotImplementedError()

    def close(self) -> None:
        """Release any underlying synchronous client resources."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    async def aclose(self) -> None:
        """Release any underlying async client resources."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()
