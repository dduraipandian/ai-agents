from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.providers import PROVIDERS
from agent.providers.base import Provider
from agent.tools import Tool, tool_map

FinishValidator = Callable[[dict[int, Any], Any], Any | Awaitable[Any]]


class TaskDefinitionError(Exception):
    """Raised when a TaskOption has invalid provider, prompt, model, or tool configuration."""


@dataclass
class TaskOption:
    """Pure-Python task configuration specifying prompt, model, provider, tools, and finish hooks."""

    name: str
    provider: Provider | str
    system_prompt: str | Path = ""
    model: str | None = None
    tools: dict[str, Tool] | Sequence[Tool] = field(default_factory=dict)
    finish_tool: str | None = None
    reasoning_level: str | None = None
    trace: bool | None = None
    model_options: dict[str, Any] = field(default_factory=dict)
    provider_config: dict[str, Any] = field(default_factory=dict)
    finish_validator: FinishValidator | None = None

    def __post_init__(self) -> None:
        self.model_options = dict(self.model_options or {})
        self.provider_config = dict(self.provider_config or {})

        if isinstance(self.tools, dict):
            self.tools = dict(self.tools)
        else:
            self.tools = tool_map(self.tools)

        if self.finish_tool is not None and self.finish_tool not in self.tools:
            raise TaskDefinitionError(
                f"{self.name}: finish tool {self.finish_tool!r} is not in its tool list"
            )

        if isinstance(self.system_prompt, Path) and not self.system_prompt.exists():
            raise TaskDefinitionError(f"Prompt file {self.system_prompt!r} does not exist.")

        if isinstance(self.provider, str):
            if self.provider not in PROVIDERS:
                raise TaskDefinitionError(f"unknown provider {self.provider!r}; known: {sorted(PROVIDERS)}")
            self.provider = PROVIDERS[self.provider](self.provider_config)

        self.model = self.model or self.provider.default_model
        if not self.model:
            raise TaskDefinitionError(f"model is not provided for task {self.name!r}")

    def get_prompt_text(self) -> str:
        """Return system prompt text from either an inline string or a Path."""
        if isinstance(self.system_prompt, Path):
            return self.system_prompt.read_text()
        return self.system_prompt
