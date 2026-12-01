import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict


class DuplicateToolError(Exception):
    """Raised when two tools share the same name."""


class ToolDescriptionNotFound(Exception):
    """Raised when a tool or any of its argument fields lacks a description."""


class ToolDefinitionError(Exception):
    """Raised when a tool is misconfigured for the requested execution mode."""


class ToolArgs(BaseModel):
    """Base schema for tool arguments; forbids extra keys and requires field descriptions."""

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        if cls is ToolArgs:
            return

        missing = [
            name
            for name, field_info in cls.model_fields.items()
            if not field_info.description or not field_info.description.strip()
        ]
        if missing:
            raise ToolDescriptionNotFound(
                f"Model '{cls.__name__}' is missing field descriptions for: {', '.join(missing)}"
            )


ToolFunction = Callable[[Any], dict[str, Any] | Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class Tool:
    """Typed callable tool definition exposed to an LLM provider."""

    name: str
    description: str
    args_model: type[ToolArgs]
    function: ToolFunction
    run_in_thread: bool = True

    @property
    def parameters(self) -> dict[str, Any]:
        return self.args_model.model_json_schema()

    @property
    def hash(self) -> str:
        defs = {"name": self.name, "description": self.description, "parameters": self.parameters}
        return hashlib.sha256(json.dumps(defs, sort_keys=True).encode("utf-8")).hexdigest()


def make_tool(
    func: ToolFunction,
    args_model: type[ToolArgs],
    description: str | None = None,
    *,
    run_in_thread: bool = True,
) -> Tool:
    """Build a Tool from a function and ToolArgs subclass, falling back to the function docstring."""
    description = description or func.__doc__
    if not description or not description.strip():
        raise ToolDescriptionNotFound(f"{func.__name__}: is missing a description")

    return Tool(
        name=func.__name__,
        description=description.strip(),
        args_model=args_model,
        function=func,
        run_in_thread=run_in_thread,
    )


def tool_map(tools: Sequence[Tool]) -> dict[str, Tool]:
    """Index tools by name while rejecting duplicate names."""
    by_name: dict[str, Tool] = {}
    for tool in tools:
        if tool.name in by_name:
            raise DuplicateToolError(f"{tool.name} is already in the tool list")
        by_name[tool.name] = tool

    return by_name


def update_tools(tools: dict[str, Tool], tool_list: Sequence[Tool]) -> dict[str, Tool]:
    """Merge new tools into an existing tool map while rejecting name collisions."""
    new_tools = tool_map(tool_list)
    overlapping_tools = set(tools).intersection(new_tools)

    if overlapping_tools:
        raise DuplicateToolError(f"{overlapping_tools} are already in the tool list")

    tools.update(new_tools)
    return tools
