"""ToolNode construction for the configured telemetry and utility tools."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from langchain_core.tools import BaseTool
from langgraph.prebuilt import ToolNode


def build_tool_node(
    available_tools: Sequence[BaseTool | Callable[..., object]],
) -> ToolNode:
    """Create a LangGraph ToolNode from the tools bound to the agent model."""
    if not available_tools:
        raise ValueError("at least one tool must be provided")
    return ToolNode(list(available_tools))
