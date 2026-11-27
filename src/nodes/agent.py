"""Tool-calling diagnosis node and its continuation router."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool

from state import AgentState, DiagnosisOutput


_AGENT_INSTRUCTIONS = (
    "You are investigating a microservice root cause. Use the supplied telemetry "
    "tools and cite only evidence returned by them. Follow the current investigation "
    "plan. When you have enough evidence, respond with only a JSON object matching "
    "DiagnosisOutput: top_k_services (ranked service names), root_cause_indicator "
    "(string or null), causal_chain (ordered service-to-service steps), and "
    "evidence_citations (finding paths such as log_nlp.templates[0], "
    "trace_flow.failed_edges[0], or metric_shift.top[0]). Do not use Markdown "
    "code fences."
)


def _normalize_json_response(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        header, separator, body = stripped.partition("\n")
        if (
            separator
            and header.strip().lower() in {"```", "```json"}
            and body.rstrip().endswith("```")
        ):
            stripped = body.rstrip()[:-3].strip()
    object_start = stripped.find("{")
    if object_start > 0:
        candidate = stripped[object_start:]
        _, object_end = json.JSONDecoder().raw_decode(candidate)
        if candidate[object_end:].strip() in {"", "```"}:
            return candidate[:object_end]
    return stripped


def build_agent_node(
    model: BaseChatModel,
    available_tools: Sequence[BaseTool | Callable[..., object]],
) -> Callable[[AgentState], dict[str, Any]]:
    """Create a tool-calling agent that validates its final diagnosis as JSON."""
    if not available_tools:
        raise ValueError("at least one tool must be provided")
    tool_bound_model = model.bind_tools(list(available_tools))

    def agent(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        if not messages:
            raise ValueError("agent requires a planning message in state['messages']")
        response = tool_bound_model.invoke(
            [SystemMessage(content=_AGENT_INSTRUCTIONS), *messages]
        )
        if not isinstance(response, AIMessage):
            raise TypeError("the bound chat model must return an AIMessage")

        updates: dict[str, Any] = {"messages": [response]}
        if not response.tool_calls:
            diagnosis_text = response.text
            if not diagnosis_text.strip():
                raise TypeError("the final diagnosis response must contain JSON text")
            updates["draft_diagnosis"] = DiagnosisOutput.model_validate_json(
                _normalize_json_response(diagnosis_text)
            ).model_dump(mode="json")
        return updates

    return agent


def should_continue(state: AgentState) -> Literal["tools", "judge"]:
    """Route tool-call messages to ToolNode and completed diagnoses to the judge."""
    messages = state.get("messages", [])
    if not messages:
        raise ValueError("agent routing requires a message in state['messages']")
    last_message = messages[-1]
    if not isinstance(last_message, AIMessage):
        raise TypeError("the last agent message must be an AIMessage")
    return "tools" if last_message.tool_calls else "judge"
