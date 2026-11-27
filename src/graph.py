"""LangGraph assembly with bounded judge retries and SQLite checkpoints."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from nodes.agent import build_agent_node, should_continue
from nodes.judge import build_judge_node
from nodes.planner import build_planning_node
from nodes.router import decision_making
from nodes.tools import build_tool_node
from state import AgentState, JudgeVerdict


def _validate_retry_limit(name: str, value: object) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def route_after_judge(
    state: AgentState,
    *,
    hard_max_retries: int,
) -> Literal["planning", "end"]:
    """Retry only ungrounded diagnoses and never exceed the graph's retry ceiling."""
    if "critique" not in state:
        raise ValueError("judge routing requires state['critique']")
    verdict = JudgeVerdict.model_validate(state["critique"])
    loop_count = _validate_retry_limit("loop_count", state.get("loop_count", 0))
    state_max_retries = _validate_retry_limit(
        "max_retries", state.get("max_retries", hard_max_retries)
    )
    effective_max_retries = min(state_max_retries, hard_max_retries)
    if not verdict.is_grounded and loop_count < effective_max_retries:
        return "planning"
    return "end"


def build_graph(
    model: BaseChatModel,
    available_tools: Sequence[BaseTool | Callable[..., object]],
    *,
    checkpointer: SqliteSaver,
    max_retries: int = 2,
    use_judge: bool = True,
) -> CompiledStateGraph:
    """Build the RCA workflow and attach a caller-managed SQLite saver.

    The saver must remain open for the graph's lifetime. Supply a unique
    ``configurable.thread_id`` for each case when invoking the compiled graph.
    Set ``use_judge=False`` for the no-judge ablation.
    """
    hard_max_retries = _validate_retry_limit("max_retries", max_retries)
    if not isinstance(use_judge, bool):
        raise TypeError("use_judge must be a boolean")
    if not isinstance(checkpointer, SqliteSaver):
        raise TypeError("checkpointer must be a SqliteSaver")
    checkpointer.setup()

    workflow = StateGraph(AgentState)
    workflow.add_node("planning", build_planning_node(model))
    workflow.add_node("tools", build_tool_node(available_tools))
    workflow.add_node("agent", build_agent_node(model, available_tools))
    if use_judge:
        workflow.add_node("judge", build_judge_node(model))

    workflow.add_conditional_edges(
        START,
        decision_making,
        {"planning": "planning", "end": END},
    )
    workflow.add_edge("planning", "agent")
    if use_judge:
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {"tools": "tools", "judge": "judge"},
        )
    else:
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {"tools": "tools", "judge": END},
        )
    workflow.add_edge("tools", "agent")
    if use_judge:
        workflow.add_conditional_edges(
            "judge",
            lambda state: route_after_judge(
                state,
                hard_max_retries=hard_max_retries,
            ),
            {"planning": "planning", "end": END},
        )

    return workflow.compile(checkpointer=checkpointer)
