"""Model-backed planning node."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from state import AgentState


class InvestigationPlan(BaseModel):
    """Ordered, actionable steps for investigating one incident."""

    model_config = ConfigDict(extra="forbid")

    steps: list[str] = Field(
        min_length=1,
        description="Ordered telemetry investigations to perform for this incident.",
    )


def build_planning_node(
    model: BaseChatModel,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create a planner that returns ordered steps and primes the agent conversation."""
    planner = model.with_structured_output(InvestigationPlan)

    def planning(state: AgentState) -> dict[str, Any]:
        context = {
            "case_id": state.get("case_id"),
            "inject_time": state.get("inject_time"),
            "previous_plan": state.get("plan", []),
            "observations": state.get("observations", []),
            "judge_feedback": (
                state["critique"].model_dump(mode="json")
                if "critique" in state
                else None
            ),
        }
        result = planner.invoke(
            [
                SystemMessage(
                    content=(
                        "Create a short, ordered investigation plan for root-cause "
                        "analysis. Use only the supplied context. On retries, address "
                        "the judge feedback and avoid repeating completed checks."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        context, ensure_ascii=True, separators=(",", ":")
                    )
                ),
            ]
        )
        plan = InvestigationPlan.model_validate(result)
        plan_message = HumanMessage(
            content=(
                f"Investigate case {state['case_id']} at injection time "
                f"{state['inject_time']} Unix seconds.\n"
                "Follow this investigation plan in order:\n"
                + "\n".join(
                    f"{index}. {step}" for index, step in enumerate(plan.steps, 1)
                )
            )
        )
        return {"plan": plan.steps, "messages": [plan_message]}

    return planning
