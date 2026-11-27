"""Grounding judge node."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from state import AgentState, DiagnosisOutput, JudgeVerdict


def build_judge_node(
    model: BaseChatModel,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create a judge that checks diagnosis citations against returned tool evidence."""
    judge_model = model.with_structured_output(JudgeVerdict)

    def judge(state: AgentState) -> dict[str, Any]:
        if "draft_diagnosis" not in state:
            raise ValueError("judge requires state['draft_diagnosis']")
        diagnosis = DiagnosisOutput.model_validate(state["draft_diagnosis"])
        tool_results = [
            {"tool": message.name, "content": message.content}
            for message in state.get("messages", [])
            if isinstance(message, ToolMessage)
        ]
        context = {
            "case_id": state.get("case_id"),
            "plan": state.get("plan", []),
            "observations": state.get("observations", []),
            "tool_results": tool_results,
            "diagnosis": diagnosis.model_dump(mode="json"),
        }
        result = judge_model.invoke(
            [
                SystemMessage(
                    content=(
                        "Judge whether the diagnosis is grounded only in the supplied "
                        "telemetry observations and tool results. Check that cited "
                        "services and causal edges appear in that evidence. Return "
                        "specific issues and a targeted next_plan_hint "
                        "when ungrounded; "
                        "do not treat the benchmark ground truth as evidence."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        context, ensure_ascii=True, separators=(",", ":")
                    )
                ),
            ]
        )
        verdict = JudgeVerdict.model_validate(result)
        return {
            "critique": verdict,
            "loop_count": state.get("loop_count", 0) + 1,
        }

    return judge
