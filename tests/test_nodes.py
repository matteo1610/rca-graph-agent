from __future__ import annotations

import json
import unittest
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

from nodes.agent import build_agent_node, should_continue
from nodes.judge import build_judge_node
from nodes.planner import InvestigationPlan, build_planning_node
from nodes.router import decision_making
from nodes.tools import build_tool_node
from state import DiagnosisOutput, JudgeVerdict


@tool
def sample_tool(query: str) -> str:
    """Return a sample telemetry observation."""
    return f"observed: {query}"


class FakeStructuredModel:
    def __init__(self, result: object) -> None:
        self.result = result
        self.input: Any = None

    def with_structured_output(self, _schema: type) -> FakeStructuredModel:
        return self

    def invoke(self, messages: list[object]) -> object:
        self.input = messages
        return self.result


class FakeToolCallingModel:
    def __init__(self, response: AIMessage) -> None:
        self.response = response
        self.bound_tools: list[object] = []
        self.input: Any = None

    def bind_tools(self, tools: list[object]) -> FakeToolCallingModel:
        self.bound_tools = tools
        return self

    def invoke(self, messages: list[object]) -> AIMessage:
        self.input = messages
        return self.response


class DecisionMakingTests(unittest.TestCase):
    def test_routes_valid_case_to_planning(self) -> None:
        self.assertEqual(
            decision_making({"case_id": "re3ob_case", "inject_time": 1000}),
            "planning",
        )

    def test_routes_incomplete_or_invalid_case_to_end(self) -> None:
        self.assertEqual(decision_making({"inject_time": 1000}), "end")
        self.assertEqual(
            decision_making({"case_id": "re3ob_case", "inject_time": float("nan")}),
            "end",
        )


class PlanningNodeTests(unittest.TestCase):
    def test_creates_ordered_plan_and_includes_retry_feedback(self) -> None:
        model = FakeStructuredModel(
            InvestigationPlan(steps=["Inspect log errors", "Check failing trace edges"])
        )
        planning = build_planning_node(model)  # type: ignore[arg-type]
        state = {
            "case_id": "re3ob_case",
            "inject_time": 1000,
            "critique": JudgeVerdict(
                is_grounded=False,
                issues=["No evidence for the proposed dependency."],
                next_plan_hint="Check failing trace edges.",
            ).model_dump(mode="json"),
        }

        result = planning(state)

        self.assertEqual(
            result["plan"], ["Inspect log errors", "Check failing trace edges"]
        )
        self.assertIsInstance(result["messages"][0], HumanMessage)
        self.assertIn("re3ob_case", result["messages"][0].content)
        self.assertIn("Check failing trace edges.", str(model.input[1].content))
        self.assertEqual(result["loop_count"], 1)


class ToolAndAgentNodeTests(unittest.TestCase):
    def test_builds_tool_node_from_configured_tools(self) -> None:
        self.assertIsInstance(build_tool_node([sample_tool]), ToolNode)

    def test_rejects_empty_tool_configuration(self) -> None:
        with self.assertRaises(ValueError):
            build_tool_node([])
        with self.assertRaises(ValueError):
            build_agent_node(FakeToolCallingModel(AIMessage(content="{}")), [])

    def test_routes_tool_calls_and_final_messages(self) -> None:
        tool_call = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "sample_tool",
                    "args": {"query": "errors"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        )
        self.assertEqual(should_continue({"messages": [tool_call]}), "tools")
        self.assertEqual(
            should_continue({"messages": [AIMessage(content="{}")]}), "judge"
        )

    def test_tool_call_response_is_saved_for_tool_routing(self) -> None:
        response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "sample_tool",
                    "args": {"query": "errors"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        )
        model = FakeToolCallingModel(response)
        agent = build_agent_node(model, [sample_tool])  # type: ignore[arg-type]

        result = agent({"messages": [HumanMessage(content="Inspect logs.")]})

        self.assertEqual(result, {"messages": [response]})
        self.assertEqual(model.bound_tools, [sample_tool])

    def test_final_agent_response_is_validated_as_diagnosis(self) -> None:
        diagnosis = {
            "top_k_services": ["adservice"],
            "root_cause_indicator": "exception frequency increase",
            "causal_chain": ["frontend -> adservice"],
            "evidence_citations": ["traces:edge-1"],
        }
        response = AIMessage(content=json.dumps(diagnosis))
        model = FakeToolCallingModel(response)
        agent = build_agent_node(model, [sample_tool])  # type: ignore[arg-type]

        result = agent({"messages": [HumanMessage(content="Investigate.")]})

        self.assertEqual(
            DiagnosisOutput.model_validate(result["draft_diagnosis"]),
            DiagnosisOutput(**diagnosis),
        )
        self.assertIn("trace_flow.failed_edges[0]", model.input[0].content)

    def test_final_agent_accepts_text_content_blocks(self) -> None:
        diagnosis = {
            "top_k_services": ["adservice"],
            "root_cause_indicator": "exception frequency increase",
            "causal_chain": ["frontend -> adservice"],
            "evidence_citations": ["trace_flow.failed_edges[0]"],
        }
        response = AIMessage(
            content=[
                {
                    "type": "text",
                    "text": json.dumps(diagnosis),
                }
            ]
        )
        agent = build_agent_node(
            FakeToolCallingModel(response),
            [sample_tool],
        )

        result = agent({"messages": [HumanMessage(content="Investigate.")]})

        self.assertEqual(
            DiagnosisOutput.model_validate(result["draft_diagnosis"]),
            DiagnosisOutput(**diagnosis),
        )

    def test_final_agent_unwraps_a_complete_json_code_fence(self) -> None:
        diagnosis = {
            "top_k_services": ["adservice"],
            "root_cause_indicator": "exception frequency increase",
            "causal_chain": ["frontend -> adservice"],
            "evidence_citations": ["trace_flow.failed_edges[0]"],
        }
        response = AIMessage(
            content=f"```json\n{json.dumps(diagnosis)}\n```"
        )
        agent = build_agent_node(
            FakeToolCallingModel(response),
            [sample_tool],
        )

        result = agent({"messages": [HumanMessage(content="Investigate.")]})

        self.assertEqual(
            DiagnosisOutput.model_validate(result["draft_diagnosis"]),
            DiagnosisOutput(**diagnosis),
        )

    def test_final_agent_extracts_json_object_after_text_prefix(self) -> None:
        diagnosis = {
            "top_k_services": ["adservice"],
            "root_cause_indicator": "exception frequency increase",
            "causal_chain": ["frontend -> adservice"],
            "evidence_citations": ["trace_flow.failed_edges[0]"],
        }
        response = AIMessage(content=f"zIndex: {json.dumps(diagnosis)}")
        agent = build_agent_node(
            FakeToolCallingModel(response),
            [sample_tool],
        )

        result = agent({"messages": [HumanMessage(content="Investigate.")]})

        self.assertEqual(
            DiagnosisOutput.model_validate(result["draft_diagnosis"]),
            DiagnosisOutput(**diagnosis),
        )

    def test_rejects_non_json_final_agent_response(self) -> None:
        agent = build_agent_node(
            FakeToolCallingModel(AIMessage(content="Diagnosis: adservice")),
            [sample_tool],  # type: ignore[arg-type]
        )

        with self.assertRaises(ValueError):
            agent({"messages": [HumanMessage(content="Investigate.")]})


class JudgeNodeTests(unittest.TestCase):
    def test_checks_tool_evidence_without_counting_a_retry(self) -> None:
        verdict = JudgeVerdict(
            is_grounded=False,
            issues=["The cited service is absent from tool results."],
            next_plan_hint="Inspect the relevant trace edge.",
        )
        model = FakeStructuredModel(verdict)
        judge = build_judge_node(model)  # type: ignore[arg-type]
        state = {
            "case_id": "re3ob_case",
            "draft_diagnosis": DiagnosisOutput(
                top_k_services=["adservice"],
                root_cause_indicator="error",
                causal_chain=["frontend -> adservice"],
                evidence_citations=["trace:edge-1"],
            ).model_dump(mode="json"),
            "loop_count": 1,
            "messages": [
                ToolMessage(
                    content='{"tool":"trace_flow","failed_edges":[]}',
                    tool_call_id="call-1",
                    name="trace_flow",
                )
            ],
        }

        result = judge(state)

        self.assertEqual(result["critique"], verdict.model_dump(mode="json"))
        self.assertNotIn("loop_count", result)
        self.assertIn("failed_edges", str(model.input[1].content))


if __name__ == "__main__":
    unittest.main()
