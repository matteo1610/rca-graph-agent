from __future__ import annotations

import json
import unittest

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from graph import build_graph, route_after_judge
from nodes.planner import InvestigationPlan
from state import DiagnosisOutput, JudgeVerdict


@tool
def graph_sample_tool(query: str) -> str:
    """Return a sample telemetry observation."""
    return f"observed: {query}"


class FakeStructuredRunner:
    def __init__(self, model: FakeGraphModel, schema: type) -> None:
        self.model = model
        self.schema = schema

    def invoke(self, _messages: list[object]) -> object:
        if self.schema is InvestigationPlan:
            self.model.planning_calls += 1
            return InvestigationPlan(steps=["Inspect telemetry"])
        self.model.judge_calls += 1
        return self.model.verdicts.pop(0)


class FakeBoundAgent:
    def invoke(self, _messages: list[object]) -> AIMessage:
        self.model.agent_calls += 1
        if self.model.tool_calls_remaining:
            self.model.tool_calls_remaining -= 1
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "graph_sample_tool",
                        "args": {"query": "error events"},
                        "id": f"tool-call-{self.model.agent_calls}",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content=json.dumps(self.model.diagnosis.model_dump()))

    def __init__(self, model: FakeGraphModel) -> None:
        self.model = model


class FakeGraphModel:
    def __init__(
        self,
        verdicts: list[JudgeVerdict],
        *,
        tool_calls: int = 0,
    ) -> None:
        self.verdicts = verdicts
        self.tool_calls_remaining = tool_calls
        self.planning_calls = 0
        self.judge_calls = 0
        self.agent_calls = 0
        self.diagnosis = DiagnosisOutput(
            top_k_services=["adservice"],
            root_cause_indicator="error increase",
            causal_chain=["frontend -> adservice"],
            evidence_citations=["trace:edge-1"],
        )

    def with_structured_output(self, schema: type) -> FakeStructuredRunner:
        return FakeStructuredRunner(self, schema)

    def bind_tools(self, _tools: list[object]) -> FakeBoundAgent:
        return FakeBoundAgent(self)


def _verdict(is_grounded: bool) -> JudgeVerdict:
    return JudgeVerdict(
        is_grounded=is_grounded,
        issues=[] if is_grounded else ["Check the evidence again."],
        next_plan_hint=None if is_grounded else "Inspect telemetry.",
    )


class RouteAfterJudgeTests(unittest.TestCase):
    def test_retries_only_ungrounded_diagnoses_below_limit(self) -> None:
        state = {"critique": _verdict(False), "loop_count": 1, "max_retries": 2}

        self.assertEqual(
            route_after_judge(state, hard_max_retries=3),
            "planning",
        )
        self.assertEqual(
            route_after_judge(
                {"critique": _verdict(False), "loop_count": 2, "max_retries": 2},
                hard_max_retries=3,
            ),
            "end",
        )

    def test_state_retry_limit_cannot_exceed_graph_ceiling(self) -> None:
        state = {"critique": _verdict(False), "loop_count": 2, "max_retries": 100}

        self.assertEqual(route_after_judge(state, hard_max_retries=2), "end")

    def test_grounded_diagnosis_ends_even_when_retries_remain(self) -> None:
        state = {"critique": _verdict(True), "loop_count": 0, "max_retries": 2}

        self.assertEqual(route_after_judge(state, hard_max_retries=2), "end")


class GraphIntegrationTests(unittest.TestCase):
    def test_agent_tool_call_runs_tool_node_before_judging(self) -> None:
        model = FakeGraphModel([_verdict(True)], tool_calls=1)
        config = {"configurable": {"thread_id": "tool-cycle-case"}}

        with SqliteSaver.from_conn_string(":memory:") as checkpointer:
            app = build_graph(
                model, [graph_sample_tool], checkpointer=checkpointer, max_retries=2
            )
            result = app.invoke(
                {"case_id": "re3ob_test", "inject_time": 1000},
                config=config,
            )

        self.assertEqual(model.agent_calls, 2)
        self.assertTrue(
            any(isinstance(message, ToolMessage) for message in result["messages"])
        )
        self.assertTrue(JudgeVerdict.model_validate(result["critique"]).is_grounded)

    def test_sqlite_checkpointed_graph_stops_at_hard_retry_limit(self) -> None:
        model = FakeGraphModel([_verdict(False), _verdict(False), _verdict(False)])
        config = {"configurable": {"thread_id": "retry-limit-case"}}

        with SqliteSaver.from_conn_string(":memory:") as checkpointer:
            app = build_graph(
                model, [graph_sample_tool], checkpointer=checkpointer, max_retries=2
            )
            result = app.invoke(
                {
                    "case_id": "re3ob_test",
                    "inject_time": 1000,
                    "max_retries": 2,
                },
                config=config,
            )
            checkpoint = app.get_state(config)

        self.assertEqual(model.judge_calls, 3)
        self.assertEqual(model.planning_calls, 3)
        self.assertEqual(model.agent_calls, 3)
        self.assertEqual(result["loop_count"], 2)
        self.assertEqual(checkpoint.values["loop_count"], 2)
        self.assertFalse(
            JudgeVerdict.model_validate(checkpoint.values["critique"]).is_grounded
        )

    def test_grounded_result_stops_without_spending_retry(self) -> None:
        model = FakeGraphModel([_verdict(True)])
        with SqliteSaver.from_conn_string(":memory:") as checkpointer:
            app = build_graph(
                model, [graph_sample_tool], checkpointer=checkpointer, max_retries=2
            )
            result = app.invoke(
                {"case_id": "re3ob_test", "inject_time": 1000},
                config={"configurable": {"thread_id": "grounded-case"}},
            )

        self.assertEqual(model.judge_calls, 1)
        self.assertEqual(model.planning_calls, 1)
        self.assertNotIn("loop_count", result)
        self.assertTrue(JudgeVerdict.model_validate(result["critique"]).is_grounded)

    def test_no_judge_ablation_ends_after_agent_without_judge_node(self) -> None:
        model = FakeGraphModel([])
        with SqliteSaver.from_conn_string(":memory:") as checkpointer:
            app = build_graph(
                model,
                [graph_sample_tool],
                checkpointer=checkpointer,
                use_judge=False,
            )
            result = app.invoke(
                {"case_id": "re3ob_test", "inject_time": 1000},
                config={"configurable": {"thread_id": "no-judge-case"}},
            )

        self.assertIn("draft_diagnosis", result)
        self.assertNotIn("critique", result)
        self.assertEqual(model.judge_calls, 0)


if __name__ == "__main__":
    unittest.main()
