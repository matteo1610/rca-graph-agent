import operator
import unittest
from typing import Annotated, get_args, get_origin, get_type_hints

from langgraph.graph.message import add_messages
from pydantic import ValidationError

from state import AgentState, DiagnosisOutput, JudgeVerdict


class DiagnosisOutputTests(unittest.TestCase):
    def test_preserves_ranked_services_and_structured_evidence(self) -> None:
        diagnosis = DiagnosisOutput(
            top_k_services=["adservice", "frontend"],
            root_cause_indicator="post-injection exception frequency increase",
            causal_chain=["frontend -> adservice"],
            evidence_citations=["logs:template-1", "traces:edge-1"],
        )

        self.assertEqual(diagnosis.top_k_services, ["adservice", "frontend"])
        self.assertEqual(
            diagnosis.model_dump(),
            {
                "top_k_services": ["adservice", "frontend"],
                "root_cause_indicator": "post-injection exception frequency increase",
                "causal_chain": ["frontend -> adservice"],
                "evidence_citations": ["logs:template-1", "traces:edge-1"],
            },
        )

    def test_rejects_missing_fields_and_unexpected_fields(self) -> None:
        with self.assertRaises(ValidationError):
            DiagnosisOutput(top_k_services=["adservice"])

        with self.assertRaises(ValidationError):
            DiagnosisOutput(
                top_k_services=["adservice"],
                root_cause_indicator=None,
                causal_chain=[],
                evidence_citations=[],
                unsupported_field="not allowed",
            )


class JudgeVerdictTests(unittest.TestCase):
    def test_accepts_grounded_verdict_and_null_retry_hint(self) -> None:
        verdict = JudgeVerdict(
            is_grounded=True,
            issues=[],
            next_plan_hint=None,
        )

        self.assertTrue(verdict.is_grounded)
        self.assertEqual(verdict.issues, [])
        self.assertIsNone(verdict.next_plan_hint)

    def test_rejects_non_boolean_grounding_decision(self) -> None:
        with self.assertRaises(ValidationError):
            JudgeVerdict(
                is_grounded="yes",
                issues=[],
                next_plan_hint="Check failing trace edges.",
            )


class AgentStateTests(unittest.TestCase):
    def test_state_fields_are_optional_and_have_accumulating_reducers(self) -> None:
        expected_fields = {
            "case_id",
            "inject_time",
            "plan",
            "observations",
            "messages",
            "draft_diagnosis",
            "critique",
            "loop_count",
            "max_retries",
        }
        self.assertEqual(AgentState.__optional_keys__, expected_fields)

        annotations = get_type_hints(AgentState, include_extras=True)
        observations = annotations["observations"]
        messages = annotations["messages"]
        self.assertIs(get_origin(observations), Annotated)
        self.assertIs(get_args(observations)[1], operator.add)
        self.assertIs(get_origin(messages), Annotated)
        self.assertIs(get_args(messages)[1], add_messages)


if __name__ == "__main__":
    unittest.main()
