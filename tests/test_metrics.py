import json
import unittest

import pandas as pd

from eval.metrics import (
    aggregate_case_metrics,
    evaluate_case,
    load_rcaeval_ground_truth,
    verify_evidence_citations,
)


def _finding_payloads() -> dict[str, object]:
    return {
        "log_nlp": {
            "templates": [
                {
                    "service": "adservice",
                    "template": "request failed",
                    "pre": 0,
                    "post": 3,
                    "delta_per_min": 2.0,
                }
            ],
            "roles": [
                {
                    "service": "adservice",
                    "error": "TimeoutError",
                    "stack": "worker.py:12",
                    "target": "catalog",
                }
            ],
        },
        "trace_flow": json.dumps(
            {
                "services": [
                    {
                        "service": "adservice",
                        "error_delta": 0.5,
                        "p95_delta": 12.0,
                        "post_errors": [2, 4],
                    }
                ],
                "failed_edges": [
                    {
                        "from": "frontend",
                        "to": "adservice",
                        "count": 2,
                        "codes": [14],
                        "operations": ["GetAds"],
                    }
                ],
            }
        ),
        "metric_shift": {
            "top": [
                {
                    "service": "adservice",
                    "metric": "adservice_cpu",
                    "z": 4.2,
                    "delta": 0.5,
                    "n": [5, 5],
                }
            ]
        },
    }


class GroundTruthTests(unittest.TestCase):
    def test_loads_re3_ob_labels_and_selects_requested_cases(self) -> None:
        index = pd.DataFrame(
            [
                {
                    "case": "re3ob_adservice_f3_1",
                    "dataset": "RE3-OB",
                    "root_cause_service": "adservice",
                },
                {
                    "case": "re3ob_emailservice_f1_1",
                    "dataset": "RE3-OB",
                    "root_cause_service": "emailservice",
                },
                {
                    "case": "re2ob_adservice_cpu_1",
                    "dataset": "RE2-OB",
                    "root_cause_service": "adservice",
                },
            ]
        )

        labels = load_rcaeval_ground_truth(
            index, case_ids=["re3ob_emailservice_f1_1"]
        )

        self.assertEqual(labels, {"re3ob_emailservice_f1_1": "emailservice"})

    def test_rejects_missing_requested_cases_and_duplicate_labels(self) -> None:
        index = pd.DataFrame(
            [
                {
                    "case": "case-1",
                    "dataset": "RE3-OB",
                    "root_cause_service": "adservice",
                },
                {
                    "case": "case-1",
                    "dataset": "RE3-OB",
                    "root_cause_service": "adservice",
                },
            ]
        )

        with self.assertRaises(ValueError):
            load_rcaeval_ground_truth(index, case_ids=["missing"])
        with self.assertRaises(ValueError):
            load_rcaeval_ground_truth(index)


class EvidenceGroundingTests(unittest.TestCase):
    def test_verifies_citations_against_structured_tool_findings(self) -> None:
        result = verify_evidence_citations(
            [
                "log_nlp.templates[0]",
                "log_nlp.roles[0]",
                "trace_flow.failed_edges[0]",
                "metric_shift.top[0]",
                "trace_flow.failed_edges[4]",
                "traces:edge-1",
            ],
            _finding_payloads(),
        )

        self.assertEqual((result.verified, result.total), (4, 6))
        self.assertAlmostEqual(result.rate, 4 / 6)

    def test_reports_undefined_rate_when_no_evidence_is_cited(self) -> None:
        result = verify_evidence_citations([], _finding_payloads())

        self.assertEqual((result.verified, result.total), (0, 0))
        self.assertIsNone(result.rate)


class CaseMetricsTests(unittest.TestCase):
    def test_computes_ac_at_one_three_and_average_at_five(self) -> None:
        result = evaluate_case(
            "case-1",
            "adservice",
            ["frontend", "adservice", "cartservice"],
            latency_seconds=1.5,
            tool_calls=3,
        )

        self.assertEqual(result.ac_at_1, 0.0)
        self.assertEqual(result.ac_at_3, 1.0)
        self.assertAlmostEqual(result.avg_at_5, 0.8)
        self.assertIsNone(result.evidence_grounding_rate)

    def test_missing_prediction_is_scored_as_incorrect(self) -> None:
        result = evaluate_case(
            "case-1",
            "adservice",
            [],
            latency_seconds=0,
            tool_calls=0,
        )

        self.assertEqual((result.ac_at_1, result.ac_at_3, result.avg_at_5), (0, 0, 0))

    def test_citation_rate_and_efficiency_fields_are_recorded(self) -> None:
        result = evaluate_case(
            "case-1",
            "adservice",
            ["adservice"],
            evidence_citations=[
                "trace_flow.failed_edges[0]",
                "trace_flow.failed_edges[2]",
            ],
            tool_outputs=_finding_payloads(),
            latency_seconds=2.25,
            tool_calls=4,
            input_tokens=120,
            output_tokens=40,
        )

        self.assertEqual(result.evidence_grounding_rate, 0.5)
        self.assertEqual((result.verified_citations, result.total_citations), (1, 2))
        self.assertEqual(result.latency_seconds, 2.25)
        self.assertEqual(result.tool_calls, 4)
        self.assertEqual((result.input_tokens, result.output_tokens), (120, 40))


class AggregationTests(unittest.TestCase):
    def test_aggregates_case_scores_and_complete_run_metrics(self) -> None:
        first = evaluate_case(
            "case-1",
            "adservice",
            ["adservice"],
            evidence_citations=["trace_flow.failed_edges[0]"],
            tool_outputs=_finding_payloads(),
            latency_seconds=1.0,
            tool_calls=2,
            input_tokens=100,
            output_tokens=20,
        )
        second = evaluate_case(
            "case-2",
            "emailservice",
            ["frontend"],
            evidence_citations=["not-a-valid-citation"],
            latency_seconds=3.0,
            tool_calls=4,
            input_tokens=200,
            output_tokens=30,
        )

        summary = aggregate_case_metrics([first, second])

        self.assertEqual(summary.cases_evaluated, 2)
        self.assertEqual(summary.ac_at_1, 0.5)
        self.assertEqual(summary.ac_at_3, 0.5)
        self.assertAlmostEqual(summary.avg_at_5, 0.5)
        self.assertEqual(summary.evidence_grounding_rate, 0.5)
        self.assertEqual(summary.mean_latency_seconds, 2.0)
        self.assertEqual(summary.mean_tool_calls_per_case, 3.0)
        self.assertEqual(summary.total_input_tokens, 300)
        self.assertEqual(summary.total_output_tokens, 50)

    def test_does_not_claim_complete_token_totals_when_counts_are_missing(self) -> None:
        first = evaluate_case(
            "case-1",
            "adservice",
            ["adservice"],
            latency_seconds=1.0,
            tool_calls=1,
            input_tokens=100,
        )
        second = evaluate_case(
            "case-2",
            "emailservice",
            ["emailservice"],
            latency_seconds=1.0,
            tool_calls=1,
            input_tokens=200,
            output_tokens=20,
        )

        summary = aggregate_case_metrics([first, second])

        self.assertEqual(summary.total_input_tokens, 300)
        self.assertEqual(summary.input_token_cases, 2)
        self.assertIsNone(summary.total_output_tokens)
        self.assertEqual(summary.output_token_cases, 1)


if __name__ == "__main__":
    unittest.main()
