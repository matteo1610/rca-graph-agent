from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult
from langchain_core.runnables import RunnableLambda

from eval.baselines import CaseTelemetry, run_zero_shot_baseline
from eval.run_benchmark import TokenUsageCollector, run_benchmark
from nodes.planner import InvestigationPlan
from state import DiagnosisOutput, JudgeVerdict


def _diagnosis() -> DiagnosisOutput:
    return DiagnosisOutput(
        top_k_services=["adservice"],
        root_cause_indicator="failed request span",
        causal_chain=["frontend -> adservice"],
        evidence_citations=["trace_flow.failed_edges[0]"],
    )


class FakeModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "benchmark-test-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="unused"))]
        )

    def with_structured_output(self, schema, **kwargs):
        def respond(_messages):
            if schema is InvestigationPlan:
                return InvestigationPlan(steps=["Inspect trace failures"])
            if schema is JudgeVerdict:
                return JudgeVerdict(
                    is_grounded=True,
                    issues=[],
                    next_plan_hint=None,
                )
            if schema is DiagnosisOutput:
                return _diagnosis()
            raise AssertionError(f"Unexpected output schema: {schema}")

        return RunnableLambda(respond)

    def bind_tools(self, tools, **kwargs):
        trace_tool = next(item for item in tools if item.name == "trace_flow")
        calls = 0

        def respond(_messages):
            nonlocal calls
            calls += 1
            if calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": trace_tool.name,
                            "args": {},
                            "id": f"trace-call-{calls}",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content=_diagnosis().model_dump_json())

        return RunnableLambda(respond)


class FailingAgentModel(FakeModel):
    def bind_tools(self, tools, **kwargs):
        raise RuntimeError("simulated agent setup failure")


def _write_case(data_dir: Path, case_id: str) -> None:
    case_dir = data_dir / case_id
    case_dir.mkdir(parents=True)
    (case_dir / "inject_time.txt").write_text("2000000\n", encoding="utf-8")
    pd.DataFrame(
        [
            {
                "timestamp": 2_000_000,
                "container_name": "adservice",
                "message": "Error: request failed while calling catalog",
            }
        ]
    ).to_parquet(case_dir / "logs.parquet")
    pd.DataFrame(
        [
            {"time": 1_999_700, "adservice_cpu": 0.1},
            {"time": 1_999_750, "adservice_cpu": 0.2},
            {"time": 2_000_000, "adservice_cpu": 0.9},
            {"time": 2_000_050, "adservice_cpu": 1.0},
        ]
    ).to_parquet(case_dir / "metrics.parquet")
    pd.DataFrame(
        [
            {
                "startTimeMillis": 1_999_950_000,
                "traceID": "trace-1",
                "spanID": "parent",
                "parentSpanID": None,
                "serviceName": "frontend",
                "operationName": "Frontend",
                "duration": 10,
                "statusCode": 0,
            },
            {
                "startTimeMillis": 2_000_000_000,
                "traceID": "trace-1",
                "spanID": "child",
                "parentSpanID": "parent",
                "serviceName": "adservice",
                "operationName": "/hipstershop.AdService/GetAds",
                "duration": 40,
                "statusCode": 14,
            },
        ]
    ).to_parquet(case_dir / "traces.parquet")


class BenchmarkHarnessTests(unittest.TestCase):
    def test_runs_all_variants_on_identical_cases_and_records_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            data_dir = root / "data"
            index_path = root / "cases.parquet"
            report_path = root / "benchmark.json"
            _write_case(data_dir, "case-1")
            _write_case(data_dir, "case-2")
            pd.DataFrame(
                [
                    {
                        "case": "case-1",
                        "dataset": "RE3-OB",
                        "root_cause_service": "adservice",
                    },
                    {
                        "case": "case-2",
                        "dataset": "RE3-OB",
                        "root_cause_service": "emailservice",
                    },
                ]
            ).to_parquet(index_path)

            report = run_benchmark(
                FakeModel(),
                data_dir=data_dir,
                cases_index_path=index_path,
                case_ids=["case-2", "case-1"],
                checkpoint_path=root / "checkpoints" / "benchmark.sqlite",
                progress_path=report_path,
                model_label="deterministic-test-double",
            )
            saved_report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report.case_ids, ["case-2", "case-1"])
        self.assertEqual(saved_report["status"], "completed")
        self.assertEqual(len(saved_report["results"]), 6)
        self.assertEqual(report.variants, ("zero_shot", "agent_no_judge", "full_system"))
        self.assertEqual(
            [(run.variant, run.case_id) for run in report.results],
            [
                ("zero_shot", "case-2"),
                ("agent_no_judge", "case-2"),
                ("full_system", "case-2"),
                ("zero_shot", "case-1"),
                ("agent_no_judge", "case-1"),
                ("full_system", "case-1"),
            ],
        )
        self.assertEqual(report.summaries["zero_shot"].ac_at_1, 0.5)
        self.assertEqual(report.summaries["agent_no_judge"].ac_at_1, 0.5)
        self.assertEqual(report.summaries["full_system"].ac_at_1, 0.5)
        self.assertEqual(
            [run.metrics.tool_calls for run in report.results],
            [0, 1, 1, 0, 1, 1],
        )
        self.assertEqual(
            [run.metrics.evidence_grounding_rate for run in report.results],
            [0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        )
        self.assertTrue(
            all(run.metrics.input_tokens is None for run in report.results)
        )

    def test_persists_completed_variants_when_a_later_variant_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            data_dir = root / "data"
            index_path = root / "cases.parquet"
            progress_path = root / "benchmark.json"
            _write_case(data_dir, "case-1")
            pd.DataFrame(
                [
                    {
                        "case": "case-1",
                        "dataset": "RE3-OB",
                        "root_cause_service": "adservice",
                    }
                ]
            ).to_parquet(index_path)

            with self.assertRaisesRegex(RuntimeError, "simulated"):
                run_benchmark(
                    FailingAgentModel(),
                    data_dir=data_dir,
                    cases_index_path=index_path,
                    case_ids=["case-1"],
                    checkpoint_path=root / "checkpoints" / "benchmark.sqlite",
                    progress_path=progress_path,
                )
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            resumed_report = run_benchmark(
                FakeModel(),
                data_dir=data_dir,
                cases_index_path=index_path,
                case_ids=["case-1"],
                checkpoint_path=root / "checkpoints" / "benchmark.sqlite",
                progress_path=progress_path,
                resume=True,
            )
            completed = json.loads(progress_path.read_text(encoding="utf-8"))

        self.assertEqual(progress["status"], "in_progress")
        self.assertEqual(
            [
                (result["variant"], result["case_id"])
                for result in progress["completed_results"]
            ],
            [("zero_shot", "case-1")],
        )
        self.assertEqual(resumed_report.run_id, progress["run_id"])
        self.assertEqual(len(resumed_report.results), 3)
        self.assertEqual(completed["status"], "completed")

    def test_zero_shot_prompt_is_bounded_and_contains_raw_telemetry(self) -> None:
        telemetry = CaseTelemetry(
            case_id="case-1",
            inject_time=2_000_000,
            logs=pd.DataFrame(
                [{"timestamp": 2_000_000, "message": "request failed"}]
            ),
            metrics=pd.DataFrame(
                [{"time": 2_000_000, "adservice_cpu": 0.9}]
            ),
            traces=pd.DataFrame(
                [
                    {
                        "startTimeMillis": 2_000_000_000,
                        "traceID": "trace-1",
                    }
                ]
            ),
        )

        prompt = telemetry.raw_truncated_summary(max_chars=2_000)
        response = run_zero_shot_baseline(FakeModel(), telemetry, max_chars=2_000)

        self.assertLessEqual(len(prompt), 2_000)
        self.assertIn('"logs_raw"', prompt)
        self.assertIn('"traces_raw"', prompt)
        self.assertIn('"metrics_raw"', prompt)
        self.assertEqual(response.top_k_services, ["adservice"])

    def test_token_collector_sums_provider_neutral_usage_metadata(self) -> None:
        collector = TokenUsageCollector()
        collector.on_llm_end(
            LLMResult(
                generations=[
                    [
                        ChatGeneration(
                            message=AIMessage(
                                content="done",
                                usage_metadata={
                                    "input_tokens": 10,
                                    "output_tokens": 4,
                                    "total_tokens": 14,
                                },
                            )
                        )
                    ]
                ],
                llm_output=None,
            )
        )
        collector.on_llm_end(
            LLMResult(
                generations=[],
                llm_output={
                    "token_usage": {
                        "prompt_tokens": 6,
                        "completion_tokens": 2,
                    }
                },
            )
        )

        self.assertEqual(collector.totals(), (16, 6))


if __name__ == "__main__":
    unittest.main()
