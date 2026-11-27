from __future__ import annotations

import json
import unittest
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from graph import build_graph
from nodes.planner import InvestigationPlan
from state import DiagnosisOutput, JudgeVerdict
from tools.log_nlp import extract_log_roles, score_template_frequency
from tools.metric_shift import compute_metric_shifts
from tools.prompt_summaries import (
    log_prompt_json,
    metric_prompt_json,
    trace_prompt_json,
)
from tools.trace_flow import analyze_trace_flow


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw" / "rcaeval"
CASE_IDS = (
    "re3ob_adservice_f3_1",
    "re3ob_emailservice_f1_1",
    "re3ob_cartservice_f1_1",
)
HAS_CASE_DATA = all(
    all(
        (DATA_DIR / case_id / filename).is_file()
        for filename in (
            "inject_time.txt",
            "logs.parquet",
            "metrics.parquet",
            "traces.parquet",
        )
    )
    for case_id in CASE_IDS
)
REPLAN_HINT = (
    "Inspect the failing trace edges and rank only services present in telemetry."
)


@lru_cache(maxsize=3)
def _case_tool_result(case_id: str) -> str:
    if case_id not in CASE_IDS:
        raise ValueError(f"case is outside the integration-test allowlist: {case_id}")
    case_dir = DATA_DIR / case_id
    inject_time = int(
        (case_dir / "inject_time.txt").read_text(encoding="utf-8").strip()
    )
    logs = pd.read_parquet(case_dir / "logs.parquet")
    traces = pd.read_parquet(case_dir / "traces.parquet")
    metrics = pd.read_parquet(case_dir / "metrics.parquet")

    log_scores = score_template_frequency(logs, inject_time)
    error_logs = logs.loc[
        (logs["timestamp"] >= inject_time)
        & logs["message"]
        .astype(str)
        .str.contains(
            r"error|failed|exception|timeout|unavailable",
            case=False,
            regex=True,
        )
    ]
    role_examples = []
    for row in error_logs.itertuples(index=False):
        role = extract_log_roles(row.message, row.container_name)
        if any((role.trigger_error, role.stack_location, role.target)):
            role_examples.append(role)
        if len(role_examples) == 3:
            break

    trace_analysis = analyze_trace_flow(traces, inject_time, delta_seconds=60)
    metric_scores = compute_metric_shifts(
        metrics,
        inject_time,
        w_pre_seconds=300,
        w_post_seconds=300,
    )
    return json.dumps(
        {
            "case_id": case_id,
            "log_nlp": json.loads(log_prompt_json(log_scores, role_examples)),
            "trace_flow": json.loads(trace_prompt_json(trace_analysis)),
            "metric_shift": json.loads(metric_prompt_json(metric_scores)),
        },
        ensure_ascii=True,
        separators=(",", ":"),
    )


@tool
def inspect_case_telemetry(case_id: str) -> str:
    """Return compact log, trace, and metric evidence for an allowlisted case."""
    return _case_tool_result(case_id)


class CaseStructuredRunner:
    def __init__(self, model: CaseGraphModel, schema: type) -> None:
        self.model = model
        self.schema = schema

    def invoke(self, messages: list[object]) -> object:
        prompt = next(
            message.content
            for message in messages
            if isinstance(message, HumanMessage)
        )
        context = json.loads(prompt)
        if self.schema is InvestigationPlan:
            self.model.planner_contexts.append(context)
            feedback = context["judge_feedback"]
            return InvestigationPlan(
                steps=(
                    [feedback["next_plan_hint"]]
                    if feedback is not None
                    else ["Collect compact telemetry summaries."]
                )
            )

        self.model.judge_contexts.append(context)
        tool_outputs = [
            json.loads(result["content"]) for result in context["tool_results"]
        ]
        latest = tool_outputs[-1]
        trace = latest["trace_flow"]
        supported_services = {
            item["service"] for item in trace["services"] if item["service"]
        }
        edges = trace["failed_edges"]
        for edge in edges:
            supported_services.update((edge["from"], edge["to"]))

        diagnosis = context["diagnosis"]
        candidate_services = set(diagnosis["top_k_services"])
        citations_supported = (
            "trace_flow.failed_edges[0]" in diagnosis["evidence_citations"]
            and bool(edges)
            and diagnosis["causal_chain"]
            == [f"{edges[0]['from']} -> {edges[0]['to']}"]
        )
        is_grounded = (
            bool(candidate_services)
            and candidate_services.issubset(supported_services)
            and citations_supported
        )
        return JudgeVerdict(
            is_grounded=is_grounded,
            issues=(
                []
                if is_grounded
                else ["A proposed service or causal citation is unsupported."]
            ),
            next_plan_hint=None if is_grounded else REPLAN_HINT,
        )


class CaseAgent:
    def __init__(self, model: CaseGraphModel) -> None:
        self.model = model

    def invoke(self, messages: list[object]) -> AIMessage:
        plan_count = sum(
            isinstance(message, HumanMessage)
            and "Follow this investigation plan in order:" in message.content
            for message in messages
        )
        tool_results = [
            message for message in messages if isinstance(message, ToolMessage)
        ]
        if len(tool_results) < plan_count:
            plan_text = next(
                message.content
                for message in reversed(messages)
                if isinstance(message, HumanMessage)
                and "Follow this investigation plan in order:" in message.content
            )
            case_id = plan_text.split("Investigate case ", 1)[1].split(
                " at injection time", 1
            )[0]
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "inspect_case_telemetry",
                        "args": {"case_id": case_id},
                        "id": f"case-tool-{plan_count}",
                        "type": "tool_call",
                    }
                ],
            )

        payload = json.loads(tool_results[-1].content)
        edges = payload["trace_flow"]["failed_edges"]
        if not edges:
            raise AssertionError("selected integration case has no failing trace edge")
        edge = edges[0]
        diagnosis = {
            "top_k_services": (
                ["unsupported-service"] if plan_count == 1 else [edge["to"]]
            ),
            "root_cause_indicator": "injection-window trace error",
            "causal_chain": [f"{edge['from']} -> {edge['to']}"],
            "evidence_citations": ["trace_flow.failed_edges[0]"],
        }
        return AIMessage(content=json.dumps(diagnosis, separators=(",", ":")))


class CaseGraphModel:
    def __init__(self) -> None:
        self.planner_contexts: list[dict[str, Any]] = []
        self.judge_contexts: list[dict[str, Any]] = []

    def with_structured_output(self, schema: type) -> CaseStructuredRunner:
        return CaseStructuredRunner(self, schema)

    def bind_tools(self, _tools: list[object]) -> CaseAgent:
        return CaseAgent(self)


@unittest.skipUnless(
    HAS_CASE_DATA,
    "Download the selected RE3-OB cases to run graph traces",
)
class GraphCaseIntegrationTests(unittest.TestCase):
    def test_judge_replans_unsupported_service_on_three_real_cases(self) -> None:
        for case_id in CASE_IDS:
            with self.subTest(case_id=case_id):
                model = CaseGraphModel()
                config = {"configurable": {"thread_id": f"trace-{case_id}"}}
                initial_state = {
                    "case_id": case_id,
                    "inject_time": int(
                        (DATA_DIR / case_id / "inject_time.txt")
                        .read_text(encoding="utf-8")
                        .strip()
                    ),
                    "max_retries": 2,
                }

                with SqliteSaver.from_conn_string(":memory:") as checkpointer:
                    app = build_graph(
                        model,
                        [inspect_case_telemetry],
                        checkpointer=checkpointer,
                        max_retries=2,
                    )
                    updates = list(
                        app.stream(
                            initial_state,
                            config=config,
                            stream_mode="updates",
                        )
                    )
                    final_state = app.get_state(config).values

                transitions = [
                    node_name
                    for update in updates
                    for node_name in update
                ]
                judge_updates = [
                    update["judge"]["critique"]
                    for update in updates
                    if "judge" in update
                ]
                expected_transitions = [
                    "planning",
                    "agent",
                    "tools",
                    "agent",
                    "judge",
                    "planning",
                    "agent",
                    "tools",
                    "agent",
                    "judge",
                ]
                self.assertEqual(transitions, expected_transitions)
                self.assertEqual(len(judge_updates), 2)
                self.assertFalse(judge_updates[0]["is_grounded"])
                self.assertIn("unsupported", judge_updates[0]["issues"][0])
                self.assertTrue(judge_updates[1]["is_grounded"])
                self.assertEqual(final_state["loop_count"], 1)
                self.assertEqual(
                    final_state["plan"], [REPLAN_HINT]
                )
                diagnosis = DiagnosisOutput.model_validate(
                    final_state["draft_diagnosis"]
                )
                latest_trace = json.loads(
                    [
                        message.content
                        for message in final_state["messages"]
                        if isinstance(message, ToolMessage)
                    ][-1]
                )["trace_flow"]
                observed_services = {
                    service["service"] for service in latest_trace["services"]
                }
                for edge in latest_trace["failed_edges"]:
                    observed_services.update((edge["from"], edge["to"]))
                self.assertTrue(
                    set(diagnosis.top_k_services).issubset(observed_services)
                )
                self.assertEqual(
                    model.planner_contexts[1]["judge_feedback"]["next_plan_hint"],
                    REPLAN_HINT,
                )
                print(
                    f"{case_id}: rejected unsupported-service; "
                    f"replanned with {REPLAN_HINT!r}; "
                    f"grounded services={diagnosis.top_k_services}; "
                    f"transitions={' -> '.join(transitions)}"
                )


if __name__ == "__main__":
    unittest.main()
