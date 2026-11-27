import json
import unittest
from pathlib import Path

import pandas as pd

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
SAMPLE_CASES = {
    "re3ob_adservice_f3_1": ("frontend", "adservice"),
    "re3ob_emailservice_f1_1": ("checkoutservice", "emailservice"),
    "re3ob_cartservice_f1_1": ("frontend", "cartservice"),
}
HAS_SAMPLE_DATA = all(
    all(
        (DATA_DIR / case / filename).is_file()
        for filename in ("inject_time.txt", "logs.parquet", "metrics.parquet", "traces.parquet")
    )
    for case in SAMPLE_CASES
)


@unittest.skipUnless(
    HAS_SAMPLE_DATA,
    "Download the RE3-OB sample data to run integration tests",
)
class PromptSummaryIntegrationTests(unittest.TestCase):
    def test_all_tools_produce_compact_structured_json_for_three_cases(self) -> None:
        for case, expected_edge in SAMPLE_CASES.items():
            with self.subTest(case=case):
                case_dir = DATA_DIR / case
                inject_time = int(
                    (case_dir / "inject_time.txt").read_text(encoding="utf-8").strip()
                )
                logs = pd.read_parquet(case_dir / "logs.parquet")
                traces = pd.read_parquet(case_dir / "traces.parquet")
                metrics = pd.read_parquet(case_dir / "metrics.parquet")

                log_scores = score_template_frequency(logs, inject_time)
                roles = []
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
                for row in error_logs.itertuples(index=False):
                    role = extract_log_roles(row.message, row.container_name)
                    if any((role.trigger_error, role.stack_location, role.target)):
                        roles.append(role)
                    if len(roles) == 3:
                        break

                trace_analysis = analyze_trace_flow(traces, inject_time, delta_seconds=60)
                metric_scores = compute_metric_shifts(
                    metrics,
                    inject_time,
                    w_pre_seconds=300,
                    w_post_seconds=300,
                )
                snippets = [
                    log_prompt_json(log_scores, roles),
                    trace_prompt_json(trace_analysis),
                    metric_prompt_json(metric_scores),
                ]
                payloads = [json.loads(snippet) for snippet in snippets]

                self.assertEqual(
                    [payload["tool"] for payload in payloads],
                    ["log_nlp", "trace_flow", "metric_shift"],
                )
                self.assertTrue(payloads[0]["templates"])
                self.assertTrue(payloads[0]["roles"])
                self.assertLessEqual(len(payloads[0]["templates"]), 3)
                self.assertLessEqual(len(payloads[0]["roles"]), 3)
                self.assertTrue(
                    any(
                        (edge["from"], edge["to"]) == expected_edge
                        for edge in payloads[1]["failed_edges"]
                    )
                )
                self.assertTrue(payloads[2]["top"])
                self.assertLessEqual(len(payloads[1]["services"]), 3)
                self.assertLessEqual(len(payloads[1]["failed_edges"]), 3)
                self.assertLessEqual(len(payloads[2]["top"]), 3)
                self.assertNotIn("spans", payloads[1])
                self.assertLessEqual(
                    sum(len(snippet.encode("utf-8")) for snippet in snippets),
                    2048,
                    "Combined summaries should stay within the 2 KiB prompt budget",
                )


if __name__ == "__main__":
    unittest.main()
