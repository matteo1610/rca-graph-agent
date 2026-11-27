import unittest

import pandas as pd

from tools.metric_shift import compute_metric_shifts


class MetricShiftTests(unittest.TestCase):
    def test_computes_robust_z_for_supported_metric_families(self) -> None:
        metrics = pd.DataFrame(
            {
                "time": [0, 1, 2, 3, 4, 5, 6, 7],
                "frontend_cpu": [1, 2, 3, 4, 5, 10, 11, 12],
                "frontend_mem": [10, 20, 30, 40, 50, 100, 110, 120],
                "frontend_socket": [1, 2, 3, 4, 5, 10, 11, 12],
                "frontend_latency-50": [1, 2, 3, 4, 5, 10, 11, 12],
                "frontend_latency-90": [1, 2, 3, 4, 5, 10, 11, 12],
                "frontend_diskio": [0] * 8,
            }
        )

        scores = compute_metric_shifts(
            metrics,
            inject_time=5,
            w_pre_seconds=5,
            w_post_seconds=2,
        )

        self.assertEqual(len(scores), 5)
        cpu = next(score for score in scores if score.metric == "frontend_cpu")
        self.assertEqual((cpu.baseline_count, cpu.fault_count), (5, 3))
        self.assertEqual(cpu.baseline_median, 3.0)
        self.assertEqual(cpu.baseline_mad, 1.0)
        self.assertEqual(cpu.fault_median, 11.0)
        self.assertAlmostEqual(cpu.robust_z, 8 / 1.4826)

    def test_zero_mad_keeps_median_delta_but_marks_z_undefined(self) -> None:
        metrics = pd.DataFrame(
            {
                "time": [0, 1, 2, 3],
                "frontend_socket": [3, 3, 6, 6],
            }
        )

        score = compute_metric_shifts(
            metrics,
            inject_time=2,
            w_pre_seconds=2,
            w_post_seconds=1,
        )[0]

        self.assertEqual(score.median_delta, 3.0)
        self.assertEqual(score.baseline_mad, 0.0)
        self.assertIsNone(score.robust_z)

    def test_uses_half_open_baseline_and_inclusive_fault_window(self) -> None:
        metrics = pd.DataFrame(
            {
                "time": [0, 1, 2, 3, 4, 5],
                "checkoutservice_cpu": [100, 1, 1, 5, 5, 100],
            }
        )

        score = compute_metric_shifts(
            metrics,
            inject_time=3,
            w_pre_seconds=2,
            w_post_seconds=1,
        )[0]

        self.assertEqual(score.baseline_count, 2)
        self.assertEqual(score.baseline_median, 1.0)
        self.assertEqual(score.fault_count, 2)
        self.assertEqual(score.fault_median, 5.0)

    def test_rejects_missing_window_data_and_nonpositive_windows(self) -> None:
        metrics = pd.DataFrame({"time": [5, 6], "adservice_cpu": [1, 2]})

        with self.assertRaisesRegex(ValueError, "baseline window"):
            compute_metric_shifts(metrics, inject_time=5, w_pre_seconds=1, w_post_seconds=1)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            compute_metric_shifts(metrics, inject_time=5, w_pre_seconds=0, w_post_seconds=1)

    def test_rejects_nonfinite_metric_values(self) -> None:
        metrics = pd.DataFrame(
            {"time": [0, 1, 2], "adservice_cpu": [1.0, float("inf"), 2.0]}
        )

        with self.assertRaisesRegex(ValueError, "finite values"):
            compute_metric_shifts(metrics, inject_time=2, w_pre_seconds=2, w_post_seconds=1)


if __name__ == "__main__":
    unittest.main()
