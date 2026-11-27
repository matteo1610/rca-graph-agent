import unittest

import pandas as pd

from tools.log_nlp import (
    cluster_log_templates,
    extract_log_roles,
    mask_variables,
    score_template_frequency,
    tokenize_log,
)


class LogNlpTests(unittest.TestCase):
    def test_masks_variable_values_before_template_clustering(self) -> None:
        message = (
            "request from 10.2.3.4 id=42 uuid=123e4567-e89b-12d3-a456-426614174000 "
            "for ../srv/app/handler.py:42 user=alice@example.org on [::]:7070"
        )

        normalized = mask_variables(message)

        self.assertIn("<IP>", normalized)
        self.assertIn("<UUID>", normalized)
        self.assertIn("<PATH>", normalized)
        self.assertIn("<EMAIL>", normalized)
        self.assertIn("id=<NUM>", normalized)

    def test_tokenized_variable_values_have_identical_signatures(self) -> None:
        first = "request from 10.0.0.1 id=11111111-2222-3333-4444-555555555555"
        second = "request from 10.0.0.2 id=aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

        self.assertEqual(tokenize_log(first), tokenize_log(second))

    def test_clusters_normalized_messages_by_frequency(self) -> None:
        clusters = cluster_log_templates(
            ["request failed with code 500", "request failed with code 503", "healthy"]
        )

        self.assertEqual(clusters[0].count, 2)
        self.assertEqual(clusters[0].template, "request failed with code <NUM>")

    def test_extracts_frame_roles_from_traceback(self) -> None:
        message = (
            'Traceback (most recent call last):\n'
            '  File "/srv/email/server.py", line 127, in send\n'
            'AttributeError: server has no attribute Check\n'
            'POST /api/orders/42 failed'
        )

        roles = extract_log_roles(message, service=" emailservice ")

        self.assertEqual(roles.service, "emailservice")
        self.assertIn("AttributeError", roles.trigger_error)
        self.assertEqual(roles.stack_location, "/srv/email/server.py:127 in send")
        self.assertEqual(roles.target, "POST /api/orders/42")

    def test_scores_post_injection_rate_increase_per_service(self) -> None:
        logs = pd.DataFrame(
            {
                "timestamp": [0, 30, 60, 75, 90, 100],
                "container_name": ["cartservice"] * 6,
                "message": [
                    "request error 500",
                    "request error 501",
                    "request error 502",
                    "request error 503",
                    "request error 504",
                    "healthy",
                ],
            }
        )

        scores = score_template_frequency(
            logs,
            inject_time=60,
            window_start=0,
            window_end=119,
        )
        error_score = next(score for score in scores if score.template.startswith("request error"))

        self.assertEqual(error_score.service, "cartservice")
        self.assertEqual((error_score.pre_count, error_score.post_count), (2, 3))
        self.assertEqual(error_score.pre_rate_per_minute, 2.0)
        self.assertEqual(error_score.post_rate_per_minute, 3.0)
        self.assertEqual(error_score.delta_per_minute, 1.0)


if __name__ == "__main__":
    unittest.main()
