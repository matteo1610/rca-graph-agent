import unittest

import pandas as pd

from tools.trace_flow import analyze_trace_flow, filter_spans_around_injection


class TraceFlowTests(unittest.TestCase):
    def test_filters_inclusive_window_using_epoch_milliseconds(self) -> None:
        traces = pd.DataFrame(
            {"startTimeMillis": [939999, 940000, 1000000, 1060000, 1060001]}
        )

        selected = filter_spans_around_injection(traces, 1000, 60)

        self.assertEqual(selected["startTimeMillis"].tolist(), [940000, 1000000, 1060000])

    def test_computes_service_deltas_and_failed_parent_child_edge(self) -> None:
        traces = pd.DataFrame(
            [
                {
                    "startTimeMillis": 998000,
                    "traceID": "trace-1",
                    "spanID": "parent",
                    "parentSpanID": None,
                    "serviceName": "checkoutservice",
                    "operationName": "checkout",
                    "duration": 100,
                    "statusCode": None,
                },
                {
                    "startTimeMillis": 999500,
                    "traceID": "trace-1",
                    "spanID": "pre-client",
                    "parentSpanID": "parent",
                    "serviceName": "checkoutservice",
                    "operationName": "hipstershop.EmailService/SendOrderConfirmation",
                    "duration": 200,
                    "statusCode": 0,
                },
                {
                    "startTimeMillis": 1000000,
                    "traceID": "trace-1",
                    "spanID": "failed-client",
                    "parentSpanID": "parent",
                    "serviceName": "checkoutservice",
                    "operationName": "hipstershop.EmailService/SendOrderConfirmation",
                    "duration": 500,
                    "statusCode": 14,
                },
            ]
        )

        analysis = analyze_trace_flow(traces, inject_time=1000, delta_seconds=1)
        checkout = next(
            delta for delta in analysis.service_deltas if delta.service == "checkoutservice"
        )

        self.assertEqual(len(analysis.spans), 2)
        self.assertEqual(checkout.pre_status_count, 1)
        self.assertEqual(checkout.post_error_count, 1)
        self.assertEqual(checkout.pre_error_rate, 0.0)
        self.assertEqual(checkout.post_error_rate, 1.0)
        self.assertEqual(checkout.error_rate_delta, 1.0)
        self.assertEqual(checkout.pre_p95_duration, 200.0)
        self.assertEqual(checkout.post_p95_duration, 500.0)
        self.assertEqual(checkout.p95_duration_delta, 300.0)
        self.assertEqual(len(analysis.failing_edges), 1)
        edge = analysis.failing_edges[0]
        self.assertEqual((edge.parent_service, edge.child_service), ("checkoutservice", "emailservice"))
        self.assertEqual(edge.status_codes, (14,))
        self.assertEqual(edge.failed_span_count, 1)

    def test_null_status_codes_are_not_counted_as_errors(self) -> None:
        traces = pd.DataFrame(
            [
                {
                    "startTimeMillis": 999000,
                    "traceID": "trace-1",
                    "spanID": "pre",
                    "parentSpanID": None,
                    "serviceName": "frontend",
                    "operationName": "frontend",
                    "duration": 100,
                    "statusCode": None,
                },
                {
                    "startTimeMillis": 1000000,
                    "traceID": "trace-1",
                    "spanID": "post",
                    "parentSpanID": None,
                    "serviceName": "frontend",
                    "operationName": "frontend",
                    "duration": 200,
                    "statusCode": None,
                },
            ]
        )

        analysis = analyze_trace_flow(traces, inject_time=1000, delta_seconds=1)
        frontend = analysis.service_deltas[0]

        self.assertIsNone(frontend.pre_error_rate)
        self.assertIsNone(frontend.post_error_rate)
        self.assertIsNone(frontend.error_rate_delta)
        self.assertEqual(analysis.failing_edges, [])


if __name__ == "__main__":
    unittest.main()
