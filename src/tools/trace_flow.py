"""Windowed trace analysis for service-level RCA evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from numbers import Real

import pandas as pd


_REQUIRED_TRACE_COLUMNS = {
    "startTimeMillis",
    "traceID",
    "spanID",
    "parentSpanID",
    "serviceName",
    "operationName",
    "duration",
    "statusCode",
}
_OPERATION_SERVICE = re.compile(
    r"(?:^|[./])hipstershop\.(?P<service>[A-Z][A-Za-z0-9]*Service)/"
)
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


@dataclass(frozen=True, slots=True)
class ServiceTraceDelta:
    """Pre/post trace counts, error rates, and p95 durations for one service."""

    service: str
    pre_span_count: int
    post_span_count: int
    pre_error_count: int
    post_error_count: int
    pre_status_count: int
    post_status_count: int
    pre_error_rate: float | None
    post_error_rate: float | None
    error_rate_delta: float | None
    pre_p95_duration: float | None
    post_p95_duration: float | None
    p95_duration_delta: float | None


@dataclass(frozen=True, slots=True)
class FailingEdge:
    """Aggregated failed calls from a parent service to a child service."""

    parent_service: str
    child_service: str
    failed_span_count: int
    status_codes: tuple[int, ...]
    operations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TraceFlowAnalysis:
    """Filtered spans and derived service and call-edge evidence."""

    window_start_ms: float
    window_end_ms: float
    spans: pd.DataFrame
    service_deltas: list[ServiceTraceDelta]
    failing_edges: list[FailingEdge]


@dataclass(slots=True)
class _EdgeAccumulator:
    count: int = 0
    status_codes: set[int] = field(default_factory=set)
    operations: set[str] = field(default_factory=set)


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


def _numeric_column(frame: pd.DataFrame, name: str, *, allow_null: bool) -> pd.Series:
    values = pd.to_numeric(frame[name], errors="coerce")
    invalid = frame[name].notna() & values.isna()
    if invalid.any():
        raise ValueError(f"{name} must contain numeric values")
    if not allow_null and values.isna().any():
        raise ValueError(f"{name} must not contain null values")
    return values


def filter_spans_around_injection(
    traces: pd.DataFrame,
    inject_time: Real,
    delta_seconds: Real,
    *,
    start_time_column: str = "startTimeMillis",
) -> pd.DataFrame:
    """Select spans whose start times fall in the inclusive injection window.

    RCAEval's ``startTimeMillis`` is Unix epoch milliseconds, while
    ``inject_time.txt`` contains Unix seconds. ``delta_seconds`` is required so
    callers choose the incident window explicitly.
    """
    if not isinstance(traces, pd.DataFrame):
        raise TypeError("traces must be a pandas DataFrame")
    _require_columns(traces, {start_time_column}, "traces")
    if not isinstance(inject_time, Real) or isinstance(inject_time, bool):
        raise TypeError("inject_time must be a numeric Unix timestamp in seconds")
    if not isinstance(delta_seconds, Real) or isinstance(delta_seconds, bool):
        raise TypeError("delta_seconds must be a number")
    if delta_seconds < 0:
        raise ValueError("delta_seconds must be non-negative")

    start_times = _numeric_column(traces, start_time_column, allow_null=False)
    inject_time_ms = float(inject_time) * 1000
    delta_ms = float(delta_seconds) * 1000
    window_start_ms = inject_time_ms - delta_ms
    window_end_ms = inject_time_ms + delta_ms
    in_window = start_times.between(window_start_ms, window_end_ms, inclusive="both")
    return traces.loc[in_window].copy()


def _error_rate(status_codes: pd.Series) -> tuple[int, int, float | None]:
    known_codes = status_codes.dropna()
    status_count = len(known_codes)
    error_count = int(known_codes.ne(0).sum())
    rate = error_count / status_count if status_count else None
    return error_count, status_count, rate


def _p95_duration(durations: pd.Series) -> float | None:
    observed = durations.dropna()
    return float(observed.quantile(0.95)) if not observed.empty else None


def _delta(after: float | None, before: float | None) -> float | None:
    return after - before if after is not None and before is not None else None


def _service_deltas(
    spans: pd.DataFrame,
    inject_time_ms: float,
    start_time_column: str,
) -> list[ServiceTraceDelta]:
    start_times = _numeric_column(spans, start_time_column, allow_null=False)
    durations = _numeric_column(spans, "duration", allow_null=True)
    status_codes = _numeric_column(spans, "statusCode", allow_null=True)
    if durations.lt(0).any():
        raise ValueError("duration values must be non-negative")
    known_status_codes = status_codes.dropna()
    if known_status_codes.mod(1).ne(0).any():
        raise ValueError("statusCode values must be integers")
    if spans["serviceName"].isna().any():
        raise ValueError("serviceName must not contain null values")

    before_injection = start_times < inject_time_ms
    services = sorted(spans["serviceName"].astype(str).unique())
    deltas = []
    for service in services:
        service_rows = spans["serviceName"].astype(str).eq(service)
        pre = service_rows & before_injection
        post = service_rows & ~before_injection

        pre_errors, pre_status_count, pre_error_rate = _error_rate(status_codes[pre])
        post_errors, post_status_count, post_error_rate = _error_rate(status_codes[post])
        pre_p95 = _p95_duration(durations[pre])
        post_p95 = _p95_duration(durations[post])

        deltas.append(
            ServiceTraceDelta(
                service=service,
                pre_span_count=int(pre.sum()),
                post_span_count=int(post.sum()),
                pre_error_count=pre_errors,
                post_error_count=post_errors,
                pre_status_count=pre_status_count,
                post_status_count=post_status_count,
                pre_error_rate=pre_error_rate,
                post_error_rate=post_error_rate,
                error_rate_delta=_delta(post_error_rate, pre_error_rate),
                pre_p95_duration=pre_p95,
                post_p95_duration=post_p95,
                p95_duration_delta=_delta(post_p95, pre_p95),
            )
        )
    return sorted(
        deltas,
        key=lambda item: (
            item.error_rate_delta is None,
            -(item.error_rate_delta or 0.0),
            item.p95_duration_delta is None,
            -(item.p95_duration_delta or 0.0),
            item.service,
        ),
    )


def _operation_target(operation: object) -> str | None:
    if not isinstance(operation, str):
        return None
    match = _OPERATION_SERVICE.search(operation)
    if not match:
        return None
    return _CAMEL_BOUNDARY.sub("", match.group("service")).lower()


def extract_failing_edges(
    windowed_spans: pd.DataFrame,
    *,
    context_spans: pd.DataFrame | None = None,
) -> list[FailingEdge]:
    """Aggregate non-zero-status calls by parent and target service.

    ``context_spans`` should contain the full case when available, so a failed
    span can still be connected to its parent if that parent starts outside the
    selected window. For client spans, the RPC operation name identifies the
    destination service; otherwise the span's service name is used.
    """
    if not isinstance(windowed_spans, pd.DataFrame):
        raise TypeError("windowed_spans must be a pandas DataFrame")
    _require_columns(
        windowed_spans,
        {"traceID", "spanID", "parentSpanID", "serviceName", "operationName", "statusCode"},
        "windowed_spans",
    )
    context = windowed_spans if context_spans is None else context_spans
    if not isinstance(context, pd.DataFrame):
        raise TypeError("context_spans must be a pandas DataFrame")
    _require_columns(
        context,
        {"traceID", "spanID", "serviceName"},
        "context_spans",
    )

    status_codes = _numeric_column(windowed_spans, "statusCode", allow_null=True)
    known_codes = status_codes.dropna()
    if known_codes.mod(1).ne(0).any():
        raise ValueError("statusCode values must be integers")

    parent_services = {
        (trace_id, span_id): service
        for trace_id, span_id, service in zip(
            context["traceID"], context["spanID"], context["serviceName"]
        )
        if pd.notna(trace_id) and pd.notna(span_id) and pd.notna(service)
    }
    failures: dict[tuple[str, str], _EdgeAccumulator] = {}

    columns = ["traceID", "parentSpanID", "serviceName", "operationName"]
    for position, row in enumerate(windowed_spans[columns].itertuples(index=False, name=None)):
        status_code = status_codes.iloc[position]
        if pd.isna(status_code) or status_code == 0:
            continue
        trace_id, parent_span_id, span_service, operation = row
        if pd.isna(trace_id) or pd.isna(parent_span_id) or pd.isna(span_service):
            continue
        parent_service = parent_services.get((trace_id, parent_span_id))
        if parent_service is None or pd.isna(parent_service):
            continue

        operation_target = _operation_target(operation)
        child_service = operation_target or str(span_service)
        edge = failures.setdefault(
            (str(parent_service), child_service),
            _EdgeAccumulator(),
        )
        edge.count += 1
        edge.status_codes.add(int(status_code))
        if isinstance(operation, str) and operation:
            edge.operations.add(operation)

    result = [
        FailingEdge(
            parent_service=parent,
            child_service=child,
            failed_span_count=details.count,
            status_codes=tuple(sorted(details.status_codes)),
            operations=tuple(sorted(details.operations)),
        )
        for (parent, child), details in failures.items()
    ]
    return sorted(
        result,
        key=lambda item: (-item.failed_span_count, item.parent_service, item.child_service),
    )


def analyze_trace_flow(
    traces: pd.DataFrame,
    inject_time: Real,
    delta_seconds: Real,
    *,
    start_time_column: str = "startTimeMillis",
) -> TraceFlowAnalysis:
    """Filter a trace window and derive service deltas and failed call edges.

    A status code of zero is successful; non-zero known codes are errors, and
    null status codes are excluded from the error-rate denominator. P95 duration
    is reported in the source data's native ``duration`` units.
    """
    _require_columns(
        traces,
        _REQUIRED_TRACE_COLUMNS.difference({"startTimeMillis"}) | {start_time_column},
        "traces",
    )
    spans = filter_spans_around_injection(
        traces,
        inject_time,
        delta_seconds,
        start_time_column=start_time_column,
    )
    inject_time_ms = float(inject_time) * 1000
    delta_ms = float(delta_seconds) * 1000
    return TraceFlowAnalysis(
        window_start_ms=inject_time_ms - delta_ms,
        window_end_ms=inject_time_ms + delta_ms,
        spans=spans,
        service_deltas=_service_deltas(spans, inject_time_ms, start_time_column),
        failing_edges=extract_failing_edges(spans, context_spans=traces),
    )
