"""Robust pre/post injection scoring for RCAEval metric series."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from numbers import Real

import pandas as pd


_METRIC_COLUMN = re.compile(
    r"(?P<service>.+)_(?P<metric_type>cpu|mem|socket|latency-50|latency-90)"
)
_MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True, slots=True)
class MetricShift:
    """Robust baseline-to-fault summary for a single service metric."""

    service: str
    metric: str
    metric_type: str
    baseline_count: int
    fault_count: int
    baseline_median: float | None
    baseline_mad: float | None
    fault_median: float | None
    median_delta: float | None
    robust_z: float | None


def _validate_window_value(name: str, value: Real) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a numeric value in seconds")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


def _supported_metrics(columns: pd.Index, timestamp_column: str) -> list[tuple[str, str, str]]:
    matched = []
    for column in columns:
        if column == timestamp_column:
            continue
        if not isinstance(column, str):
            continue
        match = _METRIC_COLUMN.fullmatch(column)
        if match:
            matched.append((column, match.group("service"), match.group("metric_type")))
    return matched


def compute_metric_shifts(
    metrics: pd.DataFrame,
    inject_time: Real,
    w_pre_seconds: Real,
    w_post_seconds: Real,
    *,
    timestamp_column: str = "time",
) -> list[MetricShift]:
    """Compare metric medians in ``[inject-W_pre, inject)`` and
    ``[inject, inject+W_post]`` using a baseline median/MAD robust z-score.

    The score is ``(fault_median - baseline_median) / (1.4826 * baseline_MAD)``.
    If the baseline MAD is zero or either window has no non-null observations,
    ``robust_z`` is ``None``; the available counts and median delta are retained.
    """
    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a pandas DataFrame")
    if not metrics.columns.is_unique:
        raise ValueError("metric column names must be unique")
    if timestamp_column not in metrics.columns:
        raise ValueError(f"metrics is missing timestamp column {timestamp_column!r}")

    inject = _validate_window_value("inject_time", inject_time)
    w_pre = _validate_window_value("w_pre_seconds", w_pre_seconds)
    w_post = _validate_window_value("w_post_seconds", w_post_seconds)
    if w_pre <= 0 or w_post <= 0:
        raise ValueError("baseline and fault window lengths must be positive")

    metric_columns = _supported_metrics(metrics.columns, timestamp_column)
    if not metric_columns:
        raise ValueError(
            "metrics contains no supported *_cpu, *_mem, *_socket, "
            "*_latency-50, or *_latency-90 columns"
        )

    timestamps = pd.to_numeric(metrics[timestamp_column], errors="coerce")
    if metrics[timestamp_column].isna().any() or timestamps.isna().any():
        raise ValueError(f"{timestamp_column} must contain numeric timestamps")
    if not timestamps.dropna().map(math.isfinite).all():
        raise ValueError(f"{timestamp_column} must contain finite timestamps")

    baseline_start = inject - w_pre
    fault_end = inject + w_post
    baseline_rows = (timestamps >= baseline_start) & (timestamps < inject)
    fault_rows = (timestamps >= inject) & (timestamps <= fault_end)
    if not baseline_rows.any():
        raise ValueError("no metric timestamps fall in the baseline window")
    if not fault_rows.any():
        raise ValueError("no metric timestamps fall in the fault window")

    scores = []
    for metric, service, metric_type in metric_columns:
        values = pd.to_numeric(metrics[metric], errors="coerce")
        invalid = metrics[metric].notna() & values.isna()
        if invalid.any():
            raise ValueError(f"{metric} must contain numeric values")
        if not values.dropna().map(math.isfinite).all():
            raise ValueError(f"{metric} must contain finite values")

        baseline = values.loc[baseline_rows].dropna()
        fault = values.loc[fault_rows].dropna()
        baseline_median = float(baseline.median()) if not baseline.empty else None
        baseline_mad = (
            float((baseline - baseline_median).abs().median())
            if baseline_median is not None
            else None
        )
        fault_median = float(fault.median()) if not fault.empty else None
        median_delta = (
            fault_median - baseline_median
            if fault_median is not None and baseline_median is not None
            else None
        )
        robust_z = None
        if median_delta is not None and baseline_mad is not None and baseline_mad > 0:
            robust_z = median_delta / (_MAD_TO_SIGMA * baseline_mad)

        scores.append(
            MetricShift(
                service=service,
                metric=metric,
                metric_type=metric_type,
                baseline_count=len(baseline),
                fault_count=len(fault),
                baseline_median=baseline_median,
                baseline_mad=baseline_mad,
                fault_median=fault_median,
                median_delta=median_delta,
                robust_z=robust_z,
            )
        )

    return sorted(
        scores,
        key=lambda item: (
            item.robust_z is None,
            -(abs(item.robust_z) if item.robust_z is not None else 0.0),
            -(abs(item.median_delta) if item.median_delta is not None else 0.0),
            item.service,
            item.metric_type,
            item.metric,
        ),
    )
