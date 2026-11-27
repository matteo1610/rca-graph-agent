"""Compact JSON summaries for passing telemetry findings into an LLM prompt."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from tools.log_nlp import LogRoles, TemplateFrequency, mask_variables
from tools.metric_shift import MetricShift
from tools.trace_flow import TraceFlowAnalysis


_DEFAULT_LIMIT = 3
_MAX_LIMIT = 5
_MAX_TEXT_CHARS = 128


def _validate_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an integer")
    if not 1 <= limit <= _MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {_MAX_LIMIT}")


def _short_text(value: str | None, *, mask: bool = False) -> str | None:
    if value is None:
        return None
    text = mask_variables(value) if mask else value
    if len(text) > _MAX_TEXT_CHARS:
        return text[: _MAX_TEXT_CHARS - 1] + "…"
    return text


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def log_prompt_json(
    frequencies: Sequence[TemplateFrequency],
    role_examples: Sequence[LogRoles] = (),
    *,
    limit: int = _DEFAULT_LIMIT,
) -> str:
    """Serialize top log templates and selected role evidence without raw logs."""
    _validate_limit(limit)
    roles = [
        {
            "service": _short_text(role.service),
            "error": _short_text(role.trigger_error, mask=True),
            "stack": _short_text(role.stack_location),
            "target": _short_text(role.target, mask=True),
        }
        for role in role_examples
        if any((role.service, role.trigger_error, role.stack_location, role.target))
    ][:limit]
    return _json(
        {
            "tool": "log_nlp",
            "templates": [
                {
                    "service": _short_text(item.service),
                    "template": _short_text(item.template, mask=True),
                    "pre": item.pre_count,
                    "post": item.post_count,
                    "delta_per_min": round(item.delta_per_minute, 3),
                }
                for item in frequencies[:limit]
            ],
            "roles": roles,
        }
    )


def trace_prompt_json(
    analysis: TraceFlowAnalysis,
    *,
    limit: int = _DEFAULT_LIMIT,
) -> str:
    """Serialize service deltas and failing edges, omitting raw filtered spans."""
    _validate_limit(limit)
    return _json(
        {
            "tool": "trace_flow",
            "window_ms": [
                round(analysis.window_start_ms),
                round(analysis.window_end_ms),
            ],
            "services": [
                {
                    "service": _short_text(item.service),
                    "error_delta": (
                        round(item.error_rate_delta, 4)
                        if item.error_rate_delta is not None
                        else None
                    ),
                    "p95_delta": (
                        round(item.p95_duration_delta, 2)
                        if item.p95_duration_delta is not None
                        else None
                    ),
                    "post_errors": [item.post_error_count, item.post_status_count],
                }
                for item in analysis.service_deltas[:limit]
            ],
            "failed_edges": [
                {
                    "from": _short_text(item.parent_service),
                    "to": _short_text(item.child_service),
                    "count": item.failed_span_count,
                    "codes": list(item.status_codes),
                    "operations": [
                        _short_text(operation) for operation in item.operations[:1]
                    ],
                }
                for item in analysis.failing_edges[:limit]
            ],
        }
    )


def metric_prompt_json(
    shifts: Sequence[MetricShift],
    *,
    limit: int = _DEFAULT_LIMIT,
) -> str:
    """Serialize top scored metrics and count metrics without a robust z-score."""
    _validate_limit(limit)
    scored = [item for item in shifts if item.robust_z is not None]
    return _json(
        {
            "tool": "metric_shift",
            "scored": len(scored),
            "unscored": len(shifts) - len(scored),
            "top": [
                {
                    "service": _short_text(item.service),
                    "metric": _short_text(item.metric),
                    "z": round(item.robust_z, 2) if item.robust_z is not None else None,
                    "delta": round(item.median_delta, 4)
                    if item.median_delta is not None
                    else None,
                    "n": [item.baseline_count, item.fault_count],
                }
                for item in scored[:limit]
            ],
        }
    )
