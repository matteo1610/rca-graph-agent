"""Provider-agnostic baseline inputs and RCAEval case telemetry tools."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool

from state import DiagnosisOutput
from tools.log_nlp import LogRoles, extract_log_roles, score_template_frequency
from tools.metric_shift import compute_metric_shifts
from tools.prompt_summaries import (
    log_prompt_json,
    metric_prompt_json,
    trace_prompt_json,
)
from tools.trace_flow import analyze_trace_flow


@dataclass(slots=True)
class CaseTelemetry:
    """Raw telemetry tables and injection time for one benchmark case."""

    case_id: str
    inject_time: int
    logs: pd.DataFrame
    metrics: pd.DataFrame
    traces: pd.DataFrame

    @classmethod
    def load(cls, data_dir: str | Path, case_id: str) -> CaseTelemetry:
        case_dir = Path(data_dir) / case_id
        if not case_dir.is_dir():
            raise FileNotFoundError(f"RCAEval case directory not found: {case_dir}")
        injection_file = case_dir / "inject_time.txt"
        if not injection_file.is_file():
            raise FileNotFoundError(f"Injection-time file not found: {injection_file}")
        return cls(
            case_id=case_id,
            inject_time=int(injection_file.read_text(encoding="utf-8").strip()),
            logs=pd.read_parquet(case_dir / "logs.parquet"),
            metrics=pd.read_parquet(case_dir / "metrics.parquet"),
            traces=pd.read_parquet(case_dir / "traces.parquet"),
        )

    def _log_roles(self) -> list[LogRoles]:
        if self.logs.empty:
            return []
        error_logs = self.logs.loc[
            (self.logs["timestamp"] >= self.inject_time)
            & self.logs["message"]
            .astype(str)
            .str.contains(
                r"error|failed|exception|timeout|unavailable",
                case=False,
                regex=True,
            )
        ]
        roles = []
        for row in error_logs.itertuples(index=False):
            role = extract_log_roles(row.message, row.container_name)
            if any((role.trigger_error, role.stack_location, role.target)):
                roles.append(role)
            if len(roles) == 3:
                break
        return roles

    def log_summary(self) -> str:
        return log_prompt_json(
            score_template_frequency(self.logs, self.inject_time),
            self._log_roles(),
        )

    def trace_summary(self) -> str:
        return trace_prompt_json(
            analyze_trace_flow(self.traces, self.inject_time, delta_seconds=60)
        )

    def metric_summary(self) -> str:
        return metric_prompt_json(
            compute_metric_shifts(
                self.metrics,
                self.inject_time,
                w_pre_seconds=300,
                w_post_seconds=300,
            )
        )

    def build_tools(self) -> list[BaseTool]:
        """Create the three compact telemetry tools bound to this case's data."""

        @tool("log_nlp")
        def log_nlp_tool() -> str:
            """Analyze the case's logs and return compact normalized findings."""
            return self.log_summary()

        @tool("trace_flow")
        def trace_flow_tool() -> str:
            """Analyze the case's traces and return compact service and edge findings."""
            return self.trace_summary()

        @tool("metric_shift")
        def metric_shift_tool() -> str:
            """Analyze the case's metrics and return compact shift findings."""
            return self.metric_summary()

        return [log_nlp_tool, trace_flow_tool, metric_shift_tool]

    def raw_truncated_summary(self, *, max_chars: int = 12_000) -> str:
        """Serialize nearby raw rows without analysis, capped to ``max_chars``."""
        if isinstance(max_chars, bool) or not isinstance(max_chars, int):
            raise TypeError("max_chars must be an integer")
        if max_chars < 1:
            raise ValueError("max_chars must be positive")

        rows = {
            "logs": _nearby_records(
                self.logs, "timestamp", self.inject_time, limit=12
            ),
            "traces": _nearby_records(
                self.traces,
                "startTimeMillis",
                self.inject_time * 1000,
                limit=12,
            ),
            "metrics": _nearby_records(
                self.metrics,
                "time",
                self.inject_time,
                limit=6,
                max_columns=17,
            ),
        }
        payload: dict[str, Any] = {
            "case_id": self.case_id,
            "inject_time": self.inject_time,
            "logs_raw": rows["logs"],
            "traces_raw": rows["traces"],
            "metrics_raw": rows["metrics"],
        }
        serialized = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
        while len(serialized) > max_chars and any(rows.values()):
            largest_table = max(
                rows,
                key=lambda table: len(
                    json.dumps(rows[table], ensure_ascii=True, separators=(",", ":"))
                ),
            )
            rows[largest_table].pop()
            serialized = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
        if len(serialized) > max_chars:
            raise ValueError("max_chars is too small for the case metadata")
        return serialized


def _shorten_raw_values(value: object, max_string_chars: int = 300) -> object:
    if isinstance(value, str) and len(value) > max_string_chars:
        return value[: max_string_chars - 1] + "…"
    if isinstance(value, list):
        return [_shorten_raw_values(item, max_string_chars) for item in value]
    if isinstance(value, dict):
        return {
            key: _shorten_raw_values(item, max_string_chars)
            for key, item in value.items()
        }
    return value


def _nearby_records(
    frame: pd.DataFrame,
    timestamp_column: str,
    anchor: int,
    *,
    limit: int,
    max_columns: int | None = None,
) -> list[dict[str, object]]:
    if timestamp_column not in frame.columns:
        raise ValueError(f"telemetry table is missing {timestamp_column!r}")
    if frame.empty:
        return []
    timestamps = pd.to_numeric(frame[timestamp_column], errors="coerce")
    if timestamps.isna().any():
        raise ValueError(f"{timestamp_column} must contain numeric timestamps")
    nearest = timestamps.sub(anchor).abs().nsmallest(limit).index
    selected = frame.loc[nearest]
    if max_columns is not None:
        selected = selected.iloc[:, :max_columns]
    records = json.loads(selected.to_json(orient="records", double_precision=4))
    return [
        _shorten_raw_values(record)
        for record in records
    ]


def run_zero_shot_baseline(
    model: BaseChatModel,
    telemetry: CaseTelemetry,
    *,
    max_chars: int = 12_000,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> DiagnosisOutput:
    """Request a single structured diagnosis from a bounded raw telemetry prompt."""
    prompt = telemetry.raw_truncated_summary(max_chars=max_chars)
    structured_model = model.with_structured_output(DiagnosisOutput)
    messages = [
        SystemMessage(
            content=(
                "Diagnose the root-cause service from the raw telemetry excerpt. "
                "Do not use tools. Return only a DiagnosisOutput and cite only "
                "findings visible in the supplied excerpt."
            )
        ),
        HumanMessage(content=prompt),
    ]
    config = {"callbacks": callbacks} if callbacks else None
    response = structured_model.invoke(messages, config=config)
    return DiagnosisOutput.model_validate(response)
