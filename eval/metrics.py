"""RCAEval ranking, evidence-grounding, and efficiency metrics."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import pandas as pd


_EVIDENCE_PATH = re.compile(
    r"^(?P<tool>log_nlp|trace_flow|metric_shift)\."
    r"(?P<section>templates|roles|services|failed_edges|top)"
    r"\[(?P<index>\d+)\]$"
)
_TOOL_SECTIONS = {
    "log_nlp": {
        "templates": {"service", "template", "pre", "post", "delta_per_min"},
        "roles": {"service", "error", "stack", "target"},
    },
    "trace_flow": {
        "services": {"service", "error_delta", "p95_delta", "post_errors"},
        "failed_edges": {"from", "to", "count", "codes", "operations"},
    },
    "metric_shift": {
        "top": {"service", "metric", "z", "delta", "n"},
    },
}


@dataclass(frozen=True, slots=True)
class CitationGrounding:
    """Counts of evidence citations that resolve to structured tool findings."""

    verified: int
    total: int

    @property
    def rate(self) -> float | None:
        """Return the verified fraction, or None when no citations were supplied."""
        return self.verified / self.total if self.total else None


@dataclass(frozen=True, slots=True)
class CaseMetrics:
    """Ranking, grounding, and efficiency results for one evaluated case."""

    case_id: str
    ac_at_1: float
    ac_at_3: float
    avg_at_5: float
    evidence_grounding_rate: float | None
    verified_citations: int
    total_citations: int
    latency_seconds: float
    tool_calls: int
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Macro-averaged case metrics and aggregate citation/token counts."""

    cases_evaluated: int
    ac_at_1: float
    ac_at_3: float
    avg_at_5: float
    evidence_grounding_rate: float | None
    verified_citations: int
    total_citations: int
    mean_latency_seconds: float
    mean_tool_calls_per_case: float
    total_input_tokens: int | None
    input_token_cases: int
    total_output_tokens: int | None
    output_token_cases: int


def load_rcaeval_ground_truth(
    index: pd.DataFrame,
    *,
    dataset: str = "RE3-OB",
    case_ids: Sequence[str] | None = None,
) -> dict[str, str]:
    """Return case-to-root-service labels from an RCAEval cases index.

    By default, labels are restricted to RE3-OB. Requested cases must all exist
    in the selected dataset and each selected case must have exactly one label.
    """
    if not isinstance(index, pd.DataFrame):
        raise TypeError("index must be a pandas DataFrame")
    required = {"case", "dataset", "root_cause_service"}
    missing = required.difference(index.columns)
    if missing:
        raise ValueError(f"cases index is missing columns: {sorted(missing)}")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset must be a non-empty string")

    selected = index.loc[index["dataset"].eq(dataset), ["case", "root_cause_service"]]
    if case_ids is not None:
        if isinstance(case_ids, str) or not isinstance(case_ids, Sequence):
            raise TypeError("case_ids must be a sequence of case identifiers")
        requested = list(case_ids)
        if any(
            not isinstance(case_id, str) or not case_id.strip()
            for case_id in requested
        ):
            raise ValueError("case_ids must contain non-empty strings")
        if len(set(requested)) != len(requested):
            raise ValueError("case_ids must not contain duplicates")
        available = set(selected["case"].dropna())
        missing_cases = sorted(set(requested).difference(available))
        if missing_cases:
            raise ValueError(
                f"cases are missing from dataset {dataset!r}: {missing_cases}"
            )
        selected = selected.loc[selected["case"].isin(requested)]

    if selected.empty:
        raise ValueError(f"no cases found for dataset {dataset!r}")
    if selected["case"].isna().any():
        raise ValueError("case identifiers must not be null")
    duplicates = selected["case"].duplicated(keep=False)
    if duplicates.any():
        duplicate_cases = sorted(selected.loc[duplicates, "case"].unique().tolist())
        raise ValueError(f"cases index contains duplicate case rows: {duplicate_cases}")
    if selected["root_cause_service"].isna().any():
        raise ValueError("root_cause_service labels must not be null")
    if not selected["root_cause_service"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError("root_cause_service labels must be non-empty strings")
    return dict(
        zip(
            selected["case"].astype(str),
            selected["root_cause_service"].astype(str),
            strict=True,
        )
    )


def _decode_tool_payload(value: object, tool_name: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"tool output for {tool_name!r} must be a JSON object")
    return value


def _citation_resolves(
    citation: str,
    tool_outputs: Mapping[str, object],
) -> bool:
    match = _EVIDENCE_PATH.fullmatch(citation)
    if match is None:
        return False
    tool_name = match.group("tool")
    section = match.group("section")
    required_fields = _TOOL_SECTIONS[tool_name].get(section)
    if required_fields is None or tool_name not in tool_outputs:
        return False

    payload = _decode_tool_payload(tool_outputs[tool_name], tool_name)
    if payload is None:
        return False
    findings = payload.get(section)
    if not isinstance(findings, Sequence) or isinstance(findings, (str, bytes)):
        return False
    index = int(match.group("index"))
    if index >= len(findings):
        return False
    finding = findings[index]
    return isinstance(finding, Mapping) and required_fields.issubset(finding.keys())


def verify_evidence_citations(
    citations: Sequence[str],
    tool_outputs: Mapping[str, object],
) -> CitationGrounding:
    """Verify canonical finding paths against the corresponding tool summaries.

    Supported citation paths are ``log_nlp.templates[i]``,
    ``log_nlp.roles[i]``, ``trace_flow.services[i]``,
    ``trace_flow.failed_edges[i]``, and ``metric_shift.top[i]``.
    Tool outputs are keyed by tool name and may be mappings or JSON objects
    serialized as strings.
    """
    if isinstance(citations, str) or not isinstance(citations, Sequence):
        raise TypeError("citations must be a sequence of strings")
    if not isinstance(tool_outputs, Mapping):
        raise TypeError("tool_outputs must be a mapping keyed by tool name")
    if any(not isinstance(citation, str) for citation in citations):
        raise TypeError("each evidence citation must be a string")

    verified = sum(
        _citation_resolves(citation, tool_outputs) for citation in citations
    )
    return CitationGrounding(verified=verified, total=len(citations))


def _validate_nonempty_string(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _validate_ranked_services(services: Sequence[str]) -> list[str]:
    if isinstance(services, str) or not isinstance(services, Sequence):
        raise TypeError("predicted_services must be a sequence of service names")
    normalized = []
    seen = set()
    for service in services:
        name = _validate_nonempty_string("predicted service", service)
        if name not in seen:
            normalized.append(name)
            seen.add(name)
    return normalized


def _validate_latency(latency_seconds: Real) -> float:
    if not isinstance(latency_seconds, Real) or isinstance(latency_seconds, bool):
        raise TypeError("latency_seconds must be numeric")
    value = float(latency_seconds)
    if not math.isfinite(value) or value < 0:
        raise ValueError("latency_seconds must be finite and non-negative")
    return value


def _validate_nonnegative_integer(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError(f"{name} must be a non-negative integer or None")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def evaluate_case(
    case_id: str,
    ground_truth_service: str,
    predicted_services: Sequence[str],
    *,
    evidence_citations: Sequence[str] = (),
    tool_outputs: Mapping[str, object] | None = None,
    latency_seconds: Real,
    tool_calls: int,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> CaseMetrics:
    """Compute top-k accuracy, citation grounding, and efficiency for one case.

    ``Avg@5`` is the mean of five binary hit@k values for k=1..5. Unranked
    cases receive zero accuracy. Citation paths use ``verify_evidence_citations``.
    """
    case = _validate_nonempty_string("case_id", case_id)
    truth = _validate_nonempty_string("ground_truth_service", ground_truth_service)
    ranked = _validate_ranked_services(predicted_services)
    latency = _validate_latency(latency_seconds)
    calls = _validate_nonnegative_integer("tool_calls", tool_calls)
    input_count = _validate_nonnegative_integer("input_tokens", input_tokens)
    output_count = _validate_nonnegative_integer("output_tokens", output_tokens)
    if calls is None:
        raise TypeError("tool_calls is required")
    outputs = {} if tool_outputs is None else tool_outputs
    grounding = verify_evidence_citations(evidence_citations, outputs)
    hits = [float(truth in ranked[:k]) for k in range(1, 6)]

    return CaseMetrics(
        case_id=case,
        ac_at_1=hits[0],
        ac_at_3=float(truth in ranked[:3]),
        avg_at_5=sum(hits) / 5,
        evidence_grounding_rate=grounding.rate,
        verified_citations=grounding.verified,
        total_citations=grounding.total,
        latency_seconds=latency,
        tool_calls=calls,
        input_tokens=input_count,
        output_tokens=output_count,
    )


def aggregate_case_metrics(
    cases: Sequence[CaseMetrics],
) -> EvaluationSummary:
    """Macro-average per-case accuracy and efficiency over a non-empty run."""
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)):
        raise TypeError("cases must be a sequence of CaseMetrics")
    if not cases:
        raise ValueError("at least one case metric is required")
    if any(not isinstance(case, CaseMetrics) for case in cases):
        raise TypeError("cases must contain only CaseMetrics")
    case_ids = [case.case_id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("case metrics must have unique case_id values")

    verified = sum(case.verified_citations for case in cases)
    cited = sum(case.total_citations for case in cases)
    input_token_cases = sum(case.input_tokens is not None for case in cases)
    output_token_cases = sum(case.output_tokens is not None for case in cases)
    return EvaluationSummary(
        cases_evaluated=len(cases),
        ac_at_1=math.fsum(case.ac_at_1 for case in cases) / len(cases),
        ac_at_3=math.fsum(case.ac_at_3 for case in cases) / len(cases),
        avg_at_5=math.fsum(case.avg_at_5 for case in cases) / len(cases),
        evidence_grounding_rate=verified / cited if cited else None,
        verified_citations=verified,
        total_citations=cited,
        mean_latency_seconds=math.fsum(
            case.latency_seconds for case in cases
        )
        / len(cases),
        mean_tool_calls_per_case=math.fsum(case.tool_calls for case in cases)
        / len(cases),
        total_input_tokens=(
            sum(case.input_tokens for case in cases if case.input_tokens is not None)
            if input_token_cases == len(cases)
            else None
        ),
        input_token_cases=input_token_cases,
        total_output_tokens=(
            sum(case.output_tokens for case in cases if case.output_tokens is not None)
            if output_token_cases == len(cases)
            else None
        ),
        output_token_cases=output_token_cases,
    )
