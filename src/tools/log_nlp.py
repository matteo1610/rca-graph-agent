"""Rule-based log normalization, template analysis, and evidence extraction."""

from __future__ import annotations

import ipaddress
import re
from collections import Counter
from dataclasses import dataclass
from numbers import Real
from typing import Iterable

import pandas as pd


_UUID = re.compile(
    r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)
_EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_IP_CANDIDATE = re.compile(
    r"(?<![\w])(?:\[[0-9a-fA-F:.]+\]|(?:\d{1,3}\.){3}\d{1,3})(?![\w])"
)
_PATH = re.compile(r"(?<![\w:/])(?:[A-Za-z]:[\\/]|/|\.\.?[\\/])(?:[^\s\"'<>(),;]+)")
_NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?(?:0[xX][0-9a-fA-F]+|\d+(?:[.,]\d+)*)(?![A-Za-z_])")
_TOKEN = re.compile(r"<[A-Z_]+>|[A-Za-z_][A-Za-z0-9_.-]*|\d+|[^\w\s]", re.UNICODE)

_EXCEPTION = re.compile(r"\b[A-Za-z_$][\w.$]*(?:Exception|Error)\b", re.IGNORECASE)
_ERROR_SIGNAL = re.compile(
    r"\b(?:error|exception|failed|failure|fatal|panic|timeout|unavailable|"
    r"refused|denied|overflow|crash(?:ed)?)\b",
    re.IGNORECASE,
)
_PYTHON_FRAME = re.compile(
    r"""^\s*File\s+["'](?P<path>[^"']+)["'],\s*line\s+(?P<line>\d+)(?:,\s*in\s+(?P<function>.+))?"""
)
_DOTNET_FRAME = re.compile(
    r"^\s*at\s+(?P<function>.+?)\s+in\s+(?P<path>.+?):line\s+(?P<line>\d+)\s*$"
)
_NODE_FRAME = re.compile(
    r"^\s*at\s+(?P<function>.*?)\s+\((?P<location>[^()\s]+:\d+(?::\d+)?)\)\s*$"
)
_ANONYMOUS_NODE_FRAME = re.compile(
    r"^\s*at\s+(?P<location>(?:[A-Za-z]:)?[^()\s]+:\d+(?::\d+)?)\s*$"
)
_URL = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_RPC_TARGET = re.compile(r"\b(?:[\w-]+\.)+[A-Z][\w$]*/[A-Za-z_][\w$]*\b")
_HTTP_TARGET = re.compile(r"\b(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+([^\s,;]+)", re.I)


@dataclass(frozen=True, slots=True)
class TemplateCluster:
    """A normalized log template and the number of messages that match it."""

    template: str
    count: int


@dataclass(frozen=True, slots=True)
class TemplateFrequency:
    """Pre/post injection counts and per-minute frequency change for a template."""

    service: str | None
    template: str
    pre_count: int
    post_count: int
    pre_rate_per_minute: float
    post_rate_per_minute: float
    delta_per_minute: float


@dataclass(frozen=True, slots=True)
class LogRoles:
    """Evidence roles extracted from a log message and its container metadata."""

    service: str | None
    trigger_error: str | None
    stack_location: str | None
    target: str | None


def _mask_ip(match: re.Match[str]) -> str:
    candidate = match.group().strip("[]")
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        return match.group()
    return "<IP>"


def mask_variables(message: str) -> str:
    """Mask common variable values while preserving useful log wording."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")

    normalized = _UUID.sub("<UUID>", message)
    normalized = _EMAIL.sub("<EMAIL>", normalized)
    normalized = _IP_CANDIDATE.sub(_mask_ip, normalized)
    normalized = _PATH.sub("<PATH>", normalized)
    normalized = _NUMBER.sub("<NUM>", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def tokenize_log(message: str) -> tuple[str, ...]:
    """Return stable, case-insensitive tokens with variable markers preserved."""
    normalized = mask_variables(message)
    return tuple(
        token if token.startswith("<") else token.lower()
        for token in _TOKEN.findall(normalized)
    )


def _template_signature(message: str) -> str:
    return " ".join(tokenize_log(message))


def cluster_log_templates(messages: Iterable[str]) -> list[TemplateCluster]:
    """Group messages by exact token signature after variable masking."""
    counts = Counter(_template_signature(message) for message in messages)
    return [
        TemplateCluster(template=template, count=count)
        for template, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def _first_trigger_error(lines: list[str]) -> str | None:
    for line in reversed(lines):
        if _EXCEPTION.search(line):
            return line.strip()[:500]
    for line in lines:
        if _ERROR_SIGNAL.search(line):
            return line.strip()[:500]
    return None


def _first_stack_location(lines: list[str]) -> str | None:
    fallback = None
    for line in lines:
        match = _PYTHON_FRAME.search(line)
        if match:
            location = f"{match.group('path')}:{match.group('line')}"
            function = match.group("function")
            return f"{location} in {function}" if function else location

        match = _DOTNET_FRAME.search(line)
        if match:
            return f"{match.group('function')} ({match.group('path')}:{match.group('line')})"

        match = _NODE_FRAME.search(line)
        if match:
            function = match.group("function").strip()
            location = match.group("location")
            return f"{function} ({location})" if function else location

        match = _ANONYMOUS_NODE_FRAME.search(line)
        if match:
            return match.group("location")

        if fallback is None and re.match(r"^\s*at\s+\S+", line):
            fallback = line.strip()
    return fallback


def _first_target(message: str) -> str | None:
    for pattern in (_URL, _RPC_TARGET):
        match = pattern.search(message)
        if match:
            return match.group().rstrip(".,;:!?)]}")

    match = _HTTP_TARGET.search(message)
    if match:
        return f"{match.group().split()[0].upper()} {match.group(1).rstrip('.,;:!?)]}')}"
    return None


def extract_log_roles(message: str, service: str | None = None) -> LogRoles:
    """Extract service, error, stack-frame, and request-target evidence heuristically."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    lines = message.splitlines()
    normalized_service = service.strip() if isinstance(service, str) else None
    return LogRoles(
        service=normalized_service or None,
        trigger_error=_first_trigger_error(lines),
        stack_location=_first_stack_location(lines),
        target=_first_target(message),
    )


def score_template_frequency(
    logs: pd.DataFrame,
    inject_time: Real,
    *,
    timestamp_column: str = "timestamp",
    message_column: str = "message",
    service_column: str = "container_name",
    window_start: Real | None = None,
    window_end: Real | None = None,
) -> list[TemplateFrequency]:
    """Score each service/template by its post-minus-pre event rate per minute.

    If bounds are omitted, the first and last log timestamps define the observed
    window. Supply both bounds to compare rates over the full case window,
    including quiet periods at either edge.
    """
    if not isinstance(logs, pd.DataFrame):
        raise TypeError("logs must be a pandas DataFrame")
    required_columns = {timestamp_column, message_column}
    missing_columns = required_columns.difference(logs.columns)
    if missing_columns:
        raise ValueError(f"logs is missing required columns: {sorted(missing_columns)}")
    if not isinstance(inject_time, Real) or isinstance(inject_time, bool):
        raise TypeError("inject_time must be a numeric timestamp")
    if (window_start is None) != (window_end is None):
        raise ValueError("window_start and window_end must be supplied together")
    if logs.empty:
        return []
    if logs[timestamp_column].isna().any() or logs[message_column].isna().any():
        raise ValueError("log timestamps and messages must not contain null values")
    if not logs[message_column].map(lambda value: isinstance(value, str)).all():
        raise TypeError("log messages must be strings")

    timestamps = pd.to_numeric(logs[timestamp_column], errors="coerce")
    if timestamps.isna().any():
        raise ValueError(f"{timestamp_column} must contain numeric timestamps")

    if window_start is None:
        start = timestamps.min()
        end = timestamps.max()
    else:
        if not isinstance(window_start, Real) or not isinstance(window_end, Real):
            raise TypeError("window bounds must be numeric timestamps")
        start, end = window_start, window_end

    if not start < inject_time <= end:
        raise ValueError("timestamps must satisfy window_start < inject_time <= window_end")
    if (timestamps < start).any() or (timestamps > end).any():
        raise ValueError("log timestamps fall outside the supplied window bounds")

    pre_duration = float(inject_time - start)
    post_duration = float(end - inject_time + 1)
    if pre_duration <= 0 or post_duration <= 0:
        raise ValueError("pre- and post-injection windows must have positive duration")

    counts: Counter[tuple[str | None, str, str]] = Counter()
    signatures: dict[str, str] = {}
    for timestamp, message, service in zip(
        timestamps, logs[message_column], logs.get(service_column, [None] * len(logs))
    ):
        if message not in signatures:
            signatures[message] = _template_signature(message)
        normalized_service = service.strip() if isinstance(service, str) else None
        period = "pre" if timestamp < inject_time else "post"
        counts[(normalized_service or None, signatures[message], period)] += 1

    frequencies: list[TemplateFrequency] = []
    templates = {(service, template) for service, template, _ in counts}
    for service, template in templates:
        pre_count = counts[(service, template, "pre")]
        post_count = counts[(service, template, "post")]
        pre_rate = pre_count / pre_duration * 60
        post_rate = post_count / post_duration * 60
        frequencies.append(
            TemplateFrequency(
                service=service,
                template=template,
                pre_count=pre_count,
                post_count=post_count,
                pre_rate_per_minute=pre_rate,
                post_rate_per_minute=post_rate,
                delta_per_minute=post_rate - pre_rate,
            )
        )

    return sorted(
        frequencies,
        key=lambda item: (
            -item.delta_per_minute,
            -item.post_count,
            item.service or "",
            item.template,
        ),
    )
