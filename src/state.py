"""LangGraph state and structured diagnosis/judge output schemas."""

from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field


class DiagnosisOutput(BaseModel):
    """Structured diagnosis with services ordered from most to least likely."""

    model_config = ConfigDict(extra="forbid")

    top_k_services: list[str] = Field(
        description="Candidate root-cause services, ranked from most to least likely."
    )
    root_cause_indicator: str | None = Field(
        description=(
            "Fault or telemetry indicator supporting the diagnosis, or null if unknown."
        )
    )
    causal_chain: list[str] = Field(
        description=(
            "Ordered service-to-service steps describing the suspected failure path."
        )
    )
    evidence_citations: list[str] = Field(
        description=(
            "Finding paths such as log_nlp.templates[0], "
            "trace_flow.failed_edges[0], or metric_shift.top[0]."
        )
    )


class JudgeVerdict(BaseModel):
    """Grounding decision and optional guidance for another investigation pass."""

    model_config = ConfigDict(extra="forbid")

    is_grounded: bool = Field(
        strict=True,
        description="Whether the diagnosis is supported by the available observations."
    )
    issues: list[str] = Field(
        description="Specific grounding or consistency issues found in the diagnosis."
    )
    next_plan_hint: str | None = Field(
        description=(
            "Targeted next investigation step when the diagnosis needs revision, "
            "or null."
        )
    )


class AgentState(TypedDict, total=False):
    """Partial-update-friendly state shared by the LangGraph workflow nodes."""

    case_id: str
    inject_time: float
    plan: list[str]
    observations: Annotated[list[dict[str, object]], add]
    messages: Annotated[list[AnyMessage], add_messages]
    draft_diagnosis: dict[str, object]
    critique: dict[str, object]
    loop_count: int
    max_retries: int
