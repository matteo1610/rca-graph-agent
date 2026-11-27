"""Entry routing for RCA cases."""

from __future__ import annotations

import math
from numbers import Real
from typing import Literal

from state import AgentState


def decision_making(state: AgentState) -> Literal["planning", "end"]:
    """Route complete case inputs to planning and malformed inputs to graph end."""
    case_id = state.get("case_id")
    inject_time = state.get("inject_time")
    if not isinstance(case_id, str) or not case_id.strip():
        return "end"
    if (
        not isinstance(inject_time, Real)
        or isinstance(inject_time, bool)
        or not math.isfinite(inject_time)
    ):
        return "end"
    return "planning"
