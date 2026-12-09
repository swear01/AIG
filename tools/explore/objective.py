"""Objectives for comparing graph states (lower score is better)."""

from __future__ import annotations

import math


def score(objective: str, ands: int, depth: int, depth_limit: int | None) -> float:
    """`ands`: minimize ANDs subject to depth <= depth_limit.
    `adp`: minimize ANDs x depth (area-delay product), subject to the same limit."""
    if depth_limit is not None and depth > depth_limit:
        return math.inf
    if objective == "ands":
        return float(ands)
    if objective == "adp":
        return float(ands) * depth
    raise ValueError(f"unknown objective {objective!r}")


def describe(objective: str, depth_limit: int | None) -> str:
    lim = f"depth <= {depth_limit}" if depth_limit is not None else "no depth limit"
    if objective == "ands":
        return f"minimize AND count subject to {lim} (ties: lower depth)"
    return f"minimize ANDs x depth subject to {lim}"
