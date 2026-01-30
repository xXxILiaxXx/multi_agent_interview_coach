from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class InternalThought:
    from_agent: str
    to_agent: str
    content: str
    meta: Optional[Dict[str, Any]] = None


@dataclass
class DomainContext:
    domain: str
    rubric: str
    focus_areas: List[str]


@dataclass
class EvaluationResult:
    score_0_10: int
    strengths: List[str]
    weaknesses: List[str]
    next_followups: List[str]
    notes: str
