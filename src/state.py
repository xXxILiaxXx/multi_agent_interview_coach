from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
import time


@dataclass
class CandidateProfile:
    name: str
    position: str
    grade: str
    experience: str


@dataclass
class TurnLog:
    turn_id: int
    user_message: str
    agent_visible_message: str
    internal_thoughts: List[Dict[str, Any]] = field(default_factory=list)
    ts: float = field(default_factory=lambda: time.time())


@dataclass
class InterviewState:
    team_name: str
    profile: CandidateProfile
    scenario_name: str = "manual"
    turn_id: int = 0

    # short memory
    history: List[Dict[str, str]] = field(default_factory=list)

    # structured memory
    asked_topics: Set[str] = field(default_factory=set)
    confirmed_skills: List[str] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)
    red_flags: List[str] = field(default_factory=list)

    # scoring placeholders
    hard_score: float = 0.0
    soft_score: float = 0.0
    confidence: int = 50

    # log
    turns: List[TurnLog] = field(default_factory=list)
    final_feedback: Optional[Dict[str, Any]] = None

    def add_history_user(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})

    def add_history_assistant(self, text: str) -> None:
        self.history.append({"role": "assistant", "content": text})

    def next_turn_id(self) -> int:
        self.turn_id += 1
        return self.turn_id

