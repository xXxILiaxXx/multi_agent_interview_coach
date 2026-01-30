# src/submission_exporter.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import json

from .state import InterviewState


def thoughts_to_string(internal_thoughts: Any) -> str:
    if not internal_thoughts:
        return ""

    lines = []

    if isinstance(internal_thoughts, str):
        return internal_thoughts

    if isinstance(internal_thoughts, list):
        for t in internal_thoughts:
            if isinstance(t, dict):
                agent = (t.get("from") or t.get("from_agent") or "Agent").strip()
                content = (t.get("content") or "").strip()
                if content:
                    lines.append(f"[{agent}]: {content}")
            else:
                s = str(t).strip()
                if s:
                    lines.append(s)

    return "\n".join(lines) + ("\n" if lines else "")


def export_submission_log(
    state: InterviewState,
    out_path: str | Path,
    participant_name: str,
    final_feedback: str,
) -> Path:
    out_path = Path(out_path)

    turns_out = []
    for t in state.turns:
        turns_out.append(
            {
                "turn_id": t.turn_id,
                "agent_visible_message": t.agent_visible_message,
                "user_message": t.user_message,
                "internal_thoughts": thoughts_to_string(t.internal_thoughts),
            }
        )

    payload = {
        "participant_name": participant_name,
        "turns": turns_out,
        "final_feedback": final_feedback,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path