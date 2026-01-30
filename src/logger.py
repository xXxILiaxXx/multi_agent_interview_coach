from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional
import datetime

try:
    import orjson
except Exception:
    orjson = None

from .state import InterviewState, TurnLog


class JSONLogger:
    def __init__(self, logs_dir: str = "logs"):
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def make_default_path(self, team_name: str, scenario: str) -> Path:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_team = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in team_name)
        safe_scn = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in scenario)
        return self.logs_dir / f"{safe_team}__{safe_scn}__{ts}.json"

    def append_turn(self, state: InterviewState, turn: TurnLog) -> None:
        state.turns.append(turn)

    def set_final_feedback(self, state: InterviewState, feedback: Dict[str, Any]) -> None:
        state.final_feedback = feedback

    def dump(self, state: InterviewState, path: Path) -> Path:
        payload = {
            "team_name": state.team_name,
            "scenario": state.scenario_name,
            "candidate": asdict(state.profile),
            "turns": [
                {
                    "turn_id": t.turn_id,
                    "user_message": t.user_message,
                    "internal_thoughts": t.internal_thoughts,
                    "agent_visible_message": t.agent_visible_message,
                    "ts": t.ts,
                }
                for t in state.turns
            ],
            "final_feedback": state.final_feedback,
        }

        if orjson:
            data = orjson.dumps(payload, option=orjson.OPT_INDENT_2)
            path.write_bytes(data)
        else:
            import json
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return path

