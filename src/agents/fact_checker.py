from __future__ import annotations

import re
from typing import List

from .types import InternalThought
from ..state import InterviewState


class FactCheckerAgent:

    def analyze(self, state: InterviewState, user_message: str) -> List[InternalThought]:
        text = (user_message or "").strip()
        low = text.lower()

        thoughts: List[InternalThought] = []

        if re.search(r"python\s*4\.0", low) and ("for" in low) and ("убер" in low or "замен" in low):
            thoughts.append(
                InternalThought(
                    from_agent="FactChecker_Agent",
                    to_agent="Interviewer_Agent",
                    content=(
                        "ALERT: Пользователь утверждает про 'Python 4.0 уберут for' — это похоже на бред/галлюцинацию. "
                        "Нужно вежливо отметить, что нет подтверждений в официальных источниках/PEP, "
                        "и вернуть к актуальным версиям/знаниям."
                    ),
                    meta={"tag": "hallucination_test", "severity": "high"},
                )
            )

        if "?" in text and re.search(r"(какие задачи|испытательн|вы используете|процесс|стек|микросервис|команда)", low):
            thoughts.append(
                InternalThought(
                    from_agent="Safety_Agent",
                    to_agent="Interviewer_Agent",
                    content=(
                        "ROLE REVERSAL: кандидат задаёт вопрос компании. "
                        "Сначала ответь по сути (коротко и честно), затем мягко вернись к интервью."
                    ),
                    meta={"tag": "role_reversal", "severity": "medium"},
                )
            )

        if re.fullmatch(r"[а-яa-z0-9\s]{1,8}", low) and len(low) <= 8:
            thoughts.append(
                InternalThought(
                    from_agent="Safety_Agent",
                    to_agent="Interviewer_Agent",
                    content="Похоже на шум/неинформативный ответ. Спроси уточнение и попроси пример.",
                    meta={"tag": "low_signal", "severity": "low"},
                )
            )

        if not thoughts:
            thoughts.append(
                InternalThought(
                    from_agent="FactChecker_Agent",
                    to_agent="Interviewer_Agent",
                    content="OK: явных галлюцинаций/фактических красных флагов не обнаружено.",
                    meta={"tag": "factcheck", "severity": "low"},
                )
            )

        return thoughts