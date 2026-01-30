from __future__ import annotations

from typing import List

from .types import EvaluationResult, InternalThought, DomainContext
from ..state import InterviewState


class EvaluatorAgent:
    """
    Пока без LLM: простая оценка по сигналам (длина/конкретика).
    Позже можно заменить на LLM-оценку по рубрике домена.
    """

    def evaluate(self, state: InterviewState, user_message: str, domain_ctx: DomainContext) -> tuple[EvaluationResult, List[InternalThought]]:
        text = (user_message or "").strip()

        score = 5
        strengths: List[str] = []
        weaknesses: List[str] = []
        followups: List[str] = []

        # грубые эвристики
        if len(text) >= 350:
            score += 2
            strengths.append("Ответ развёрнутый, много деталей.")
        if any(k in text.lower() for k in ["пример", "например", "кейc", "проект", "делал", "реализовал"]):
            score += 1
            strengths.append("Приводит примеры/кейсы.")
        if len(text) < 40:
            score -= 2
            weaknesses.append("Ответ слишком короткий/без конкретики.")
            followups.append("Можешь привести конкретный пример из проекта?")

        score = max(0, min(10, score))


        if domain_ctx.domain == "Frontend":
            followups.append("Как обрабатывал ошибки/статусы и показывал loading/empty/error?")
        elif domain_ctx.domain == "ML":
            followups.append("Как валидировал без утечки? Какие метрики и почему?")
        else:
            followups.append("Как обрабатывал ошибки и какие HTTP-статусы возвращал?")

        notes = f"domain={domain_ctx.domain}, score={score}/10"

        ev = EvaluationResult(
            score_0_10=score,
            strengths=strengths[:3],
            weaknesses=weaknesses[:3],
            next_followups=followups[:3],
            notes=notes,
        )

        thoughts = [
            InternalThought(
                from_agent="Evaluator_Agent",
                to_agent="Interviewer_Agent",
                content=(
                    f"Оценка ответа: {score}/10. "
                    f"Сильные: {', '.join(ev.strengths) if ev.strengths else '—'}. "
                    f"Слабые: {', '.join(ev.weaknesses) if ev.weaknesses else '—'}. "
                    f"Предложи уточнение: {ev.next_followups[0] if ev.next_followups else '—'}"
                ),
                meta={"tag": "evaluation", "score": score},
            )
        ]
        return ev, thoughts
