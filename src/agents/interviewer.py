from __future__ import annotations

from typing import List

from .types import DomainContext, EvaluationResult, InternalThought
from ..state import InterviewState
from ..llm.mistral_client import MistralClient


def _safe_text(s: str) -> str:
    out = []
    for ch in (s or ""):
        o = ord(ch)
        if ch in ("\n", "\t") or o >= 32:
            out.append(ch)
    return "".join(out).strip()


class InterviewerAgent:
    def __init__(self, llm: MistralClient):
        self.llm = llm

    def respond(
        self,
        state: InterviewState,
        domain_ctx: DomainContext,
        eval_result: EvaluationResult,
        internal_thoughts: List[InternalThought],
    ) -> str:
        internal_brief = "\n".join(
            [f"- [{t.from_agent}] {t.content}" for t in (internal_thoughts or [])]
        ) or "- (нет внутренних сигналов)"
        internal_brief = _safe_text(internal_brief)[:2500]  # защита от раздувания

        system = _safe_text(
            "Ты Interviewer_Agent. Веди интервью строго по домену и грейду.\n"
            f"Домен: {domain_ctx.domain}\n"
            f"Рубрика: {domain_ctx.rubric}\n"
            f"Фокус домена: {', '.join(domain_ctx.focus_areas)}\n"
            f"Оценка последнего ответа: {eval_result.score_0_10}/10\n"
            "Внутренние сигналы:\n"
            f"{internal_brief}\n\n"
            "Правила:\n"
            "1) 1–2 вопроса за ход.\n"
            "2) Если был role reversal — сначала ответь кандидату.\n"
            "3) Если была галлюцинация — вежливо поправь и вернись к теме.\n"
            "4) Если ответ кандидата короткий/расплывчатый — попроси пример.\n"
            "5) Отвечай по-русски. Без markdown. Без длинных списков.\n"
            "Сформируй следующий ход интервьюера: короткий комментарий + 1–2 вопроса.\n"
        )


        messages = [{"role": "system", "content": system}] + state.history[-10:]

        reply = self.llm.chat(messages)
        reply = _safe_text(reply or "")

        if (not reply) or ("ошибка при запросе к модели" in reply.lower()) or ("sdkerror" in reply.lower()):
            if eval_result.next_followups:
                return _safe_text(eval_result.next_followups[0])
            return "Ок. Приведи, пожалуйста, конкретный пример из проекта и объясни, как ты это реализовал(а)."

        return reply


