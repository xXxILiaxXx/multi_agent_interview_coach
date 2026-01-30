from __future__ import annotations

from typing import List, Tuple

from ..state import InterviewState
from ..agents.domain_agent import DomainAgent
from ..agents.fact_checker import FactCheckerAgent
from ..agents.evaluator import EvaluatorAgent
from ..agents.types import InternalThought, EvaluationResult, DomainContext
from ..agents.interviewer import InterviewerAgent


class InterviewEngine:
    def __init__(
        self,
        interviewer: InterviewerAgent,
        domain_agent: DomainAgent | None = None,
        fact_checker: FactCheckerAgent | None = None,
        evaluator: EvaluatorAgent | None = None,
    ):
        self.interviewer = interviewer
        self.domain_agent = domain_agent or DomainAgent()
        self.fact_checker = fact_checker or FactCheckerAgent()
        self.evaluator = evaluator or EvaluatorAgent()

    def step(self, state: InterviewState, user_message: str) -> tuple[str, List[InternalThought], EvaluationResult, DomainContext]:

        domain_ctx = self.domain_agent.build_context(state.profile)


        fact_thoughts = self.fact_checker.analyze(state, user_message)


        ev, eval_thoughts = self.evaluator.evaluate(state, user_message, domain_ctx)


        internal = []
        internal.extend(fact_thoughts)
        internal.extend(eval_thoughts)

        # 5) Генерируем видимый ответ интервьюера (через InterviewerAgent)
        reply = self.interviewer.reply(
            state=state,
            user_message=user_message,
            domain_ctx=domain_ctx,
            evaluation=ev,
            internal_thoughts=internal,
        )
        return reply, internal, ev, domain_ctx

