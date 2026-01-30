from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .agents.types import DomainContext, EvaluationResult, InternalThought
from .agents.domain_agent import DomainAgent
from .agents.fact_checker import FactCheckerAgent
from .agents.evaluator import EvaluatorAgent
from .agents.interviewer import InterviewerAgent
from .state import InterviewState


@dataclass
class EngineResult:
    visible_message: str
    internal_thoughts: List[InternalThought]
    domain_ctx: DomainContext
    eval_result: EvaluationResult


class InterviewEngine:
    def __init__(
        self,
        domain_agent: DomainAgent,
        fact_checker: FactCheckerAgent,
        evaluator: EvaluatorAgent,
        interviewer: InterviewerAgent,
    ):
        self.domain_agent = domain_agent
        self.fact_checker = fact_checker
        self.evaluator = evaluator
        self.interviewer = interviewer

    def run_turn(self, state: InterviewState, user_message: str) -> EngineResult:
        domain_ctx = self.domain_agent.build_context(state.profile)

        domain_thought = InternalThought(
            from_agent="DomainAgent",
            to_agent="Interviewer_Agent",
            content=f"DOMAIN_SELECTED: {domain_ctx.domain}",
            meta={"tag": "domain"},
        )

        fc_thoughts = self.fact_checker.analyze(state, user_message)
        eval_result, ev_thoughts = self.evaluator.evaluate(state, user_message, domain_ctx)

        internal = [domain_thought] + (fc_thoughts or []) + (ev_thoughts or [])

        visible = self.interviewer.respond(
            state=state,
            domain_ctx=domain_ctx,
            eval_result=eval_result,
            internal_thoughts=internal,
        )

        return EngineResult(
            visible_message=visible,
            internal_thoughts=internal,
            domain_ctx=domain_ctx,
            eval_result=eval_result,
        )