from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.prompt import Prompt

from .config import load_settings
from .logger import JSONLogger
from .state import CandidateProfile, InterviewState, TurnLog
from .llm.mistral_client import MistralClient
from .utils.cli import multiline_input

from .engine import InterviewEngine

from .agents.domain_agent import DomainAgent
from .agents.fact_checker import FactCheckerAgent
from .agents.evaluator import EvaluatorAgent
from .agents.interviewer import InterviewerAgent
from .submission_exporter import export_submission_log


console = Console()


STOP_KEYWORDS = [
    "стоп игра",
    "стоп-игра",
    "стоп",
    "останови",
    "остановим",
    "остановить",
    "закончим",
    "закончить",
    "давай закончим",
    "давай остановим",
    "хватит",
    "заверши",
    "завершим",
    "завершить",
    "закрывай",
    "фидбек",
    "фидбэк",
    "фитбек",
    "feedback",
    "обратную связь",
    "обратная связь",
    "дай отзыв",
    "подведи итог",
    "итог интервью",
    "оцен(и меня)",
]


LOW_SIGNAL_RE = re.compile(
    r"(?is)^\s*("
    r"не\s*знаю|"
    r"без\s*понятия|"
    r"хз|"
    r"idk|"
    r"ok|"
    r"угу|"
    r"да|"
    r"нет|"
    r"лол|"
    r"\.+"
    r")\s*$"
)


def _slug(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "team_demo"


def simple_boot_answer(profile: CandidateProfile) -> str:
    return (
        f"Привет, {profile.name}! Я интервьюер. "
        f"Позиция: {profile.position}, грейд: {profile.grade}. "
        f"Начнём. Расскажи кратко, что ты делал(а) на последних проектах?"
    )


def fallback_question(profile: CandidateProfile) -> str:
    pos = (profile.position or "").lower()
    if "frontend" in pos or "фронт" in pos:
        return "Ок. Приведи пример компонента: форма + валидация + запрос к API. Как устроил стейт, обработку ошибок и загрузку?"
    if "backend" in pos or "бэкенд" in pos:
        return "Ок. Опиши простой REST endpoint: валидация входа, работа с БД, ошибки, какие статусы возвращаешь?"
    if "ml" in pos or "машин" in pos or "data" in pos or "аналит" in pos:
        return "Ок. Опиши ML-пайплайн: данные → препроцессинг → модель → метрики → валидация без утечки → деплой/инференс."
    return "Ок. Дай пример задачи, где ты принимал техническое решение: варианты, критерии, итог."


def _thoughts_to_json(thoughts) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for t in thoughts or []:
        out.append(
            {
                "from": getattr(t, "from_agent", "Unknown"),
                "to": getattr(t, "to_agent", "Interviewer_Agent"),
                "content": getattr(t, "content", ""),
                "meta": getattr(t, "meta", None),
            }
        )
    return out


def _engine_call(engine: InterviewEngine, state: InterviewState, user_msg: str):
    if hasattr(engine, "run_turn"):
        return engine.run_turn(state, user_msg)

    if hasattr(engine, "step"):
        reply, internal_thoughts, ev, domain_ctx = engine.step(state, user_msg)

        class _Tmp:
            def __init__(self, visible_message: str, internal_thoughts: List[Any]):
                self.visible_message = visible_message
                self.internal_thoughts = internal_thoughts

        return _Tmp(reply, internal_thoughts)

    raise RuntimeError("Engine must have run_turn(...) or step(...).")


def _match_stop_keyword(text: str) -> Optional[str]:
    user_lower = (text or "").lower()
    for k in STOP_KEYWORDS:
        if k in user_lower:
            return k
    return None


def _is_low_signal(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if len(t) <= 3:
        return True
    if LOW_SIGNAL_RE.match(t):
        return True
    return False


def _extract_scores_and_flags(state: InterviewState) -> Tuple[List[int], List[str]]:
    scores: List[int] = []
    red_flags: List[str] = []

    for turn in state.turns:
        for th in (turn.internal_thoughts or []):
            if not isinstance(th, dict):
                continue

            meta = th.get("meta")
            if isinstance(meta, dict):
                if meta.get("tag") == "evaluation" and isinstance(meta.get("score"), int):
                    scores.append(int(meta["score"]))
                if meta.get("severity") in ("high", "critical"):
                    content = (th.get("content") or "").strip()
                    if content:
                        red_flags.append(content)

            frm = (th.get("from") or "").lower()
            content = (th.get("content") or "").strip()
            if "factchecker" in frm and "alert" in content.lower():
                red_flags.append(content)

    uniq_flags: List[str] = []
    seen = set()
    for f in red_flags:
        key = f.lower()
        if key not in seen:
            uniq_flags.append(f)
            seen.add(key)

    return scores, uniq_flags


def _avg(xs: List[int]) -> Optional[float]:
    if not xs:
        return None
    return sum(xs) / len(xs)


def _recommendation_from_score(avg_score: Optional[float], has_red_flags: bool) -> str:
    if has_red_flags:
        return "No Hire (knowledge red flags)"
    if avg_score is None:
        return "TBD"
    if avg_score >= 8.5:
        return "Hire"
    if avg_score >= 7.0:
        return "Leaning Hire"
    if avg_score >= 5.5:
        return "Leaning No Hire"
    return "No Hire"


def _confidence_from_score(avg_score: Optional[float], n_scores: int, has_red_flags: bool) -> int:
    if has_red_flags:
        return 75
    if avg_score is None or n_scores == 0:
        return 40
    base = 45 + min(35, n_scores * 5)
    if avg_score >= 8.0:
        base += 10
    elif avg_score <= 5.0:
        base += 5
    return max(30, min(90, base))


def _build_final_feedback(
    state: InterviewState,
    profile: CandidateProfile,
    domain_agent: DomainAgent,
    stop_message: str,
) -> Dict[str, Any]:
    domain_ctx = domain_agent.build_context(profile)
    scores, red_flags = _extract_scores_and_flags(state)
    avg_score = _avg(scores)
    has_red = len(red_flags) > 0

    rec = _recommendation_from_score(avg_score, has_red)
    conf = _confidence_from_score(avg_score, len(scores), has_red)

    summary_parts: List[str] = []
    summary_parts.append(f"Домен интервью: {domain_ctx.domain}.")
    if avg_score is not None:
        summary_parts.append(f"Средняя оценка по Evaluator: {avg_score:.1f}/10 (по {len(scores)} ответам).")
    else:
        summary_parts.append("Оценки Evaluator не накоплены (мало ходов или нет meta.score).")
    if has_red:
        summary_parts.append("Есть red flags/проверки знаний (см. red_flags).")

    if domain_ctx.domain.lower() in ("frontend", "фронт"):
        next_steps = [
            "Дать 1 конкретный пример: форма + валидация + запрос, показать обработку loading/error.",
            "Пояснить оптимизации: memo/useMemo/useCallback и почему это нужно.",
        ]
    elif domain_ctx.domain.lower() in ("ml",):
        next_steps = [
            "Дать 1 кейс: сплит без утечки + метрики + анализ ошибок.",
            "Пояснить деплой/инференс: latency, batching, ONNX/TFLite и мониторинг.",
        ]
    else:
        next_steps = [
            "Уточнить работу с БД: индексы/транзакции/почему так.",
            "Дать 1 пример кода: валидация/ошибки/HTTP-статусы.",
        ]

    feedback: Dict[str, Any] = {
        "decision": {
            "domain": domain_ctx.domain,
            "grade": profile.grade,
            "recommendation": rec,
            "confidence": conf,
        },
        "summary": " ".join(summary_parts),
        "red_flags": red_flags[:5],
        "scores": {
            "per_turn": scores,
            "avg": round(avg_score, 2) if avg_score is not None else None,
        },
        "next_steps": next_steps,
        "stop_message": stop_message,
    }
    return feedback


def _format_feedback_for_console(feedback: Dict[str, Any]) -> str:
    d = feedback.get("decision", {})
    domain = d.get("domain", "?")
    rec = d.get("recommendation", "TBD")
    conf = d.get("confidence", 50)
    grade = d.get("grade", "?")

    lines: List[str] = []
    lines.append("Финальный фидбек:")
    lines.append(f"Домен: {domain} | Грейд: {grade}")
    lines.append(f"Рекомендация: {rec} | Confidence: {conf}%")
    lines.append(feedback.get("summary", ""))

    red_flags = feedback.get("red_flags") or []
    if red_flags:
        lines.append("Red flags:")
        for rf in red_flags[:3]:
            lines.append(f"- {rf}")

    steps = feedback.get("next_steps") or []
    if steps:
        lines.append("Что улучшить / что спросить дальше:")
        for s in steps[:3]:
            lines.append(f"- {s}")

    trig = feedback.get("trigger_phrase")
    if trig:
        lines.append(f"Триггер остановки: {trig}")

    reason = feedback.get("auto_stop_reason")
    if reason:
        lines.append(f"Авто-остановка: {reason}")

    return "\n".join(lines)


def main():
    settings = load_settings()
    logger = JSONLogger(settings.logs_dir)

    llm = MistralClient(api_key=settings.mistral_api_key, model=settings.mistral_model)

    domain_agent = DomainAgent()

    engine = InterviewEngine(
        domain_agent=domain_agent,
        fact_checker=FactCheckerAgent(),
        evaluator=EvaluatorAgent(),
        interviewer=InterviewerAgent(llm),
    )

    console.print("[bold]Multi-Agent Interview Coach (skeleton)[/bold]")

    team_name = "Team Alpha"

    name = Prompt.ask("Имя", default="Алекс")
    position = Prompt.ask("Позиция", default="Backend Developer")
    grade = Prompt.ask("Грейд", default="Junior")
    experience = Prompt.ask("Опыт", default="Пет-проекты на Django, немного SQL")

    profile = CandidateProfile(name=name, position=position, grade=grade, experience=experience)
    state = InterviewState(team_name=team_name, profile=profile, scenario_name="manual")

    log_path = logger.make_default_path(team_name=team_name, scenario=state.scenario_name)
    console.print(f"[dim]Log file will be saved to: {log_path}[/dim]")

    agent_msg = simple_boot_answer(profile)
    console.print(f"\n[bold cyan]Interviewer:[/bold cyan] {agent_msg}")
    state.add_history_assistant(agent_msg)

    last_empty = False
    last_bot_reply: Optional[str] = None
    repeat_count = 0
    low_signal_streak = 0

    try:
        while True:
            user_msg = multiline_input("You")

            if not user_msg:
                if not last_empty:
                    console.print("[dim]Empty input. Type something, then finish with Ctrl+D.[/dim]")
                last_empty = True
                continue

            last_empty = False
            state.add_history_user(user_msg)
            turn_id = state.next_turn_id()

            matched = _match_stop_keyword(user_msg)
            if matched is not None:
                feedback = _build_final_feedback(
                    state=state,
                    profile=profile,
                    domain_agent=domain_agent,
                    stop_message=user_msg,
                )
                feedback["trigger_phrase"] = matched

                text_fb = _format_feedback_for_console(feedback)

                logger.append_turn(
                    state,
                    TurnLog(
                        turn_id=turn_id,
                        user_message=user_msg,
                        agent_visible_message=(last_bot_reply or ""),
                        internal_thoughts=[
                            {
                                "from": "ReportAgent",
                                "to": "JSONLogger",
                                "content": f"FINAL_FEEDBACK_TRIGGERED: {matched}",
                                "meta": {"tag": "final_feedback", "stop_reason": "user_request", "trigger": matched},
                            }
                        ],
                    ),
                )

                logger.set_final_feedback(state, feedback)
                logger.dump(state, log_path)

                submission_path = log_path.parent / "interview_log_1.json"
                export_submission_log(
                    state=state,
                    out_path=submission_path,
                    participant_name=profile.name,
                    final_feedback=text_fb,
                )

                console.print(f"[dim]Submission export:[/dim] {submission_path}")
                console.print(f"\n[bold cyan]Interviewer:[/bold cyan] {text_fb}")
                console.print(f"\n[bold]Saved log:[/bold] {log_path}")
                break

            if _is_low_signal(user_msg):
                low_signal_streak += 1
            else:
                low_signal_streak = 0

            if low_signal_streak >= 3:
                feedback = _build_final_feedback(
                    state=state,
                    profile=profile,
                    domain_agent=domain_agent,
                    stop_message=user_msg,
                )
                feedback["trigger_phrase"] = None
                feedback["auto_stop_reason"] = "low_signal_3x"

                text_fb = _format_feedback_for_console(feedback)

                logger.append_turn(
                    state,
                    TurnLog(
                        turn_id=turn_id,
                        user_message=user_msg,
                        agent_visible_message=(last_bot_reply or ""),
                        internal_thoughts=[
                            {
                                "from": "ReportAgent",
                                "to": "JSONLogger",
                                "content": "AUTO_STOP: low_signal_3x",
                                "meta": {"tag": "final_feedback", "stop_reason": "auto", "auto_stop_reason": "low_signal_3x"},
                            }
                        ],
                    ),
                )

                logger.set_final_feedback(state, feedback)
                logger.dump(state, log_path)

                submission_path = log_path.parent / "interview_log_1.json"
                export_submission_log(
                    state=state,
                    out_path=submission_path,
                    participant_name=profile.name,
                    final_feedback=text_fb,
                )

                console.print(f"[dim]Submission export:[/dim] {submission_path}")
                console.print(f"\n[bold cyan]Interviewer:[/bold cyan] {text_fb}")
                console.print(f"\n[bold]Saved log:[/bold] {log_path}")
                break

            with console.status("[bold cyan]Engine is thinking...[/bold cyan]"):
                eng = _engine_call(engine, state, user_msg)

            model_reply = (getattr(eng, "visible_message", "") or "").strip()
            internal = _thoughts_to_json(getattr(eng, "internal_thoughts", []))

            bad = (not model_reply) or ("ошибка при запросе к модели" in model_reply.lower()) or ("sdkerror" in model_reply.lower())
            if bad:
                console.print(f"[yellow]LLM error/fallback triggered:[/yellow] {model_reply!r}")
                model_reply = fallback_question(profile)

            if last_bot_reply and model_reply.strip() == last_bot_reply.strip():
                repeat_count += 1
            else:
                repeat_count = 0

            if repeat_count >= 1:
                model_reply = fallback_question(profile) + " (уточни 2–3 пункта)"

            last_bot_reply = model_reply
            state.add_history_assistant(model_reply)

            logger.append_turn(
                state,
                TurnLog(
                    turn_id=turn_id,
                    user_message=user_msg,
                    agent_visible_message=model_reply,
                    internal_thoughts=internal,
                ),
            )

            console.print(f"[bold cyan]Interviewer:[/bold cyan] {model_reply}")

    except KeyboardInterrupt:
        console.print("\n[dim]Interrupted (Ctrl+C). Saving log...[/dim]")
        if state.final_feedback is None:
            feedback = _build_final_feedback(
                state=state,
                profile=profile,
                domain_agent=domain_agent,
                stop_message="KeyboardInterrupt",
            )
            feedback["trigger_phrase"] = "KeyboardInterrupt"
            feedback["auto_stop_reason"] = "keyboard_interrupt"

            text_fb = _format_feedback_for_console(feedback)

            logger.append_turn(
                state,
                TurnLog(
                    turn_id=state.next_turn_id(),
                    user_message="KeyboardInterrupt",
                    agent_visible_message=(last_bot_reply or ""),
                    internal_thoughts=[
                        {
                            "from": "ReportAgent",
                            "to": "JSONLogger",
                            "content": "AUTO_STOP: KeyboardInterrupt",
                            "meta": {"tag": "final_feedback", "stop_reason": "auto", "auto_stop_reason": "keyboard_interrupt"},
                        }
                    ],
                ),
            )

            logger.set_final_feedback(state, feedback)

            submission_path = log_path.parent / "interview_log_1.json"
            export_submission_log(
                state=state,
                out_path=submission_path,
                participant_name=profile.name,
                final_feedback=text_fb,
            )
            console.print(f"[dim]Submission export:[/dim] {submission_path}")

        logger.dump(state, log_path)
        console.print(f"[bold]Saved log:[/bold] {log_path}")

    console.print("[dim]Done.[/dim]")


if __name__ == "__main__":
    main()