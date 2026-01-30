from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from .types import DomainContext
from ..state import CandidateProfile


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def _has_any(text: str, keywords: Iterable[str]) -> bool:
    t = _norm(text)
    return any(k in t for k in keywords)


def _normalize_grade(grade: str) -> str:
    g = _norm(grade) or "junior"

    if any(k in g for k in ["intern", "trainee", "стаж", "интерн", "стажер", "стажёр"]):
        return "Intern"
    if any(k in g for k in ["junior", "джун", "jun", "джуниор", "младш"]):
        return "Junior"
    if any(k in g for k in ["middle", "mid", "мид", "мидл", "средн"]):
        return "Middle"
    if any(k in g for k in ["senior", "sr", "sen", "сень", "сеньор", "старш", "lead", "лид", "тимлид", "teamlead"]):
        return "Senior"

    return "Junior"


@dataclass(frozen=True)
class _DomainSpec:
    domain: str
    keywords: List[str]


class DomainAgent:
    _DOMAIN_SPECS: List[_DomainSpec] = [
        _DomainSpec(
            domain="Frontend",
            keywords=[
                "front", "frontend", "fe", "ui", "react", "vue", "angular",
                "фронт", "фронтенд", "верст", "вёрст", "верстк", "веб", "ui/ux"
            ],
        ),
        _DomainSpec(
            domain="DevOps",
            keywords=[
                "devops", "sre", "platform", "infra", "infrastructure", "cloud",
                "kubernetes", "k8s", "docker", "ci/cd", "cicd",
                "девопс", "инфра", "инфраструкт", "платформ", "клауд", "облако"
            ],
        ),
        _DomainSpec(
            domain="BigData",
            keywords=[
                "big data", "bigdata", "data engineer", "data engineering", "de",
                "dwh", "etl", "elt", "bi", "analytics", "analyst", "data analyst", "da",
                "spark", "hadoop", "kafka", "airflow", "dbt",
                "биг", "бигдата", "данные", "аналит", "дата инженер", "инженер данных",
                "витрина", "хранилищ", "etl", "bi", "аналитик"
            ],
        ),
        _DomainSpec(
            domain="ML",
            keywords=[
                "ml", "machine learning", "data scientist", "ds", "ai",
                "deep learning", "nlp", "cv", "computer vision", "llm",
                "машин", "машинное", "ml-инженер", "дата саентист", "дата-сайентист",
                "искусствен", "нейрон", "нейросет", "нлп", "компьютерн", "зрение", "llm"
            ],
        ),
        _DomainSpec(
            domain="Fullstack",
            keywords=[
                "full", "fullstack", "full-stack", "fs",
                "фул", "фулстек", "фуллстек", "фулл-стек"
            ],
        ),
        _DomainSpec(
            domain="Backend",
            keywords=[
                "back", "backend", "be",
                "server", "api", "golang", "go", "java", "spring", "ktor",
                "python", "django", "fastapi", "flask", "node", "nestjs",
                "c#", ".net", "asp.net",
                "бэк", "бэкенд", "сервер", "апи", "микросервис"
            ],
        ),
    ]

    def choose_domain(self, profile: CandidateProfile) -> str:
        p = _norm(profile.position)

        for spec in self._DOMAIN_SPECS:
            if _has_any(p, spec.keywords):
                return spec.domain

        return "Backend"

    def build_context(self, profile: CandidateProfile) -> DomainContext:
        domain = self.choose_domain(profile)
        grade_norm = _normalize_grade(profile.grade)

        if domain == "Frontend":
            focus = [
                "React: компоненты/хуки, стейт-менеджмент, жизненный цикл",
                "Работа с API: fetch/axios, обработка ошибок, отмена запросов",
                "Формы: валидация, React Hook Form, зависимые поля",
                "Оптимизация: memo, useMemo/useCallback, виртуализация списков",
                "Тестирование: unit/e2e, Storybook (как плюс)",
            ]
            rubric = (
                "Оценивай: конкретику примеров, понимание стейта/эффектов, корректную работу с API, "
                "умение объяснить архитектуру компонентов и обработку ошибок. Для Junior важны базовые хуки, "
                "понятные паттерны и аккуратный UI/UX (loading/error/empty)."
            )

        elif domain == "ML":
            focus = [
                "Данные: сбор/чистка, разметка, утечки, сплит",
                "Модели: baselines vs NN, метрики, overfitting",
                "Валидация: CV, subject split, reproducibility",
                "Инференс/деплой: latency, size, ONNX/TFLite",
                "Интерпретация: confusion matrix, ошибки, hard negatives",
            ]
            rubric = (
                "Оценивай: понимает ли пайплайн end-to-end, корректно ли говорит про метрики/валидацию, "
                "отсутствие утечки, и умеет ли связывать решения с ограничениями продукта (скорость/размер)."
            )

        elif domain == "BigData":
            focus = [
                "ETL/ELT: пайплайны, батчи vs стриминг",
                "Хранилища: DWH, партиционирование, форматы (Parquet), схемы",
                "Инструменты: Spark, Kafka, Airflow, dbt (если есть)",
                "Качество данных: валидации, дедупликация, ретраи, идемпотентность",
                "Метрики/стоимость: latency, throughput, ресурсы/оптимизация запросов",
            ]
            rubric = (
                "Оценивай: умеет ли объяснить поток данных end-to-end, выбор батч/стрим, "
                "как обеспечивает качество и надёжность, и как оптимизирует стоимость/производительность."
            )

        elif domain == "DevOps":
            focus = [
                "CI/CD: пайплайн, артефакты, окружения, rollout/rollback",
                "Контейнеры/оркестрация: Docker, K8s, деплой, конфиги/секреты",
                "Наблюдаемость: логи/метрики/трейсы, алерты, SLO/SLA",
                "Надёжность: rate limits, retries, timeouts, disaster recovery",
                "Инфраструктура: cloud, IaC (Terraform), сети/безопасность",
            ]
            rubric = (
                "Оценивай: практичность и конкретику, понимание CI/CD и деплоя, "
                "наблюдаемость и SLO, и умение рассуждать про надёжность/безопасность."
            )

        elif domain == "Fullstack":
            focus = [
                "API + UI: контракт, ошибки, версияция, совместимость",
                "Frontend: стейт/формы/API/UX (loading/error)",
                "Backend: REST, БД, валидация, транзакции",
                "Auth: сессии/JWT, роли, безопасность",
                "Тестирование: e2e цепочка и изоляция слоёв",
            ]
            rubric = (
                "Оценивай: баланс фронта и бэка, умение держать контракт API, "
                "корректную обработку ошибок и безопасность. Для Junior — базовая целостность решений."
            )

        else:
            focus = [
                "REST: эндпоинты, статусы, ошибки",
                "БД: SQL, индексы, ORM, транзакции",
                "Архитектура: слои, зависимости",
                "Тесты: unit/integration",
                "Git/CI: базовые практики",
            ]
            rubric = (
                "Оценивай: ясность объяснений, правильные принципы REST/DB, базовую практику разработки. "
                "Для Junior — простые, но корректные ответы и умение признать пробел."
            )

        if grade_norm == "Intern":
            rubric += " Для Intern/стажёра — база, обучаемость, аккуратность и честность в пробелах."
        elif grade_norm == "Middle":
            rubric += " Для Middle ожидается больше самостоятельности: компромиссы, оптимизация, архитектурные решения."
        elif grade_norm == "Senior":
            rubric += " Для Senior — системный дизайн, масштабирование, надёжность, безопасность, лидерство."

        return DomainContext(domain=domain, rubric=rubric, focus_areas=focus)