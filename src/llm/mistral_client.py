from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from mistralai import Mistral
from mistralai.models import SDKError


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _clean_text(x: Any) -> str:
    if x is None:
        s = ""
    elif isinstance(x, str):
        s = x
    else:
        # чтобы точно стало JSON-safe
        try:
            s = json.dumps(x, ensure_ascii=False)
        except Exception:
            s = str(x)

    # вычищаем управляющие символы (TAB оставим как пробелы)
    s = s.replace("\t", "    ")
    s = _CONTROL_CHARS.sub("", s)
    return s


def _sanitize_messages(messages: List[Dict[str, Any]], max_chars_total: int = 24000) -> List[Dict[str, str]]:
    safe: List[Dict[str, str]] = []
    for m in messages or []:
        role = _clean_text(m.get("role", "")).strip() or "user"
        # ограничим роль на допустимые (на всякий)
        if role not in ("system", "user", "assistant"):
            role = "user"

        content = _clean_text(m.get("content", ""))

        safe.append({"role": role, "content": content})

    # если общий размер слишком большой — режем с начала, оставляя конец
    total = sum(len(m["content"]) for m in safe)
    if total <= max_chars_total:
        return safe

    trimmed: List[Dict[str, str]] = []
    total2 = 0
    # берём с конца, чтобы сохранить актуальный контекст
    for m in reversed(safe):
        if total2 + len(m["content"]) > max_chars_total:
            # обрежем последнее сообщение если оно одно огромное
            remain = max_chars_total - total2
            if remain > 500:
                trimmed.append({"role": m["role"], "content": m["content"][-remain:]})
            break
        trimmed.append(m)
        total2 += len(m["content"])

    return list(reversed(trimmed))


class MistralClient:
    def __init__(self, api_key: str, model: str = "mistral-large-latest"):
        self.client = Mistral(api_key=api_key)
        self.model = model

    def chat(self, messages: List[Dict[str, Any]], model: Optional[str] = None) -> str:
        try:
            safe_messages = _sanitize_messages(messages)
            resp = self.client.chat.complete(
                model=model or self.model,
                messages=safe_messages,
            )
            return (resp.choices[0].message.content or "").strip()

        except SDKError as e:
            # максимально полезная диагностика (не падаем)
            details = ""
            try:
                # у SDKError часто есть http_res_text / response body
                details = getattr(e, "message", "") or str(e)
            except Exception:
                details = str(e)

            return f"Похоже, произошла ошибка при запросе к модели (LLM). Продолжим. (SDKError: {details})"

        except Exception as e:
            return f"Похоже, произошла ошибка при запросе к модели (LLM). Продолжим. ({type(e).__name__}: {e})"