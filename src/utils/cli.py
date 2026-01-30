from __future__ import annotations

from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.formatted_text import HTML


def multiline_input(label: str = "You") -> str:
    """
    Многострочный ввод.
    - Enter: новая строка
    - Ctrl+D: закончить ввод (как EOF)
    - Ctrl+C: отмена (вернёт пустую строку)
    """
    kb = KeyBindings()
    session = PromptSession(key_bindings=kb)

    try:
        text = session.prompt(
            HTML(f"<b><ansigreen>{label}</ansigreen></b>: "),
            multiline=False,
        )
        return (text or "").strip()
    except (EOFError, KeyboardInterrupt):
        return ""
