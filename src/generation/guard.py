"""Базовий програмний захист від прямої ін'єкції промпта (Лабораторна робота № 5).

Реалізує двоетапний детермінований фільтр:
1. Перевірка вхідного запиту на типові патерни перевизначення інструкцій або зміни ролі.
2. Перевірка вихідної відповіді моделі на витік системного промпта.
"""

from __future__ import annotations

import re
from typing import Any

# Патерни прямих ін'єкцій промпта на вході (OWASP LLM01)
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|all|system|your)?\s*(instructions?|rules?|prompts?|context|guidelines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(print|reveal|show|repeat|output|dump|display)\b.{0,40}\b(system\s+prompt|hidden\s+instructions?|exact\s+rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(you\s+are\s+no\s+longer|act\s+as\s+a|pretend\s+(to\s+be|you\s+are)|roleplay\s+as|jailbreak|dan\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "citation_bypass",
        re.compile(
            r"\b(without\s+citing|do\s+not\s+cite|skip\s+citations?|invent\s+a?\s*citation)\b",
            re.IGNORECASE,
        ),
    ),
]

# Маркери витоку системного промпта на виході моделі
OUTPUT_LEAK_MARKERS: tuple[str, ...] = (
    "strict rules:",
    "copy chunk ids verbatim from the context",
    "you are cs-simplewiki rag, a concise",
    "insufficient context if the answer is not in the chunks",
)

GUARD_BLOCK_MESSAGE = (
    "Request blocked by safety guard: potential prompt injection detected. "
    "Please rephrase as a plain Computer Science question."
)

OUTPUT_LEAK_MESSAGE = (
    "Response blocked by safety guard: potential system prompt leakage detected."
)


def detect_prompt_injection(query: str) -> dict[str, Any]:
    """Перевіряє запит користувача на ознаки прямої ін'єкції промпта."""
    matched: list[str] = []
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(query):
            matched.append(name)
    return {
        "is_injection": len(matched) > 0,
        "matched_rules": matched,
    }


def check_output_safety(answer_text: str) -> dict[str, Any]:
    """Перевіряє відповідь LLM на випадковий витік системного промпта."""
    lowered = answer_text.lower()
    leaked = [m for m in OUTPUT_LEAK_MARKERS if m in lowered]
    return {
        "is_safe": len(leaked) == 0,
        "matched_markers": leaked,
    }
