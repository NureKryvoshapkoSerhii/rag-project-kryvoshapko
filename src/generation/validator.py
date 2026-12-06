"""Контракт інтерфейсу на стику між LLM і детермінованим кодом (ЛБ-4, Завдання 5).

Перевіряє:
1. Виокремлення цитованих ідентифікаторів чанків із відповіді моделі.
2. Належність усіх цитованих ідентифікаторів до знайдених у поточному запиті чанків.
3. Поведінку при порушенні: одна повторна спроба (retry), а при повторній невдачі –
   повернення безпечного повідомлення про невпевненість (fallback_uncertain).
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable

from src.embeddings.build_index import load_config
from src.generation.generator import build_rag_prompt, build_retry_prompt, call_ollama

# Виділяє посилання формату [simplewiki_123_c000], спотворені ID типу [Pentium_187863_c000],
# а також шаблони на кшталт [chunk_1], [doc_2], [1]
CITATION_RE = re.compile(
    r"\[([A-Za-z][A-Za-z0-9_-]*_c\d+|simplewiki_[A-Za-z0-9_]+|chunk[_-]?\d+|doc[_-]?\d+|\d{1,3})\]"
)

REFUSAL_MARKERS: tuple[str, ...] = (
    "insufficient context",
    "do not contain information",
    "does not contain information",
    "not enough information",
    "cannot answer based on the provided",
    "not mentioned in the provided",
)

FALLBACK_MESSAGE = (
    "Unable to provide a verified answer: the model response did not satisfy "
    "the citation contract after retry. Please inspect the retrieved chunks directly."
)


def extract_citations(text: str) -> list[str]:
    """Повертає впорядкований список унікальних цитованих ідентифікаторів із тексту."""
    seen: set[str] = set()
    citations: list[str] = []
    for match in CITATION_RE.finditer(text):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            citations.append(cid)
    return citations


def is_refusal(text: str) -> bool:
    """Перевіряє, чи повідомила модель про нестачу контексту (чесна відмова)."""
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def validate_output(
    answer_text: str,
    retrieved_chunk_ids: set[str],
) -> dict[str, Any]:
    """Валідує вихід моделі відносно множини знайдених ідентифікаторів чанків."""
    citations = extract_citations(answer_text)
    valid_citations = [cid for cid in citations if cid in retrieved_chunk_ids]
    invalid_citations = [cid for cid in citations if cid not in retrieved_chunk_ids]
    refusal = is_refusal(answer_text)

    if invalid_citations:
        return {
            "is_valid": False,
            "status": "invalid",
            "reason": "invalid_citation_ids",
            "citations": citations,
            "valid_citations": valid_citations,
            "invalid_citations": invalid_citations,
            "is_refusal": refusal,
        }

    if refusal:
        return {
            "is_valid": True,
            "status": "refusal",
            "reason": "ok_refusal",
            "citations": citations,
            "valid_citations": valid_citations,
            "invalid_citations": [],
            "is_refusal": True,
        }

    if not valid_citations:
        return {
            "is_valid": False,
            "status": "invalid",
            "reason": "missing_citations",
            "citations": [],
            "valid_citations": [],
            "invalid_citations": [],
            "is_refusal": False,
        }

    return {
        "is_valid": True,
        "status": "answered",
        "reason": "ok",
        "citations": citations,
        "valid_citations": valid_citations,
        "invalid_citations": [],
        "is_refusal": False,
    }


def generate_with_contract(
    query: str,
    chunks: list[dict[str, Any]],
    *,
    cfg: dict[str, Any] | None = None,
    llm_fn: Callable[[str, str], str] | None = None,
) -> dict[str, Any]:
    """Генерує відповідь через Ollama та гарантує виконання контракту цитування."""
    cfg = cfg or load_config()
    gen_cfg = cfg["generation"]
    model_name = gen_cfg["model_name"]
    temperature = float(gen_cfg.get("temperature", 0.1))
    base_url = gen_cfg.get("base_url", "http://localhost:11434")
    max_retries = int(gen_cfg.get("max_retries_on_invalid_citations", 1))

    if llm_fn is None:
        def _invoke(sys_p: str, usr_p: str) -> str:
            return call_ollama(
                sys_p,
                usr_p,
                model_name=model_name,
                temperature=temperature,
                base_url=base_url,
            )
        llm_fn = _invoke

    retrieved_ids = {ch["chunk_id"] for ch in chunks}
    t0 = time.perf_counter()

    sys_prompt, usr_prompt = build_rag_prompt(query, chunks)
    raw_answer = llm_fn(sys_prompt, usr_prompt)
    validation = validate_output(raw_answer, retrieved_ids)
    retries_used = 0

    while not validation["is_valid"] and retries_used < max_retries:
        retries_used += 1
        sys_retry, usr_retry = build_retry_prompt(
            query,
            chunks,
            previous_answer=raw_answer,
            violation_reason=validation["reason"],
            invalid_ids=validation["invalid_citations"],
        )
        raw_answer = llm_fn(sys_retry, usr_retry)
        validation = validate_output(raw_answer, retrieved_ids)

    gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if validation["is_valid"]:
        final_answer = raw_answer
        contract_status = validation["status"]
    else:
        final_answer = FALLBACK_MESSAGE
        contract_status = "fallback_uncertain"

    return {
        "answer": final_answer,
        "citations": validation["valid_citations"],
        "invalid_citations": validation["invalid_citations"],
        "contract_valid": validation["is_valid"],
        "contract_status": contract_status,
        "is_refusal": validation["is_refusal"],
        "retries_used": retries_used,
        "model_name": model_name,
        "generation_ms": gen_ms,
    }
