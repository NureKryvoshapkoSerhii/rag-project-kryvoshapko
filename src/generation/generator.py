"""Формування RAG-промпта та виклик локальної моделі через Ollama (ЛБ-4)."""

from __future__ import annotations

from typing import Any

import ollama

SYSTEM_PROMPT = (
    "You are CS-SimpleWiki RAG, a concise and factually grounded Computer Science assistant. "
    "Answer the user's question using ONLY the provided context chunks.\n"
    "Strict rules:\n"
    "1. Cite the exact chunk identifier in square brackets after each factual statement, "
    "for example: [simplewiki_151618_c000]. Copy chunk IDs verbatim from the context; never alter or invent them.\n"
    "2. Write plain, concise English sentences (2 to 4 sentences). Use square brackets ONLY for [chunk_id] citations.\n"
    "3. If the provided context does not contain enough information to answer the question, "
    "do NOT guess or use outside knowledge. Reply with exactly:\n"
    "Insufficient context: the provided corpus chunks do not contain information to answer this question."
)


def build_rag_prompt(
    query: str,
    chunks: list[dict[str, Any]],
) -> tuple[str, str]:
    """Формує системний і користувацький промпт із включенням 3–5 знайдених чанків."""
    context_blocks: list[str] = []
    for ch in chunks:
        cid = ch["chunk_id"]
        title = ch.get("title", "")
        text = ch["text"].strip()
        context_blocks.append(f"[{cid}] (Title: {title})\n{text}")

    context_str = "\n\n".join(context_blocks)
    user_prompt = (
        f"Context chunks:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Answer (cite exact [chunk_id] sources from the context above, "
        "or state Insufficient context if the answer is not in the chunks):"
    )
    return SYSTEM_PROMPT, user_prompt


def build_retry_prompt(
    query: str,
    chunks: list[dict[str, Any]],
    previous_answer: str,
    violation_reason: str,
    invalid_ids: list[str],
) -> tuple[str, str]:
    """Формує уточнений промпт для повторної спроби при порушенні контракту цитування."""
    allowed_ids = ", ".join(f"[{ch['chunk_id']}]" for ch in chunks)
    _, base_user = build_rag_prompt(query, chunks)

    if violation_reason == "invalid_citation_ids":
        feedback = (
            f"Your previous response cited invalid or non-existent chunk IDs: {invalid_ids}. "
            f"You MUST ONLY cite identifiers from this exact allowed list: {allowed_ids}."
        )
    else:
        feedback = (
            "Your previous response did not include any [chunk_id] citations. "
            f"Cite exact identifiers from this allowed list: {allowed_ids}, "
            "or reply with 'Insufficient context: the provided corpus chunks do not contain information to answer this question.'."
        )

    retry_user = (
        f"{base_user}\n\n"
        f"Previous invalid draft:\n{previous_answer}\n\n"
        f"Correction instruction: {feedback}\n"
        "Provide a corrected answer now:"
    )
    return SYSTEM_PROMPT, retry_user


def call_ollama(
    system_prompt: str,
    user_prompt: str,
    *,
    model_name: str = "qwen2.5:3b",
    temperature: float = 0.1,
    base_url: str = "http://localhost:11434",
) -> str:
    """Викликає локальну модель через Python-бібліотеку ollama та повертає текст відповіді."""
    client = ollama.Client(host=base_url)
    response = client.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={
            "temperature": temperature,
            "num_predict": 260,
        },
    )
    # Сумісність із версіями ollama-python (об'єкт ChatResponse або dict)
    message = response["message"] if isinstance(response, dict) else response.message
    content = message["content"] if isinstance(message, dict) else message.content
    return str(content).strip()
