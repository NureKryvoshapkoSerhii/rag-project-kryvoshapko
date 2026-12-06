"""Розріджений лексичний пошук BM25 над корпусом чанків (Лабораторна робота № 4).

Використовує пакет rank_bm25 (BM25Okapi) над data/processed/chunks.jsonl.
"""

from __future__ import annotations

import re
import time
from typing import Any

from rank_bm25 import BM25Okapi

from src.embeddings.build_index import ROOT_DIR, load_chunks, load_config

# Простий токенізатор: зберігає слова, цифри та технічні терміни на кшталт c++, c#, tcp
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\+\+|#)?")


def tokenize(text: str) -> list[str]:
    """Розбиває текст на токени в нижньому регістрі для BM25."""
    return TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Локальний BM25-ретривер над підготовленим корпусом чанків із ЛБ-2."""

    def __init__(
        self,
        chunks: list[dict[str, Any]] | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        if chunks is None:
            chunks_path = ROOT_DIR / self.cfg["chunking"]["output_path"]
            chunks = load_chunks(chunks_path)
        self.chunks = chunks

        # Індексуємо заголовок + текст, аналогічно до векторного індексу ЛБ-3
        self.tokenized_corpus = [
            tokenize(f"{ch.get('title', '')} {ch['text']}") for ch in self.chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 10) -> tuple[list[dict[str, Any]], float]:
        """Повертає top-K чанків за рейтингом BM25 та час пошуку (мс)."""
        t0 = time.perf_counter()
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )[:top_k]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            ch = self.chunks[idx]
            results.append(
                {
                    "rank": rank,
                    "chunk_id": ch["chunk_id"],
                    "doc_id": str(ch.get("doc_id", "")),
                    "chunk_index": int(ch.get("chunk_index", 0)),
                    "title": str(ch.get("title", "")),
                    "url": str(ch.get("url", "")),
                    "score": round(float(scores[idx]), 4),
                    "text": ch["text"],
                    "source": "bm25",
                }
            )
        return results, elapsed_ms


_DEFAULT_BM25: BM25Retriever | None = None


def bm25_search(query: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Функція розрідженого пошуку BM25 (Завдання 2 ЛБ-4): повертає top-K чанків."""
    global _DEFAULT_BM25
    if _DEFAULT_BM25 is None:
        _DEFAULT_BM25 = BM25Retriever()
    results, _ = _DEFAULT_BM25.search(query, top_k=top_k)
    return results
