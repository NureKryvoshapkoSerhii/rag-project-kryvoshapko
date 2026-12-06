"""Щільний векторний пошук (Dense Retrieval) над індексом ChromaDB з ЛБ-3 (ЛБ-4).

Повертає top-K семантично найближчих чанків у єдиному форматі для гібридного RRF.
"""

from __future__ import annotations

import time
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from src.embeddings.build_index import ROOT_DIR, load_config, resolve_chroma_path
from src.embeddings.search import distance_to_similarity


class DenseRetriever:
    """Обгортка над моделлю all-MiniLM-L6-v2 та колекцією ChromaDB з кешуванням."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        emb_cfg = self.cfg["embeddings"]
        vs_cfg = self.cfg["vector_store"]

        self.normalize = bool(emb_cfg.get("normalize_embeddings", True))
        self.model = SentenceTransformer(
            emb_cfg["model_name"],
            device=emb_cfg.get("device", "cpu"),
        )
        persist_dir = ROOT_DIR / vs_cfg["persist_directory"]
        client = chromadb.PersistentClient(path=resolve_chroma_path(persist_dir))
        self.collection = client.get_collection(name=vs_cfg["collection_name"])
        self.metric = (self.collection.metadata or {}).get(
            "hnsw:space", vs_cfg.get("distance_metric", "cosine")
        )

    def search(self, query: str, top_k: int = 10) -> tuple[list[dict[str, Any]], float]:
        """Повертає top-K чанків за векторною подібністю та час пошуку (мс)."""
        t0 = time.perf_counter()
        query_vec = self.model.encode(
            [query],
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )[0].tolist()

        raw = self.collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        results: list[dict[str, Any]] = []
        for rank, (cid, doc_text, meta, dist) in enumerate(
            zip(
                raw["ids"][0],
                raw["documents"][0],
                raw["metadatas"][0],
                raw["distances"][0],
            ),
            start=1,
        ):
            results.append(
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "doc_id": str(meta.get("doc_id", "")),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "title": str(meta.get("title", "")),
                    "url": str(meta.get("url", "")),
                    "score": distance_to_similarity(dist, metric=self.metric),
                    "text": doc_text,
                    "source": "dense",
                }
            )
        return results, elapsed_ms


_DEFAULT_DENSE: DenseRetriever | None = None


def dense_search(query: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Функція щільного пошуку (Завдання 1 ЛБ-4): повертає top-K чанків."""
    global _DEFAULT_DENSE
    if _DEFAULT_DENSE is None:
        _DEFAULT_DENSE = DenseRetriever()
    results, _ = _DEFAULT_DENSE.search(query, top_k=top_k)
    return results
