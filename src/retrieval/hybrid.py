"""Гібридний пошук через Reciprocal Rank Fusion (RRF, k=60) та порівняння ретриверів (ЛБ-4).

Приклади запуску із кореня репозиторію:
    python -m src.retrieval.hybrid --compare
    python -m src.retrieval.hybrid --eval
    python -m src.retrieval.hybrid "How does a compiler turn code into tokens?"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.embeddings.build_index import ROOT_DIR, load_config
from src.eval.eval_retrieval import compute_recall_at_k, load_eval_set
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever

RETRIEVAL_EVAL_PATH = ROOT_DIR / "data" / "processed" / "lab4_retrieval_eval.json"

# 5 показових запитів для порівняння Dense vs BM25 vs RRF (Завдання 2–3)
COMPARISON_QUERIES: list[dict[str, str]] = [
    {
        "query": "Inside a compiler, what happens after source code is turned into tokens and before optimization?",
        "note": "внутрішній чанк із точними термінами tokens/optimization",
    },
    {
        "query": "What is the Pentium F00F bug and instruction F00FC7C8?",
        "note": "рідкісний точний код F00F / F00FC7C8 (сильна сторона BM25)",
    },
    {
        "query": "What system works like the Internet's telephone book to turn names into numeric addresses?",
        "note": "перефразований запит без абревіатури DNS (сильна сторона Dense)",
    },
    {
        "query": "How do websites use small browser text files to keep shopping carts between visits?",
        "note": "перефразований запит без слова cookie (сильна сторона Dense)",
    },
    {
        "query": "What three guarantees are described by Eric Brewer's CAP theorem in distributed databases?",
        "note": "комбінація точної назви CAP/Brewer і семантики (синергія RRF)",
    },
]


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    *,
    k: int = 60,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Об'єднує видачі кількох ретриверів за формулою RRF(d) = sum(1 / (k + rank_i(d)))."""
    rrf_scores: dict[str, float] = {}
    chunk_store: dict[str, dict[str, Any]] = {}
    source_ranks: dict[str, dict[str, int]] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

            if cid not in chunk_store:
                chunk_store[cid] = dict(item)
            source = str(item.get("source", "unknown"))
            source_ranks.setdefault(cid, {})[source] = rank

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[
        :top_k
    ]

    fused: list[dict[str, Any]] = []
    for final_rank, cid in enumerate(sorted_ids, start=1):
        base = chunk_store[cid]
        ranks = source_ranks.get(cid, {})
        fused.append(
            {
                "rank": final_rank,
                "chunk_id": cid,
                "doc_id": base["doc_id"],
                "chunk_index": base["chunk_index"],
                "title": base["title"],
                "url": base["url"],
                "rrf_score": round(rrf_scores[cid], 6),
                "dense_rank": ranks.get("dense"),
                "bm25_rank": ranks.get("bm25"),
                "text": base["text"],
                "source": "hybrid_rrf",
            }
        )
    return fused


class HybridRetriever:
    """Гібридний ретривер: ChromaDB (Dense) + BM25 + Reciprocal Rank Fusion (k=60)."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        ret_cfg = self.cfg["retrieval"]
        self.dense_top_k = int(ret_cfg.get("dense_top_k", 10))
        self.bm25_top_k = int(ret_cfg.get("bm25_top_k", 10))
        self.rrf_k = int(ret_cfg.get("rrf_k", 60))
        self.final_top_k = int(ret_cfg.get("final_top_k", 5))

        self.dense = DenseRetriever(cfg=self.cfg)
        self.bm25 = BM25Retriever(cfg=self.cfg)

    def search_detailed(
        self,
        query: str,
        top_k: int | None = None,
        dense_top_k: int | None = None,
        bm25_top_k: int | None = None,
    ) -> dict[str, Any]:
        """Повертає результати Dense, BM25, об'єднаного RRF та виміряні затримки (мс)."""
        k_final = top_k or self.final_top_k
        k_dense = max(k_final, dense_top_k or self.dense_top_k)
        k_bm25 = max(k_final, bm25_top_k or self.bm25_top_k)

        dense_res, dense_ms = self.dense.search(query, top_k=k_dense)
        bm25_res, bm25_ms = self.bm25.search(query, top_k=k_bm25)
        hybrid_res = reciprocal_rank_fusion(
            [dense_res, bm25_res],
            k=self.rrf_k,
            top_k=k_final,
        )
        return {
            "query": query,
            "dense_ms": dense_ms,
            "bm25_ms": bm25_ms,
            "total_retrieval_ms": round(dense_ms + bm25_ms, 2),
            "dense_results": dense_res,
            "bm25_results": bm25_res,
            "hybrid_results": hybrid_res,
        }

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Повертає top-K чанків з об'єднаним RRF-рангом."""
        return self.search_detailed(query, top_k=top_k)["hybrid_results"]


_DEFAULT_HYBRID: HybridRetriever | None = None


def hybrid_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Функція гібридного пошуку RRF (Завдання 3 ЛБ-4): повертає top-K чанків."""
    global _DEFAULT_HYBRID
    if _DEFAULT_HYBRID is None:
        _DEFAULT_HYBRID = HybridRetriever()
    return _DEFAULT_HYBRID.search(query, top_k=top_k)


def evaluate_all_retrievers(retriever: HybridRetriever) -> dict[str, Any]:
    """Порівнює Dense, BM25 та Hybrid RRF на 20 запитах tests/eval-set.jsonl."""
    eval_items = load_eval_set()
    modes = ("dense", "bm25", "hybrid_rrf")
    stats: dict[str, dict[str, Any]] = {
        m: {"hits_5": 0, "hits_10": 0, "doc_5": 0, "mrr_sum": 0.0, "lat_ms": [], "per_query": []}
        for m in modes
    }

    for item in eval_items:
        detail = retriever.search_detailed(
            item["query"], top_k=10, dense_top_k=10, bm25_top_k=10
        )
        mapping = {
            "dense": (detail["dense_results"], detail["dense_ms"]),
            "bm25": (detail["bm25_results"], detail["bm25_ms"]),
            "hybrid_rrf": (detail["hybrid_results"], detail["total_retrieval_ms"]),
        }
        target_chunk = item["relevant_chunk_id"]
        target_doc = str(item["relevant_doc_id"])

        for m, (res_list, lat_ms) in mapping.items():
            cids = [r["chunk_id"] for r in res_list]
            dids = [str(r["doc_id"]) for r in res_list]
            rank_c = cids.index(target_chunk) + 1 if target_chunk in cids else None

            h5 = int(compute_recall_at_k(cids, target_chunk, 5))
            h10 = int(compute_recall_at_k(cids, target_chunk, 10))
            d5 = int(compute_recall_at_k(dids, target_doc, 5))

            stats[m]["hits_5"] += h5
            stats[m]["hits_10"] += h10
            stats[m]["doc_5"] += d5
            if rank_c is not None:
                stats[m]["mrr_sum"] += 1.0 / rank_c
            stats[m]["lat_ms"].append(lat_ms)
            stats[m]["per_query"].append(
                {
                    "query_id": item["query_id"],
                    "title": item["title"],
                    "chunk_position": item.get("chunk_position", ""),
                    "target_chunk_id": target_chunk,
                    "rank": rank_c,
                    "top1_chunk_id": cids[0] if cids else None,
                    "top1_title": res_list[0]["title"] if res_list else None,
                }
            )

    n = max(1, len(eval_items))
    summary_metrics: dict[str, Any] = {}
    for m in modes:
        st = stats[m]
        summary_metrics[m] = {
            "hits_at_5": st["hits_5"],
            "hits_at_10": st["hits_10"],
            "recall_at_5": round(st["hits_5"] / n, 4),
            "recall_at_10": round(st["hits_10"] / n, 4),
            "doc_recall_at_5": round(st["doc_5"] / n, 4),
            "mrr_at_10": round(st["mrr_sum"] / n, 4),
            "avg_latency_ms": round(sum(st["lat_ms"]) / n, 2),
            "per_query": st["per_query"],
        }

    # Зберігаємо також порівняння на 5 контрольних запитах
    comparison_examples: list[dict[str, Any]] = []
    for cq in COMPARISON_QUERIES:
        det = retriever.search_detailed(cq["query"], top_k=5, dense_top_k=10, bm25_top_k=10)
        comparison_examples.append(
            {
                "query": cq["query"],
                "note": cq["note"],
                "dense_top3": [
                    {
                        "rank": r["rank"],
                        "chunk_id": r["chunk_id"],
                        "title": r["title"],
                        "score": r["score"],
                    }
                    for r in det["dense_results"][:3]
                ],
                "bm25_top3": [
                    {
                        "rank": r["rank"],
                        "chunk_id": r["chunk_id"],
                        "title": r["title"],
                        "score": r["score"],
                    }
                    for r in det["bm25_results"][:3]
                ],
                "hybrid_top3": [
                    {
                        "rank": r["rank"],
                        "chunk_id": r["chunk_id"],
                        "title": r["title"],
                        "rrf_score": r["rrf_score"],
                        "dense_rank": r["dense_rank"],
                        "bm25_rank": r["bm25_rank"],
                    }
                    for r in det["hybrid_results"][:3]
                ],
            }
        )

    payload = {
        "eval_set_size": len(eval_items),
        "rrf_k": retriever.rrf_k,
        "metrics": summary_metrics,
        "comparison_examples": comparison_examples,
    }
    RETRIEVAL_EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RETRIEVAL_EVAL_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def print_comparison(detail: dict[str, Any], top_k: int = 3) -> None:
    """Друкує наочне порівняння Dense, BM25 та Hybrid RRF для одного запиту."""
    print(f'\nЗапит: "{detail["query"]}"')
    print("=" * 80)
    print(f"  [Dense / ChromaDB] ({detail['dense_ms']} мс):")
    for r in detail["dense_results"][:top_k]:
        print(f"    #{r['rank']} {r['chunk_id']:<24s} score={r['score']:.4f} | {r['title']} (c{r['chunk_index']})")

    print(f"  [BM25 / rank_bm25] ({detail['bm25_ms']} мс):")
    for r in detail["bm25_results"][:top_k]:
        print(f"    #{r['rank']} {r['chunk_id']:<24s} score={r['score']:.4f} | {r['title']} (c{r['chunk_index']})")

    print(f"  [Hybrid RRF, k=60]:")
    for r in detail["hybrid_results"][:top_k]:
        print(
            f"    #{r['rank']} {r['chunk_id']:<24s} rrf={r['rrf_score']:.5f} "
            f"(D={r['dense_rank']}, B={r['bm25_rank']}) | {r['title']} (c{r['chunk_index']})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Порівняння Dense, BM25 та гібридного пошуку RRF (ЛБ-4)"
    )
    parser.add_argument("query", nargs="?", default=None, help="Довільний запит для порівняння")
    parser.add_argument("--top-k", type=int, default=5, help="Кількість чанків у видачі")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Порівняти Dense, BM25 та RRF на 5 контрольних прикладах",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Оцінити Recall@5, Recall@10 та MRR@10 для Dense, BM25 та RRF на eval-set.jsonl",
    )
    args = parser.parse_args()

    retriever = HybridRetriever()

    if args.eval:
        payload = evaluate_all_retrievers(retriever)
        print("=== ПОРІВНЯННЯ РЕТРИВЕРІВ НА tests/eval-set.jsonl (20 запитів) ===")
        for mode, m in payload["metrics"].items():
            print(
                f"  {mode:<11s} | R@5={m['recall_at_5']*100:5.1f}% ({m['hits_at_5']:2d}/20) | "
                f"R@10={m['recall_at_10']*100:5.1f}% ({m['hits_at_10']:2d}/20) | "
                f"Doc R@5={m['doc_recall_at_5']*100:5.1f}% | MRR@10={m['mrr_at_10']:.4f} | "
                f"lat={m['avg_latency_ms']:.2f} мс"
            )
        print(f"[OK] Результати збережено у {RETRIEVAL_EVAL_PATH}")

    if args.compare:
        for cq in COMPARISON_QUERIES:
            det = retriever.search_detailed(cq["query"], top_k=args.top_k)
            print_comparison(det, top_k=3)
    elif args.query:
        det = retriever.search_detailed(args.query, top_k=args.top_k)
        print_comparison(det, top_k=args.top_k)
    elif not args.eval:
        parser.error("Вкажіть запит або прапорець --compare / --eval.")


if __name__ == "__main__":
    main()
