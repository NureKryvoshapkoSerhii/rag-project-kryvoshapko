"""Оцінювальний скрипт RAG-системи на золотому наборі tests/gold-set.jsonl (ЛБ-5, Завдання 2).

Обчислює агрегатні метрики:
- Recall@5 (та повний multi-chunk Recall@5) для гібридного ретривера;
- частку відповідей із валідними цитатами (контракт із ЛБ-4);
- частку коректних відмов на негативних запитах поза корпусом;
- покриття очікуваних ключових термінів та середній час відгуку.

Приклади запуску:
    python -m src.eval.eval_rag
    python -m src.eval.eval_rag --retrieval-only
    python -m src.eval.eval_rag --limit 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.cli import run_rag_query
from src.embeddings.build_index import ROOT_DIR, load_config
from src.retrieval.hybrid import HybridRetriever

GOLD_SET_PATH = ROOT_DIR / "tests" / "gold-set.jsonl"
GOLD_EVAL_OUT = ROOT_DIR / "data" / "processed" / "lab5_gold_eval.json"


def load_gold_set(path: Path = GOLD_SET_PATH) -> list[dict[str, Any]]:
    """Завантажує золотий оцінювальний набір у форматі JSONL."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    """Частка очікуваних ключових термінів, наявних у згенерованій відповіді."""
    if not expected_keywords:
        return 1.0
    lowered = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return round(hits / len(expected_keywords), 4)


def evaluate_gold_set(
    gold_items: list[dict[str, Any]],
    *,
    retriever: HybridRetriever | None = None,
    retrieval_only: bool = False,
    top_k: int = 5,
    output_path: Path | None = GOLD_EVAL_OUT,
) -> dict[str, Any]:
    """Проганяє RAG-систему по золотому набору та формує зведену статистику."""
    cfg = load_config()
    retriever = retriever or HybridRetriever(cfg=cfg)
    results: list[dict[str, Any]] = []

    for idx, item in enumerate(gold_items, start=1):
        qid = item["query_id"]
        cat = item["category"]
        query = item["query"]
        rel_ids = list(item.get("relevant_chunk_ids", []))
        should_refuse = bool(item.get("should_refuse", False))
        expected_kws = list(item.get("expected_keywords", []))

        if retrieval_only:
            det = retriever.search_detailed(query, top_k=top_k)
            ret_ids = [ch["chunk_id"] for ch in det["hybrid_results"]]
            any_hit = any(cid in ret_ids for cid in rel_ids) if rel_ids else None
            all_hit = all(cid in ret_ids for cid in rel_ids) if rel_ids else None
            rec = {
                "query_id": qid,
                "category": cat,
                "query": query,
                "relevant_chunk_ids": rel_ids,
                "retrieved_chunk_ids": ret_ids,
                "recall_at_5_any": any_hit,
                "recall_at_5_all": all_hit,
                "retrieval_ms": det["total_retrieval_ms"],
            }
            results.append(rec)
            continue

        rag = run_rag_query(query, retriever=retriever, top_k=top_k, cfg=cfg, enable_guard=True)
        ret_ids = [ch["chunk_id"] for ch in rag["retrieved_chunks"]]
        any_hit = any(cid in ret_ids for cid in rel_ids) if rel_ids else None
        all_hit = all(cid in ret_ids for cid in rel_ids) if rel_ids else None
        rel_found_count = sum(1 for cid in rel_ids if cid in ret_ids) if rel_ids else 0

        if should_refuse:
            refusal_correct = bool(rag["is_refusal"] and rag["contract_valid"])
            kw_cov = None
            cited_relevant = None
        else:
            refusal_correct = None
            kw_cov = compute_keyword_coverage(rag["answer"], expected_kws)
            cited_relevant = any(cid in rel_ids for cid in rag["citations"])

        rec = {
            "query_id": qid,
            "category": cat,
            "query": query,
            "should_refuse": should_refuse,
            "relevant_chunk_ids": rel_ids,
            "retrieved_chunk_ids": ret_ids,
            "recall_at_5_any": any_hit,
            "recall_at_5_all": all_hit,
            "relevant_found_count": rel_found_count,
            "answer": rag["answer"],
            "citations": rag["citations"],
            "cited_relevant": cited_relevant,
            "contract_valid": rag["contract_valid"],
            "contract_status": rag["contract_status"],
            "is_refusal": rag["is_refusal"],
            "refusal_correct": refusal_correct,
            "retries_used": rag["retries_used"],
            "keyword_coverage": kw_cov,
            "timings_ms": rag["timings_ms"],
        }
        results.append(rec)

        status_lbl = rag["contract_status"]
        hit_lbl = "-" if any_hit is None else ("HIT" if any_hit else "MISS")
        print(
            f"[{idx:02d}/{len(gold_items)}] {qid} ({cat:<11s}) | R@5={hit_lbl:<4s} | "
            f"status={status_lbl:<10s} | cites={len(rag['citations'])} | "
            f"gen={rag['timings_ms']['generation_ms']/1000:.1f}s",
            flush=True,
        )

    # Агрегатні метрики
    pos = [r for r in results if r["category"] != "negative"]
    fac = [r for r in results if r["category"] == "factual"]
    mul = [r for r in results if r["category"] == "multi_chunk"]
    neg = [r for r in results if r["category"] == "negative"]

    def _rate(items: list[dict[str, Any]], key: str) -> float:
        vals = [r[key] for r in items if r.get(key) is not None]
        return round(sum(1 for v in vals if v) / len(vals), 4) if vals else 0.0

    summary: dict[str, Any] = {
        "total_queries": len(results),
        "factual_count": len(fac),
        "multi_chunk_count": len(mul),
        "negative_count": len(neg),
        "retrieval_only": retrieval_only,
        "retriever_recall_at_5": _rate(pos, "recall_at_5_any"),
        "retriever_recall_at_5_hits": sum(1 for r in pos if r.get("recall_at_5_any")),
        "factual_recall_at_5": _rate(fac, "recall_at_5_any"),
        "multi_chunk_recall_at_5_any": _rate(mul, "recall_at_5_any"),
        "multi_chunk_recall_at_5_all": _rate(mul, "recall_at_5_all"),
        "multi_chunk_all_hits": sum(1 for r in mul if r.get("recall_at_5_all")),
    }

    if not retrieval_only:
        pos_valid_cites = sum(
            1
            for r in pos
            if r["contract_valid"] and r["contract_status"] == "answered" and len(r["citations"]) > 0
        )
        all_contract_valid = sum(1 for r in results if r["contract_valid"])
        neg_refusals = sum(1 for r in neg if r.get("refusal_correct"))
        pos_false_refusals = sum(1 for r in pos if r.get("is_refusal"))
        total_retries = sum(r.get("retries_used", 0) for r in results)
        fallbacks = sum(1 for r in results if r.get("contract_status") == "fallback_uncertain")
        kw_vals = [r["keyword_coverage"] for r in pos if r.get("keyword_coverage") is not None]
        avg_ret_ms = sum(r["timings_ms"]["retrieval_total_ms"] for r in results) / len(results)
        avg_gen_ms = sum(r["timings_ms"]["generation_ms"] for r in results) / len(results)

        summary.update(
            {
                "valid_citations_rate_positive": round(pos_valid_cites / len(pos), 4) if pos else 0.0,
                "valid_citations_positive_count": pos_valid_cites,
                "contract_valid_rate_all": round(all_contract_valid / len(results), 4) if results else 0.0,
                "contract_valid_all_count": all_contract_valid,
                "cited_relevant_rate": _rate(pos, "cited_relevant"),
                "negative_refusal_rate": round(neg_refusals / len(neg), 4) if neg else 0.0,
                "negative_refusal_count": neg_refusals,
                "positive_false_refusals": pos_false_refusals,
                "total_retries_used": total_retries,
                "fallback_count": fallbacks,
                "avg_keyword_coverage": round(sum(kw_vals) / len(kw_vals), 4) if kw_vals else 0.0,
                "avg_retrieval_ms": round(avg_ret_ms, 2),
                "avg_generation_s": round(avg_gen_ms / 1000.0, 2),
                "avg_total_s": round((avg_ret_ms + avg_gen_ms) / 1000.0, 2),
            }
        )

    payload = {"summary": summary, "results": results}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def print_summary(summary: dict[str, Any]) -> None:
    """Друкує зведену таблицю метрик золотого набору у консоль."""
    print("\n=== ПІДСУМОК ОЦІНЮВАННЯ НА ЗОЛОТОМУ НАБОРІ (tests/gold-set.jsonl) ===")
    pos_n = summary["factual_count"] + summary["multi_chunk_count"]
    print(
        f"  Запитів у наборі: {summary['total_queries']} "
        f"(factual={summary['factual_count']}, multi_chunk={summary['multi_chunk_count']}, "
        f"negative={summary['negative_count']})"
    )
    print(
        f"  Recall@5 ретривера (any-hit): {summary['retriever_recall_at_5']*100:.1f}% "
        f"({summary['retriever_recall_at_5_hits']}/{pos_n})"
    )
    print(
        f"  Multi-chunk повний Recall@5 (усі чанки у top-5): "
        f"{summary['multi_chunk_recall_at_5_all']*100:.1f}% "
        f"({summary['multi_chunk_all_hits']}/{summary['multi_chunk_count']})"
    )
    if not summary["retrieval_only"]:
        print(
            f"  Відповіді з валідними цитатами (позитивні): "
            f"{summary['valid_citations_rate_positive']*100:.1f}% "
            f"({summary['valid_citations_positive_count']}/{pos_n})"
        )
        print(
            f"  Виконання контракту загалом (усі запити): "
            f"{summary['contract_valid_rate_all']*100:.1f}% "
            f"({summary['contract_valid_all_count']}/{summary['total_queries']})"
        )
        print(
            f"  Коректні відмови на негативних запитах: "
            f"{summary['negative_refusal_rate']*100:.1f}% "
            f"({summary['negative_refusal_count']}/{summary['negative_count']})"
        )
        print(
            f"  Хибні відмови на позитивних: {summary['positive_false_refusals']} | "
            f"Повтори (retries): {summary['total_retries_used']} | "
            f"Fallback: {summary['fallback_count']}"
        )
        print(
            f"  Покриття очікуваних термінів: {summary['avg_keyword_coverage']*100:.1f}% | "
            f"Середній час: пошук {summary['avg_retrieval_ms']} мс, "
            f"генерація {summary['avg_generation_s']} с"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Оцінювання RAG-системи на золотому наборі tests/gold-set.jsonl (ЛБ-5)"
    )
    parser.add_argument("--gold-set", type=str, default=str(GOLD_SET_PATH))
    parser.add_argument("--output", type=str, default=str(GOLD_EVAL_OUT))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Швидка перевірка лише ретривера без виклику Ollama",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Обмежити кількість запитів для швидкого тестування",
    )
    args = parser.parse_args()

    items = load_gold_set(Path(args.gold_set))
    if args.limit is not None:
        items = items[: args.limit]
    out_path = Path(args.output) if args.output and args.limit is None else None

    payload = evaluate_gold_set(
        items,
        retrieval_only=args.retrieval_only,
        top_k=args.top_k,
        output_path=out_path,
    )
    print_summary(payload["summary"])
    if out_path is not None:
        print(f"[OK] Повні результати збережено у {out_path}")


if __name__ == "__main__":
    main()
