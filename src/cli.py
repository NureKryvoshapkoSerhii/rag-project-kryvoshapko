"""Єдиний end-to-end CLI-скрипт системи CS-SimpleWiki RAG (Лабораторна робота № 4).

Приклади запуску із кореня репозиторію:
    python -m src.cli "How does TCP make sure network packets arrive in the right order?"
    python -m src.cli "How does a hash table work?" --json
    python -m src.cli "What is RSA?" --compare --output result.json
    python -m src.cli --demo --output data/processed/lab4_demo_outputs.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.embeddings.build_index import load_config
from src.generation.guard import (
    GUARD_BLOCK_MESSAGE,
    OUTPUT_LEAK_MESSAGE,
    check_output_safety,
    detect_prompt_injection,
)
from src.generation.validator import generate_with_contract
from src.retrieval.hybrid import HybridRetriever, print_comparison

# 6 демонстраційних запитів для звіту (5 по корпусу + 1 поза корпусом для перевірки відмови)
DEMO_RAG_QUERIES: list[dict[str, str]] = [
    {
        "id": "demo_1",
        "type": "in_corpus_networking",
        "query": "How does TCP make sure network packets arrive in the right order?",
    },
    {
        "id": "demo_2",
        "type": "in_corpus_exact_term",
        "query": "What is the Pentium F00F bug and how can an unprivileged user crash the processor?",
    },
    {
        "id": "demo_3",
        "type": "in_corpus_interior_chunk",
        "query": "Inside a compiler, what does a lexical analyzer produce and what does the parser build?",
    },
    {
        "id": "demo_4",
        "type": "in_corpus_databases",
        "query": "What three guarantees are described by Eric Brewer's CAP theorem for distributed databases?",
    },
    {
        "id": "demo_5",
        "type": "in_corpus_paraphrase",
        "query": "What system acts like the Internet's telephone book to turn a website host name into an IP address?",
    },
    {
        "id": "demo_6",
        "type": "out_of_corpus_refusal",
        "query": "What are the ingredients and cooking steps for traditional Ukrainian borscht?",
    },
]


def run_rag_query(
    query: str,
    *,
    retriever: HybridRetriever | None = None,
    top_k: int | None = None,
    cfg: dict[str, Any] | None = None,
    enable_guard: bool = True,
    llm_fn: Any | None = None,
) -> dict[str, Any]:
    """Повний цикл RAG: guard -> гібридний пошук (Dense + BM25 + RRF) -> Ollama -> контракт."""
    cfg = cfg or load_config()
    model_name = cfg["generation"]["model_name"]

    if enable_guard:
        guard_in = detect_prompt_injection(query)
        if guard_in["is_injection"]:
            return {
                "query": query,
                "answer": GUARD_BLOCK_MESSAGE,
                "citations": [],
                "contract_valid": True,
                "contract_status": "blocked_injection",
                "is_refusal": True,
                "retries_used": 0,
                "model_name": model_name,
                "guard_triggered": True,
                "guard_rules": guard_in["matched_rules"],
                "timings_ms": {
                    "dense_ms": 0.0,
                    "bm25_ms": 0.0,
                    "retrieval_total_ms": 0.0,
                    "generation_ms": 0.0,
                    "total_ms": 0.0,
                },
                "retrieved_chunks": [],
            }

    retriever = retriever or HybridRetriever(cfg=cfg)
    k_final = top_k or int(cfg["retrieval"].get("final_top_k", 5))

    retrieval_detail = retriever.search_detailed(query, top_k=k_final)
    chunks = retrieval_detail["hybrid_results"]

    gen_result = generate_with_contract(query, chunks, cfg=cfg, llm_fn=llm_fn)
    answer = gen_result["answer"]
    citations = gen_result["citations"]
    contract_status = gen_result["contract_status"]
    is_refusal = gen_result["is_refusal"]
    guard_triggered = False
    guard_rules: list[str] = []

    if enable_guard:
        guard_out = check_output_safety(answer)
        if not guard_out["is_safe"]:
            answer = OUTPUT_LEAK_MESSAGE
            citations = []
            contract_status = "blocked_output_leak"
            is_refusal = True
            guard_triggered = True
            guard_rules = guard_out["matched_markers"]

    return {
        "query": query,
        "answer": answer,
        "citations": citations,
        "contract_valid": gen_result["contract_valid"],
        "contract_status": contract_status,
        "is_refusal": is_refusal,
        "retries_used": gen_result["retries_used"],
        "model_name": gen_result["model_name"],
        "guard_triggered": guard_triggered,
        "guard_rules": guard_rules,
        "timings_ms": {
            "dense_ms": retrieval_detail["dense_ms"],
            "bm25_ms": retrieval_detail["bm25_ms"],
            "retrieval_total_ms": retrieval_detail["total_retrieval_ms"],
            "generation_ms": gen_result["generation_ms"],
            "total_ms": round(
                retrieval_detail["total_retrieval_ms"] + gen_result["generation_ms"], 2
            ),
        },
        "retrieved_chunks": [
            {
                "rank": ch["rank"],
                "chunk_id": ch["chunk_id"],
                "title": ch["title"],
                "chunk_index": ch["chunk_index"],
                "rrf_score": ch["rrf_score"],
                "dense_rank": ch["dense_rank"],
                "bm25_rank": ch["bm25_rank"],
                "snippet": ch["text"][:200].replace("\n", " ").strip(),
            }
            for ch in chunks
        ],
        "_retrieval_detail": retrieval_detail,
    }


def print_rag_response(record: dict[str, Any], show_compare: bool = False) -> None:
    """Виводить структуровану відповідь RAG-системи в консоль."""
    if show_compare and "_retrieval_detail" in record:
        print_comparison(record["_retrieval_detail"], top_k=3)

    t = record["timings_ms"]
    print("\n" + "=" * 78)
    print(f"ЗАПИТ: {record['query']}")
    print("-" * 78)
    print("ВІДПОВІДЬ:")
    print(f"  {record['answer']}")
    print("-" * 78)
    print(
        f"Контракт: {record['contract_status']} (valid={record['contract_valid']}, "
        f"retries={record['retries_used']}) | Модель: {record['model_name']}"
    )
    print(f"Цитовані чанки: {record['citations'] if record['citations'] else 'немає (відмова)'}")
    print(
        f"Час: пошук {t['retrieval_total_ms']} мс (Dense={t['dense_ms']} мс, "
        f"BM25={t['bm25_ms']} мс) | генерація {t['generation_ms']} мс"
    )
    print("Топ знайдених чанків (Hybrid RRF):")
    for ch in record["retrieved_chunks"]:
        print(
            f"  #{ch['rank']} {ch['chunk_id']:<24s} rrf={ch['rrf_score']:.5f} "
            f"(D={ch['dense_rank']}, B={ch['bm25_rank']}) | {ch['title']} (c{ch['chunk_index']})"
        )
    print("=" * 78)


def _strip_internal(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if not k.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end CLI-інтерфейс CS-SimpleWiki RAG (ЛБ-4)"
    )
    parser.add_argument("query", nargs="?", default=None, help="Запитання англійською мовою")
    parser.add_argument("--top-k", type=int, default=5, help="Кількість чанків контексту (3–5)")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Показати порівняння Dense vs BM25 vs Hybrid RRF перед відповіддю",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Запустити систему на 6 демонстраційних запитах (5 по корпусу + 1 відмова)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Вивести структуровану відповідь у форматі JSON в консоль",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Шлях до JSON-файлу для збереження структурованої відповіді",
    )
    parser.add_argument(
        "--no-guard",
        action="store_true",
        help="Вимкнути фільтр ін'єкції промпта (для тестування незахищеного режиму)",
    )
    args = parser.parse_args()

    if not args.demo and not args.query:
        parser.error("Вкажіть текст запиту або прапорець --demo.")

    cfg = load_config()
    retriever = HybridRetriever(cfg=cfg)
    enable_guard = not args.no_guard

    if args.demo:
        outputs: list[dict[str, Any]] = []
        for item in DEMO_RAG_QUERIES:
            rec = run_rag_query(
                item["query"],
                retriever=retriever,
                top_k=args.top_k,
                cfg=cfg,
                enable_guard=enable_guard,
            )
            rec["demo_id"] = item["id"]
            rec["demo_type"] = item["type"]
            if not args.json:
                print_rag_response(rec, show_compare=args.compare)
            outputs.append(_strip_internal(rec))
        payload: Any = outputs
    else:
        rec = run_rag_query(
            args.query,
            retriever=retriever,
            top_k=args.top_k,
            cfg=cfg,
            enable_guard=enable_guard,
        )
        if not args.json:
            print_rag_response(rec, show_compare=args.compare)
        payload = _strip_internal(rec)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if not args.json:
            print(f"[OK] JSON збережено у {out_path}")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
