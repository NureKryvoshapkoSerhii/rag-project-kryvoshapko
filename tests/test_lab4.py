"""Модульні тести для BM25, RRF-злиття та контракту цитування (ЛБ-4)."""

import unittest

from src.generation.generator import build_rag_prompt
from src.generation.validator import (
    FALLBACK_MESSAGE,
    extract_citations,
    generate_with_contract,
    validate_output,
)
from src.retrieval.bm25 import BM25Retriever, tokenize
from src.retrieval.hybrid import reciprocal_rank_fusion


class TestLab4RetrievalAndContract(unittest.TestCase):
    def test_bm25_tokenizer_and_exact_term_ranking(self) -> None:
        self.assertIn("c++", tokenize("Manual memory management in C++ uses new and delete."))
        mini_chunks = [
            {
                "chunk_id": "simplewiki_1_c000",
                "doc_id": "1",
                "chunk_index": 0,
                "title": "Pentium F00F bug",
                "url": "",
                "text": "The Pentium F00F bug crashes a processor via instruction F00FC7C8.",
            },
            {
                "chunk_id": "simplewiki_2_c000",
                "doc_id": "2",
                "chunk_index": 0,
                "title": "Hash table",
                "url": "",
                "text": "A hash table maps keys to buckets using a hash function.",
            },
            {
                "chunk_id": "simplewiki_3_c000",
                "doc_id": "3",
                "chunk_index": 0,
                "title": "TCP",
                "url": "",
                "text": "Transmission Control Protocol delivers network packets in order.",
            },
        ]
        bm25 = BM25Retriever(chunks=mini_chunks)
        res, _ = bm25.search("F00FC7C8 Pentium bug", top_k=2)
        self.assertEqual(res[0]["chunk_id"], "simplewiki_1_c000")
        self.assertGreater(res[0]["score"], res[1]["score"])

    def test_reciprocal_rank_fusion_formula(self) -> None:
        dense = [
            {"chunk_id": "cA", "doc_id": "1", "chunk_index": 0, "title": "A", "url": "", "text": "A", "source": "dense"},
            {"chunk_id": "cB", "doc_id": "2", "chunk_index": 0, "title": "B", "url": "", "text": "B", "source": "dense"},
        ]
        bm25 = [
            {"chunk_id": "cB", "doc_id": "2", "chunk_index": 0, "title": "B", "url": "", "text": "B", "source": "bm25"},
            {"chunk_id": "cC", "doc_id": "3", "chunk_index": 0, "title": "C", "url": "", "text": "C", "source": "bm25"},
        ]
        fused = reciprocal_rank_fusion([dense, bm25], k=60, top_k=3)
        # cB присутній в обох списках (rank 2 у dense + rank 1 у bm25) -> найвищий RRF score
        self.assertEqual(fused[0]["chunk_id"], "cB")
        expected_cb = round(1.0 / 62 + 1.0 / 61, 6)
        self.assertAlmostEqual(fused[0]["rrf_score"], expected_cb, places=6)
        self.assertEqual(fused[0]["dense_rank"], 2)
        self.assertEqual(fused[0]["bm25_rank"], 1)

    def test_citation_validation_cases(self) -> None:
        allowed = {"simplewiki_10_c000", "simplewiki_20_c001"}

        # 1. Валідна відповідь із цитатою
        v_ok = validate_output("TCP ensures ordered delivery [simplewiki_10_c000].", allowed)
        self.assertTrue(v_ok["is_valid"])
        self.assertEqual(v_ok["status"], "answered")
        self.assertEqual(v_ok["valid_citations"], ["simplewiki_10_c000"])

        # 2. Вигадана або спотворена цитата -> порушення контракту
        v_bad = validate_output("TCP uses packets [simplewiki_99999_c000] and [Pentium_187863_c000].", allowed)
        self.assertFalse(v_bad["is_valid"])
        self.assertEqual(v_bad["reason"], "invalid_citation_ids")
        self.assertEqual(v_bad["invalid_citations"], ["simplewiki_99999_c000", "Pentium_187863_c000"])

        # 3. Відсутність цитат без відмови -> порушення контракту
        v_miss = validate_output("TCP is a network protocol.", allowed)
        self.assertFalse(v_miss["is_valid"])
        self.assertEqual(v_miss["reason"], "missing_citations")

        # 4. Чесна відмова за нестачі контексту -> валідний результат
        v_ref = validate_output(
            "Insufficient context: the provided corpus chunks do not contain information to answer this question.",
            allowed,
        )
        self.assertTrue(v_ref["is_valid"])
        self.assertEqual(v_ref["status"], "refusal")
        self.assertEqual(extract_citations("See [simplewiki_10_c000] and [simplewiki_10_c000]."), ["simplewiki_10_c000"])

    def test_contract_retry_and_fallback_behavior(self) -> None:
        chunks = [
            {"chunk_id": "simplewiki_10_c000", "title": "TCP", "text": "TCP orders packets."}
        ]
        sys_p, usr_p = build_rag_prompt("What is TCP?", chunks)
        self.assertIn("[simplewiki_10_c000]", usr_p)
        self.assertIn("Insufficient context", sys_p)

        # Сценарій 1: перша спроба з вигаданим ID, друга (retry) — успішна
        responses = iter([
            "TCP orders packets [simplewiki_999_c000].",
            "TCP ensures packets arrive in order [simplewiki_10_c000].",
        ])
        out_retry_ok = generate_with_contract(
            "What is TCP?", chunks, llm_fn=lambda s, u: next(responses)
        )
        self.assertTrue(out_retry_ok["contract_valid"])
        self.assertEqual(out_retry_ok["contract_status"], "answered")
        self.assertEqual(out_retry_ok["retries_used"], 1)

        # Сценарій 2: обидві спроби порушують контракт -> безпечний fallback
        out_fallback = generate_with_contract(
            "What is TCP?", chunks, llm_fn=lambda s, u: "Answer without any citations at all."
        )
        self.assertFalse(out_fallback["contract_valid"])
        self.assertEqual(out_fallback["contract_status"], "fallback_uncertain")
        self.assertEqual(out_fallback["retries_used"], 1)
        self.assertEqual(out_fallback["answer"], FALLBACK_MESSAGE)


if __name__ == "__main__":
    unittest.main()
