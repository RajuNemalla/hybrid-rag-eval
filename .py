"""
Hybrid RAG & Automated Evaluation Pipeline (EN/JA)
--------------------------------------------------
A pure-Python, zero-external-dependency Information Retrieval & RAG evaluation
benchmark designed for portfolio and interview demonstrations.

Features:
  - Bilingual (English + Japanese) tokenization using word tokens + CJK bigrams
  - BM25 (Okapi) lexical retrieval
  - TF-IDF Cosine Similarity retrieval
  - Reciprocal Rank Fusion (RRF) hybrid ranker
  - Automated golden-set evaluation: Precision@K, Recall@K, MRR, and p95 latency
  - Side-by-side comparison table across BM25, TF-IDF, and Hybrid (RRF)

Usage:
  python hybrid_rag_eval.py
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class EvalCase:
    query: str
    relevant_doc_ids: Tuple[str, ...]
    language: str


# ---------------------------------------------------------------------------
# 2. Bilingual (EN/JA) Tokenizer
# ---------------------------------------------------------------------------

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "for",
    "on", "with", "at", "by", "from", "and", "or", "what", "which", "who",
    "how", "does", "do", "can", "it", "be", "as", "that", "this", "what's",
}

_EN_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")


def tokenize(text: str) -> List[str]:
    """Tokenizes English words and Japanese/CJK character bigrams."""
    lower = text.lower()
    tokens: List[str] = []

    for word in _EN_TOKEN_RE.findall(lower):
        if len(word) > 1 and word not in STOP_WORDS:
            tokens.append(word)

    for run in _CJK_RUN_RE.findall(lower):
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])

    return tokens


# ---------------------------------------------------------------------------
# 3. Retrievers: BM25, TF-IDF Cosine, and Hybrid RRF
# ---------------------------------------------------------------------------

class HybridRetriever:
    """In-memory hybrid retriever combining Okapi BM25 and TF-IDF Cosine via RRF."""

    def __init__(self, docs: Sequence[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.k1 = k1
        self.b = b

        self.doc_tokens: List[List[str]] = [tokenize(f"{d.title} {d.text}") for d in self.docs]
        self.doc_freqs: List[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens: List[int] = [len(toks) for toks in self.doc_tokens]
        self.avgdl: float = sum(self.doc_lens) / max(1, len(self.docs))

        # Document frequency across corpus
        self.df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                self.df[term] += 1

        self.n_docs = len(self.docs)

        # Precompute TF-IDF norms for fast cosine similarity
        self.tfidf_norms: List[float] = []
        for freq in self.doc_freqs:
            norm_sq = 0.0
            for term, tf in freq.items():
                w = tf * self._tfidf_idf(term)
                norm_sq += w * w
            self.tfidf_norms.append(math.sqrt(norm_sq) or 1.0)

    def _bm25_idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def _tfidf_idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((self.n_docs + 1.0) / (df + 1.0)) + 1.0

    def search_bm25(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        q_tokens = tokenize(query)
        scores: List[Tuple[str, float]] = []

        for idx, freq in enumerate(self.doc_freqs):
            score = 0.0
            dl = self.doc_lens[idx]
            for term in q_tokens:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                idf = self._bm25_idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scores.append((self.docs[idx].doc_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def search_tfidf(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        q_freq = Counter(tokenize(query))
        q_norm_sq = sum((tf * self._tfidf_idf(t)) ** 2 for t, tf in q_freq.items())
        q_norm = math.sqrt(q_norm_sq) or 1.0

        scores: List[Tuple[str, float]] = []
        for idx, freq in enumerate(self.doc_freqs):
            dot = 0.0
            for term, q_tf in q_freq.items():
                d_tf = freq.get(term, 0)
                if d_tf > 0:
                    idf = self._tfidf_idf(term)
                    dot += (q_tf * idf) * (d_tf * idf)
            cos = dot / (self.tfidf_norms[idx] * q_norm)
            scores.append((self.docs[idx].doc_id, cos))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def search_rrf(
        self, query: str, top_k: int = 3, rrf_k: int = 60, candidate_pool: int = 5
    ) -> List[Tuple[str, float]]:
        """Combines BM25 and TF-IDF rankings using Reciprocal Rank Fusion."""
        bm25_ranked = self.search_bm25(query, top_k=candidate_pool)
        tfidf_ranked = self.search_tfidf(query, top_k=candidate_pool)

        fused: Dict[str, float] = {}
        for rank, (doc_id, _) in enumerate(bm25_ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (doc_id, _) in enumerate(tfidf_ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


# ---------------------------------------------------------------------------
# 4. Evaluation Harness (Precision@K, Recall@K, MRR, p95 Latency)
# ---------------------------------------------------------------------------

def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((p / 100.0) * len(ordered))) - 1))
    return ordered[idx]


def evaluate(
    retriever: HybridRetriever,
    eval_cases: Sequence[EvalCase],
    method: str,
    top_k: int = 3,
) -> Dict[str, float]:
    precisions: List[float] = []
    recalls: List[float] = []
    reciprocal_ranks: List[float] = []
    latencies_ms: List[float] = []

    fn_map = {
        "BM25": retriever.search_bm25,
        "TF-IDF": retriever.search_tfidf,
        "Hybrid RRF": retriever.search_rrf,
    }
    search_fn = fn_map[method]

    for case in eval_cases:
        t0 = time.perf_counter()
        results = search_fn(case.query, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        retrieved_ids = [doc_id for doc_id, _ in results]
        relevant_set = set(case.relevant_doc_ids)

        hits = sum(1 for doc_id in retrieved_ids if doc_id in relevant_set)
        precisions.append(hits / max(1, top_k))
        recalls.append(hits / max(1, len(relevant_set)))

        rr = 0.0
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_set:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return {
        "precision_at_k": sum(precisions) / len(precisions),
        "recall_at_k": sum(recalls) / len(recalls),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "p95_ms": percentile(latencies_ms, 95),
    }


# ---------------------------------------------------------------------------
# 5. Sample Bilingual Corpus & Golden Evaluation Set
# ---------------------------------------------------------------------------

SAMPLE_CORPUS: List[Document] = [
    Document(
        "doc-sla",
        "API SLA Policy",
        "Monthly API uptime target is 99.9% excluding scheduled maintenance windows. "
        "Health checks run every 60 seconds across regional endpoints.",
    ),
    Document(
        "doc-maint-ja",
        "計画メンテナンス規定",
        "計画メンテナンスには少なくとも24時間前の通知が必要です。"
        "緊急セキュリティパッチは最大2時間のサービス停止が許容されます。",
    ),
    Document(
        "doc-sec",
        "Security & Key Rotation",
        "All API keys must be stored in environment variables and rotated every 90 days. "
        "PII must be masked prior to logging.",
    ),
    Document(
        "doc-rag",
        "RAG Grounding Spec",
        "Every factual claim must include an inline citation referencing the retrieved chunk. "
        "If retrieval scores fall below the safety threshold, the assistant must refuse to guess.",
    ),
    Document(
        "doc-incident",
        "Incident Response Tiers",
        "Severity-1 production outages receive a 15-minute initial response target 24/7. "
        "Severity-2 issues receive a response within 2 business hours.",
    ),
    Document(
        "doc-deploy-ja",
        "本番デプロイ手順",
        "本番環境へのデプロイはCIテストとコードレビューの承認後にのみ実行できます。"
        "ロールバック手順はリリース前に必ず確認してください。",
    ),
]

GOLDEN_EVAL_SET: List[EvalCase] = [
    EvalCase("What is the monthly API uptime target?", ("doc-sla",), "en"),
    EvalCase("How often must API keys be rotated?", ("doc-sec",), "en"),
    EvalCase("What should happen if retrieval scores are too low?", ("doc-rag",), "en"),
    EvalCase("Severity-1 outage response time SLA", ("doc-incident",), "en"),
    EvalCase("計画メンテナンスの通知期限は？", ("doc-maint-ja",), "ja"),
    EvalCase("本番デプロイの前に必要な承認は？", ("doc-deploy-ja",), "ja"),
]


def main() -> None:
    top_k = 3
    retriever = HybridRetriever(SAMPLE_CORPUS)

    print("=" * 72)
    print(f"Hybrid RAG Evaluation Benchmark  |  Docs: {len(SAMPLE_CORPUS)}  |  Queries: {len(GOLDEN_EVAL_SET)}  |  K={top_k}")
    print("=" * 72)
    print(f"{'Method':<14} {'Precision@K':>12} {'Recall@K':>10} {'MRR':>8} {'p95 Latency':>14}")
    print("-" * 72)

    for method in ("BM25", "TF-IDF", "Hybrid RRF"):
        metrics = evaluate(retriever, GOLDEN_EVAL_SET, method=method, top_k=top_k)
        print(
            f"{method:<14} "
            f"{metrics['precision_at_k']:>12.3f} "
            f"{metrics['recall_at_k']:>10.3f} "
            f"{metrics['mrr']:>8.3f} "
            f"{metrics['p95_ms']:>11.3f} ms"
        )

    print("-" * 72)
    sample_q = "計画メンテナンスとAPI稼働率"
    print(f"\nDemo Hybrid RRF Query: {sample_q}")
    for rank, (doc_id, score) in enumerate(retriever.search_rrf(sample_q, top_k=3), start=1):
        print(f"  {rank}. {doc_id:<14} rrf_score={score:.4f}")


if __name__ == "__main__":
    main()
