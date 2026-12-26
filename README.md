Hybrid RAG & Automated Evaluation Pipeline (EN/JA)

A zero-dependency, pure-Python Information Retrieval and RAG evaluation benchmark implementing Okapi BM25, TF-IDF Cosine Similarity, and Reciprocal Rank Fusion (RRF) with bilingual (English + Japanese) tokenization.

Why I Built This

Many RAG demos only wrap an LLM API call without measuring retrieval quality. This project isolates the retrieval layer and benchmarks ranking methods against a golden evaluation set using standard IR metrics (Precision@K, Recall@K, MRR, and p95 latency).

Key Features

Bilingual Tokenizer (EN/JA): Combines stop-word-filtered alphanumeric tokens for English with character bigrams for Japanese/CJK text—no heavy NLP libraries required.

Okapi BM25 Retriever: Tunable k1 and b parameters with smoothed IDF and document-length normalization.

TF-IDF Cosine Similarity: Precomputed document norms for fast vector-space scoring.

Reciprocal Rank Fusion (RRF): Combines lexical rankings (score = sum(1 / (k + rank))) to improve robustness across exact-match and semantic overlap.

Automated Evaluation Harness: Reports Precision@K, Recall@K, MRR, and p95 latency (ms) side-by-side.

Quick Start

python hybrid_rag_eval.py


Requires Python 3.9+ (standard library only).

Next Steps / Roadmap

Load custom .txt / .csv corpora and larger golden eval sets

Add dense embedding retrieval (sentence-transformers or Gemini embeddings) to compare Lexical vs. Dense vs. Hybrid

Export evaluation metrics as JSON/CSV for experiment tracking
