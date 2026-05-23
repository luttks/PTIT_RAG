"""Main evaluation engine for chunking configurations.

This module runs retrieval experiments across multiple chunk configurations,
computes Hit@K, keyword match rates, and chunk quality metrics, then returns
structured results for plotting.
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from src.embedder import BaseEmbedder
from src.vector_db import ChromaVectorDB

from tests.utils import (
    CHUNK_CONFIGS,
    build_chunks,
    create_embedder_for_test,
    index_chunks,
    load_questions,
)


# ──────────────────────────────────────────────────────────────────────────────
#  Evaluation metrics
# ──────────────────────────────────────────────────────────────────────────────

def compute_hit_at_k(
    retrieved_doc_ids: list[str],
    expected_doc_id: str,
    k: int,
) -> bool:
    """Return True if expected_doc_id appears in the top-k results."""
    top_k_ids = [r.get("metadata", {}).get("id") for r in retrieved_doc_ids[:k]]
    return str(expected_doc_id) in [str(i) for i in top_k_ids]


def compute_keyword_match(
    retrieved_chunks: list[dict[str, Any]],
    keywords: list[str],
    k: int = 3,
) -> float:
    """Fraction of keywords found in at least one of the top-k retrieved chunks."""
    if not keywords:
        return 1.0

    texts = [r.get("text", "") for r in retrieved_chunks[:k]]
    joined = " ".join(texts).lower()

    matched = sum(
        1 for kw in keywords if kw.lower() in joined
    )
    return matched / len(keywords)


def compute_chunk_quality_metrics(chunks: list) -> dict[str, Any]:
    """Compute per-chunk statistics for quality assessment."""
    if not chunks:
        return {}

    sizes = [len(c.text) for c in chunks]

    # Duplicate ratio: how many chunks are near-identical (overlap effect)
    texts = [c.text for c in chunks]
    unique_texts = len(set(texts))
    dup_ratio = 1 - (unique_texts / len(texts)) if chunks else 0

    # Title preservation: how many chunks start with "# " or contain title
    title_preserved = sum(
        1 for c in chunks if "# " in c.text or c.metadata.get("title", "")[:20] in c.text
    )
    title_preserved_ratio = title_preserved / len(chunks) if chunks else 0

    # Chunk size statistics
    mean_size = np.mean(sizes)
    std_size = np.std(sizes)
    min_size = np.min(sizes)
    max_size = np.max(sizes)

    return {
        "total_chunks": len(chunks),
        "mean_chunk_size": round(float(mean_size), 1),
        "std_chunk_size": round(float(std_size), 1),
        "min_chunk_size": int(min_size),
        "max_chunk_size": int(max_size),
        "duplicate_ratio": round(float(dup_ratio), 4),
        "title_preserved_ratio": round(float(title_preserved_ratio), 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Single-config evaluator
# ──────────────────────────────────────────────────────────────────────────────

class ChunkEvaluator:
    """Evaluate a single chunk configuration."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        embedder: BaseEmbedder,
        questions: list[dict[str, Any]],
        persist_dir: str = "./_eval_chroma",
        collection_suffix: str = "",
    ) -> None:
        self.documents = documents
        self.embedder = embedder
        self.questions = questions
        self.persist_dir = Path(persist_dir)
        self.collection_suffix = collection_suffix

    def evaluate(
        self,
        chunk_size: int,
        chunk_overlap: int,
        top_ks: list[int] = [1, 3, 5, 10],
    ) -> dict[str, Any]:
        """Run full evaluation for a single chunk configuration."""
        # ── 1. Chunk documents ────────────────────────────────────────────────
        chunks = build_chunks(self.documents, chunk_size, chunk_overlap)

        # ── 2. Embed chunks ───────────────────────────────────────────────────
        chunk_texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_texts(chunk_texts)

        # ── 3. Index into ChromaDB ────────────────────────────────────────────
        collection_name = f"eval_{chunk_size}_{chunk_overlap}{self.collection_suffix}"
        db = index_chunks(
            chunks=chunks,
            embeddings=embeddings,
            persist_path=str(self.persist_dir / collection_name),
            collection_name=collection_name,
        )

        # ── 4. Retrieve & evaluate each question ──────────────────────────────
        hit_at_k: dict[int, list[bool]] = {k: [] for k in top_ks}
        keyword_matches: list[float] = []

        for q in tqdm(self.questions, desc=f"  Evaluating (size={chunk_size})", leave=False):
            query = q["question"]
            expected_id = str(q["expected_doc_id"])
            keywords = q.get("keywords", [])

            # Embed query
            q_emb = self.embedder.embed_query(query)

            # Retrieve top_k results
            results = db.query(
                query_embedding=q_emb,
                top_k=max(top_ks),
                score_threshold=None,
            )

            # Hit@K
            for k in top_ks:
                hit_at_k[k].append(compute_hit_at_k(results, expected_id, k))

            # Keyword match
            keyword_matches.append(compute_keyword_match(results, keywords, k=3))

        # ── 5. Compute aggregate metrics ───────────────────────────────────────
        metrics = {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "total_chunks": len(chunks),
            "total_questions": len(self.questions),
        }

        for k in top_ks:
            metrics[f"hit_at_{k}"] = round(np.mean(hit_at_k[k]) * 100, 2)

        metrics["keyword_match_rate"] = round(np.mean(keyword_matches) * 100, 2)

        # Chunk quality
        quality = compute_chunk_quality_metrics(chunks)
        metrics.update(quality)

        return metrics


# ──────────────────────────────────────────────────────────────────────────────
#  Multi-config runner
# ──────────────────────────────────────────────────────────────────────────────

def run_full_evaluation(
    documents: list[dict[str, Any]],
    embedder: BaseEmbedder,
    questions: list[dict[str, Any]],
    output_dir: str = "./tests/results",
    persist_dir: str = "./_eval_chroma",
) -> dict[str, Any]:
    """Run evaluation across all CHUNK_CONFIGS and return summary results."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Clean up previous runs
    if Path(persist_dir).exists():
        shutil.rmtree(persist_dir)
    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    evaluator = ChunkEvaluator(
        documents=documents,
        embedder=embedder,
        questions=questions,
        persist_dir=persist_dir,
    )

    all_results: list[dict[str, Any]] = []

    print("\n" + "=" * 70)
    print("  CHUNK EVALUATION SUITE")
    print("=" * 70)

    for cfg in CHUNK_CONFIGS:
        name = cfg["name"]
        chunk_size = cfg["chunk_size"]
        chunk_overlap = cfg["chunk_overlap"]

        print(f"\n  Config: {name}")
        print(f"  chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")

        metrics = evaluator.evaluate(chunk_size, chunk_overlap)

        # Format output
        result = {"Name": name, **metrics}
        all_results.append(result)

        # Print summary
        print(f"  ─────────────────────────────────────────")
        print(f"  Hit@1:     {metrics.get('hit_at_1', 0):.1f}%")
        print(f"  Hit@3:     {metrics.get('hit_at_3', 0):.1f}%")
        print(f"  Hit@5:     {metrics.get('hit_at_5', 0):.1f}%")
        print(f"  Hit@10:    {metrics.get('hit_at_10', 0):.1f}%")
        print(f"  Keyword:   {metrics.get('keyword_match_rate', 0):.1f}%")
        print(f"  Chunks:   {metrics.get('total_chunks', 0)}")
        print(f"  Mean size: {metrics.get('mean_chunk_size', 0):.0f} chars")
        print(f"  Title %:   {metrics.get('title_preserved_ratio', 0)*100:.1f}%")

    # Save results
    results_file = output_path / "chunk_evaluation_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n  Results saved to: {results_file}")

    # Best config
    best = max(all_results, key=lambda r: r.get("hit_at_3", 0))
    print(f"\n  BEST CONFIG: {best['Name']}")
    print(f"  Hit@3 = {best.get('hit_at_3', 0):.1f}%")

    return {
        "results": all_results,
        "best_config": best,
        "results_file": str(results_file),
    }
