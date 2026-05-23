#!/usr/bin/env python3
"""
Chunk Evaluation Runner
======================
Usage:
    python tests/run_evaluation.py

This script:
  1. Loads articles from tests/testing data.csv
  2. Loads test questions from tests/questions.json
  3. Runs retrieval evaluation across all chunk configurations
  4. Generates plots and a summary table
  5. Suggests the best CHUNK_SIZE / CHUNK_OVERLAP values
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.utils import (
    load_csv_articles,
    load_questions,
    article_to_document,
)
from tests.test_chunking import run_full_evaluation
from tests.visualizer import plot_all, print_summary_table, load_results


def main() -> None:
    # ── Paths ─────────────────────────────────────────────────────────────────
    project_root = Path(__file__).parent.parent
    csv_path = project_root / "tests" / "testing data.csv"
    questions_path = project_root / "tests" / "questions.json"
    results_dir = project_root / "tests" / "results"

    # ── 1. Load data ───────────────────────────────────────────────────────────
    print("=" * 70)
    print("  Loading data...")
    print("=" * 70)

    if not csv_path.exists():
        print(f"  ERROR: CSV file not found at {csv_path}")
        sys.exit(1)

    articles = load_csv_articles(csv_path)
    print(f"  Loaded {len(articles)} articles from CSV")

    # Convert to documents (matching the pipeline's clean_text + article_to_document)
    documents = [article_to_document(a) for a in articles]
    print(f"  Converted to {len(documents)} documents")

    # ── 2. Load questions ───────────────────────────────────────────────────────
    if not questions_path.exists():
        print(f"  ERROR: Questions file not found at {questions_path}")
        sys.exit(1)

    questions = load_questions(questions_path)
    print(f"  Loaded {len(questions)} test questions")

    # ── 3. Create embedder ────────────────────────────────────────────────────
    # NOTE: Change model_name here if you want to test a different embedding model
    # Default: BAAI/bge-m3 (multilingual, 1024-dim) — requires torch >= 2.6
    model_name = "BAAI/bge-m3"

    print(f"\n  Embedding model: {model_name}")
    print("  (Change model_name in tests/run_evaluation.py to test other models)")

    from tests.utils import create_embedder_for_test
    embedder = create_embedder_for_test(model_name=model_name, provider="huggingface")

    # ── 4. Run evaluation ──────────────────────────────────────────────────────
    output = run_full_evaluation(
        documents=documents,
        embedder=embedder,
        questions=questions,
        output_dir=str(results_dir),
        persist_dir=str(project_root / "_eval_chroma"),
    )

    results = output["results"]
    best = output["best_config"]

    # ── 5. Print summary ───────────────────────────────────────────────────────
    print_summary_table(results)

    # ── 6. Generate plots ─────────────────────────────────────────────────────
    plot_all(results, output_dir=results_dir)

    # ── 7. Print recommendation ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  RECOMMENDATION")
    print("=" * 70)
    print(f"""
  Based on Hit@3 (primary metric) and Keyword Match Rate:

    Best config : {best['Name']}
    Hit@1       : {best.get('hit_at_1', 0):.1f}%
    Hit@3       : {best.get('hit_at_3', 0):.1f}%
    Hit@5       : {best.get('hit_at_5', 0):.1f}%
    Hit@10      : {best.get('hit_at_10', 0):.1f}%
    Keyword     : {best.get('keyword_match_rate', 0):.1f}%
    Total chunks: {best.get('total_chunks', 0)}
    Mean size   : {best.get('mean_chunk_size', 0):.0f} chars

  Recommended values for .env:
    CHUNK_SIZE     = {best.get('chunk_size', 650)}
    CHUNK_OVERLAP = {best.get('chunk_overlap', 150)}

  To update .env automatically, run:
    python tests/update_env.py
""")

    # Save best config
    best_config_file = results_dir / "best_config.json"
    with open(best_config_file, "w") as f:
        json.dump(best, f, ensure_ascii=False, indent=2)
    print(f"  Best config saved to: {best_config_file}")


if __name__ == "__main__":
    main()
