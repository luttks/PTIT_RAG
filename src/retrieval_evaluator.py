import math
from typing import Any


def deduplicate_by_article_id(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_ids: set[int] = set()
    unique_results: list[dict[str, Any]] = []

    for item in results:
        article_id = int(item["metadata"]["id"])

        if article_id in seen_ids:
            continue

        seen_ids.add(article_id)
        unique_results.append(item)

    return unique_results


def hit_at_k(results: list[dict[str, Any]], ground_truth_ids: set[int]) -> float:
    for item in results:
        if int(item["metadata"]["id"]) in ground_truth_ids:
            return 1.0
    return 0.0


def recall_at_k(results: list[dict[str, Any]], ground_truth_ids: set[int]) -> float:
    retrieved_ids = {int(item["metadata"]["id"]) for item in results}
    hits = retrieved_ids.intersection(ground_truth_ids)

    return len(hits) / len(ground_truth_ids) if ground_truth_ids else 0.0


def mrr(results: list[dict[str, Any]], ground_truth_ids: set[int]) -> float:
    for rank, item in enumerate(results, start=1):
        if int(item["metadata"]["id"]) in ground_truth_ids:
            return 1.0 / rank

    return 0.0


def average_precision(
    results: list[dict[str, Any]],
    ground_truth_ids: set[int],
) -> float:
    hits = 0
    precision_sum = 0.0
    matched_ids: set[int] = set()

    for rank, item in enumerate(results, start=1):
        article_id = int(item["metadata"]["id"])

        if article_id in ground_truth_ids and article_id not in matched_ids:
            hits += 1
            matched_ids.add(article_id)
            precision_sum += hits / rank

    return precision_sum / len(ground_truth_ids) if ground_truth_ids else 0.0


def ndcg_at_k(results: list[dict[str, Any]], ground_truth_ids: set[int]) -> float:
    dcg = 0.0
    matched_ids: set[int] = set()

    for rank, item in enumerate(results, start=1):
        article_id = int(item["metadata"]["id"])

        relevance = 0.0
        if article_id in ground_truth_ids and article_id not in matched_ids:
            relevance = 1.0
            matched_ids.add(article_id)

        dcg += relevance / math.log2(rank + 1)

    ideal_hits = min(len(ground_truth_ids), len(results))
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(
    query: str,
    results: list[dict[str, Any]],
    ground_truth_ids: set[int],
) -> dict[str, float | str]:
    unique_results = deduplicate_by_article_id(results)
    similarities = [item["similarity"] for item in unique_results]

    return {
        "query": query,
        "hit_at_k": hit_at_k(unique_results, ground_truth_ids),
        "recall_at_k": recall_at_k(unique_results, ground_truth_ids),
        "mrr": mrr(unique_results, ground_truth_ids),
        "map": average_precision(unique_results, ground_truth_ids),
        "ndcg_at_k": ndcg_at_k(unique_results, ground_truth_ids),
        "max_similarity": max(similarities) if similarities else 0.0,
        "min_similarity": min(similarities) if similarities else 0.0,
        "avg_similarity": sum(similarities) / len(similarities) if similarities else 0.0,
        "unique_results": float(len(unique_results)),
    }