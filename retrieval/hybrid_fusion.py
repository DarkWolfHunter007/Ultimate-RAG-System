from typing import Any


def fuse_rrf(
    dense_results: list[dict[str, Any]],
    sparse_results: list[dict[str, Any]],
    alpha: float = 0.5,
    k: int = 60
) -> list[dict[str, Any]]:
    """
    Reciprocal Rank Fusion (RRF) with hybrid score weighting.
    alpha = 1.0 -> Dense (vector) primary
    alpha = 0.0 -> Sparse (BM25) primary
    """
    fused_scores: dict[str, dict[str, Any]] = {}

    for results, weight, label in ((dense_results, alpha, "dense_rank"),
                                  (sparse_results, 1 - alpha, "sparse_rank")):
        if weight <= 0:
            continue
        for position, item in enumerate(results, 1):
            rank = item.get("variant_rank", position)
            entry = fused_scores.setdefault(item["chunk_id"], {
                "chunk_id": item["chunk_id"], "content": item["content"],
                "metadata": item["metadata"], "rrf_score": 0.0,
                "dense_rank": None, "sparse_rank": None,
            })
            entry["rrf_score"] += weight / (k + rank)
            entry[label] = min(entry[label] or rank, rank)

    fused_list = list(fused_scores.values())
    if fused_list:
        max_s = max(x["rrf_score"] for x in fused_list)
        for x in fused_list:
            x["score"] = round(float(x["rrf_score"] / max_s), 4) if max_s > 0 else 0.0

    fused_list.sort(key=lambda x: x["score"], reverse=True)
    return fused_list


def _features(text):
    text = text.lower()
    return set(text.split()), {text[i:i+3] for i in range(len(text)-2)}


def _jaccard(a, b):
    shared = len(a & b)
    return shared / (len(a) + len(b) - shared) if shared else 0.0


def apply_mmr(candidates: list[dict[str, Any]], top_n: int = 5,
              mmr_lambda: float = 0.5) -> list[dict[str, Any]]:
    """Cache features per request and compare only with the newest selected passage."""
    if top_n <= 0:
        return []
    if len(candidates) <= top_n or mmr_lambda == 1:
        return candidates[:top_n]

    relevance = [c["score"] for c in candidates]
    if all("rerank_score" in c for c in candidates):
        # The cross-encoder may return logits. Preserve its ordering during diversity selection.
        values = [float(c["rerank_score"]) for c in candidates]
        low, high = min(values), max(values)
        if high > low:
            relevance = [(v - low) / (high - low) for v in values]

    features = [_features(c["content"]) for c in candidates]
    remaining = list(range(1, len(candidates)))
    selected = [0]
    redundancy = [0.0] * len(candidates)
    while len(selected) < top_n:
        words, grams = features[selected[-1]]
        for i in remaining:
            other_words, other_grams = features[i]
            overlap = 0.5 * (_jaccard(words, other_words) + _jaccard(grams, other_grams))
            redundancy[i] = max(redundancy[i], overlap)
        best = max(remaining, key=lambda i: mmr_lambda * relevance[i] - (1 - mmr_lambda) * redundancy[i])
        remaining.remove(best)
        selected.append(best)
    return [candidates[i] for i in selected]
