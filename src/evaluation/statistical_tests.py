"""Retrieval and paired comparison measures for the thesis benchmark."""

from __future__ import annotations

import math


def retrieval_metrics(ranked: list[str], relevant: set[str], k: int = 5,
                      depth: int = 100) -> dict[str, float]:
    """Recall@k, average precision and NDCG at depth (binary qrels)."""
    if not relevant:
        raise ValueError("at least one relevant passage is required")
    top = ranked[:depth]
    hits = 0
    ap = 0.0
    dcg = 0.0
    for rank, did in enumerate(top, 1):
        if did in relevant:
            hits += 1
            ap += hits / rank
            dcg += 1 / math.log2(rank + 1)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), depth) + 1))
    return {f"recall_at_{k}": len(relevant.intersection(ranked[:k])) / len(relevant),
            f"map_at_{depth}": ap / min(len(relevant), depth),
            f"ndcg_at_{depth}": dcg / ideal if ideal else 0.0}


def exact_mcnemar(left: list[bool], right: list[bool]) -> dict:
    """Two-sided exact binomial McNemar test on paired binary outcomes."""
    if len(left) != len(right):
        raise ValueError("paired outcomes need equal lengths")
    b = sum(a and not c for a, c in zip(left, right))
    c = sum(c and not a for a, c in zip(left, right))
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n) if n else 1.0
    return {"left_only": b, "right_only": c, "discordant": n, "p_two_sided": p}
