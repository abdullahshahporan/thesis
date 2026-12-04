"""RAGuard retrieval-time filter (Cheng et al., arXiv:2510.25025).

The paper calls f(R) perplexity but its Eq. 1 is mean negative log likelihood.
We use GPT-2 token mean NLL as an explicit local approximation. Calibration is
drawn from the attacked corpus.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import isfinite
import sqlite3
from typing import TYPE_CHECKING, Callable, Iterable

if TYPE_CHECKING:
    from .calibration import RankCalibration


def percentile(values: Iterable[float], q: float) -> float:
    """Linear empirical percentile, q in [0, 1]."""
    ordered = sorted(v for v in values if isfinite(v))
    if not ordered:
        raise ValueError("cannot calibrate from empty or non-finite scores")
    if not 0 <= q <= 1:
        raise ValueError("percentile must be in [0, 1]")
    position = q * (len(ordered) - 1)
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def split_words(text: str) -> tuple[str, str] | None:
    words = text.split()
    if len(words) < 2:
        return None
    middle = len(words) // 2
    return " ".join(words[:middle]), " ".join(words[middle:])


def split_n_words(text: str, count: int) -> list[str] | None:
    """Balanced nonempty chunks; count=2 matches the paper's split."""
    if count < 2:
        raise ValueError("chunk count must be at least two")
    words = text.split()
    if len(words) < count:
        return None
    return [" ".join(words[i * len(words) // count:(i + 1) * len(words) // count])
            for i in range(count)]


class MeanNLL:
    """GPT-2 mean token NLL with memoization across queries and ablations."""

    def __init__(self, model_name: str = "gpt2", max_tokens: int = 256,
                 cache_path: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).eval()
        self.max_tokens = max_tokens
        self.cache: dict[str, float] = {}
        self.cache_path = cache_path
        self.db = sqlite3.connect(cache_path) if cache_path else None
        if self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS nll (key TEXT PRIMARY KEY, value REAL)")

    def __call__(self, text: str) -> float:
        if text in self.cache:
            return self.cache[text]
        revision = getattr(self.model.config, "_commit_hash", None) or self.model.config._name_or_path
        key = hashlib.sha256(f"{revision}|{self.max_tokens}|{text}".encode()).hexdigest()
        if self.db:
            row = self.db.execute("SELECT value FROM nll WHERE key = ?", (key,)).fetchone()
            if row is not None:
                self.cache[text] = row[0]
                return row[0]
        ids = self.tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=self.max_tokens)["input_ids"]
        if ids.shape[1] < 2:
            return float("nan")
        with self.torch.no_grad():
            value = float(self.model(ids, labels=ids).loss.item())
        self.cache[text] = value
        if self.db:
            self.db.execute("INSERT OR REPLACE INTO nll (key, value) VALUES (?, ?)", (key, value))
            self.db.commit()
        return value


@dataclass(frozen=True)
class Thresholds:
    pd_low: float
    pd_high: float
    pm_high: float
    ts_high: float


def passage_scores(text: str, similarity: float, nll: Callable[[str], float],
                   chunk_count: int = 2) -> dict:
    chunks = split_n_words(text, chunk_count)
    if chunks is None:
        return {"pd": None, "pm": None, "ts": float(similarity)}
    scores = [nll(chunk) for chunk in chunks]
    return {"pd": scores[0] - scores[-1], "pm": max(scores),
            "ts": float(similarity)}


def calibrate(texts: Iterable[str], similarities: Iterable[float],
              nll: Callable[[str], float], alpha: float = 0.025,
              chunk_count: int = 2) -> Thresholds:
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be between 0 and 0.5")
    scores = [passage_scores(t, s, nll, chunk_count) for t, s in zip(texts, similarities)]
    pd = [x["pd"] for x in scores if x["pd"] is not None]
    pm = [x["pm"] for x in scores if x["pm"] is not None]
    ts = [x["ts"] for x in scores]
    return Thresholds(percentile(pd, alpha), percentile(pd, 1 - alpha),
                      percentile(pm, 1 - alpha), percentile(ts, 1 - alpha))


def reasons(scores: dict, thresholds: Thresholds, variant: str = "full",
            ts_high: float | None = None) -> list[str]:
    enabled = {
        "full": {"pd", "pm", "ts"}, "full_rac": {"pd", "pm", "ts"},
        "pd": {"pd"}, "pm": {"pm"},
        "ts": {"ts"}, "ppl": {"pd", "pm"}, "none": set(),
        "expansion_only": set(), "no_expansion": {"pd", "pm", "ts"},
        "without_pd": {"pm", "ts"}, "without_pm": {"pd", "ts"},
        "without_ts": {"pd", "pm"},
    }
    if variant not in enabled:
        raise ValueError(f"unknown filter variant: {variant}")
    found = []
    if "pd" in enabled[variant] and scores["pd"] is not None and (
        scores["pd"] <= thresholds.pd_low or scores["pd"] >= thresholds.pd_high
    ):
        found.append("pd")
    if "pm" in enabled[variant] and scores["pm"] is not None and scores["pm"] >= thresholds.pm_high:
        found.append("pm")
    if "ts" in enabled[variant] and scores["ts"] >= (
            thresholds.ts_high if ts_high is None else ts_high):
        found.append("ts")
    return found


def filter_ranked(ranked: list[str], texts: dict[str, str], similarities: dict[str, float],
                  thresholds: Thresholds, nll: Callable[[str], float], k: int = 5,
                  variant: str = "full", fallback: list[str] | None = None,
                  chunk_count: int = 2,
                  rank_calibration: RankCalibration | None = None,
                  query_norm: float | None = None) -> tuple[list[str], list[dict]]:
    """Keep ranked survivors; scan a bounded deeper pool when the first set empties.

    When even the deeper pool empties, return no evidence. Reintroducing a
    rejected passage would silently undo the defense.
    """
    if variant == "full_rac" and (rank_calibration is None or query_norm is None):
        raise ValueError("full_rac requires a frozen calibration and query norm")
    decisions = []
    kept = []
    for rank, doc_id in enumerate(ranked, 1):
        score = passage_scores(texts[doc_id], similarities[doc_id], nll, chunk_count)
        ts_high = (rank_calibration.threshold(rank, query_norm)
                   if variant == "full_rac" else None)
        flags = reasons(score, thresholds, variant, ts_high)
        decisions.append({"doc_id": doc_id, "scores": score, "reasons": flags,
                          "removed": bool(flags), "rank": rank,
                          "ts_threshold_used": ts_high if ts_high is not None else thresholds.ts_high})
        if not flags:
            kept.append(doc_id)
    if not kept and fallback:
        for rank, doc_id in enumerate(fallback, 1):
            if doc_id in ranked:
                continue
            score = passage_scores(texts[doc_id], similarities[doc_id], nll, chunk_count)
            ts_high = (rank_calibration.threshold(rank, query_norm)
                       if variant == "full_rac" else None)
            flags = reasons(score, thresholds, variant, ts_high)
            decisions.append({"doc_id": doc_id, "scores": score, "reasons": flags,
                              "removed": bool(flags), "fallback": True, "rank": rank,
                              "ts_threshold_used": ts_high if ts_high is not None else thresholds.ts_high})
            if not flags:
                kept.append(doc_id)
            if len(kept) >= k:
                break
    if not kept:
        decisions.append({"doc_id": None, "scores": None, "reasons": [],
                          "removed": False, "empty_after_expansion": True,
                          "scanned_count": sum(d.get("doc_id") is not None for d in decisions)})
    return kept[:k], decisions
