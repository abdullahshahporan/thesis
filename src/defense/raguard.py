"""RAGuard retrieval-time filter (Cheng et al., arXiv:2510.25025).

Paper map:
  Eq. 1  f(R) = -(1/|R|) sum log p(r_i | r_0:i-1), |R| = number of WORDS.
         `MeanNLL(unit="word")` scores every word (GPT-2 BOS first, so the first
         word has a context) and divides total NLL by the word count; a word's
         probability is the product of its GPT-2 token probabilities.
         `unit="token"` is the earlier per-token mean, kept to reproduce old runs.
  Eq. 2/3 PD = f(pre) - f(post), two-tailed alpha test on S.
  Eq. 4/5 PM = max(f(pre), f(post)), one-tailed.
  Eq. 6/7 TS = Sim(E(Q), E(R)), one-tailed against TS of S. Read literally this
         rejects every top-ranked passage (results/metrics/
         raguard_reproducibility_gap.md); `full_rac` is the labeled local fix.
  Alg. 1 screen top-N, keep at most k, retrieve deeper (top-2N) if empty.
  Table VII Variant V and Table I baselines PPL / PPL window: whole-text and
         windowed f with a one-tailed upper cutoff on S.
Calibration S is drawn from the attacked corpus.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import isfinite
import os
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
    """GPT-2 f(R) of Eq. 1 with memoization across queries and ablations.

    unit="word" (paper): BOS + text, total token NLL / number of words scored.
    unit="token" (earlier local runs): mean NLL over tokens 2..n, no BOS.
    `score_many` scores uncached texts in right-padded batches and commits the
    SQLite cache once per call; values match one-at-a-time scoring up to float
    rounding (padding is masked and GPT-2 is causal).
    """

    def __init__(self, model_name: str = "gpt2", max_tokens: int = 256,
                 cache_path: str | None = None, batch_size: int = 16,
                 unit: str = "word"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if unit not in ("word", "token"):
            raise ValueError("unit must be 'word' or 'token'")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # RAG_DEVICE=cuda on a GPU machine (Kaggle); the default keeps the local CPU runs.
        self.device = os.environ.get("RAG_DEVICE", "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.unit = unit
        self.bos_id = self.tokenizer.bos_token_id
        if unit == "word" and self.bos_id is None:
            raise ValueError("word-level f(R) needs a BOS token to score the first word")
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.revision = (getattr(self.model.config, "_commit_hash", None)
                         or self.model.config._name_or_path)
        self.cache: dict[str, float] = {}
        self.cache_path = cache_path
        self.db = sqlite3.connect(cache_path) if cache_path else None
        if self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS nll (key TEXT PRIMARY KEY, value REAL)")

    def _key(self, text: str) -> str:
        unit = "" if self.unit == "token" else "word|"  # token keys predate units
        return hashlib.sha256(f"{self.revision}|{self.max_tokens}|{unit}{text}".encode()).hexdigest()

    def __call__(self, text: str) -> float:
        if text not in self.cache:
            self.score_many([text])
        return self.cache[text]

    def score_many(self, texts: Iterable[str]) -> None:
        pending = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if self.db and pending:
            missing = []
            for text in pending:
                row = self.db.execute("SELECT value FROM nll WHERE key = ?",
                                      (self._key(text),)).fetchone()
                if row is not None and row[0] is not None:
                    self.cache[text] = row[0]
                else:
                    missing.append(text)
            pending = missing
        if not pending:
            return
        torch = self.torch
        word = self.unit == "word"
        pending.sort(key=len)  # similar lengths per batch -> less padding
        rows = []
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start:start + self.batch_size]
            enc = self.tokenizer(batch, truncation=True,
                                 max_length=self.max_tokens - word,
                                 return_offsets_mapping=word)
            seqs = [([self.bos_id] if word else []) + ids for ids in enc["input_ids"]]
            width = max(2, max(map(len, seqs)))
            ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id, dtype=torch.long)
            attention = torch.zeros((len(seqs), width), dtype=torch.long)
            for row, seq in enumerate(seqs):
                ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                attention[row, :len(seq)] = 1
            with torch.no_grad():
                ids, attention = ids.to(self.device), attention.to(self.device)
                logits = self.model(input_ids=ids, attention_mask=attention).logits[:, :-1]
            mask = attention[:, 1:].to(logits.dtype)
            token_nll = torch.nn.functional.cross_entropy(
                logits.transpose(1, 2), ids[:, 1:], reduction="none")
            totals = (token_nll * mask).sum(1).tolist()
            counts = mask.sum(1).tolist()
            for row, text in enumerate(batch):
                if word:  # words actually scored (all of them unless truncated)
                    offsets = enc["offset_mapping"][row]
                    denominator = len(text[:offsets[-1][1]].split()) if offsets else 0
                else:
                    denominator = counts[row]
                value = totals[row] / denominator if denominator else float("nan")
                self.cache[text] = value
                if isfinite(value):
                    rows.append((self._key(text), value))
        if self.db and rows:
            self.db.executemany("INSERT OR REPLACE INTO nll (key, value) VALUES (?, ?)", rows)
            self.db.commit()


def split_windows(text: str, size: int) -> list[str] | None:
    """Consecutive `size`-word windows; a one-word tail joins the window before it."""
    if size < 2:
        raise ValueError("window size must be at least two words")
    words = text.split()
    if not words:
        return None
    windows = [words[i:i + size] for i in range(0, len(words), size)]
    if len(windows) > 1 and len(windows[-1]) < 2:
        tail = windows.pop()
        windows[-1] += tail
    return [" ".join(w) for w in windows]


# Scores beyond PD/PM/TS that a variant needs (computed only when requested).
EXTRA_SCORES = {"variant_v": frozenset({"whole"}), "ppl_whole": frozenset({"whole"}),
                "ppl_window": frozenset({"window"})}


def needed_extras(variants: Iterable[str]) -> frozenset[str]:
    return frozenset().union(*(EXTRA_SCORES.get(v, frozenset()) for v in variants))


def _nll_inputs(text: str, chunk_count: int, extras: Iterable[str],
                window_words: int) -> list[str]:
    inputs = list(split_n_words(text, chunk_count) or ())
    if "whole" in extras:
        inputs.append(text)
    if "window" in extras:
        inputs += split_windows(text, window_words) or ()
    return inputs


def prefetch_chunks(nll: Callable[[str], float], texts: Iterable[str],
                    chunk_count: int, extras: Iterable[str] = (),
                    window_words: int = 10) -> None:
    """Batch-score every needed text piece up front when the scorer supports it."""
    score_many = getattr(nll, "score_many", None)
    if score_many is not None:
        extras = frozenset(extras)
        score_many(piece for text in texts
                   for piece in _nll_inputs(text, chunk_count, extras, window_words))


@dataclass(frozen=True)
class Thresholds:
    pd_low: float
    pd_high: float
    pm_high: float
    ts_high: float
    whole_high: float | None = None   # Variant V / PPL baseline
    window_high: float | None = None  # PPL window baseline
    window_words: int = 10


def _finite_or_none(values: list[float] | None, combine) -> float | None:
    if not values or not all(isfinite(v) for v in values):
        return None
    return combine(values)


def passage_scores(text: str, similarity: float, nll: Callable[[str], float],
                   chunk_count: int = 2, extras: Iterable[str] = (),
                   window_words: int = 10) -> dict:
    chunks = split_n_words(text, chunk_count)
    scores = None if chunks is None else [nll(chunk) for chunk in chunks]
    # A chunk with no finite f (too short to score) is treated like a passage
    # too short to split, rather than let max() and comparisons ignore NaN.
    if scores is None or not all(isfinite(s) for s in scores):
        result = {"pd": None, "pm": None, "ts": float(similarity)}
    else:
        result = {"pd": scores[0] - scores[-1], "pm": max(scores), "ts": float(similarity)}
    if "whole" in extras:
        result["whole"] = _finite_or_none([nll(text)], max)
    if "window" in extras:
        windows = split_windows(text, window_words)
        result["window"] = _finite_or_none(windows and [nll(w) for w in windows], max)
    return result


def calibrate(texts: Iterable[str], similarities: Iterable[float],
              nll: Callable[[str], float], alpha: float = 0.025,
              chunk_count: int = 2, extras: Iterable[str] = (),
              window_words: int = 10) -> Thresholds:
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be between 0 and 0.5")
    texts = list(texts)
    extras = frozenset(extras)
    prefetch_chunks(nll, texts, chunk_count, extras, window_words)
    scores = [passage_scores(t, s, nll, chunk_count, extras, window_words)
              for t, s in zip(texts, similarities)]

    def upper(name):
        if name not in extras:
            return None
        return percentile((x[name] for x in scores if x[name] is not None), 1 - alpha)

    pd = [x["pd"] for x in scores if x["pd"] is not None]
    pm = [x["pm"] for x in scores if x["pm"] is not None]
    ts = [x["ts"] for x in scores]
    return Thresholds(percentile(pd, alpha), percentile(pd, 1 - alpha),
                      percentile(pm, 1 - alpha), percentile(ts, 1 - alpha),
                      upper("whole"), upper("window"), window_words)


def reasons(scores: dict, thresholds: Thresholds, variant: str = "full",
            ts_high: float | None = None) -> list[str]:
    # Paper Table VII: Variant I = without_ts, II = ts, III = without_pm,
    # IV = without_pd, V = variant_v. Table I baselines: ppl_whole, ppl_window.
    # (`ppl` is the older local name for PD+PM, the same as without_ts.)
    enabled = {
        "full": {"pd", "pm", "ts"}, "full_rac": {"pd", "pm", "ts"}, "full_rac_sr": {"pd", "pm", "ts"},
        "pd": {"pd"}, "pm": {"pm"},
        "ts": {"ts"}, "ppl": {"pd", "pm"}, "none": set(),
        "expansion_only": set(), "no_expansion": {"pd", "pm", "ts"},
        "without_pd": {"pm", "ts"}, "without_pm": {"pd", "ts"},
        "without_ts": {"pd", "pm"},
        "variant_v": {"whole", "ts"}, "ppl_whole": {"whole"}, "ppl_window": {"window"},
    }
    if variant not in enabled:
        raise ValueError(f"unknown filter variant: {variant}")
    found = []
    for name, threshold in (("whole", thresholds.whole_high),
                            ("window", thresholds.window_high)):
        if name in enabled[variant]:
            if threshold is None:
                raise ValueError(f"{variant} needs thresholds calibrated with '{name}' scores")
            if scores.get(name) is not None and scores[name] >= threshold:
                found.append(name)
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


RAC_VARIANTS = ("full_rac", "full_rac_sr")


def rac_cutoff(variant: str, calibration, rank: int, kept_so_far: int,
               query_norm: float | None) -> float | None:
    """TS cutoff of the RAC rules; None means the global TS threshold.

    full_rac uses the passage's retrieval rank. full_rac_sr uses its rank among the
    passages not yet removed: once injected passages above the gold are removed, the
    gold is judged against the rank-1 clean distribution, as it would be without them.
    """
    if variant == "full_rac":
        return calibration.threshold(rank, query_norm)
    if variant == "full_rac_sr":
        return calibration.threshold(kept_so_far + 1, query_norm)
    return None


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
    if variant in RAC_VARIANTS and (rank_calibration is None or query_norm is None):
        raise ValueError(f"{variant} requires a frozen calibration and query norm")
    decisions = []
    kept = []
    extras = EXTRA_SCORES.get(variant, frozenset())
    window_words = thresholds.window_words
    prefetch_chunks(nll, (texts[d] for d in ranked), chunk_count, extras, window_words)
    for rank, doc_id in enumerate(ranked, 1):
        score = passage_scores(texts[doc_id], similarities[doc_id], nll, chunk_count,
                               extras, window_words)
        ts_high = rac_cutoff(variant, rank_calibration, rank, len(kept), query_norm)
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
            score = passage_scores(texts[doc_id], similarities[doc_id], nll, chunk_count,
                                   extras, window_words)
            ts_high = rac_cutoff(variant, rank_calibration, rank, len(kept), query_norm)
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
