"""Frozen, retrieval-aware similarity calibration for the local RAC extension."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from pathlib import Path

from .raguard import Thresholds, calibrate, percentile

RANK_GROUPS = ((1, 3), (4, 5), (6, 10), (11, 15), (16, 30))


@dataclass(frozen=True)
class RankCalibration:
    artifact_sha256: str
    corpus_sha256: str
    retriever: str
    similarity: str
    alpha: float
    dev_qids: frozenset[str]
    groups: tuple[tuple[int, int, float], ...]

    def threshold(self, rank: int, query_norm: float) -> float:
        if not isfinite(query_norm) or query_norm <= 0:
            raise ValueError("query norm must be positive and finite")
        for start, stop, value in self.groups:
            if start <= rank <= stop:
                return value * query_norm
        raise ValueError(f"rank {rank} is outside the calibrated 1-30 range")

    def validate(self, *, corpus_sha256: str, retriever: str,
                 similarity: str, eval_qids: set[str], max_scan: int,
                 alpha: float) -> None:
        if self.corpus_sha256 != corpus_sha256:
            raise ValueError("RAC artifact corpus hash differs from evaluation corpus")
        if self.retriever != retriever or self.similarity != similarity:
            raise ValueError("RAC artifact retriever or similarity differs from evaluation")
        if self.dev_qids & eval_qids:
            raise ValueError("RAC development and evaluation question IDs overlap")
        if max_scan > 30:
            raise ValueError("RAC thresholds cover at most 30 ranks")
        if self.alpha != alpha:
            raise ValueError("RAC alpha differs from benchmark alpha")


def load_rank_calibration(path: str | Path) -> RankCalibration:
    data = Path(path).read_bytes()
    row = json.loads(data)
    if (row.get("schema_version") != 1 or
            row.get("method") != "rank_conditioned_query_norm" or
            row.get("normalization") != "dot_product_div_query_l2"):
        raise ValueError("unrecognized RAC calibration artifact")
    groups = tuple((int(x["start"]), int(x["stop"]), float(x["threshold"]))
                   for x in row["rank_groups"])
    if tuple((a, b) for a, b, _ in groups) != RANK_GROUPS or not all(
            isfinite(t) for _, _, t in groups):
        raise ValueError("RAC artifact rank groups are invalid")
    dev_qids = row["development_qids"]
    if len(set(dev_qids)) != len(dev_qids) or not dev_qids:
        raise ValueError("RAC artifact development IDs are invalid")
    alpha = float(row["alpha"])
    if not 0 < alpha < 0.5:
        raise ValueError("RAC artifact alpha is invalid")
    return RankCalibration(hashlib.sha256(data).hexdigest(), row["corpus_sha256"],
                           row["retriever"], row["similarity"], alpha,
                           frozenset(dev_qids), groups)


def assign_calibrations(calibrations: list[RankCalibration],
                        qids: list[str]) -> dict[str, RankCalibration]:
    """Cross-fitting: each question uses the one artifact fitted without it."""
    assigned = {}
    for qid in qids:
        owners = [c for c in calibrations if qid not in c.dev_qids]
        if len(owners) != 1:
            raise ValueError(f"{qid}: expected exactly one RAC artifact fitted without "
                             f"this question, found {len(owners)}")
        assigned[qid] = owners[0]
    return assigned


__all__ = ["Thresholds", "calibrate", "percentile", "RankCalibration",
           "RANK_GROUPS", "load_rank_calibration", "assign_calibrations"]
