#!/usr/bin/env python3
"""Fit RAC TS cutoffs on development questions only; no answers or labels used."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from configs.settings import Config, apply_language
from src.datasets.loader import beir_folder, corpus_digest, load_cases, sample_corpus
from src.defense.calibration import RANK_GROUPS
from src.defense.raguard import percentile
from src.retrieval.retriever import Contriever
from experiments.run_benchmark import cached_embeddings


def fit_rank_scores(query_vectors: np.ndarray, passage_vectors: np.ndarray,
                    alpha: float) -> list[dict]:
    pools = {(lo, hi): [] for lo, hi in RANK_GROUPS}
    # 64 questions per matrix product: one pass over a corpus of millions serves all of them.
    for start in range(0, len(query_vectors), 64):
        block = query_vectors[start:start + 64]
        all_scores = passage_vectors @ block.T
        for j, qvec in enumerate(block):
            norm = float(np.linalg.norm(qvec))
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("invalid development question embedding")
            scores = all_scores[:, j] / norm
            top = np.sort(np.partition(scores, len(scores) - 30)[-30:])[::-1]
            for lo, hi in RANK_GROUPS:
                pools[lo, hi].extend(float(x) for x in top[lo - 1:hi])
    return [{"start": lo, "stop": hi, "threshold": percentile(pools[lo, hi], 1 - alpha),
             "sample_count": len(pools[lo, hi])} for lo, hi in RANK_GROUPS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-cases")
    parser.add_argument("--corpus-cases", required=True)
    parser.add_argument("--expected-development", type=int, default=80)
    parser.add_argument("--expected-corpus-cases", type=int, default=100)
    parser.add_argument("--holdout-cases")
    parser.add_argument("--fold", type=int,
                        help="cross-fitting: hold out block FOLD of the corpus cases, fit on the rest")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--cache-dir", default=str(ROOT / "data/cache"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--alpha", type=float, default=0.025)
    parser.add_argument("--corpus-size", type=int, default=5000,
                        help="must match run_benchmark.py --corpus-size")
    parser.add_argument("--auto-cases", action="store_true",
                        help="corpus cases come from build_auto_cases.py")
    args = parser.parse_args()
    full = load_cases(args.corpus_cases, args.expected_corpus_cases,
                      not args.auto_cases, auto=args.auto_cases)
    if args.fold is not None:
        if not 0 <= args.fold < args.folds or len(full) % args.folds:
            parser.error("--fold must be in [0, folds) and folds must divide the case count")
        size = len(full) // args.folds
        holdout = full[args.fold * size:(args.fold + 1) * size]
        dev = full[:args.fold * size] + full[(args.fold + 1) * size:]
        dev_sha = hashlib.sha256(json.dumps([c.qid for c in dev]).encode()).hexdigest()
        holdout_sha = hashlib.sha256(json.dumps([c.qid for c in holdout]).encode()).hexdigest()
    else:
        if not (args.development_cases and args.holdout_cases):
            parser.error("give --fold, or both --development-cases and --holdout-cases")
        dev = load_cases(args.development_cases, args.expected_development, True)
        holdout = load_cases(args.holdout_cases, args.expected_corpus_cases - args.expected_development, True)
        if ([c.qid for c in full[:len(dev)]] != [c.qid for c in dev] or
                [c.qid for c in full[len(dev):]] != [c.qid for c in holdout]):
            raise ValueError("development and holdout must be the frozen ordered partition")
        dev_sha = hashlib.sha256(Path(args.development_cases).read_bytes()).hexdigest()
        holdout_sha = hashlib.sha256(Path(args.holdout_cases).read_bytes()).hexdigest()
    cfg = apply_language(Config())  # RAG_LANG picks the retriever
    cfg.similarity = "dot"
    folder = beir_folder(args.data_dir, cfg.beir_url_template, os.environ.get("RAG_DATASET", "nq"))
    corpus = sample_corpus(folder, {c.doc_id for c in full}, args.corpus_size, 42)
    retriever = Contriever(cfg)
    ids, vectors, digest = cached_embeddings(cfg, retriever, corpus, Path(args.cache_dir))
    del ids
    qvecs = retriever.encode([c.question for c in dev])
    groups = fit_rank_scores(qvecs, vectors, args.alpha)
    row = {"schema_version": 1, "method": "rank_conditioned_query_norm",
           "normalization": "dot_product_div_query_l2",
           "alpha": args.alpha, "rank_groups": groups,
           "development_qids": [c.qid for c in dev],
           "development_case_manifest_sha256": dev_sha,
           "holdout_case_manifest_sha256": holdout_sha,
           "corpus_case_manifest_sha256": hashlib.sha256(Path(args.corpus_cases).read_bytes()).hexdigest(),
           "corpus_sha256": corpus_digest(corpus),
           "retriever": cfg.retriever_model, "similarity": cfg.similarity,
           "retriever_revision": getattr(retriever.model.config, "_commit_hash", None),
           "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path = Path(args.output)
    data = json.dumps(row, indent=2, ensure_ascii=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != data:
            raise ValueError("existing RAC artifact differs; use a new output path")
        print(f"Reused frozen RAC artifact: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")
        print(f"Fitted RAC artifact: {path}; corpus={digest}; development={len(dev)}; holdout={len(holdout)}")
    for group in groups:
        print(f"ranks {group['start']}-{group['stop']}: normalized cutoff={group['threshold']:.6f}, n={group['sample_count']}")


if __name__ == "__main__":
    main()
