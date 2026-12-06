"""Check the paper-literal RAGuard TS rule (Eq. 6-7) on clean retrieval, no LLM.

For each question: S = 1,000 random corpus passages (same seed rule as the
runner), cutoff = (1 - alpha) percentile of Sim(E(Q), E(s)) over S. Count how
many of the clean top-N passages reach the cutoff. Run with dot and cosine
(paper Table II says both give similar results).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.settings import Config
from experiments.run_benchmark import cached_embeddings
from src.datasets.loader import beir_folder, load_cases, sample_corpus
from src.defense.raguard import percentile
from src.retrieval.retriever import Contriever
from src.utils.reproducibility import stable_seed


def flagged_counts(qvec, matrix, sample_rows, n, alpha):
    """Return (cutoff, how many of the top-n reach it, rank-n score)."""
    scores = matrix @ qvec
    cutoff = percentile(scores[sample_rows].tolist(), 1 - alpha)
    top = np.sort(scores)[::-1][:n]
    return cutoff, int((top >= cutoff).sum()), float(top[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=str(ROOT / "data/queries/cases_pilot100_human.jsonl"))
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--cache-dir", default=str(ROOT / "data/cache"))
    parser.add_argument("--output", default=str(ROOT / "results/metrics/ts_literal_probe.json"))
    parser.add_argument("--n", type=int, default=15)
    parser.add_argument("--calibration-size", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.025)
    args = parser.parse_args()

    cases = load_cases(args.cases, expected=100, require_human_verified=True)
    cfg = Config()
    cfg.data_dir, cfg.corpus_size, cfg.seed, cfg.similarity = args.data_dir, 5000, 42, "dot"
    corpus = sample_corpus(beir_folder(cfg.data_dir, cfg.beir_url_template),
                           {c.doc_id for c in cases}, cfg.corpus_size, cfg.seed)
    retriever = Contriever(cfg)
    ids, vectors, _ = cached_embeddings(cfg, retriever, corpus, Path(args.cache_dir))
    row_of = {d: i for i, d in enumerate(ids)}
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    qvecs = retriever.encode([c.question for c in cases])

    rows = []
    for case, q in zip(cases, qvecs):
        rng = random.Random(stable_seed(case.qid, 42, "calibration"))
        sample = [row_of[d] for d in rng.sample(ids, min(args.calibration_size, len(ids)))]
        row = {"qid": case.qid}
        for name, matrix, qv in (("dot", vectors, q), ("cosine", unit, q / np.linalg.norm(q))):
            cutoff, hit, last = flagged_counts(qv, matrix, sample, args.n, args.alpha)
            row[name] = {"cutoff": cutoff, "topN_flagged": hit, "rankN_score": last}
        rows.append(row)

    summary = {"questions": len(rows), "N": args.n, "corpus": len(ids),
               "calibration_size": args.calibration_size, "alpha": args.alpha}
    for name in ("dot", "cosine"):
        flagged = [r[name]["topN_flagged"] for r in rows]
        summary[name] = {
            "clean_topN_FPR": sum(flagged) / (args.n * len(rows)),
            "questions_all_flagged": sum(f == args.n for f in flagged),
            "questions_none_flagged": sum(f == 0 for f in flagged),
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
