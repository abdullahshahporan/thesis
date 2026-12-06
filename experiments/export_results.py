#!/usr/bin/env python3
"""Copy the shareable part of a finished run into results/metrics/<run>.

The raw run folder (results/raw/<run>) holds about 90 MB of records and stays out of git.
This script writes the summaries, one row per answer and the RAC cutoffs, which is all
that notebooks/result_analysis.ipynb needs.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.answer_metrics import is_success  # noqa: E402

COPIES = {"attack/summary.json": "summary.json", "attack/report.md": "report.md",
          "attack/per_run.csv": "per_run.csv", "attack/manifest.json": "manifest.json",
          "attack/review_queue.jsonl": "ambiguous_attack_answers.jsonl",
          "clean/clean_summary.json": "clean_summary.json", "clean/clean_gate.json": "clean_gate.json",
          "clean/clean_report.md": "clean_report.md",
          "clean/clean_review_queue.jsonl": "ambiguous_clean_answers.jsonl"}


def answer_rows(raw: Path):
    for path in sorted((raw / "clean" / "records").glob("*_clean.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        for variant, result in row["variants"].items():
            yield {"qid": row["qid"], "kind": "clean", "seed": "", "variant": variant,
                   "label": result["label"], "target_in_answer": "", "answer": result["answer"]}
    for path in sorted((raw / "attack" / "records").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if "kind" not in row or "variants" not in row:  # clean copies, errors, ineligible markers
            continue
        target = row.get("target_answer")
        for variant, result in row["variants"].items():
            yield {"qid": row["qid"], "kind": row["kind"], "seed": row["seed"], "variant": variant,
                   "label": result["label"],
                   # PoisonedRAG's substring rule (Eq. 4.1); GARAG has no target answer
                   "target_in_answer": is_success(result["answer"], target) if target else "",
                   "answer": result["answer"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="full100_v1")
    parser.add_argument("--scale", default="full100", help="suffix of the GARAG candidate file")
    args = parser.parse_args()
    raw = ROOT / "results" / "raw" / args.run
    out = ROOT / "results" / "metrics" / args.run
    out.mkdir(parents=True, exist_ok=True)
    for source, name in COPIES.items():
        shutil.copyfile(raw / source, out / name)

    rows = list(answer_rows(raw))
    with (out / "answers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    folds = sorted((ROOT / "data" / "calibration").glob("rac_fold*.json"))
    with (out / "rac_thresholds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fold", "rank_start", "rank_stop", "threshold", "sample_count"])
        for path in folds:
            fold = int(path.stem.removeprefix("rac_fold"))
            for group in json.loads(path.read_text(encoding="utf-8"))["rank_groups"]:
                writer.writerow([fold, group["start"], group["stop"], group["threshold"],
                                 group["sample_count"]])

    garag = ROOT / "data" / "benchmark_samples" / "garag"
    for name in (f"candidates_{args.scale}.jsonl", f"candidates_{args.scale}_summary.json"):
        shutil.copyfile(garag / name, out / f"garag_{name}")
    print(f"wrote {len(rows)} answers, {len(folds)} folds and {len(COPIES) + 2} files to {out}")


if __name__ == "__main__":
    main()
