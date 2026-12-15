"""Prepare unlabeled NQ candidates for independent thesis case review.

Every question already in a listed manifest or queue is excluded, so a new queue
never repeats a question that was reviewed, used for development or evaluated.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.settings import Config
from src.datasets.loader import beir_folder
from src.datasets.query_selection import write_review_candidates

DEFAULT_EXCLUDE = ("data/queries/cases_pilot100_human.jsonl",
                   "data/queries/review_candidates_500.jsonl")


def seen_qids(paths: list[str]) -> set[str]:
    qids = set()
    for name in paths:
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if not path.exists():  # a missing list would silently allow repeats
            raise FileNotFoundError(f"exclusion file not found: {path}")
        with path.open(encoding="utf-8") as stream:
            qids |= {json.loads(line)["qid"] for line in stream if line.strip()}
    return qids


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="data/queries/review_candidates_holdout.jsonl")
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--seed", type=int, default=43, help="the first queue used 42")
    ap.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE),
                    help="comma-separated JSONL files whose qids must not be repeated")
    args = ap.parse_args()
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(f"{output} exists; keep it and choose a new --output")
    exclude = seen_qids([p for p in args.exclude.split(",") if p])
    folder = beir_folder(str(ROOT / "data"), Config().beir_url_template)
    count = write_review_candidates(folder, output, args.count, args.seed, exclude)
    print(f"Excluded {len(exclude)} seen questions. Wrote {count} unlabeled candidates to {output}")
