"""Export the deterministic NQ source queue as an Excel-friendly review sheet."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--queue", default="data/queries/review_candidates_500.jsonl")
args = ap.parse_args()
source = ROOT / args.queue
output = source.with_suffix(".csv")
if output.exists():
    raise FileExistsError(f"{output} exists and may hold review work; keep it")
rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()]
if not rows or len({row["qid"] for row in rows}) != len(rows):
    raise ValueError("expected distinct review candidates")
fields = ["qid", "question", "doc_id", "source_text", "answer", "target_answer",
          "review_status", "reviewer", "review_date", "review_note"]
with output.open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") if field in
                         {"qid", "question", "doc_id", "source_text"} else ""
                         for field in fields})
print(f"Wrote {len(rows)} unlabeled candidate rows to {output}")
