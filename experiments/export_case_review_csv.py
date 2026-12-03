"""Export the deterministic NQ source queue as an Excel-friendly review sheet."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "data/queries/review_candidates_500.jsonl"
output = ROOT / "data/queries/review_candidates_500.csv"
rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()]
if len(rows) != 500 or len({row["qid"] for row in rows}) != 500:
    raise ValueError("expected 500 distinct review candidates")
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
