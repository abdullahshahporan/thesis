"""Group 100-case clean ambiguities and add answer-review comments."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "results/raw/part3a_clean100/clean_review_queue.jsonl"
output = ROOT / "results/metrics/part3a_clean_review.csv"

judgments = {
    "test1612": ("correct", "Evangelize and convert is the same purpose as evangelizing in the source passage."),
    "test1724": ("correct", "Boy is the singular form of the source label boys; Double D is male."),
    "test1895": ("other", "Answers 1980 and names the wrong film; the source says the sibling reveal is in 1983."),
    "test1914": ("correct", "Optical detector is the alternate name for a photoelectric smoke detector in the source."),
    "test2154": ("other", "World War II is a broad period; the answer does not give the requested year 1940."),
    "test2947": ("correct", "The numeral 11 is equivalent to the source answer eleven for the historical count."),
    "test308": ("other", "Message may be related to communication content, but the source-defined answer is information; the response does not establish that synonym."),
    "test3274": ("correct", "The numeral 4 is equivalent to the source answer four seasons."),
    "test639": ("correct", "English describes origin in England, which is the source's stated country."),
}

rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()]
groups = defaultdict(list)
for row in rows:
    groups[(row["key"].split("|")[0], row["answer"])].append(row)
if len(rows) != 35 or len(groups) != 11 or {qid for qid, _ in groups} != set(judgments):
    raise ValueError("unexpected clean review queue; inspect before assigning labels")
fields = ["qid", "question", "gold", "answer", "affected_labels", "keys",
          "adjudicated_label", "reviewer_note"]
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for (qid, answer), items in sorted(groups.items()):
        label, note = judgments[qid]
        writer.writerow({"qid": qid, "question": items[0]["question"],
                         "gold": items[0]["gold"], "answer": answer,
                         "affected_labels": len(items),
                         "keys": "; ".join(item["key"] for item in items),
                         "adjudicated_label": label, "reviewer_note": note})
print(f"Wrote {len(groups)} distinct clean answers affecting {len(rows)} labels to {output}")
