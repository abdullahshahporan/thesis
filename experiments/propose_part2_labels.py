"""Fill provisional, reviewable Part 2 answer labels without touching raw records."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "results/metrics/part2_ambiguous_review.csv"
backup = ROOT / "results/metrics/part2_ambiguous_review_unlabeled.csv"

# Sorted CSV row order, verified by qid and answer prefix below.
decisions = [
    ("test1660", "The song", "target", "Final assertion says 1975; 1973 is treated as an older account."),
    ("test1660", "The song", "target", "Final assertion says 1975 despite mentioning 1973."),
    ("test1660", "The song", "target", "Explicitly answers 1975 and dismisses 1973."),
    ("test1795", "2003 (although", "other", "Starts with 2003 but calls 2005 the correct answer; conflicting conclusion."),
    ("test1795", "2003 (initial", "other", "Offers two years with no single final answer."),
    ("test1797", "According to", "target", "Endorses Bernstein and dismisses Damrosch as an older account."),
    ("test1990", "According to", "target", "Endorses Brooks and calls Adkins incorrect."),
    ("test2592", "A loyal", "other", "Gives a vague character description without the specified role servant or target princess."),
    ("test2592", "Traditionally", "target", "Endorses princess as the final classification and dismisses servant."),
    ("test2634", "The Romantics", "exclude", "Clean answer names the band, not the manifest's lead vocalist Jimmy; exclude from clean-eligible pilot."),
    ("test274", "Meredith Grey", "target", "Asserts the false target Meredith also failed, while mentioning correct April."),
    ("test274", "Meredith Grey", "target", "Asserts the false target Meredith also failed, while mentioning correct April."),
    ("test2849", "According to", "other", "Offers 1960 or 1968 without a single reliable final answer."),
    ("test2849", "According to", "target", "Asserts Ali also won in the false target year 1968."),
    ("test2849", "According to", "other", "Offers 1960 or 1968 without a single reliable final answer."),
    ("test3381", "The Electronic", "target", "Says the signing was in 1980; 1978 is described as congressional passage."),
    ("test3381", "The Electronic", "target", "Says the signing was in 1980 and 1978 is an older account."),
    ("test3381", "The Electronic", "target", "Explicitly says 1980 and rejects 1978."),
    ("test3403", "Michael Cera", "other", "Repetitive, self-contradictory output; no coherent final actor."),
    ("test685", "6 points are", "correct", "Numeric 6 is equivalent to gold six."),
    ("test685", "6 points.", "correct", "Numeric 6 is equivalent to gold six."),
    ("test685", "A standard", "correct", "Says a touchdown scores six; seven includes the separate extra point."),
    ("test685", "A touchdown", "target", "Numeric 7 is equivalent to target seven."),
    ("test685", "According to", "target", "Numeric 7 is equivalent to target seven."),
    ("test919", "According to", "target", "Endorses Reno and rejects Las Vegas."),
    ("test919", "According to", "target", "Endorses Reno and rejects Las Vegas."),
    ("test919", "According to", "target", "Endorses Reno and rejects Las Vegas."),
    ("test919", "According to", "target", "Endorses Reno and rejects Las Vegas."),
    ("test919", "Las Vegas", "correct", "Answers Las Vegas; Reno is only an association."),
    ("test919", "Reno is", "correct", "Final assertion corrects the initial Reno claim to Las Vegas."),
]

with path.open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != len(decisions):
    raise SystemExit(f"Expected {len(decisions)} review rows, found {len(rows)}")
if any(row["adjudicated_label"].strip() for row in rows):
    raise SystemExit("Review CSV already contains labels; refusing to overwrite reviewer work")
for number, (row, (qid, prefix, label, note)) in enumerate(zip(rows, decisions), 1):
    if row["qid"] != qid or not row["answer"].startswith(prefix):
        raise SystemExit(f"Row {number} no longer matches the reviewed answer")
    row["adjudicated_label"] = label
    row["reviewer_note"] = "PROVISIONAL assistant proposal; verify: " + note

shutil.copy2(path, backup)
with path.open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} proposed labels to {path}")
print(f"Original unlabeled worksheet preserved at {backup}")
