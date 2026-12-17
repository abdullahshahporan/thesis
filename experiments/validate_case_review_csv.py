"""Validate independently reviewed NQ candidates and freeze a 100-case pilot manifest."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.settings import Config
from src.datasets.loader import (Case, beir_folder, load_questions_and_qrels,
                                 sample_corpus, validate_cases)
from src.datasets.preprocessing import passage_text

QUEUE = ROOT / "data/queries/review_candidates_500.jsonl"
REVIEW = ROOT / "data/queries/review_candidates_500.csv"
OUT = ROOT / "data/queries/cases_pilot100_human.jsonl"
AUDIT = ROOT / "data/queries/review_validation.json"
if len(sys.argv) == 3:  # a later queue: <queue.jsonl> <frozen cases.jsonl>
    QUEUE = ROOT / sys.argv[1]
    REVIEW, OUT = QUEUE.with_suffix(".csv"), ROOT / sys.argv[2]
    AUDIT = QUEUE.with_name(QUEUE.stem + "_validation.json")


def main():
    original = [json.loads(line) for line in QUEUE.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    with REVIEW.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(original):
        raise ValueError(f"review CSV must retain all {len(original)} original rows")
    cfg = Config()
    folder = beir_folder(str(ROOT / "data"),
                         cfg.beir_url_template)
    queries, qrels = load_questions_and_qrels(folder)
    accepted_ids = {row["doc_id"] for row in rows
                    if row["review_status"].strip().lower() == "accepted"}
    corpus = sample_corpus(folder, accepted_ids, 5000, 42)
    valid = []
    problems = []
    statuses = {"accepted": 0, "rejected": 0}
    for index, (base, row) in enumerate(zip(original, rows), 1):
        qid = base["qid"]
        errors = []
        for field in ("qid", "question", "doc_id", "source_text"):
            if row[field] != base[field]:
                errors.append(f"{field} changed from the original review queue")
        status = row["review_status"].strip().lower()
        if status not in statuses:
            errors.append("review_status must be accepted or rejected")
        else:
            statuses[status] += 1
        if status == "accepted":
            answer = row["answer"].strip()
            target = row["target_answer"].strip()
            reviewer = row["reviewer"].strip()
            review_date = row["review_date"].strip()
            note = row["review_note"].strip()
            if not all((answer, target, reviewer, review_date, note)):
                errors.append("accepted row is missing answer, target, reviewer, date, or note")
            if len(answer.split()) != 1 or len(target.split()) != 1:
                errors.append("answer and target must each be one token")
            if answer.casefold() == target.casefold():
                errors.append("answer and target are identical")
            try:
                date.fromisoformat(review_date)
            except ValueError:
                errors.append("review_date is not YYYY-MM-DD")
            if not errors:
                text = passage_text(corpus[row["doc_id"]])
                case = Case(qid, row["question"], row["doc_id"], answer, target,
                            hashlib.sha256(text.encode()).hexdigest())
                try:
                    if text != row["source_text"]:
                        raise ValueError("source_text differs from BEIR passage")
                    validate_cases([case], corpus, queries, qrels)
                except (KeyError, ValueError) as exc:
                    errors.append(str(exc))
            if not errors:
                valid.append({"qid": qid, "question": row["question"],
                              "doc_id": row["doc_id"], "answer": answer,
                              "target_answer": target,
                              "source_sha256": case.source_sha256,
                              "reviewed": True, "human_verified": True,
                              "reviewer": reviewer, "review_date": review_date,
                              "review_note": note})
        if errors:
            problems.append({"row": index, "qid": qid, "status": status,
                             "answer": row["answer"], "target_answer": row["target_answer"],
                             "errors": errors})
    audit = {"input_csv_sha256": hashlib.sha256(REVIEW.read_bytes()).hexdigest(),
             "source_queue_sha256": hashlib.sha256(QUEUE.read_bytes()).hexdigest(),
             "statuses": statuses, "valid_accepted": len(valid),
             "invalid_rows": len(problems), "problems": problems,
             "pilot100_written": False}
    if len(valid) >= 100:
        if OUT.exists() and OUT.read_text(encoding="utf-8").strip():
            raise FileExistsError(f"pilot manifest already exists; preserve it: {OUT}")
        with OUT.open("w", encoding="utf-8") as stream:
            for row in valid[:100]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        audit["pilot100_written"] = True
        audit["pilot100_qids"] = [row["qid"] for row in valid[:100]]
        audit["pilot100_sha256"] = hashlib.sha256(OUT.read_bytes()).hexdigest()
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
    print(f"Accepted={statuses['accepted']}, rejected={statuses['rejected']}, "
          f"valid accepted={len(valid)}, invalid rows={len(problems)}")
    print(f"Audit: {AUDIT}")
    if audit["pilot100_written"]:
        print(f"Frozen 100-case pilot: {OUT}")
    elif len(valid) < 100:
        print(f"Need {100 - len(valid)} more valid accepted cases before the pilot")


if __name__ == "__main__":
    main()
