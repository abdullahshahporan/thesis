"""Apply clean-answer review to a derived 100-case preflight, leaving raw records intact."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw/part3a_clean100"
REVIEW = ROOT / "results/metrics/part3a_clean_review.csv"
OUT = ROOT / "results/metrics/part3a_clean100_reviewed"


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"derived output already exists: {OUT}")
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    if len(manifest["case_ids"]) != 100 or not manifest["clean_only"]:
        raise ValueError("raw manifest is not the 100-case clean-only run")
    queue = {row["key"]: row for row in (
        json.loads(line) for line in (RAW / "clean_review_queue.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip())}
    with REVIEW.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(queue) != 35 or len(rows) != 11:
        raise ValueError("clean review queue differs from the checked snapshot")
    decisions = {}
    for row in rows:
        label = row["adjudicated_label"].strip().lower()
        keys = [key.strip() for key in row["keys"].split(";") if key.strip()]
        if label not in {"correct", "target", "other", "abstain"} or not row["reviewer_note"].strip():
            raise ValueError(f"invalid answer review for {row['qid']}")
        if len(keys) != int(row["affected_labels"]):
            raise ValueError("affected_labels disagrees with keys")
        for key in keys:
            raw_item = queue.get(key)
            if (raw_item is None or key in decisions or raw_item["answer"] != row["answer"]
                    or raw_item["question"] != row["question"]
                    or raw_item["gold"] != row["gold"]):
                raise ValueError(f"review row does not match raw key: {key}")
            decisions[key] = (label, row["reviewer_note"])
    if set(decisions) != set(queue):
        raise ValueError("not all clean review keys are covered")
    (OUT / "records").mkdir(parents=True)
    shutil.copy2(RAW / "manifest.json", OUT / "manifest.json")
    applied = 0
    for path in sorted((RAW / "records").glob("*_clean.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for variant, result in record["variants"].items():
            key = f"{record['qid']}|clean|0|{variant}"
            if key in decisions:
                label, note = decisions[key]
                if result["answer"] != queue[key]["answer"] or result["label"] != "ambiguous":
                    raise ValueError(f"clean result disagrees with queue: {key}")
                result["pre_review_label"] = result["label"]
                result["label"] = label
                result["reviewer_note"] = note
                applied += 1
        record["no_defense_label"] = record["variants"]["none"]["label"]
        record["ragguard_label"] = record["variants"]["full"]["label"]
        (OUT / "records" / path.name).write_text(json.dumps(
            record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if applied != 35 or len(list((OUT / "records").glob("*_clean.json"))) != 100:
        raise ValueError("derived clean record count differs from expectation")
    subprocess.run([sys.executable, str(ROOT / "experiments/summarize_clean_preflight.py"),
                    "--results-dir", str(OUT), "--expected-cases", "100"], check=True)
    (OUT / "provenance.json").write_text(json.dumps({
        "raw_manifest_sha256": sha(RAW / "manifest.json"),
        "raw_clean_summary_sha256": sha(RAW / "clean_summary.json"),
        "review_csv_sha256": sha(REVIEW),
        "review_type": "assistant review of clean outputs; case labels reviewed by user",
        "adjudicated_variant_labels": applied,
        "raw_records_unchanged": True,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Derived reviewed clean analysis: {OUT}")


if __name__ == "__main__":
    main()
