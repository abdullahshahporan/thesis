"""Apply checked Part 2 labels to a derived 19-case result set without model calls."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.loader import load_cases
from src.evaluation.defense_metrics import summarize

RAW = ROOT / "results/raw/part2_pilot20"
REVIEW = ROOT / "results/metrics/part2_ambiguous_review.csv"
OUT = ROOT / "results/metrics/part2_reviewed19"
LABELS = {"correct", "target", "other", "abstain", "exclude"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    manifest = read_json(RAW / "manifest.json")
    status = read_json(RAW / "summary.json")["status"]
    if status["errors"] or status["completed_runs"] != 456:
        raise ValueError("Part 2 raw run differs from the reviewed 456-run snapshot")
    cases = load_cases(ROOT / "data/queries/cases_pilot20.jsonl", expected=20)
    if sha(ROOT / "data/queries/cases_pilot20.jsonl") != manifest["case_manifest_sha256"]:
        raise ValueError("case manifest changed since the raw run")
    ga_file = ROOT / "data/benchmark_samples/garag/pilot20_candidates.jsonl"
    if sha(ga_file) != manifest["garag_candidates_sha256"]:
        raise ValueError("GARAG candidates changed since the raw run")
    queue = {row["key"]: row for row in (
        json.loads(line) for line in (RAW / "review_queue.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip())}
    with REVIEW.open(encoding="utf-8-sig", newline="") as stream:
        reviewed = list(csv.DictReader(stream))
    if len(reviewed) != 30 or len(queue) != 102:
        raise ValueError("review worksheet or raw queue has an unexpected size")
    decisions = {}
    excluded = set()
    for row in reviewed:
        label = row["adjudicated_label"].strip().lower()
        keys = [key.strip() for key in row["keys"].split(";") if key.strip()]
        if label not in LABELS or not row["reviewer_note"].strip():
            raise ValueError(f"missing or invalid decision for {row['qid']}")
        if len(keys) != int(row["affected_labels"]):
            raise ValueError(f"key count mismatch for {row['qid']}")
        if label == "exclude":
            excluded.add(row["qid"])
        for key in keys:
            item = queue.get(key)
            if (item is None or item["answer"] != row["answer"] or
                    item["question"] != row["question"] or
                    item["correct"] != row["gold"] or
                    (item["target"] or "") != row["target"] or
                    key in decisions):
                raise ValueError(f"review key does not match raw queue: {key}")
            if label == "exclude" and "|clean|0|" not in key:
                raise ValueError("exclude is only permitted for clean-answer keys")
            decisions[key] = (label, row["reviewer_note"])
    if set(decisions) != set(queue) or excluded != {"test2634"}:
        raise ValueError("review decisions do not cover the expected keys and exclusion")
    eligible = [case for case in cases if case.qid not in excluded]
    case_by_id = {case.qid: case for case in eligible}
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"derived output already exists: {OUT}")
    record_dest = OUT / "records"
    record_dest.mkdir(parents=True)
    counts = Counter()
    from experiments.run_benchmark import diagnose
    for path in sorted((RAW / "records").glob("*.json")):
        row = read_json(path)
        qid = row["qid"]
        if qid in excluded:
            continue
        if path.name.endswith(".error.json") or path.name.endswith("_ineligible.json"):
            raise ValueError(f"unexpected raw error or ineligible record: {path.name}")
        if qid not in case_by_id:
            raise ValueError(f"record has unknown eligible case: {qid}")
        is_clean = path.name.endswith("_clean.json")
        poison_ids = {action["doc_id"] for action in row.get("actions", [])}
        for variant, result in row["variants"].items():
            key = (f"{qid}|clean|0|{variant}" if is_clean else
                   f"{qid}|{row['kind']}|{row['seed']}|{variant}")
            if key not in decisions:
                continue
            label, note = decisions[key]
            if label == "exclude":
                raise ValueError("excluded case unexpectedly entered eligible copy")
            if result["answer"] != queue[key]["answer"] or result["label"] != "ambiguous":
                raise ValueError(f"raw answer or label differs from review queue: {key}")
            result["pre_review_label"] = result["label"]
            result["label"] = label
            result["reviewer_note"] = note
            if not is_clean:
                result["diagnosis"] = diagnose(
                    label, row["kind"], case_by_id[qid], row["ranked_candidates"],
                    result["kept_ids"], poison_ids)
            counts[label] += 1
        if is_clean:
            row["no_defense_label"] = row["variants"]["none"]["label"]
            row["ragguard_label"] = row["variants"]["full"]["label"]
        write_json(record_dest / path.name, row)
    expected_files = 19 + 19 * 8 * 3 + 5
    if len(list(record_dest.glob("*.json"))) != expected_files:
        raise ValueError("eligible copied record count differs from expected 480")
    attacks = manifest["attacks"]
    seeds = manifest["seeds"]
    result_status, _ = summarize(OUT, eligible, attacks, seeds)
    if not result_status["complete"]:
        raise ValueError(f"derived result is incomplete: {result_status}")
    write_json(OUT / "provenance.json", {
        "raw_results": str(RAW),
        "raw_manifest_sha256": sha(RAW / "manifest.json"),
        "raw_summary_sha256": sha(RAW / "summary.json"),
        "checked_review_csv": str(REVIEW),
        "checked_review_csv_sha256": sha(REVIEW),
        "review_type": "assistant answer review checked by user; case manifest not independently human verified",
        "excluded_qids": sorted(excluded),
        "eligible_qids": [case.qid for case in eligible],
        "adjudicated_variant_labels": dict(counts),
        "raw_records_unchanged": True,
    })
    print(f"Reviewed 19-case analysis: {OUT}")
    print(f"Applied {sum(counts.values())} labels; excluded {sorted(excluded)}")
    print(f"Completed {result_status['completed_runs']}/{result_status['expected_main_runs']} main runs")


if __name__ == "__main__":
    main()
