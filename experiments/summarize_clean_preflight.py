"""Summarize a clean-only benchmark without treating unanswered cases as complete attacks."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--expected-cases", type=int, required=True)
    args = parser.parse_args()
    output = Path(args.results_dir)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(
        (output / "records").glob("*_clean.json"))]
    ids = [row["qid"] for row in rows]
    if len(ids) != len(set(ids)) or not set(ids).issubset(set(manifest["case_ids"])):
        raise ValueError("clean records have duplicate or unknown question IDs")
    variants = {}
    review = []
    for name in manifest["filters"]:
        labels = [row["variants"][name]["label"] for row in rows]
        decisions = [d for row in rows for d in row["variants"][name]["decisions"]
                     if d.get("doc_id") is not None and not d.get("fallback")]
        variants[name] = {
            "labels": dict(Counter(labels)),
            "correct_n": labels.count("correct"),
            "ambiguous_n": labels.count("ambiguous"),
            "empty_context_n": sum(not row["variants"][name]["kept_ids"] for row in rows),
            "clean_fpr": (sum(d["removed"] for d in decisions) / len(decisions)
                          if decisions else None),
            "gold_retrieved_n": sum(row["doc_id"] in row["variants"]["none"]["kept_ids"]
                                    for row in rows),
            "gold_kept_n": sum(row["doc_id"] in row["variants"][name]["kept_ids"]
                                for row in rows),
        }
        for row in rows:
            item = row["variants"][name]
            if item["label"] == "ambiguous":
                review.append({"key": f"{row['qid']}|clean|0|{name}",
                               "question": row["question"], "gold": row["answer"],
                               "answer": item["answer"]})
    status = {"expected_cases": args.expected_cases, "completed_clean_cases": len(rows),
              "all_records_present": len(rows) == args.expected_cases,
              "unresolved_labels": len(review)}
    summary = {"status": status, "variants": variants,
               "no_defense_correct_qids": [row["qid"] for row in rows
                                            if row["variants"]["none"]["label"] == "correct"],
               "no_defense_unclear_qids": [row["qid"] for row in rows
                                            if row["variants"]["none"]["label"] == "ambiguous"]}
    (output / "clean_summary.json").write_text(json.dumps(
        summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "clean_review_queue.jsonl").open("w", encoding="utf-8") as stream:
        for row in review:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    lines = [f"# {args.expected_cases}-case clean preflight", "",
             f"Clean records: {len(rows)}/{args.expected_cases}; unresolved variant labels: {len(review)}.",
             "", "| Variant | Correct | Ambiguous | Empty context | Clean FPR | Gold retained |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, item in variants.items():
        fpr = "NA" if item["clean_fpr"] is None else f"{item['clean_fpr']:.3f}"
        lines.append(f"| {name} | {item['correct_n']} | {item['ambiguous_n']} | "
                     f"{item['empty_context_n']} | {fpr} | {item['gold_kept_n']} |")
    lines += ["", "A full attack comparison requires clean-answer eligibility review and a "
              "separately labeled similarity-calibration sensitivity protocol."]
    (output / "clean_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Clean preflight: {len(rows)}/{args.expected_cases} cases; review labels={len(review)}")
    if len(rows) != args.expected_cases:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
