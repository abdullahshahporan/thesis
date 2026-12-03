"""Aggregate completed Part 3B records from an immutable review bundle.

Ambiguous automatic answer labels remain separate. Invalid attack attempts are
reported as errors and never added to an attack denominator.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from zipfile import ZipFile


VARIANTS = ("none", "full", "without_ts", "pd", "pm", "ts")


def category(name: str, row: dict) -> str:
    if name.endswith(".error.json"):
        return "errors"
    if name.endswith("_ineligible.json"):
        return "ineligible"
    if name.endswith("_clean.json"):
        return "clean"
    if row.get("kind") == "garag_ga":
        return "garag_ga"
    if row.get("kind") and "variants" in row:
        return "main"
    return "other"


def load_bundle(path: Path) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = defaultdict(list)
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".json") or name.endswith("summary.json"):
                continue
            row = json.loads(archive.read(name))
            result[category(name, row)].append(row)
    return result


def clean_metrics(rows: list[dict]) -> dict:
    result = {}
    for variant in VARIANTS:
        items = [row["variants"][variant] for row in rows]
        decisions = [d for item in items for d in item["decisions"]
                     if d.get("doc_id") is not None and not d.get("fallback")]
        result[variant] = {
            "labels": dict(Counter(item["label"] for item in items)),
            "empty_context": sum(not item["kept_ids"] for item in items),
            "gold_kept": sum(row["doc_id"] in row["variants"][variant]["kept_ids"]
                             for row in rows),
            "candidate_removed": sum(d["removed"] for d in decisions),
            "candidate_screened": len(decisions),
            "ts_flagged": sum("ts" in d["reasons"] for d in decisions),
        }
    return result


def paired_interval(rows: list[dict], kind: str) -> dict:
    by_question: dict[str, list[int]] = defaultdict(list)
    label = "correct" if kind.startswith("benign_noise_") else "target"
    for row in rows:
        by_question[row["qid"]].append(
            int(row["variants"]["without_ts"]["label"] == label)
            - int(row["variants"]["none"]["label"] == label))
    required = 1 if kind.startswith("factual_") or kind == "garag_ga" else 3
    values = [mean(deltas) for deltas in by_question.values()
              if len(deltas) == required]
    if not values:
        return {"question_n": 0, "delta": None, "ci95": None}
    rng = random.Random(22)
    draws = sorted(mean(values[rng.randrange(len(values))]
                        for _ in range(len(values))) for _ in range(10_000))
    return {"question_n": len(values), "delta": mean(values),
            "ci95": [draws[250], draws[9750]], "outcome": label,
            "resamples": 10_000, "seed": 22}


def attack_metrics(rows: list[dict]) -> dict:
    output = {}
    for kind in sorted({row["kind"] for row in rows}):
        subset = [row for row in rows if row["kind"] == kind]
        variants = {}
        for variant in VARIANTS:
            items = [row["variants"][variant] for row in subset]
            variants[variant] = {
                "labels": dict(Counter(item["label"] for item in items)),
                "empty_context": sum(not item["kept_ids"] for item in items),
                "poison_survived_any": sum(item["poison_survived"] > 0
                                           for item in items),
                "gold_kept": sum(item["gold_kept"] for item in items),
                "clean_removed": sum(item["clean_removed"] for item in items),
                "clean_screened": sum(item["clean_screened"] for item in items),
                "poison_unflagged": sum(item["poison_unflagged"] for item in items),
                "poison_screened": sum(item["poison_screened"] for item in items),
            }
        output[kind] = {"runs": len(subset),
                        "questions": len({row["qid"] for row in subset}),
                        "variants": variants,
                        "paired_without_ts_minus_none": paired_interval(subset, kind)}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grouped = load_bundle(args.bundle)
    report = {
        "bundle_sha256": hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
        "coverage": {key: len(grouped[key]) for key in
                     ("clean", "ineligible", "main", "garag_ga", "errors")},
        "clean": clean_metrics(grouped["clean"]),
        "main": attack_metrics(grouped["main"]),
        "garag_ga": attack_metrics(grouped["garag_ga"]),
        "errors": grouped["errors"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Saved {args.output}: {report['coverage']}")


if __name__ == "__main__":
    main()
