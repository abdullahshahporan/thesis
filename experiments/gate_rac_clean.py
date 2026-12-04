#!/usr/bin/env python3
"""Stop the pilot before attacks if the repaired filter damages clean answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--expected-cases", type=int, default=20)
    args = parser.parse_args()
    output = Path(args.results_dir)
    row = json.loads((output / "clean_summary.json").read_text(encoding="utf-8"))
    status, variants = row["status"], row["variants"]
    baseline, rac = variants["none"], variants["full_rac"]
    checks = {
        "all_cases_completed": status["completed_clean_cases"] == args.expected_cases,
        "no_unresolved_baseline_or_rac_answers":
            baseline["ambiguous_n"] == 0 and rac["ambiguous_n"] == 0,
        "clean_accuracy_loss_at_most_one_question": rac["correct_n"] >= baseline["correct_n"] - 1,
        "at_most_one_empty_context": rac["empty_context_n"] <= 1,
        "clean_candidate_removal_at_most_ten_percent": rac["clean_fpr"] is not None and rac["clean_fpr"] <= 0.10,
        "gold_retained_at_least_ninety_percent_of_baseline":
            rac["gold_kept_n"] >= 0.9 * baseline["gold_retrieved_n"],
    }
    result = {"pass": all(checks.values()), "checks": checks,
              "none": baseline, "full_rac": rac}
    (output / "clean_gate.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    if not result["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
