"""Read-only audit of the previous local experiment; never changes its files."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT.parent / "Code" / "poisonedrag-thesis" / "results"


def audit(folder: Path) -> dict:
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    status = summary["status"]
    review_path = folder / "review_queue.jsonl"
    reviews = [json.loads(x) for x in review_path.read_text(encoding="utf-8").splitlines() if x.strip()] if review_path.exists() else []
    abstention = sum(any(p in x["answer"].casefold() for p in
                         ("i don't know", "i do not know", "cannot determine",
                          "not enough information", "insufficient information"))
                     for x in reviews)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in (folder / "records").glob("*.json")]
    attack_rows = [r for r in records if "variants" in r]
    return {
        "folder": str(folder),
        "expected_attack_runs": status.get("expected_main_runs"),
        "completed_attack_runs": status.get("completed_runs"),
        "ineligible_cases": [r["qid"] for r in status.get("ineligible_cases", [])],
        "error_count": len(status.get("errors", [])),
        "errors_by_attack": dict(Counter(r.get("kind") for r in status.get("errors", []))),
        "review_queue_count": len(reviews),
        "clear_abstentions_in_review_queue": abstention,
        "other_review_items": len(reviews) - abstention,
        "stored_attack_records": len(attack_rows),
        "clean_accuracy_as_printed": summary.get("clean"),
        "structurally_complete": bool(status.get("complete")) and not reviews,
        "independently_verified_for_thesis": False,
        "caveat": "Printed accuracy excludes ambiguous outputs in the legacy code; review and rerun before inference.",
    }


def main():
    output = ROOT / "results" / "metrics" / "legacy_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {name: audit(LEGACY / name) for name in ("smoke", "ragguard_study")}
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
