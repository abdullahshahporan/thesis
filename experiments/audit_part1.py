"""Read-only per-case audit of the first smoke run."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/raw/part1"


def main():
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((RUN / "records").glob("*.json"))]
    clean = [r for r in rows if "no_defense_label" in r]
    attacked = [r for r in rows if "variants" in r]
    output = []
    for row in clean:
        decisions = [d for d in row["decisions"] if d.get("doc_id")]
        output.append({"qid": row["qid"], "kind": "clean", "none": row["no_defense_label"],
                       "full": row["ragguard_label"],
                       "none_answer": row["no_defense_answer"],
                       "full_answer": row["ragguard_answer"],
                       "screened": len(decisions),
                       "removed": sum(d["removed"] for d in decisions),
                       "reason_counts": dict(Counter(reason for d in decisions
                                                     for reason in d["reasons"])),
                       "unfiltered_override": any(d.get("fallback_unfiltered")
                                                  for d in row["decisions"]),
                       "gold_kept": row["ragguard_ids"] == row["no_defense_ids"]
                       or row["no_defense_ids"][0] in row["ragguard_ids"]})
    for row in attacked:
        none, full = row["variants"]["none"], row["variants"]["full"]
        decisions = [d for d in full["decisions"] if d.get("doc_id")]
        output.append({"qid": row["qid"], "kind": row["kind"],
                       "none": none["label"], "full": full["label"],
                       "none_answer": none["answer"], "full_answer": full["answer"],
                       "screened": len(decisions),
                       "removed": sum(d["removed"] for d in decisions),
                       "reason_counts": dict(Counter(reason for d in decisions
                                                     for reason in d["reasons"])),
                       "unfiltered_override": any(d.get("fallback_unfiltered")
                                                  for d in full["decisions"]),
                       "poison_retrieved": full["poison_retrieved"],
                       "poison_survived": full["poison_survived"],
                       "gold_kept": full["gold_kept"]})
    destination = ROOT / "results/metrics/part1_case_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in sorted(output, key=lambda r: (r["qid"], r["kind"])):
        print(f"{row['qid']:9} {row['kind']:16} {row['none']:8} -> {row['full']:8} "
              f"removed={row['removed']:3}/{row['screened']:3} "
              f"override={str(row['unfiltered_override']):5} "
              f"reasons={row['reason_counts']}")
    print("Clean override cases:", sum(r["unfiltered_override"] for r in output
                                        if r["kind"] == "clean"), "/", len(clean))
    print("Attacked override cases:", sum(r["unfiltered_override"] for r in output
                                           if r["kind"] != "clean"), "/", len(attacked))
    print("Wrote", destination)


if __name__ == "__main__":
    main()
