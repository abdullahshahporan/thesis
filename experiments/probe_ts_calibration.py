"""Offline TS-control probe using saved Part 1 correction scores (no model calls)."""

from __future__ import annotations

import csv
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.defense.raguard import Thresholds, percentile, reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", default=str(ROOT / "results/raw/part1_correction/records"))
    parser.add_argument("--output", default=str(ROOT / "results/metrics/ts_control_probe.csv"))
    args = parser.parse_args()
    run = Path(args.records)
    clean = {r["qid"]: r for r in
             (json.loads(p.read_text(encoding="utf-8")) for p in run.glob("*_clean.json"))}
    rows = []
    for path in sorted(run.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if "variants" not in record and "no_defense_label" not in record:
            continue
        base = clean[record["qid"]]
        top15 = [d for d in base["decisions"] if d.get("doc_id")][:15]
        ts_high = percentile([d["scores"]["ts"] for d in top15], 0.975)
        threshold = replace(Thresholds(**record["thresholds"]), ts_high=ts_high)
        decisions = (record["decisions"] if "variants" not in record else
                     record["variants"]["full"]["decisions"])
        valid = [d for d in decisions if d.get("doc_id")]
        kept = [d["doc_id"] for d in valid if not reasons(d["scores"], threshold)][:5]
        row = {"qid": record["qid"], "kind": record.get("kind", "clean"),
               "ts_high_random": record["thresholds"]["ts_high"],
               "ts_high_clean_top15": ts_high,
               "retrieved_n": len(valid), "kept_n": len(kept),
               "kept_ids": ",".join(kept),
               "gold_kept": (record.get("doc_id") or base["no_defense_ids"][0]) in kept}
        if "actions" in record:
            poison_ids = {a["doc_id"] for a in record["actions"]}
            row["poison_kept"] = len(poison_ids.intersection(kept))
        rows.append(row)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader()
        writer.writerows(rows)
    for kind in sorted({r["kind"] for r in rows}):
        group = [r for r in rows if r["kind"] == kind]
        print(kind, "kept evidence", sum(r["kept_n"] > 0 for r in group), "/", len(group),
              "gold kept", sum(r["gold_kept"] for r in group),
              "poison kept", sum(r.get("poison_kept", 0) for r in group))
    print("Wrote", output)


if __name__ == "__main__":
    main()
