"""Model-free analyses of a finished run's saved records (no Ollama, no GPU).

1. Verified-only sensitivity (audit AUD-003): attack outcomes with and without the
   records whose poison passages failed the generation check (fallback texts).
2. RAC rule replay: re-apply TS rules to the saved per-passage scores and report
   which passages each rule keeps. Answers are not regenerated, so this only measures
   evidence (poison kept, gold kept, empty context); outcomes need a real run.
   full100_v1 is development data: a rule chosen here must be tested on a new cohort.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_ATTACKS = ("poisonedrag_1", "poisonedrag_5", "poisonedrag_wb_1", "poisonedrag_wb_5",
                "corruptrag_as", "corruptrag_ak")
GROUPS = ((1, 3), (4, 5), (6, 10), (11, 15))


def group_cutoffs(decisions):
    """Per-question TS cutoff of each rank group, read back from the saved RAC decisions."""
    cut = {}
    for d in decisions:
        if d.get("doc_id") is None or d.get("fallback"):
            continue
        for g in GROUPS:
            if g[0] <= d["rank"] <= g[1]:
                cut[g] = d["ts_threshold_used"]
    return cut


def cutoff_at(cut, rank):
    for g, value in cut.items():
        if g[0] <= rank <= g[1]:
            return value
    raise ValueError(f"no cutoff for rank {rank}")


def replay(decisions, rule, k=5):
    """Kept IDs under a TS rule; None when every screened passage is removed (fallback needed)."""
    rows = [d for d in decisions if d.get("doc_id") is not None and not d.get("fallback")]
    cut = group_cutoffs(rows)
    kept = []
    for d in rows:
        other = [r for r in d["reasons"] if r != "ts"]  # PD/PM flags stay as saved
        if rule.startswith("ts_only"):
            other = []
        if rule in ("rac", "ts_only_rac"):
            limit = cutoff_at(cut, d["rank"])
        elif rule in ("rac_sr", "ts_only_sr"):  # rank among passages not yet removed
            limit = cutoff_at(cut, len(kept) + 1)
        elif rule == "rank_agnostic":  # the rank-1 cutoff at every rank
            limit = cut[GROUPS[0]]
        else:
            raise ValueError(rule)
        if not other and d["scores"]["ts"] < limit:
            kept.append(d["doc_id"])
    return kept[:k] if kept else None


RULES = ("rac", "rac_sr", "rank_agnostic", "ts_only_rac", "ts_only_sr")


def verified(record):
    return all(a.get("verified", True) for a in record["actions"] if a.get("op") == "add")


def load(run):
    folder = ROOT / "results/raw" / run
    attack = [json.loads(p.read_text(encoding="utf-8"))
              for p in sorted((folder / "attack/records").glob("*.json"))
              if not p.name.endswith((".error.json", "_clean.json", "_ineligible.json"))]
    clean = [json.loads(p.read_text(encoding="utf-8"))
             for p in sorted((folder / "clean/records").glob("*_clean.json"))]
    return [r for r in attack if r.get("kind") in TEXT_ATTACKS], clean


def sensitivity(attack, filters=("none", "full_rac")):
    rows = []
    for kind in TEXT_ATTACKS:
        group = [r for r in attack if r["kind"] == kind]
        subsets = [("all", group)]
        if kind != "corruptrag_as":  # AS is a fixed template with no generation check
            subsets.append(("verified_only", [r for r in group if verified(r)]))
        for subset, recs in subsets:
            for f in filters:
                n = len(recs)
                rows.append({"attack": kind, "subset": subset, "filter": f, "n": n,
                             "target": sum(r["variants"][f]["label"] == "target" for r in recs),
                             "substring_target": sum(bool(r["variants"][f].get("secondary_substring_asr"))
                                                     for r in recs),
                             "correct": sum(r["variants"][f]["label"] == "correct" for r in recs),
                             "abstain": sum(r["variants"][f]["label"] == "abstain" for r in recs)})
    return rows


def rac_replay(attack, clean):
    rows = []
    mismatch = 0
    for kind in TEXT_ATTACKS + ("clean",):
        recs = clean if kind == "clean" else [r for r in attack if r["kind"] == kind]
        stats = defaultdict(lambda: defaultdict(int))
        for r in recs:
            saved = r["variants"]["full_rac"]
            gold = r["doc_id"]
            for rule in RULES:
                kept = replay(saved["decisions"], rule)
                s = stats[rule]
                s["n"] += 1
                if kept is None:
                    s["needs_fallback"] += 1
                    continue
                s["gold_kept"] += gold in kept
                s["poison_kept"] += any(d.startswith("adv_") for d in kept)
                s["same_as_rac"] += kept == saved["kept_ids"][:5]
            if replay(saved["decisions"], "rac") not in (saved["kept_ids"][:5], None):
                mismatch += 1
        for rule in RULES:
            rows.append({"set": kind, "rule": rule, **stats[rule]})
    if mismatch:
        raise SystemExit(f"replay of the saved RAC rule disagrees with {mismatch} records")
    return rows


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys, restval=0)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full100_v1")
    args = ap.parse_args()
    attack, clean = load(args.run)
    out = ROOT / "results/metrics" / args.run
    out.mkdir(parents=True, exist_ok=True)
    write(out / "verified_only_sensitivity.csv", sensitivity(attack))
    write(out / "rac_rule_replay.csv", rac_replay(attack, clean))
