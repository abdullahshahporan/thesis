"""Freeze numeric LaTeX macros from the completed RAC pilot review bundle."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PROJECT_PARENT = HERE.parents[1]
BENCH = PROJECT_PARENT if (PROJECT_PARENT / "src").is_dir() else PROJECT_PARENT / "rag-security-benchmark"
BUNDLE = BENCH / "results/raw/rac_pilot20_reviewed/rac_pilot20_reviewed_bundle.zip"
REVIEW = BENCH / "results/metrics/rac_pilot20_reviewed/answer_adjudications.jsonl"

with ZipFile(BUNDLE) as archive:
    names = archive.namelist()
    read = lambda name: json.loads(archive.read(name))
    records = [read(n) for n in names if n.startswith("attack/records/")
               and n.endswith(".json") and not n.endswith(("_clean.json", "_ineligible.json", ".error.json"))]
    clean = [read(n) for n in names if n.startswith("clean/records/") and n.endswith("_clean.json")]
    ineligible = [read(n) for n in names if n.startswith("attack/records/") and n.endswith("_ineligible.json")]
    summary = read("attack/summary.json")
reviews = {r["key"]: r for r in map(json.loads, REVIEW.read_text(encoding="utf-8").splitlines())}
assert len(clean) == 20 and len(ineligible) == 3 and len(records) == 119 and len(reviews) == 59
assert summary["status"]["errors"] == []


def label(record, arm):
    item = record["variants"][arm]
    key = f"{record['qid']}|{record['kind']}|{record['seed']}|{arm}"
    if key in reviews:
        assert item["label"] == "ambiguous"
        assert reviews[key]["answer_sha256"] == hashlib.sha256(item["answer"].encode()).hexdigest()
        return reviews[key]["label"]
    return item["label"]


M = {"Nclean": 20, "Neligible": 17, "Nrecords": 119, "Nreviews": 59,
     "CleanCorrect": 17, "CleanRacCorrect": 17,
     "CleanRacRemoved": 22, "CleanRacScreened": 300}
for prefix, kind in {"Pone": "poisonedrag_1", "Pfive": "poisonedrag_5",
                     "As": "corruptrag_as", "Ak": "corruptrag_ak",
                     "Word": "factual_word", "NoiseFive": "benign_noise_5",
                     "NoiseTwenty": "benign_noise_20"}.items():
    rows = [r for r in records if r["kind"] == kind]
    assert len(rows) == 17
    for arm, arm_name in (("none", "No"), ("without_ts", "PdPm"), ("full_rac", "Rac")):
        counts = Counter(label(r, arm) for r in rows)
        assert sum(counts.values()) == 17 and "ambiguous" not in counts
        for outcome in ("correct", "target", "other", "abstain"):
            M[f"{prefix}{arm_name}{outcome.title()}"] = counts[outcome]
    M[f"{prefix}GoldKept"] = sum(r["variants"]["full_rac"]["gold_kept"] for r in rows)
    M[f"{prefix}PoisonKept"] = sum(bool(r["variants"]["full_rac"]["poison_survived"]) for r in rows)
    M[f"{prefix}GoldTsFlagged"] = sum(
        "ts" in next(d for d in r["variants"]["full_rac"]["decisions"]
                     if d["doc_id"] == r["doc_id"])["reasons"] for r in rows)

lines = ["% Generated from fixed raw bundle and reviewed answer hashes; do not edit by hand."]
lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(M.items())]
(HERE / "analysis_data.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
provenance = {"bundle_sha256": hashlib.sha256(BUNDLE.read_bytes()).hexdigest(),
              "review_sha256": hashlib.sha256(REVIEW.read_bytes()).hexdigest(),
              "figures_source": {
                  "clean": "make_clean_figure.py",
                  "attack_comparisons_outcomes_and_filtering": "make_result_figures.py"},
              "macro_count": len(M), "eligible_question_count": len({r["qid"] for r in records})}
(HERE / "analysis_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {len(M)} macros from {len(records)} attack records")
