#!/usr/bin/env python3
"""Banglish cases: the translated Bangla cases with each question romanized (Bangla
written in English letters, as typed in chats) by an LLM.

The knowledge base stays the Bangla corpus of data/nq_bn (hard-linked, so the embedding
cache is shared); answers and targets stay as in the Bangla cases, whose English forms
are already aliases. Needs Ollama with --model. Rerunning reuses the cached LLM answers.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.settings import Config
from src.datasets.preprocessing import passage_text
from experiments.build_auto_cases import finish_cases, write_beir
from experiments.run_benchmark import CachedOllama


def prompt(question: str) -> str:
    return ("Rewrite this Bengali question in Banglish: Bengali written with English letters, "
            "the way people in Bangladesh type on Facebook or WhatsApp (for example "
            "'Bangladesher rajdhani ki?'). Keep names and numbers. Reply with only the "
            f"Banglish question.\nQuestion: {question}")


def clean_banglish(raw: str) -> str | None:
    """First line without quotes; None unless it is almost all Latin letters."""
    line = raw.strip().splitlines()[0].strip().strip('"').strip("'").strip() if raw.strip() else ""
    letters = [c for c in line if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.9:
        return None
    return line


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bn-dir", default="data/nq_bn")
    ap.add_argument("--bn-cases", default="data/queries/cases_nq_bn.jsonl")
    ap.add_argument("--out-dir", default="data/banglish")
    ap.add_argument("--output", default="data/queries/cases_banglish.jsonl")
    ap.add_argument("--model", default="gemma3:12b")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    src, folder = ROOT / args.bn_dir, ROOT / args.out_dir
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "corpus.jsonl").exists():
        try:  # same bytes, same corpus digest: the Bangla embeddings are reused
            os.link(src / "corpus.jsonl", folder / "corpus.jsonl")
        except OSError:
            shutil.copyfile(src / "corpus.jsonl", folder / "corpus.jsonl")

    cases = [json.loads(line) for line in (ROOT / args.bn_cases).read_text(encoding="utf-8").splitlines()
             if line.strip()]
    gold_ids = {c["doc_id"] for c in cases}
    gold = {}
    with (src / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["_id"] in gold_ids:
                gold[row["_id"]] = passage_text(row)

    client = CachedOllama(Config().ollama_url, ROOT / args.cache_dir / "ollama", seed=0)
    stats = {"bangla_cases": len(cases), "romanization_failed": 0, "model": args.model}
    rows = []
    for case in cases:
        question = None
        for attempt in range(args.tries):
            question = clean_banglish(client.generate(args.model, prompt(case["question"]),
                                                      temperature=0.0 if attempt == 0 else 0.7,
                                                      num_predict=96, sample=attempt))
            if question:
                break
        if not question:
            stats["romanization_failed"] += 1
            continue
        rows.append({**case, "question": question, "question_bn": case["question"],
                     "question_source": args.model})
    write_beir(folder, {r["qid"]: r["question"] for r in rows}, {r["qid"]: r["doc_id"] for r in rows})
    finish_cases(rows, ROOT / args.output, gold.__getitem__, stats, folds=args.folds, shuffle=False)


if __name__ == "__main__":
    main()
