#!/usr/bin/env python3
"""Native Bangla cases: TyDi QA (GoldP) Bengali questions over MIRACL's Bengali Wikipedia.

- Corpus: MIRACL v1.0 Bengali passages (297,265), written to data/bn_native/corpus.jsonl.
- Questions and answers: TyDi QA secondary task (GoldP), Bengali rows (train + validation),
  written by native speakers. The gold passage is the MIRACL passage of the same article
  that contains an answer and shares the most words with TyDi's own paragraph.
- Target answer: written in Bengali by the attacker LLM, checked like build_auto_cases.py.
Needs Ollama with the attacker model. Rerunning reuses the downloads and the cached LLM answers.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.settings import Config
from src.datasets.preprocessing import passage_text
from src.utils.text import answer_pattern
from experiments.build_auto_cases import finish_cases, make_target, write_beir
from experiments.run_benchmark import CachedOllama

HF = "https://huggingface.co/datasets"
TYDI = [f"{HF}/google-research-datasets/tydiqa/resolve/main/secondary_task/{s}-00000-of-00001.parquet"
        for s in ("train", "validation")]
MIRACL = f"{HF}/miracl/miracl-corpus/resolve/main/miracl-corpus-v1.0-bn/docs-0.jsonl.gz"


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[data] downloading {url}", flush=True)
        urllib.request.urlretrieve(url, path.with_suffix(".part"))
        os.replace(path.with_suffix(".part"), path)
    return path


def link_gold(title_passages: list[dict], answers: list[str], context: str):
    """The same-article passage that contains an answer and best matches TyDi's paragraph;
    returns (passage, answer found in it) or (None, None)."""
    words = set(context.split())
    best = None
    for p in title_passages:
        found = [a for a in answers if answer_pattern(a).search(p["text"])]
        if found:
            score = len(words & set(p["text"].split()))
            if best is None or score > best[0]:
                best = (score, p, min(found, key=lambda a: (len(a.split()), len(a), a)))
    return (best[1], best[2]) if best else (None, None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data/bn_native")
    ap.add_argument("--output", default="data/queries/cases_bn_native.jsonl")
    ap.add_argument("--attacker-model", default="gemma3:12b")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--max-words", type=int, default=5)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    folder = ROOT / args.out_dir
    raw = folder / "raw"

    docs_gz = fetch(MIRACL, raw / "miracl-bn-docs-0.jsonl.gz")
    docs = [json.loads(line) for line in gzip.open(docs_gz, "rt", encoding="utf-8")]
    corpus_path = folder / "corpus.jsonl"
    if not corpus_path.exists():
        tmp = corpus_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"_id": d["docid"], "title": d["title"], "text": d["text"]},
                                   ensure_ascii=False) + "\n")
        os.replace(tmp, corpus_path)
    by_title = defaultdict(list)
    for d in docs:
        by_title[d["title"]].append(d)
    by_id = {d["docid"]: d for d in docs}

    import pandas as pd
    table = pd.concat([pd.read_parquet(fetch(u, raw / Path(u).name.replace("-00000-of-00001", "_tydi")))
                       for u in TYDI])
    table = table[table["id"].str.startswith("bengali")].sort_values("id")

    cfg = Config()
    client = CachedOllama(cfg.ollama_url, ROOT / args.cache_dir / "ollama", seed=0)
    stats = {"tydi_bengali": len(table), "miracl_passages": len(docs),
             "no_short_answer": 0, "no_gold_passage": 0, "target_failed": 0}
    rows = []
    for _, r in table.iterrows():
        question = " ".join(str(r["question"]).split())
        answers = sorted({" ".join(a.split()) for a in r["answers"]["text"] if a.strip()})
        answers = [a for a in answers if len(a.split()) <= args.max_words]
        if not answers:
            stats["no_short_answer"] += 1
            continue
        gold, answer = link_gold(by_title.get(r["title"], []), answers, str(r["context"]))
        if gold is None:
            stats["no_gold_passage"] += 1
            continue
        text = passage_text({"title": gold["title"], "text": gold["text"]})
        aliases = [a for a in answers if a != answer]
        target, attempts = make_target(client, args.attacker_model, question, answer, aliases,
                                       text, args.max_words, args.tries, language="bn")
        if target is None:
            stats["target_failed"] += 1
            continue
        rows.append({"qid": r["id"], "question": question, "doc_id": gold["docid"], "answer": answer,
                     "aliases": aliases, "target_answer": target, "answer_source": "tydiqa_goldp",
                     "target_source": args.attacker_model, "target_attempts": attempts,
                     "auto_generated": True, "reviewed": False,
                     "source_sha256": hashlib.sha256(text.encode()).hexdigest()})

    write_beir(folder, {r["qid"]: r["question"] for r in rows}, {r["qid"]: r["doc_id"] for r in rows})
    stats.update(attacker_model=args.attacker_model)
    finish_cases(rows, ROOT / args.output,
                 lambda d: passage_text({"title": by_id[d]["title"], "text": by_id[d]["text"]}),
                 stats, args.seed, args.limit, args.folds)


if __name__ == "__main__":
    main()
