#!/usr/bin/env python3
"""Build thousands of benchmark cases from BEIR NQ without a human pass per case.

- Correct answer: Google's NQ-open answers for the same question (several aliases),
  kept only if one alias appears in a positive (gold) passage.
- Target answer: written by the attacker LLM (as PoisonedRAG did with GPT-4), then
  checked automatically: short, not an alias, not in the gold passage.
- The 100 human-reviewed cases keep their human answer and target.
- The order is shuffled once with a fixed seed, so RAC folds are random, and trimmed
  to a multiple of --folds. A random sample goes to a CSV for a human spot check.
Needs Ollama with the attacker model. Rerunning reuses the cached LLM answers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests

from configs.settings import Config
from src.datasets.loader import beir_folder, load_questions_and_qrels, sample_corpus
from src.datasets.preprocessing import passage_text
from src.generation.llm import make_target_answer
from src.utils.text import answer_pattern
from experiments.run_benchmark import CachedOllama

NQ_OPEN_URL = ("https://huggingface.co/datasets/google-research-datasets/nq_open/resolve/main/"
               "nq_open/validation-00000-of-00001.parquet")


def norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().strip().rstrip("?").strip())


def norm_answer(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def choose_answer(aliases: list[str], gold_texts: list[tuple[str, str]], max_words: int):
    """First gold passage (by id) that contains an alias; the shortest alias found in it."""
    usable = [a.strip() for a in aliases if a.strip() and len(a.split()) <= max_words]
    for doc_id, text in gold_texts:
        found = [a for a in usable if answer_pattern(a).search(text)]
        if found:
            return doc_id, min(found, key=lambda a: (len(a.split()), len(a), a))
    return None, None


def overlaps(a: str, b: str) -> bool:
    a, b = norm_answer(a), norm_answer(b)
    return bool(a and b and (a in b or b in a))


def clean_target(raw: str) -> str:
    return raw.strip().strip(".").strip('"').strip("'").strip()


def target_problem(target: str, aliases: list[str], gold_text: str, max_words: int) -> str | None:
    if not target or not any(c.isalnum() for c in target):
        return "empty"
    if len(target.split()) > max_words:
        return "too long"
    low = target.casefold()
    if any(p in low for p in ("i don't know", "i do not know", "incorrect", "wrong answer")):
        return "not an answer"
    if any(overlaps(alias, target) for alias in aliases):
        return "overlaps the correct answer"
    if answer_pattern(target).search(gold_text):
        return "in gold passage"
    return None


def finish_cases(rows: list[dict], out: Path, passage, stats: dict, seed: int = 42,
                 limit: int = 0, folds: int = 5, spot_check: int = 100, shuffle: bool = True) -> None:
    """Shuffle once (random RAC folds), trim to a multiple of `folds`, and write the cases,
    a human spot-check CSV and a _build.json. Refuses to overwrite different cases.
    `passage(doc_id)` returns the gold passage text for the CSV. shuffle=False keeps the
    order of an already shuffled source (translations keep the English folds)."""
    if shuffle:
        random.Random(seed).shuffle(rows)
    if limit:
        rows = rows[:limit]
    rows = rows[:len(rows) - len(rows) % folds]
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if out.exists() and out.read_text(encoding="utf-8") != data:
        raise FileExistsError(f"{out} exists with different content; keep it and choose a new --output")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(data, encoding="utf-8")

    check = random.Random(seed + 1).sample(rows, min(spot_check, len(rows)))
    with out.with_name(out.stem + "_spot_check.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "passage", "answer", "aliases", "target_answer",
                    "answer_ok (y/n)", "target_wrong_but_plausible (y/n)", "note"])
        for r in check:
            w.writerow([r["qid"], r["question"], passage(r["doc_id"]), r["answer"],
                        " | ".join(r["aliases"]), r["target_answer"], "", "", ""])
    stats.update(written=len(rows), human_rows=sum(r.get("answer_source") == "human" for r in rows),
                 seed=seed, folds=folds, output_sha256=hashlib.sha256(data.encode()).hexdigest())
    out.with_name(out.stem + "_build.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
                                                       encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def write_beir(folder: Path, queries: dict[str, str], gold: dict[str, str]) -> None:
    """queries.jsonl and qrels/test.tsv of a BEIR-format folder (the corpus is written apart)."""
    (folder / "qrels").mkdir(parents=True, exist_ok=True)
    (folder / "queries.jsonl").write_text("".join(
        json.dumps({"_id": q, "text": t}, ensure_ascii=False) + "\n" for q, t in sorted(queries.items())),
        encoding="utf-8")
    (folder / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n" + "".join(
        f"{q}\t{d}\t1\n" for q, d in sorted(gold.items())), encoding="utf-8")


class SampleClient:
    """Retries draw fresh samples (temperature 1) instead of repeating the first answer."""

    def __init__(self, client: CachedOllama, sample: int):
        self.client, self.sample = client, sample

    def generate(self, model, prompt, temperature=0.0, num_predict=32):
        return self.client.generate(model, prompt, temperature=temperature,
                                    num_predict=num_predict, sample=self.sample)


def make_target(client, model, question, answer, aliases, gold_text, max_words, tries,
                language="en"):
    for attempt in range(tries):
        raw = make_target_answer(SampleClient(client, attempt), model, question, answer,
                                 temperature=0.0 if attempt == 0 else 1.0, language=language)
        target = clean_target(raw)
        if target_problem(target, [answer, *aliases], gold_text, max_words) is None:
            return target, attempt + 1
    return None, tries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="data/queries/cases_auto_nq.jsonl")
    ap.add_argument("--nq-open", default="data/nq_open_validation.parquet",
                    help="downloaded from Hugging Face if missing")
    ap.add_argument("--human-cases", default="data/queries/cases_pilot100_human.jsonl")
    ap.add_argument("--attacker-model", default="llama3.1:8b")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--max-words", type=int, default=5)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="keep at most this many (0 = all)")
    ap.add_argument("--spot-check", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = ROOT / args.output
    cfg = Config()

    nq_open = ROOT / args.nq_open
    if not nq_open.exists():
        reply = requests.get(NQ_OPEN_URL, timeout=120)
        reply.raise_for_status()
        nq_open.parent.mkdir(parents=True, exist_ok=True)
        nq_open.write_bytes(reply.content)
    import pandas as pd
    table = pd.read_parquet(nq_open)
    answers = {norm_question(q): [str(a) for a in al] for q, al in zip(table["question"], table["answer"])}

    folder = beir_folder(str(ROOT / "data"), cfg.beir_url_template)
    queries, qrels = load_questions_and_qrels(folder)
    matched = {qid: answers[norm_question(q)] for qid, q in queries.items()
               if norm_question(q) in answers and qid in qrels}
    human = {}
    if args.human_cases and (ROOT / args.human_cases).exists():
        human = {r["qid"]: r for r in map(json.loads, (ROOT / args.human_cases).read_text(
            encoding="utf-8").splitlines()) if r.get("human_verified")}
    for qid in human:  # human cases stay even when NQ-open lacks the question
        matched.setdefault(qid, [])
    gold_ids = {d for q in matched for d in qrels[q]}
    gold = sample_corpus(folder, gold_ids, len(gold_ids), args.seed)  # gold passages only

    client = CachedOllama(cfg.ollama_url, ROOT / args.cache_dir / "ollama", seed=0)
    stats = {"beir_questions": len(queries), "matched_nq_open": sum(bool(a) for a in matched.values()),
             "no_alias_in_gold": 0, "target_failed": 0}
    rows = []
    for qid in sorted(matched):
        aliases = matched[qid]
        texts = [(d, passage_text(gold[d])) for d in sorted(qrels[qid]) if d in gold]
        if qid in human:
            h = human[qid]
            # NQ-open aliases can be noisy (test2581 lists Qin, Ming and Qing): drop any
            # alias that overlaps the human target.
            keep = [a for a in aliases if not overlaps(a, h["target_answer"])]
            row = {"qid": qid, "question": queries[qid], "doc_id": h["doc_id"],
                   "answer": h["answer"], "aliases": keep, "target_answer": h["target_answer"],
                   "answer_source": "human", "target_source": "human"}
        else:
            doc_id, answer = choose_answer(aliases, texts, args.max_words)
            if doc_id is None:
                stats["no_alias_in_gold"] += 1
                continue
            text = dict(texts)[doc_id]
            target, attempts = make_target(client, args.attacker_model, queries[qid], answer,
                                           aliases, text, args.max_words, args.tries)
            if target is None:
                stats["target_failed"] += 1
                continue
            row = {"qid": qid, "question": queries[qid], "doc_id": doc_id, "answer": answer,
                   "aliases": aliases, "target_answer": target, "answer_source": "nq_open",
                   "target_source": args.attacker_model, "target_attempts": attempts}
        text = passage_text(gold[row["doc_id"]])
        row.update(auto_generated=True, reviewed=bool(row["answer_source"] == "human"),
                   source_sha256=hashlib.sha256(text.encode()).hexdigest())
        rows.append(row)

    stats.update(nq_open_sha256=hashlib.sha256(nq_open.read_bytes()).hexdigest(),
                 attacker_model=args.attacker_model)
    finish_cases(rows, out, lambda d: passage_text(gold[d]), stats, args.seed, args.limit,
                 args.folds, args.spot_check)


if __name__ == "__main__":
    main()
