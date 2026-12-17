#!/usr/bin/env python3
"""Bangla twin of the English automatic run: the whole BEIR NQ corpus and the cases,
machine-translated with NLLB-200 (English -> Bengali).

- Corpus: every passage, sentence by sentence (NLLB is trained on sentences), into
  data/nq_bn/corpus.jsonl with the same passage ids. Titles are translated once each.
  Work is saved in chunks under data/nq_bn/work/, so a stopped run resumes there.
- Cases (data/queries/cases_auto_nq.jsonl): question, answer and target translated.
  A case is kept only if the Bangla answer (or an English alias) appears in the
  translated gold passage and the Bangla target does not. The English answer forms
  stay as aliases and the English target as a target alias. The English order (and so
  the RAC folds) is kept.
Needs a GPU for a sensible run time; the case step needs no LLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.datasets.preprocessing import passage_text
from src.utils.text import answer_pattern, split_sentences
from experiments.build_auto_cases import finish_cases, overlaps, write_beir


class Translator:
    def __init__(self, model_name: str, batch: int, max_tokens: int = 256):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.bos = self.tok.convert_tokens_to_ids("ben_Beng")
        self.batch, self.max_tokens = batch, max_tokens

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> list[str]:
        unique = sorted({t for t in texts if t.strip()}, key=len)  # similar lengths share a batch
        done: dict[str, str] = {}
        i, bs = 0, self.batch
        while i < len(unique):
            part = unique[i:i + bs]
            enc = self.tok(part, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_tokens).to(self.device)
            try:
                out = self.model.generate(**enc, forced_bos_token_id=self.bos, num_beams=1, do_sample=False,
                                          max_new_tokens=min(self.max_tokens, 2 * enc["input_ids"].shape[1] + 10))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                continue
            for src, dst in zip(part, self.tok.batch_decode(out, skip_special_tokens=True)):
                done[src] = dst.strip()
            i += len(part)
        return [done.get(t, "") for t in texts]


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def translate_corpus(translate: Translator, src: Path, out: Path, chunk: int) -> None:
    work = out.parent / "work"
    work.mkdir(parents=True, exist_ok=True)
    titles_path = work / "titles.jsonl"
    titles = {r["en"]: r["bn"] for r in read_jsonl(titles_path)} if titles_path.exists() else {}
    rows, part, started, new_rows = [], 0, time.monotonic(), 0
    total = sum(1 for _ in src.open(encoding="utf-8"))

    def flush(rows, part):
        nonlocal new_rows
        path = work / f"corpus_{part:05d}.jsonl"
        if path.exists():
            return
        new = sorted({r.get("title", "") for r in rows} - titles.keys() - {""})
        if new:
            with titles_path.open("a", encoding="utf-8") as f:
                for en, bn in zip(new, translate(new)):
                    titles[en] = bn
                    f.write(json.dumps({"en": en, "bn": bn}, ensure_ascii=False) + "\n")
        sentences = [split_sentences(r.get("text", "")) for r in rows]
        flat = translate([s for group in sentences for s in group])
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            k = 0
            for r, group in zip(rows, sentences):
                text = " ".join(flat[k:k + len(group)]).strip()
                k += len(group)
                f.write(json.dumps({"_id": r["_id"], "title": titles.get(r.get("title", ""), ""),
                                    "text": text}, ensure_ascii=False) + "\n")
        os.replace(tmp, path)  # a stopped run never leaves a half chunk under the real name
        new_rows += len(rows)
        rate = new_rows / max(time.monotonic() - started, 1e-9)
        print(f"[translate] {part * chunk + len(rows)}/{total} passages ({rate:.1f}/s this session)",
              flush=True)

    for row in read_jsonl(src):
        rows.append(row)
        if len(rows) == chunk:
            flush(rows, part)
            rows, part = [], part + 1
    if rows:
        flush(rows, part)
        part += 1
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for i in range(part):
            f.write((work / f"corpus_{i:05d}.jsonl").read_text(encoding="utf-8"))
    os.replace(tmp, out)
    for i in range(part):
        (work / f"corpus_{i:05d}.jsonl").unlink()


def bangla_case(case: dict, gold_bn: str, q_bn: str, a_bn: str, t_bn: str, max_words: int):
    """The translated case, or (None, reason)."""
    english = [case["answer"], *case.get("aliases", [])]
    if not q_bn:
        return None, "question_untranslated"
    if a_bn and len(a_bn.split()) <= max_words and answer_pattern(a_bn).search(gold_bn):
        answer, aliases = a_bn, english
    else:
        found = [a for a in english if len(a.split()) <= max_words and answer_pattern(a).search(gold_bn)]
        if not found:
            return None, "answer_not_in_translated_gold"
        answer = found[0]
        aliases = [a for a in [a_bn, *english] if a and a != answer]
    target_en = case["target_answer"]
    if (not t_bn or len(t_bn.split()) > max_words
            or any(overlaps(a, t) for a in (answer, *aliases) for t in (t_bn, target_en))
            or any(answer_pattern(t).search(gold_bn) for t in (t_bn, target_en))):
        return None, "target_unusable"
    unique = {}
    for a in aliases:
        if a.casefold() != answer.casefold():
            unique.setdefault(a.casefold(), a)
    aliases = list(unique.values())
    return {"qid": case["qid"], "question": q_bn, "doc_id": case["doc_id"], "answer": answer,
            "aliases": aliases, "target_answer": t_bn,
            "target_aliases": [target_en] if target_en.casefold() != t_bn.casefold() else [],
            "answer_source": case.get("answer_source", "") + "+nllb",
            "target_source": case.get("target_source", "") + "+nllb",
            "question_en": case["question"], "auto_generated": True, "reviewed": False,
            "source_sha256": hashlib.sha256(gold_bn.encode()).hexdigest()}, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", default="data/nq")
    ap.add_argument("--out-dir", default="data/nq_bn")
    ap.add_argument("--cases", default="data/queries/cases_auto_nq.jsonl")
    ap.add_argument("--output", default="data/queries/cases_nq_bn.jsonl")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--batch", type=int, default=96, help="sentences per batch (halved on out-of-memory)")
    ap.add_argument("--chunk", type=int, default=20000, help="passages per saved work file")
    ap.add_argument("--max-words", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    folder = ROOT / args.out_dir
    corpus_bn = folder / "corpus.jsonl"
    translate = Translator(args.model, args.batch)
    if not corpus_bn.exists():
        translate_corpus(translate, ROOT / args.source_dir / "corpus.jsonl", corpus_bn, args.chunk)

    cases = list(read_jsonl(ROOT / args.cases))
    gold_ids = {c["doc_id"] for c in cases}
    gold = {r["_id"]: passage_text(r) for r in read_jsonl(corpus_bn) if r["_id"] in gold_ids}
    q_bn = translate([c["question"] for c in cases])
    a_bn = translate([c["answer"] for c in cases])
    t_bn = translate([c["target_answer"] for c in cases])
    stats = {"english_cases": len(cases), "question_untranslated": 0,
             "answer_not_in_translated_gold": 0, "target_unusable": 0, "model": args.model}
    rows = []
    for case, q, a, t in zip(cases, q_bn, a_bn, t_bn):
        row, reason = bangla_case(case, gold[case["doc_id"]], q, a.strip(" ."), t.strip(" ."), args.max_words)
        if row is None:
            stats[reason] += 1
        else:
            rows.append(row)
    write_beir(folder, {r["qid"]: r["question"] for r in rows}, {r["qid"]: r["doc_id"] for r in rows})
    finish_cases(rows, ROOT / args.output, gold.__getitem__, stats, folds=args.folds, shuffle=False)


if __name__ == "__main__":
    main()
