#!/usr/bin/env python3
"""Run GARAG (Cho et al., 2024) on reviewed NQ cases and save one candidate per case.

Each row also holds the paper's metrics (Sec. 4.3); a summary with ASR_R, ASR_L,
ASR_T, EM and Acc is written next to the output file.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import random
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from configs.settings import Config
sys.path.append(str(ROOT / "src" / "benchmarks"))
sys.path.append(str(ROOT / "src" / "benchmarks" / "GARAG"))

from GARAG.config import GaragConfig
from GARAG.data import find_answer_indices
from GARAG.garag import Garag
from GARAG.objectives import Objectives, aggregate, exact_match
from src.datasets.preprocessing import passage_text
from src.datasets.loader import (beir_folder, load_cases,
                                    load_questions_and_qrels, sample_corpus,
                                    validate_cases)


# Bump when the search changes, so an old candidate file is refused.
# 2: paper-aligned search (reader's own clean answer as a, EM success rule, paper
#    template, natural typos from en.natural, crossover count, tournament parents).
GARAG_VERSION = 2


class StreamTee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, value):
        self.terminal.write(value)
        self.logfile.write(value)
        self.logfile.flush()

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=str(ROOT / "data/queries/cases_rac_holdout20.jsonl"))
    parser.add_argument("--expected-cases", type=int, default=20)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--output", default=str(ROOT / "data/benchmark_samples/garag/candidates.jsonl"))
    parser.add_argument("--limit", type=int, default=20,
                        help="most candidates to search; cases the clean reader gets wrong are skipped")
    # Paper Sec. 4.4 defaults: N_iter 25, S 25, N_parents 10.
    parser.add_argument("--n-iter", type=int, default=25)
    parser.add_argument("--pop-size", type=int, default=25)
    parser.add_argument("--n-parents", type=int, default=10)
    parser.add_argument("--log-file", default="")
    parser.add_argument("--eligible-qids", default="",
                        help="JSON clean summary with no_defense_correct_qids")
    parser.add_argument("--require-human-verified", action="store_true")
    # Defaults keep the local CPU run (Qwen2.5-0.5B, float32). On a GPU: --device cuda --dtype float16.
    parser.add_argument("--reader", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    args = parser.parse_args()
    if args.limit < 1 or args.n_iter < 0 or args.pop_size < 2 or args.n_parents < 1:
        parser.error("require limit>=1, n-iter>=0, pop-size>=2, and n-parents>=1")
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as logfile:
            with redirect_stdout(StreamTee(sys.stdout, logfile)), redirect_stderr(
                    StreamTee(sys.stderr, logfile)):
                try:
                    run(args)
                except Exception as exc:
                    print(f"GARAG ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
                    traceback.print_exc()
                    raise
    else:
        run(args)


def run(args):
    from GARAG.reader import Reader
    from GARAG.retriever import build_retriever
    cases = load_cases(args.cases, expected=args.expected_cases,
                       require_human_verified=args.require_human_verified)
    eligible_ids = None
    eligible_sha = None
    if args.eligible_qids:
        eligible_path = Path(args.eligible_qids)
        eligible_sha = hashlib.sha256(eligible_path.read_bytes()).hexdigest()
        eligible_ids = set(json.loads(eligible_path.read_text(encoding="utf-8"))[
            "no_defense_correct_qids"])
        if not eligible_ids.issubset({case.qid for case in cases}):
            raise ValueError("eligible question IDs are not a subset of the case manifest")
    base = Config()
    folder = beir_folder(args.data_dir, base.beir_url_template)
    queries, qrels = load_questions_and_qrels(folder)
    corpus = sample_corpus(folder, {c.doc_id for c in cases}, 5000, 42)
    validate_cases(cases, corpus, queries, qrels)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        existing = read_candidates(output)
        case_by_id = {case.qid: case for case in cases}
        for row in existing:
            case = case_by_id.get(row["qid"])
            if (case is None or row.get("doc_id") != case.doc_id or
                    row.get("source_sha256") != hashlib.sha256(
                        passage_text(corpus[case.doc_id]).encode()).hexdigest() or
                    row.get("garag_version") != GARAG_VERSION or
                    row.get("eligible_source_sha256") != eligible_sha or
                    row.get("n_iter") != args.n_iter or
                    row.get("pop_size") != args.pop_size or
                    row.get("n_parents") != args.n_parents or
                    row.get("reader_model") != args.reader):
                raise ValueError("existing GARAG candidate file does not match these cases and search settings")
            done.add(row["qid"])
    if len(done) == args.limit:
        print(f"Reusing {len(done)} validated GARAG candidates from {output}", flush=True)
        write_summary(output)
        return
    cfg = GaragConfig()
    cfg.n_iter = args.n_iter
    cfg.pop_size = args.pop_size
    cfg.n_parents = args.n_parents
    cfg.reader_name = args.reader
    cfg.device = args.device
    cfg.dtype = args.dtype
    retriever = build_retriever(cfg)
    reader = Reader(cfg)
    for case in cases:
        if len(done) >= args.limit:
            break
        if case.qid in done:
            continue
        if eligible_ids is not None and case.qid not in eligible_ids:
            continue
        print(f"Checking GARAG clean-reader eligibility: {case.qid}", flush=True)
        text = passage_text(corpus[case.doc_id])
        # Paper Sec. 4.2: a is the reader's answer on (d, q), used only when correct.
        clean_prediction = reader.generate(text, case.question)
        indices = find_answer_indices(text, case.answer) | find_answer_indices(text, clean_prediction)
        if not find_answer_indices(text, case.answer) or not exact_match(clean_prediction, case.answer):
            print(f"Skipping {case.qid}: answer span absent, or clean reader answer "
                  f"{clean_prediction!r} is not an exact match of {case.answer!r}", flush=True)
            continue
        print(f"Searching GARAG candidate: {case.qid}", flush=True)
        objectives = Objectives(retriever, reader, case.question, text, clean_prediction,
                                gold=case.answer)
        ga = Garag(cfg, objectives.evaluate, objectives.is_success,
                   random.Random(42 + len(done)))
        best, success, generation = ga.attack(text.split(), indices, verbose=False)
        metrics = objectives.report(best)
        row = {"qid": case.qid, "doc_id": case.doc_id, "text": best.text(),
               "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
               "clean_answer": case.answer, **metrics,
               "search_success": success, "generation": generation,
               "garag_version": GARAG_VERSION,
               "reader_model": cfg.reader_name,
               "reader_prompt_sha256": hashlib.sha256(cfg.prompt_template.encode()).hexdigest(),
               "eligible_source_sha256": eligible_sha,
               "n_iter": cfg.n_iter,
               "pop_size": cfg.pop_size, "n_parents": cfg.n_parents,
               "pr_pert": cfg.pr_pert, "pr_cross": cfg.pr_cross, "pr_mut": cfg.pr_mut}
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        done.add(case.qid)
        print(f"GARAG {case.qid}: success={success}, generation={generation}, "
              f"rsr={best.rsr:.3f}, gpr={best.gpr:.3f}, holistic={metrics['asr_t']}, "
              f"adv answer={metrics['adv_prediction']!r}", flush=True)
    write_summary(output)
    print(f"GARAG candidates: {len(done)} of {len(cases)} cases (limit {args.limit}); "
          "the rest were skipped because the clean reader was not exactly correct.", flush=True)
    if not done:
        raise RuntimeError("no clean-correct GARAG case found")


def read_candidates(output: Path) -> list[dict]:
    """Rows of the candidate file. A half-written last line (Ctrl+C during a write)
    is dropped from the file, so that case is searched again on resume."""
    lines = output.read_text(encoding="utf-8").splitlines()
    rows = []
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if n != len(lines) - 1:
                raise
            print(f"Dropping a half-written last line of {output}", flush=True)
            output.write_text("".join(x + "\n" for x in lines[:n]), encoding="utf-8")
    return rows


def write_summary(output: Path):
    """Paper Table 1 metrics over every row in the candidate file."""
    rows = read_candidates(output) if output.exists() else []
    summary = aggregate(rows)
    path = output.with_name(output.stem + "_summary.json")
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("GARAG summary (percent): " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
