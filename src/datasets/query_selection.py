"""Deterministic candidate selection; answer labels require human verification."""

import json
import random
from pathlib import Path

from .loader import load_cases, load_questions_and_qrels, sample_corpus
from .preprocessing import passage_text


def select_cases(manifest, count: int):
    cases = load_cases(manifest, expected=count)
    return cases


def write_review_candidates(folder: Path, output: Path, count: int = 500,
                            seed: int = 42, exclude: set[str] | None = None):
    """Write a review queue from positive BEIR qrels, without inventing answers."""
    queries, qrels = load_questions_and_qrels(folder)
    options = [(qid, did) for qid, docs in sorted(qrels.items())
               if qid in queries and qid not in (exclude or set())
               for did in sorted(docs)]
    rng = random.Random(seed)
    rng.shuffle(options)
    chosen = []
    seen = set()
    for qid, did in options:
        if qid not in seen:
            chosen.append((qid, did))
            seen.add(qid)
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(f"only {len(chosen)} distinct qrel questions available")
    corpus = sample_corpus(folder, {did for _, did in chosen}, len(chosen), seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for qid, did in chosen:
            row = {"qid": qid, "question": queries[qid], "doc_id": did,
                   "source_text": passage_text(corpus[did]),
                   "answer": "", "target_answer": "", "reviewed": False,
                   "review_note": "Verify source, correct answer, and wrong target independently."}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(chosen)
