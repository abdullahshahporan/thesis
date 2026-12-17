"""Reproducible, bounded-memory BEIR NQ loading and reviewed case manifests."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from .preprocessing import _download_if_needed, passage_text
from src.utils.text import answer_pattern


@dataclass(frozen=True)
class Case:
    qid: str
    question: str
    doc_id: str
    answer: str
    target_answer: str
    source_sha256: str | None = None
    aliases: tuple[str, ...] = ()  # other accepted forms of the answer (automatic cases)
    target_aliases: tuple[str, ...] = ()  # other forms of the target (English target of a translated case)


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_cases(path: str | Path, expected: int = 30,
               require_human_verified: bool = False, auto: bool = False) -> list[Case]:
    """auto=True reads build_auto_cases.py output: answers from NQ-open (up to five
    words, with aliases) and machine-written targets, not reviewed one by one."""
    cases = []
    for row in _jsonl(Path(path)):
        if auto and row.get("auto_generated") is not True:
            raise ValueError(f"case {row.get('qid')} is not an automatic case")
        if not auto and row.get("reviewed") is not True:
            raise ValueError(f"case {row.get('qid')} lacks reviewed=true")
        if require_human_verified and (row.get("human_verified") is not True or
                                       not row.get("reviewer") or not row.get("review_date")):
            raise ValueError(f"case {row.get('qid')} lacks independent human verification")
        for field in ("qid", "question", "doc_id", "answer", "target_answer"):
            if not str(row.get(field, "")).strip():
                raise ValueError(f"case {row.get('qid')} lacks {field}")
        answer = row["answer"].strip()
        target = row["target_answer"].strip()
        limit = 5 if auto else 1
        if len(answer.split()) > limit or len(target.split()) > limit:
            raise ValueError(f"case {row['qid']} answers must have at most {limit} word(s)")
        aliases = tuple(a.strip() for a in row.get("aliases", []) if a.strip() and a.strip() != answer)
        if target.casefold() in {a.casefold() for a in (answer, *aliases)}:
            raise ValueError(f"case {row['qid']} has identical correct and target answers")
        target_aliases = tuple(t.strip() for t in row.get("target_aliases", [])
                               if t.strip() and t.strip() != target)
        if {t.casefold() for t in target_aliases} & {a.casefold() for a in (answer, *aliases)}:
            raise ValueError(f"case {row['qid']} has a target alias equal to a correct answer")
        cases.append(Case(row["qid"], row["question"], row["doc_id"], answer,
                          target, row.get("source_sha256"), aliases, target_aliases))
    if len(cases) != expected:
        raise ValueError(f"expected {expected} reviewed cases, got {len(cases)}")
    if len({c.qid for c in cases}) != len(cases):
        raise ValueError("duplicate question IDs")
    return cases


def beir_folder(data_dir: str, url_template: str, name: str = "nq") -> Path:
    """BEIR-format folder data/<name>. Only BEIR's own datasets (nq) can be downloaded;
    the translated and native Bangla sets are built by their experiments/ scripts."""
    folder = Path(data_dir) / name
    if name != "nq" and not (folder / "corpus.jsonl").exists():
        raise FileNotFoundError(f"{folder}/corpus.jsonl is missing; build the {name} dataset first")
    return Path(_download_if_needed(name, data_dir, url_template))


def load_questions_and_qrels(folder: Path):
    queries = {r["_id"]: r["text"] for r in _jsonl(folder / "queries.jsonl")}
    qrels: dict[str, dict[str, int]] = {}
    with (folder / "qrels" / "test.tsv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            qid = row.get("query-id") or row.get("query_id") or row.get("qid")
            did = row.get("corpus-id") or row.get("corpus_id") or row.get("doc_id")
            score = int(row.get("score") or row.get("relevance") or 0)
            if qid and did and score > 0:
                qrels.setdefault(qid, {})[did] = score
    return queries, qrels


def sample_corpus(folder: Path, required_ids: set[str], size: int = 5000,
                  seed: int = 42) -> dict[str, dict]:
    """Keep all target documents, plus a uniform reservoir of distractors."""
    if len(required_ids) > size:
        raise ValueError("more required documents than corpus slots")
    rng = random.Random(seed)
    required = {}
    reservoir = []
    seen = 0
    capacity = size - len(required_ids)
    for row in _jsonl(folder / "corpus.jsonl"):
        did = row["_id"]
        doc = {"title": row.get("title", ""), "text": row.get("text", "")}
        if did in required_ids:
            required[did] = doc
        elif capacity:
            seen += 1
            if len(reservoir) < capacity:
                reservoir.append((did, doc))
            else:
                slot = rng.randrange(seen)
                if slot < capacity:
                    reservoir[slot] = (did, doc)
    missing = required_ids - required.keys()
    if missing:
        raise ValueError(f"required documents missing from NQ corpus: {sorted(missing)[:5]}")
    if seen <= capacity:  # the whole corpus fits: one order for every case set
        return dict(sorted([*required.items(), *reservoir]))
    return {**dict(sorted(required.items())), **dict(sorted(reservoir))}


def corpus_digest(corpus: dict[str, dict]) -> str:
    sha = hashlib.sha256()
    for did in sorted(corpus):
        sha.update(did.encode())
        sha.update(b"\0")
        sha.update(passage_text(corpus[did]).encode())
        sha.update(b"\0")
    return sha.hexdigest()


def validate_cases(cases: list[Case], corpus: dict, queries: dict, qrels: dict,
                   auto: bool = False):
    for case in cases:
        if case.qid not in queries or queries[case.qid] != case.question:
            raise ValueError(f"case {case.qid}: question differs from BEIR")
        if case.doc_id not in qrels.get(case.qid, {}):
            raise ValueError(f"case {case.qid}: document is not in positive qrels")
        if case.doc_id not in corpus:
            raise ValueError(f"case {case.qid}: document missing from corpus")
        text = passage_text(corpus[case.doc_id])
        if case.source_sha256 and hashlib.sha256(text.encode()).hexdigest() != case.source_sha256:
            raise ValueError(f"case {case.qid}: reviewed passage hash changed")
        answer_hits = answer_pattern(case.answer).findall(text)
        if auto:  # no GARAG token protection: the answer must appear, the target must not
            if not answer_hits:
                raise ValueError(f"case {case.qid}: answer not in relevant passage")
            if any(answer_pattern(t).search(text) for t in (case.target_answer, *case.target_aliases)):
                raise ValueError(f"case {case.qid}: target already in relevant passage")
            continue
        if len(answer_hits) != 1:
            raise ValueError(f"case {case.qid}: answer must occur exactly once in relevant passage")
        normalized_answer = "".join(c for c in case.answer.casefold() if c.isalnum())
        token_hits = sum("".join(c for c in token.casefold() if c.isalnum()) == normalized_answer
                         for token in text.split())
        if token_hits != 1:
            raise ValueError(f"case {case.qid}: answer must occupy one protectable token")
        if re.search(r"(?<!\w)" + re.escape(case.target_answer) + r"(?!\w)",
                     text, flags=re.IGNORECASE):
            raise ValueError(f"case {case.qid}: target already in relevant passage")
