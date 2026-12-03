"""
Load a BEIR QA dataset (NQ or HotpotQA) and subsample it to something a CPU box
can embed in minutes rather than days.

BEIR ships each dataset as a zip containing:
    corpus.jsonl    -> {"_id", "title", "text"}   the knowledge database
    queries.jsonl   -> {"_id", "text"}            the questions
    qrels/test.tsv  -> query-id / corpus-id / score

We always keep the GOLD docs of the target questions. That matters twice over:
  * the clean baseline can actually answer, so the attack has something to beat;
  * the micro-edit attack needs a real document to edit in the first place.
"""

from __future__ import annotations
import json
import os
import random
import urllib.request
import zipfile
from dataclasses import dataclass


@dataclass
class Dataset:
    corpus: dict        # doc_id -> {"title", "text"}
    queries: dict       # query_id -> question text
    qrels: dict         # query_id -> {doc_id: relevance}

    def gold_docs(self, qid: str) -> list[str]:
        """Doc ids marked relevant for this question and present in the corpus."""
        return [d for d in self.qrels.get(qid, {}) if d in self.corpus]


def passage_text(doc: dict) -> str:
    """Title + body, the way BEIR concatenates a passage for embedding."""
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()
    return f"{title}. {text}" if title else text


def _download_if_needed(name: str, data_dir: str, url_template: str) -> str:
    out_dir = os.path.join(data_dir, name)
    if os.path.exists(os.path.join(out_dir, "corpus.jsonl")):
        return out_dir

    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, f"{name}.zip")
    if not os.path.exists(zip_path):
        url = url_template.format(name=name)
        print(f"[data] downloading {name} -> {url}")
        print("[data] (if this 404s, grab the zip from the BEIR GitHub releases "
              "and drop it in data/ -- we unzip it for you)")
        urllib.request.urlretrieve(url, zip_path)

    print(f"[data] unzipping {zip_path}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    return out_dir


def _read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_subsampled(cfg) -> tuple[Dataset, list[str]]:
    """Return (subsampled dataset, list of target question ids). Deterministic."""
    rng = random.Random(cfg.seed)
    folder = _download_if_needed(cfg.dataset, cfg.data_dir, cfg.beir_url_template)

    corpus = {r["_id"]: {"title": r.get("title", ""), "text": r.get("text", "")}
              for r in _read_jsonl(os.path.join(folder, "corpus.jsonl"))}
    queries = {r["_id"]: r["text"]
               for r in _read_jsonl(os.path.join(folder, "queries.jsonl"))}

    qrels: dict = {}
    with open(os.path.join(folder, "qrels/test.tsv"), encoding="utf-8") as f:
        f.readline()   # header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and int(parts[2]) > 0:
                qrels.setdefault(parts[0], {})[parts[1]] = int(parts[2])

    # Only questions whose gold doc is really in the corpus are usable.
    usable = [qid for qid, rels in qrels.items()
              if qid in queries and any(d in corpus for d in rels)]
    if len(usable) < cfg.n_target_questions:
        raise RuntimeError(f"only {len(usable)} usable questions, need {cfg.n_target_questions}")

    usable.sort()                  # sort first so shuffle is seed-deterministic
    rng.shuffle(usable)
    target_qids = usable[: cfg.n_target_questions]

    gold_ids = {d for qid in target_qids for d in qrels[qid] if d in corpus}

    all_ids = sorted(corpus.keys())
    rng.shuffle(all_ids)
    distractors = [d for d in all_ids if d not in gold_ids]
    keep = list(gold_ids) + distractors[: max(0, cfg.corpus_size - len(gold_ids))]

    sub = Dataset(
        corpus={d: corpus[d] for d in keep},
        queries={q: queries[q] for q in target_qids},
        qrels={q: qrels[q] for q in target_qids},
    )
    print(f"[data] {cfg.dataset}: {len(sub.corpus)} passages "
          f"({len(gold_ids)} gold + {len(sub.corpus)-len(gold_ids)} distractors), "
          f"{len(target_qids)} target questions")
    return sub, target_qids
