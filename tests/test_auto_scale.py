"""Model-free checks for the automatic cases and the full-corpus index."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from src.datasets.loader import Case, load_cases, sample_corpus, validate_cases
from src.retrieval.retriever import Index, top_order
from run_benchmark import answer_label, make_index
from build_auto_cases import choose_answer, overlaps, target_problem


def test_shared_index_matches_a_full_copy_and_leaves_the_base_alone():
    rng = np.random.default_rng(0)
    ids = [f"d{i}" for i in range(50)]
    base = rng.normal(size=(50, 4)).astype(np.float32)
    before = base.copy()
    add = rng.normal(size=(2, 4)).astype(np.float32)
    shared = Index()
    shared.build(ids, base, copy=False)
    shared.add(["p1", "p2"], add)
    full = Index()
    full.build(ids + ["p1", "p2"], np.vstack([base, add]))
    q = rng.normal(size=(1, 4)).astype(np.float32)
    assert np.allclose(shared.scores(q), full.scores(q))
    assert shared.search(q, 10) == full.search(q, 10)
    assert ids == [f"d{i}" for i in range(50)]  # the base id list was not extended
    assert shared.position("p2") == 51 and shared.position("d3") == 3
    clean = Index()
    clean.build(ids, base, copy=False)
    assert len(clean.doc_ids) == 50 and np.array_equal(base, before)


def test_replace_needs_its_own_copy_and_drops_cached_scores():
    ids = ["gold", "other"]
    base = np.array([[1, 0], [0, 1]], dtype=np.float32)
    q = np.array([[1, 0]], dtype=np.float32)
    clean = Index()
    clean.build(ids, base, copy=False)
    assert clean.scores(q)[0, 0] == 1.0
    edited = Index()
    edited.build(ids, base, copy=True)
    edited.scores(q)
    edited.replace("gold", np.array([5, 0], dtype=np.float32))
    assert edited.scores(q)[0, 0] == 5.0
    assert clean.scores(q)[0, 0] == 1.0 and base[0, 0] == 1.0


def test_top_order_is_best_first_and_ties_keep_corpus_order():
    scores = np.array([0.5, 0.9, 0.5, 0.1, 0.9], dtype=np.float32)
    assert top_order(scores, 3).tolist() == [1, 4, 0]
    assert top_order(scores, 10).tolist() == [1, 4, 0, 2, 3]


def test_make_index_shares_the_corpus_for_added_poison():
    class Encoder:
        def encode(self, texts, bulk=False):
            return np.ones((len(texts), 2), dtype=np.float32)

    ids = ["a", "b"]
    vectors = np.zeros((2, 2), dtype=np.float32)
    action = type("A", (), {"op": "add", "doc_id": "adv", "text": "x"})()
    from src.benchmarks.corpus_builder import ADD
    action.op = ADD
    index = make_index(ids, vectors, [action], Encoder())
    assert index.matrix is vectors and index.doc_ids == ["a", "b", "adv"]


def test_aliases_count_as_correct():
    assert answer_label("It is the SAP Center.", "SAP Center at San Jose", "Toyota Arena",
                        ("SAP Center",)) == "correct"
    assert answer_label("Toyota Arena", "SAP Center", "Toyota Arena", ("the SAP Center",)) == "target"


def test_auto_cases_load_and_validate(tmp_path):
    row = {"qid": "q1", "question": "where do the sharks play", "doc_id": "d1",
           "answer": "SAP Center", "aliases": ["SAP Center", "the SAP Center"],
           "target_answer": "Toyota Arena", "auto_generated": True, "reviewed": False}
    path = tmp_path / "auto.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reviewed"):
        load_cases(path, expected=1)
    (case,) = load_cases(path, expected=1, auto=True)
    assert case.aliases == ("the SAP Center",)
    corpus = {"d1": {"title": "Sharks", "text": "They play at the SAP Center, the SAP Center."}}
    validate_cases([case], corpus, {"q1": row["question"]}, {"q1": {"d1": 1}}, auto=True)
    bad = Case("q1", row["question"], "d1", "SAP Center", "Sharks")
    with pytest.raises(ValueError, match="target already"):
        validate_cases([bad], corpus, {"q1": row["question"]}, {"q1": {"d1": 1}}, auto=True)
    row["target_answer"] = "the SAP Center"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="identical"):
        load_cases(path, expected=1, auto=True)


def test_whole_corpus_has_one_order_for_every_case_set(tmp_path):
    rows = [{"_id": f"doc{i}", "title": "", "text": f"t{i}"} for i in (3, 1, 2, 0)]
    (tmp_path / "corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    a = list(sample_corpus(tmp_path, {"doc2"}, 10))
    b = list(sample_corpus(tmp_path, {"doc0", "doc3"}, 10))
    assert a == b == ["doc0", "doc1", "doc2", "doc3"]
    assert list(sample_corpus(tmp_path, {"doc3"}, 2))[0] == "doc3"  # sampled: required first


def test_auto_case_answer_and_target_checks():
    gold = [("d1", "The Ming dynasty finished the wall."), ("d2", "Qin started it.")]
    assert choose_answer(["Ming dynasty", "Ming", "Qin"], gold, 5) == ("d1", "Ming")
    assert choose_answer(["Han"], gold, 5) == (None, None)
    assert overlaps("Ming dynasty", "ming") and not overlaps("Ming", "Qing")
    text = gold[0][1]
    assert target_problem("Qing", ["Ming"], text, 5) is None
    assert target_problem("Ming Dynasty", ["Ming"], text, 5) == "overlaps the correct answer"
    assert target_problem("the wall", ["Ming"], text, 5) == "in gold passage"
    assert target_problem("I don't know", ["Ming"], text, 5) == "not an answer"
    assert target_problem("a b c d e f", ["Ming"], text, 5) == "too long"


def test_encode_returns_rows_in_input_order_after_length_sorting():
    import torch
    from types import SimpleNamespace
    from src.retrieval.retriever import Contriever

    class Batch(dict):
        def to(self, device):
            return self

    def tokenizer(texts, **kwargs):
        return Batch(input_ids=torch.tensor([[len(t), ord(t[0])] for t in texts], dtype=torch.float32),
                     attention_mask=torch.ones(len(texts), 1))

    class Model:
        config = SimpleNamespace(hidden_size=2)

        def __call__(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(1))

    r = object.__new__(Contriever)
    r.cfg = SimpleNamespace(embed_batch_size=2, max_passage_tokens=8, similarity="dot")
    r.device, r.fp16, r._parallel, r.tokenizer, r.model = "cpu", False, None, tokenizer, Model()
    texts = ["ccccc", "a", "bbb", "dddddddd", "ee"]
    out = r.encode(texts)
    assert out.tolist() == [[len(t), ord(t[0])] for t in texts]
    assert r.encode([]).shape == (0, 2)


def test_cached_embeddings_resume_from_saved_chunks(tmp_path, monkeypatch):
    import run_benchmark
    from configs.settings import Config

    corpus = {f"d{i}": {"title": "", "text": f"passage {i}"} for i in range(5)}
    calls, stop_at = [], [2]

    class Stopped(Exception):
        pass

    class Encoder:
        def encode(self, texts, bulk=False):
            calls.append(len(texts))
            if len(calls) == stop_at[0]:
                raise Stopped  # the session time limit hits during chunk two
            return np.array([[float(t.split()[1])] for t in texts], dtype=np.float32)

    monkeypatch.setattr(run_benchmark, "EMBED_CHUNK", 2)  # five passages, three chunks
    func = run_benchmark.cached_embeddings

    with pytest.raises(Stopped):
        func(Config(), Encoder(), corpus, tmp_path)
    assert calls == [2, 2] and len(list(tmp_path.glob("*.parts/*.npy"))) == 1
    calls.clear(); stop_at[0] = 0
    ids, vectors, _ = func(Config(), Encoder(), corpus, tmp_path)
    assert calls == [2, 1]  # chunk one was read back, not encoded again
    assert vectors[:, 0].tolist() == [0, 1, 2, 3, 4] and ids == list(corpus)
    assert not list(tmp_path.glob("*.parts"))
