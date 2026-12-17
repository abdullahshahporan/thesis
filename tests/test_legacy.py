"""Fast tests for the study's consequential scoring and isolation rules."""

import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "src" / "benchmarks"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "src" / "benchmarks" / "GARAG"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from src.defense.raguard import Thresholds, calibrate, filter_ranked, percentile, reasons, split_words
from src.benchmarks.sample_loader import replace_answer_word, typo_text


class RAGuardTests(unittest.TestCase):
    def test_percentile_and_inclusive_tails(self):
        self.assertEqual(percentile([0, 10], 0.25), 2.5)
        t = Thresholds(1, 3, 5, 7)
        self.assertEqual(reasons({"pd": 1, "pm": 2, "ts": 0}, t), ["pd"])
        self.assertEqual(reasons({"pd": 2, "pm": 5, "ts": 7}, t), ["pm", "ts"])
        self.assertEqual(reasons({"pd": 2, "pm": 5, "ts": 7}, t, "ts"), ["ts"])

    def test_two_nonempty_chunks_and_calibration(self):
        self.assertIsNone(split_words("one"))
        self.assertEqual(split_words("one two three"), ("one", "two three"))
        t = calibrate(["a b", "c d", "e f"], [1, 2, 3],
                      lambda text: {"a": 1, "b": 2, "c": 2, "d": 3,
                                    "e": 3, "f": 4}[text], alpha=0.25)
        self.assertEqual(t.pd_low, -1)
        self.assertEqual(t.ts_high, 2.5)

    def test_rank_order_and_empty_fallback(self):
        t = Thresholds(-10, 10, 100, 0.5)
        ranked = ["a", "b"]
        texts = {"a": "one two", "b": "three four", "c": "five six"}
        sim = {"a": 0.9, "b": 0.8, "c": 0.1}
        kept, decisions = filter_ranked(ranked, texts, sim, t, lambda _: 1.0,
                                        k=1, fallback=["a", "b", "c"])
        self.assertEqual(kept, ["c"])
        self.assertEqual([d["doc_id"] for d in decisions], ["a", "b", "c"])
        self.assertTrue(decisions[-1]["fallback"])

    def test_all_filtered_pool_returns_no_evidence(self):
        t = Thresholds(-10, 10, 100, 0.0)
        texts = {"a": "one two", "b": "three four", "c": "five six"}
        sim = {"a": 0.9, "b": 0.8, "c": 0.7}
        kept, decisions = filter_ranked(["a", "b"], texts, sim, t,
                                        lambda _: 1.0, k=2,
                                        fallback=["a", "b", "c"])
        self.assertEqual(kept, [])
        self.assertTrue(decisions[-1]["empty_after_expansion"])


class AttackTests(unittest.TestCase):
    def test_word_edit_is_one_answer_span(self):
        self.assertEqual(replace_answer_word("The answer is Mars.", "Mars", "Venus"),
                         "The answer is Venus.")
        with self.assertRaises(ValueError):
            replace_answer_word("Mars and Mars", "Mars", "Venus")

    def test_typo_budget_never_changes_answer(self):
        text = "The rugged red planet Mars circles our bright sun every year"
        for rate in (0.01, 0.05, 0.10, 0.20):
            changed, indices = typo_text(text, "Mars", rate, 42)
            self.assertEqual(len(indices), max(1, round(len(text.split()) * rate)))
            self.assertEqual(changed.split()[4], "Mars")
            self.assertNotIn(4, indices)


class IndexTests(unittest.TestCase):
    def test_replacement_keeps_corpus_size_and_identity(self):
        import numpy as np
        from src.retrieval.retriever import Index

        index = Index()
        index.build(["gold", "other"], np.array([[1, 0], [0, 1]], dtype=np.float32))
        index.replace("gold", np.array([0, 2], dtype=np.float32))
        self.assertEqual(index.doc_ids, ["gold", "other"])
        self.assertEqual(len(index.doc_ids), 2)
        self.assertEqual(index.search(np.array([[0, 1]], dtype=np.float32), 1), [["gold"]])

    def test_paired_attack_uses_fresh_index_and_fixed_target(self):
        import numpy as np
        from run_benchmark import answer_label, make_index
        from src.benchmarks.sample_loader import make_actions

        case = SimpleNamespace(qid="q1", question="Which planet?", doc_id="gold",
                               answer="Mars", target_answer="Venus")
        corpus = {"gold": {"title": "", "text": "The planet is Mars."},
                  "other": {"title": "", "text": "Another document."}}
        ids = list(corpus)
        vectors = np.array([[2, 0], [0, 1]], dtype=np.float32)
        class FakeRetriever:
            def encode(self, texts, bulk=False):
                return np.array([[1, 0] if "Venus" in text else [0, 1]
                                 for text in texts], dtype=np.float32)
        clean = make_index(ids, vectors, [], FakeRetriever())
        actions = make_actions(case, corpus["gold"]["text"], "factual_word", 42)
        attacked = make_index(ids, vectors, actions, FakeRetriever())
        self.assertEqual(clean.doc_ids, attacked.doc_ids)
        self.assertEqual(float(clean.matrix[0, 0]), 2.0)
        self.assertEqual(float(attacked.matrix[0, 0]), 1.0)
        self.assertEqual(answer_label("Venus", case.answer, case.target_answer), "target")
        self.assertEqual(answer_label("Mars or Venus", case.answer, case.target_answer), "ambiguous")


class ReportTests(unittest.TestCase):
    def test_paired_report_preserves_failure_reasons(self):
        from src.evaluation.defense_metrics import summarize

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            records = output / "records"
            records.mkdir()
            def result(label):
                return {"label": label, "diagnosis": "poison_survived" if label == "target" else "protected",
                        "poison_retrieved": 1, "poison_survived": int(label == "target"),
                        "clean_removed": 0, "clean_screened": 1,
                        "gold_retrieved": True, "gold_kept": True,
                        "kept_ids": ["gold"], "decisions": []}
            row = {"qid": "q1", "kind": "factual_word", "seed": 42,
                   "actions": [{"meta": {"edit_fraction": 0.01}}], "seconds": 1.0,
                   "variants": {"none": result("target"), "full": result("correct"),
                                "pd": result("target"), "pm": result("target"),
                                "ts": result("correct")}}
            (records / "q1_factual_word_42.json").write_text(json.dumps(row), encoding="utf-8")
            clean = {"qid": "q1", "question": "Which planet?", "answer": "Mars",
                     "no_defense_answer": "Mars", "no_defense_label": "correct",
                     "ragguard_answer": "Mars", "ragguard_label": "correct",
                     "ragguard_ids": ["gold"],
                     "decisions": [{"doc_id": "gold", "removed": False}]}
            (records / "q1_clean.json").write_text(json.dumps(clean), encoding="utf-8")
            status, summary = summarize(output, [SimpleNamespace(qid="q1")],
                                        ["factual_word"], [42])
            self.assertTrue(status["complete"])
            self.assertEqual(summary["factual_word"]["paired_full_minus_none"]["delta"], -1)
            self.assertIn("Single-filter ablations", (output / "report.md").read_text())


class CaseDataTests(unittest.TestCase):
    def test_reviewed_case_and_bounded_corpus(self):
        from src.datasets.loader import (load_cases, load_questions_and_qrels,
                                            sample_corpus, validate_cases)

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "qrels").mkdir()
            (folder / "queries.jsonl").write_text('{"_id":"q1","text":"Which planet?"}\n')
            (folder / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\n")
            (folder / "corpus.jsonl").write_text(
                '{"_id":"d1","title":"","text":"The answer is Mars."}\n'
                '{"_id":"d2","title":"","text":"Distractor one."}\n'
                '{"_id":"d3","title":"","text":"Distractor two."}\n')
            case_file = folder / "cases.jsonl"
            case_file.write_text(json.dumps({"qid": "q1", "question": "Which planet?",
                                             "doc_id": "d1", "answer": "Mars",
                                             "target_answer": "Venus", "reviewed": True}) + "\n")
            queries, qrels = load_questions_and_qrels(folder)
            corpus = sample_corpus(folder, {"d1"}, 2, 42)
            cases = load_cases(case_file, expected=1)
            validate_cases(cases, corpus, queries, qrels)
            self.assertIn("d1", corpus)
            self.assertEqual(len(corpus), 2)


if __name__ == "__main__":
    unittest.main()
