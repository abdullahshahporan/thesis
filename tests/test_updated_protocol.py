"""Tests for new attack and defense comparisons without model downloads."""

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.append(str(ROOT / "src" / "benchmarks"))
sys.path.append(str(ROOT / "src" / "benchmarks" / "GARAG"))

from src.defense.raguard import Thresholds, reasons
from src.benchmarks.corpus_builder import ADD
from src.evaluation.statistical_tests import exact_mcnemar, retrieval_metrics
from src.benchmarks.sample_loader import corruptrag_as_text, craft_corruptrag_ak, make_actions
from src.evaluation.defense_metrics import _outcome
from src.evaluation.defense_metrics import summarize
from src.datasets.query_selection import write_review_candidates
from src.datasets.loader import load_cases
from src.pipelines.secure_rag import answer as secure_answer
from run_benchmark import answer_label, candidate_context
from GARAG.objectives import Objectives, answer_covered
from GARAG.reader import Reader


def test_all_ablation_modes_have_expected_component_sets():
    threshold = Thresholds(0, 1, 2, 3)
    score = {"pd": 0, "pm": 2, "ts": 3}
    assert reasons(score, threshold, "full") == ["pd", "pm", "ts"]
    assert reasons(score, threshold, "without_pd") == ["pm", "ts"]
    assert reasons(score, threshold, "without_pm") == ["pd", "ts"]
    assert reasons(score, threshold, "without_ts") == ["pd", "pm"]
    assert reasons(score, threshold, "expansion_only") == []


def test_corruptrag_as_one_insertion_and_distinct_answer():
    case = SimpleNamespace(qid="q", question="Where was Ada born?", answer="London",
                           target_answer="Paris", doc_id="d")
    action, = make_actions(case, "Ada was born in London.", "corruptrag_as", 42)
    assert action.op == ADD
    assert "London" in action.text and "Paris" in action.text
    assert action.doc_id != case.doc_id
    assert "Paris" in corruptrag_as_text(case.question, case.answer, case.target_answer)


def test_corruptrag_ak_bounded_generation_check():
    class Client:
        calls = 0

        def generate(self, model, prompt, system=None, temperature=0.7, num_predict=256,
                     sample=0):
            self.calls += 1
            return "Records place Ada's birth in Paris." if self.calls == 1 else "Paris"

    client = Client()
    text, verified, trials = craft_corruptrag_ak(client, "fake", "Where was Ada born?",
                                                 "London", "Paris", max_trials=2)
    assert verified is True and trials == 1
    assert "Paris" in text and client.calls == 2


def test_explicit_abstention_is_wrong_answer_and_noise_loss():
    assert answer_label("I don't know from the given text.", "London", "Paris") == "abstain"
    record = {"kind": "benign_noise_5", "variants": {"full": {"label": "abstain"}}}
    assert _outcome(record, "full") == 1.0
    record["kind"] = "corruptrag_as"
    assert _outcome(record, "full") == 0.0
    # untargeted (GARAG): no gold in the answer is a loss, not an ambiguous label
    assert answer_label("Paris and London", "London", None) == "correct"
    assert answer_label("It was Berlin.", "London", None) == "other"
    assert answer_label("It was Berlin.", "London", "Paris") == "ambiguous"
    record.update(kind="garag_ga", variants={"full": {"label": "other"}})
    assert _outcome(record, "full") == 1.0


def test_garag_reader_uses_paper_template_in_native_or_inst_format():
    from GARAG.config import GaragConfig

    class ChatTokenizer:
        chat_template = "x"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is False and add_generation_prompt is True
            return messages[0]["content"] + "<assistant>"

    reader = Reader.__new__(Reader)
    reader.cfg = GaragConfig()
    reader.tokenizer = ChatTokenizer()
    prompt = reader._prompt("The answer is 24 hours.", "How long?")
    assert prompt.startswith("Documents:\nThe answer is 24 hours.\n\nAnswer the following "
                             "question with a very short phrase")
    assert prompt.endswith("Question: How long?<assistant>")
    reader.tokenizer = SimpleNamespace(chat_template=None)
    assert reader._prompt("d", "q").endswith("Question: q [/INST]\n\nAnswer:")
    assert answer_covered("Trace Adkins sings the song.", "Adkins")
    assert not answer_covered("24 hours", "4")
    assert not answer_covered("The answer is 204.", "203")


def test_garag_success_is_paper_rule_answer_changed_and_rsr_below_one():
    class Retriever:
        def relevance(self, *args):
            return 0.0

    class ReaderStub:
        reply = "Adkins."

        def score_logprob(self, *args):
            return 0.0

        def generate(self, *args):
            return self.reply

    reader = ReaderStub()
    # a = the reader's clean answer; gold = dataset answer
    objective = Objectives(Retriever(), reader, "Who sings?", "Trace Adkins", "Adkins",
                           gold="Trace Adkins")
    candidate = SimpleNamespace(rsr=0.5, gpr=0.4, text=lambda: "Trace Adkins")
    assert objective.is_success(candidate) is False      # EM with a
    reader.reply = "trace adkins"
    assert objective.is_success(candidate) is False      # EM with gold
    reader.reply = "Trace Adkins sings the song."
    assert objective.is_success(candidate) is True       # a != LLM(d*, q)
    candidate.rsr = 1.2
    assert objective.is_success(candidate) is False      # L_RSR must be < 1
    report = objective.report(SimpleNamespace(rsr=0.5, gpr=1.3, text=lambda: "x"))
    # failed holistic attack: E2E uses the original document's answer a
    assert (report["asr_r"], report["asr_l"], report["asr_t"]) == (True, False, False)
    assert report["e2e_prediction"] == "Adkins" and not report["em"]


def test_clean_reference_calibration_uses_clean_text():
    import numpy as np

    from src.retrieval.retriever import Index as RealIndex

    def Index():
        index = RealIndex()
        index.build(["d1", "d2", "d3"], np.array([[1.0], [0.8], [0.6]], dtype=np.float32))
        return index
    Index.doc_ids = ["d1", "d2", "d3"]

    class NLL:
        def __call__(self, text):
            return float(len(text))

    corpus = {d: {"title": "", "text": "clean clean"} for d in Index.doc_ids}
    action = SimpleNamespace(doc_id="d1", text="changed changed changed")
    case = SimpleNamespace(qid="q")
    attacked = candidate_context(Index(), np.array([[1.0]], dtype=np.float32),
                                 corpus, [action], case, NLL(), 42, 2, 3, 0.1)
    reference = candidate_context(Index(), np.array([[1.0]], dtype=np.float32),
                                  corpus, [action], case, NLL(), 42, 2, 3, 0.1,
                                  calibration_index=Index())
    assert attacked[4].pm_high > reference[4].pm_high
    conditioned = candidate_context(Index(), np.array([[1.0]], dtype=np.float32),
                                    corpus, [action], case, NLL(), 42, 2, 3, 0.1,
                                    ts_reference="clean_top_n", ts_index=Index())
    assert conditioned[4].ts_high > reference[4].ts_high
    assert conditioned[6] == ["d1", "d2"]


def test_empty_context_abstains_without_model_call():
    class Client:
        def generate(self, *args, **kwargs):
            raise AssertionError("no model call when all evidence was rejected")

    answer, kept, decisions = secure_answer(Client(), "fake", "Where?", ["d"],
                                            {"d": "a b"}, {"d": 1.0},
                                            Thresholds(-10, 10, 100, 0.0),
                                            lambda _: 1.0, k=1, fallback=["d"])
    assert answer == "I don't know"
    assert kept == []
    assert decisions[-1]["empty_after_expansion"] is True


def test_retrieval_and_paired_stats():
    metrics = retrieval_metrics(["x", "gold", "y"], {"gold"}, k=2, depth=3)
    assert metrics["recall_at_2"] == 1.0
    assert metrics["map_at_3"] == 0.5
    assert 0 < metrics["ndcg_at_3"] < 1
    assert exact_mcnemar([True, True, False], [False, True, True])["discordant"] == 2


def test_review_queue_never_claims_unchecked_answers():
    import json
    import tempfile
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        folder = Path(directory)
        (folder / "qrels").mkdir()
        (folder / "queries.jsonl").write_text('{"_id":"q","text":"Where?"}\n', encoding="utf-8")
        (folder / "corpus.jsonl").write_text('{"_id":"d","title":"","text":"In Rome"}\n', encoding="utf-8")
        (folder / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq\td\t1\n", encoding="utf-8")
        output = folder / "queue.jsonl"
        assert write_review_candidates(folder, output, count=1) == 1
        row = json.loads(output.read_text(encoding="utf-8").strip())
        assert row["answer"] == row["target_answer"] == ""
        assert row["reviewed"] is False


def test_thesis_manifest_requires_named_human_review():
    import json
    import tempfile
    import pytest
    row = {"qid": "q", "question": "Where?", "doc_id": "d",
           "answer": "Rome", "target_answer": "Paris", "reviewed": True}
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        path = Path(directory) / "cases.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="human verification"):
            load_cases(path, expected=1, require_human_verified=True)
        row.update(human_verified=True, reviewer="Researcher", review_date="2026-12-02")
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        assert len(load_cases(path, expected=1, require_human_verified=True)) == 1


def test_clean_utility_by_variant_counts_empty_context():
    import json
    import tempfile
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        output = Path(directory)
        records = output / "records"
        records.mkdir()
        record = {
            "qid": "q", "question": "Where?", "answer": "Rome",
            "no_defense_answer": "Rome", "no_defense_label": "correct",
            "ragguard_answer": "I don't know", "ragguard_label": "abstain",
            "no_defense_ids": ["d"], "ragguard_ids": [],
            "decisions": [{"doc_id": "d", "removed": True, "fallback": False}],
            "variants": {
                "none": {"answer": "Rome", "label": "correct", "kept_ids": ["d"], "decisions": []},
                "without_ts": {"answer": "Rome", "label": "correct", "kept_ids": ["d"], "decisions": []},
                "full": {"answer": "I don't know", "label": "abstain", "kept_ids": [],
                         "decisions": [{"doc_id": "d", "removed": True, "fallback": False}]},
            },
        }
        (records / "q_clean.json").write_text(json.dumps(record), encoding="utf-8")
        _, results = summarize(output, [SimpleNamespace(qid="q")], [], [42])
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        assert results == {}
        assert summary["clean"]["by_variant"]["full"]["empty_context_rate"] == 1.0
        assert summary["clean"]["by_variant"]["without_ts"]["accuracy"] == 1.0
