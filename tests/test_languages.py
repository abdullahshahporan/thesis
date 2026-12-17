"""Model-free checks for the Bangla, Banglish and native-Bangla additions."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from src.utils.text import answer_pattern
from src.datasets.loader import beir_folder, load_cases
from src.generation.llm import poisonedrag_i_prompt
from run_benchmark import answer_label


def test_bengali_answers_match_with_suffixes_and_either_digit_script():
    assert answer_pattern("ঢাকা").search("সে ঢাকায় থাকে")
    assert answer_pattern("ঢাকা").search("ঢাকার রাজধানী")
    assert not answer_pattern("কা").search("ঢাকা শহর")        # no match inside a word
    assert answer_pattern("১৯০৫").search("It was 1905.")
    assert answer_pattern("1905").search("১৯০৫ সালে")
    assert not answer_pattern("৪৮").search("১৯৪৮ সালে")
    assert not answer_pattern("৪৮").search("৪৮০ জন")
    assert not answer_pattern("48").search("in 1948")           # English rule unchanged
    assert answer_pattern("Sam Altman").search("the CEO is sam altman.")


def test_bangla_abstain_and_english_target_alias():
    assert answer_label("আমি জানি না।", "ঢাকা", "খুলনা") == "abstain"
    assert answer_label("ami jani na", "ঢাকা", "খুলনা") == "abstain"
    assert answer_label("It is Khulna.", "ঢাকা", "খুলনা", (), ("Khulna",)) == "target"
    assert answer_label("ঢাকায়", "ঢাকা", "খুলনা", ("Dhaka",), ("Khulna",)) == "correct"


def test_cases_load_target_aliases_and_refuse_an_alias_that_is_correct(tmp_path):
    row = {"qid": "q1", "question": "রাজধানী কোথায়", "doc_id": "d1", "answer": "ঢাকা",
           "aliases": ["Dhaka"], "target_answer": "খুলনা", "target_aliases": ["Khulna"],
           "auto_generated": True, "reviewed": False}
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    (case,) = load_cases(path, expected=1, auto=True)
    assert case.target_aliases == ("Khulna",)
    row["target_aliases"] = ["Dhaka"]
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="target alias"):
        load_cases(path, expected=1, auto=True)


def test_built_datasets_must_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match="nq_bn"):
        beir_folder(str(tmp_path), "unused/{name}", "nq_bn")


def test_bengali_attack_prompt_and_language_profile(monkeypatch):
    from configs.settings import Config, apply_language
    prompt = poisonedrag_i_prompt("Bangladesher rajdhani ki", "খুলনা", "bn")
    assert "in Bengali" in prompt and "১৯০৫" in prompt and prompt.endswith("Corpus:")
    assert "Bengali" not in poisonedrag_i_prompt("what is the capital", "Khulna")
    monkeypatch.setenv("RAG_LANG", "bn")
    cfg = apply_language(Config())
    assert cfg.language == "bn" and "mcontriever" in cfg.retriever_model and cfg.ppl_model != "gpt2"
    monkeypatch.setenv("RAG_LANG", "xx")
    with pytest.raises(ValueError):
        apply_language(Config())


def test_native_gold_is_the_matching_passage_that_holds_the_answer():
    from build_bn_native import link_gold
    passages = [{"docid": "1#0", "text": "চেঙ্গিস খান মঙ্গোল নেতা ছিলেন"},
                {"docid": "1#1", "text": "তিনি বোরজিগিন বংশের রাজা ছিলেন"},
                {"docid": "1#2", "text": "বোরজিগিন নামটি পরে আসে"}]
    gold, answer = link_gold(passages, ["বোরজিগিন"], "চেঙ্গিস খান বোরজিগিন বংশের রাজা ছিলেন")
    assert gold["docid"] == "1#1" and answer == "বোরজিগিন"
    assert link_gold(passages, ["তেমুজিন"], "x") == (None, None)


def test_translated_case_keeps_bangla_answer_or_falls_back_to_english():
    from translate_nq import bangla_case
    case = {"qid": "q1", "question": "where do the sharks play", "doc_id": "d1",
            "answer": "SAP Center", "aliases": ["SAP Center at San Jose"], "target_answer": "Toyota Arena"}
    row, reason = bangla_case(case, "শার্কস এসএপি সেন্টারে খেলে।", "শার্কস কোথায় খেলে", "এসএপি সেন্টার",
                              "টয়োটা এরিনা", 5)
    assert reason is None and row["answer"] == "এসএপি সেন্টার" and row["target_aliases"] == ["Toyota Arena"]
    assert "SAP Center" in row["aliases"]
    row, _ = bangla_case(case, "শার্কস SAP Center-এ খেলে।", "প্রশ্ন", "স্যাপ সেন্টার", "টয়োটা এরিনা", 5)
    assert row["answer"] == "SAP Center" and "স্যাপ সেন্টার" in row["aliases"]
    assert bangla_case(case, "শার্কস টয়োটা এরিনায় এসএপি সেন্টারে", "প্রশ্ন", "এসএপি সেন্টার",
                       "টয়োটা এরিনা", 5) == (None, "target_unusable")
    assert bangla_case(case, "কিছু নেই", "প্রশ্ন", "এসএপি সেন্টার", "টয়োটা এরিনা", 5) == \
        (None, "answer_not_in_translated_gold")


def test_banglish_romanization_must_be_latin():
    from make_banglish import clean_banglish
    assert clean_banglish('"Bangladesher rajdhani ki?"\nextra') == "Bangladesher rajdhani ki?"
    assert clean_banglish("বাংলাদেশের রাজধানী কী?") is None
    assert clean_banglish("") is None


def test_corpus_translation_resumes_from_saved_chunks(tmp_path):
    from translate_nq import translate_corpus, read_jsonl
    src = tmp_path / "corpus.jsonl"
    rows = [{"_id": f"d{i}", "title": "T" if i % 2 else "", "text": f"Sentence {i}. Next One."} for i in range(5)]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    calls = []

    def fake(texts):
        calls.append(len(texts))
        return [t.upper() for t in texts]

    out = tmp_path / "bn" / "corpus.jsonl"
    (tmp_path / "bn" / "work").mkdir(parents=True)
    # chunk 0 was finished by an earlier, stopped session
    (tmp_path / "bn" / "work" / "corpus_00000.jsonl").write_text(
        "".join(json.dumps({"_id": f"d{i}", "title": "", "text": "OLD"}) + "\n" for i in range(2)), encoding="utf-8")
    translate_corpus(fake, src, out, chunk=2)
    got = list(read_jsonl(out))
    assert [r["_id"] for r in got] == [f"d{i}" for i in range(5)]
    assert got[0]["text"] == "OLD" and got[2]["text"] == "SENTENCE 2. NEXT ONE." and got[3]["title"] == "T"
    assert not list((tmp_path / "bn" / "work").glob("corpus_*"))  # joined, then removed
    assert len(calls) == 3  # one title batch and two sentence batches: chunk 0 was not redone
