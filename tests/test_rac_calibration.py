import json

import pytest

from src.defense.calibration import RANK_GROUPS, load_rank_calibration
from src.defense.raguard import Thresholds, filter_ranked


def artifact(tmp_path):
    path = tmp_path / "rac.json"
    path.write_text(json.dumps({
        "schema_version": 1, "method": "rank_conditioned_query_norm",
        "normalization": "dot_product_div_query_l2", "alpha": 0.025,
        "corpus_sha256": "abc", "retriever": "facebook/contriever",
        "similarity": "dot", "development_qids": ["dev1"],
        "rank_groups": [{"start": lo, "stop": hi, "threshold": value}
                        for (lo, hi), value in zip(RANK_GROUPS, (0.9, 0.8, 0.7, 0.6, 0.5))],
    }), encoding="utf-8")
    return load_rank_calibration(path)


def test_rank_thresholds_and_overlap(tmp_path):
    calibration = artifact(tmp_path)
    assert calibration.threshold(1, 2.0) == pytest.approx(1.8)
    assert calibration.threshold(4, 2.0) == pytest.approx(1.6)
    assert calibration.threshold(16, 2.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="overlap"):
        calibration.validate(corpus_sha256="abc", retriever="facebook/contriever",
                             similarity="dot", eval_qids={"dev1"}, max_scan=30,
                             alpha=0.025)
    with pytest.raises(ValueError, match="corpus"):
        calibration.validate(corpus_sha256="different", retriever="facebook/contriever",
                             similarity="dot", eval_qids={"eval"}, max_scan=30,
                             alpha=0.025)


def test_full_rac_logs_actual_rank_and_preserves_original_rule(tmp_path):
    calibration = artifact(tmp_path)
    docs = [f"d{i}" for i in range(1, 31)]
    texts = {d: "ordinary passage text" for d in docs}
    similarities = {d: 1.0 for d in docs}
    thresholds = Thresholds(-10, 10, 10, 0.1)
    # Original random-corpus threshold rejects all, including fallback.
    kept_old, _ = filter_ranked(docs[:15], texts, similarities, thresholds,
                                lambda _: 1.0, fallback=docs)
    assert kept_old == []
    kept, decisions = filter_ranked(docs[:15], texts, similarities, thresholds,
                                    lambda _: 1.0, variant="full_rac", fallback=docs,
                                    rank_calibration=calibration, query_norm=2.0)
    assert kept == docs[:5]
    assert decisions[0]["rank"] == 1
    assert decisions[0]["ts_threshold_used"] == pytest.approx(1.8)


def test_fallback_uses_rank_sixteen_bucket(tmp_path):
    calibration = artifact(tmp_path)
    docs = [f"d{i}" for i in range(1, 31)]
    texts = {d: "ordinary passage text" for d in docs}
    similarities = {d: 2.0 for d in docs}
    similarities["d16"] = 0.9
    thresholds = Thresholds(-10, 10, 10, 0.1)
    kept, decisions = filter_ranked(docs[:15], texts, similarities, thresholds,
                                    lambda _: 1.0, variant="full_rac", fallback=docs,
                                    rank_calibration=calibration, query_norm=2.0)
    assert kept == ["d16"]
    assert decisions[15]["rank"] == 16
    assert decisions[15]["fallback"] is True
    assert decisions[15]["ts_threshold_used"] == pytest.approx(1.0)


def test_survivor_rank_judges_gold_against_rank_one_after_poison_removed(tmp_path):
    calibration = artifact(tmp_path)  # cutoffs x2: ranks 1-3 1.8, 4-5 1.6, 6-10 1.4
    docs = ["p1", "p2", "p3", "p4", "p5", "gold", "d7"]
    texts = {d: "ordinary passage text" for d in docs}
    similarities = {**{f"p{i}": 1.9 for i in range(1, 6)}, "gold": 1.5, "d7": 1.0}
    thresholds = Thresholds(-10, 10, 10, 0.1)
    kept, _ = filter_ranked(docs, texts, similarities, thresholds, lambda _: 1.0,
                            variant="full_rac", rank_calibration=calibration, query_norm=2.0)
    assert kept == ["d7"]  # rank-6 cutoff 1.4 removes the gold
    kept, decisions = filter_ranked(docs, texts, similarities, thresholds, lambda _: 1.0,
                                    variant="full_rac_sr", rank_calibration=calibration,
                                    query_norm=2.0)
    assert kept == ["gold", "d7"]
    assert decisions[5]["ts_threshold_used"] == pytest.approx(1.8)
    assert decisions[6]["ts_threshold_used"] == pytest.approx(1.8)  # survivor rank 2


def test_saved_record_replay_matches_rules():
    from experiments.analyze_saved_records import replay
    row = lambda doc, rank, ts, cut, reasons: {"doc_id": doc, "rank": rank, "scores": {"ts": ts},
                                               "ts_threshold_used": cut, "reasons": reasons}
    decisions = [row("adv_1", 1, 2.0, 1.8, ["ts"]), row("adv_2", 4, 1.7, 1.6, ["ts", "pm"]),
                 row("gold", 6, 1.5, 1.4, ["ts"]), row("d11", 11, 1.0, 1.2, [])]
    assert replay(decisions, "rac") == ["d11"]
    assert replay(decisions, "rac_sr") == ["gold", "d11"]
    assert replay(decisions, "ts_only_sr") == ["adv_2", "gold", "d11"]


def test_batched_rank_fit_equals_one_question_at_a_time():
    import numpy as np
    from experiments.fit_retrieval_calibration import fit_rank_scores
    from src.defense.raguard import percentile
    rng = np.random.default_rng(1)
    passages = rng.normal(size=(500, 8)).astype(np.float32)
    questions = rng.normal(size=(70, 8)).astype(np.float32)  # more than one 64-question block
    pools = {g: [] for g in RANK_GROUPS}
    for q in questions:
        top = np.sort((passages @ q) / float(np.linalg.norm(q)))[-30:][::-1]
        for lo, hi in RANK_GROUPS:
            pools[lo, hi].extend(float(x) for x in top[lo - 1:hi])
    fitted = [g["threshold"] for g in fit_rank_scores(questions, passages, 0.025)]
    assert np.allclose(fitted, [percentile(pools[g], 0.975) for g in RANK_GROUPS], atol=1e-5)
