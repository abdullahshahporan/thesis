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
