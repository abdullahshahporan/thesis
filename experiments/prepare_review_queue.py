"""Prepare 500 unlabeled NQ candidates for independent thesis case review."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.settings import Config
from src.datasets.loader import beir_folder, load_cases
from src.datasets.query_selection import write_review_candidates

if __name__ == "__main__":
    cfg = Config()
    prior = load_cases(ROOT / "data/queries/cases_reviewed.jsonl", expected=30)
    folder = beir_folder(str(ROOT.parent / "Code/poisonedrag-thesis/data"), cfg.beir_url_template)
    output = ROOT / "data/queries/review_candidates_500.jsonl"
    count = write_review_candidates(folder, output, 500, 42, {case.qid for case in prior})
    print(f"Wrote {count} unlabeled candidates to {output}")
