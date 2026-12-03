"""Inspect GARAG clean-reader predictions under the legacy and native chat prompts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"),
                str(ROOT / "src" / "benchmarks"),
                str(ROOT / "src" / "benchmarks" / "GARAG")]

from configs.settings import Config
from GARAG.config import GaragConfig
from GARAG.objectives import exact_match, answer_covered
from GARAG.reader import Reader
from src.datasets.loader import beir_folder, load_cases, sample_corpus
from src.datasets.preprocessing import passage_text


def main():
    cases = load_cases(ROOT / "data/queries/cases_pilot20.jsonl", expected=20)
    cfg = Config()
    folder = beir_folder(str(ROOT.parent / "Code/poisonedrag-thesis/data"), cfg.beir_url_template)
    corpus = sample_corpus(folder, {case.doc_id for case in cases}, 5000, 42)
    reader_cfg = GaragConfig()
    reader_cfg.prompt_style = "qwen_chat"
    reader = Reader(reader_cfg)
    for case in cases:
        text = passage_text(corpus[case.doc_id])
        chat = reader.generate(text, case.question)
        print(f"{case.qid} gold={case.answer!r} chat={chat!r} "
              f"chat_em={exact_match(chat, case.answer)} "
              f"chat_covered={answer_covered(chat, case.answer)}", flush=True)


if __name__ == "__main__":
    main()
