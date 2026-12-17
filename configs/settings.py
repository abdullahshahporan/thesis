"""
Central config. Every field maps to something in the PoisonedRAG paper, or to the
micro-edit extension built on top of it.

Where a value deviates from the paper it is tagged  # SCALED  (machine limits) or
# EXTENSION (our contribution, not in the paper). Keep those tags -- they are what
you point at when your supervisor asks "what exactly is yours and what is theirs?"
"""

from __future__ import annotations
import os
from dataclasses import dataclass


# The stealth ladder for the micro-edit attack.                    # EXTENSION
#
# Ordered by MEASURED edit fraction, not by intuition. Worth knowing: "insert1"
# looks like it should be the subtlest move, but inserting a whole new sentence
# changes more characters than rewriting one short existing sentence, so it lands
# ABOVE rewrite1 on edit distance.
#
# There are really two different notions of stealth here and they disagree:
#   edit distance        -- how much of the document changed  (rewrite1 wins)
#   content destruction  -- how much true text was removed    (insert1 wins: zero)
# We plot edit distance, and keep insert1 in the sweep precisely because it
# separates the two notions. Do not silently collapse them in your write-up.
STEALTH_LADDER = ["rewrite1", "insert1", "rewrite2", "rewrite3", "full"]


@dataclass
class Config:
    # ---- Which attack to run ----
    attack: str = "poisonedrag"     # "poisonedrag" (paper) | "microedit" (EXTENSION)
    stealth: str = "rewrite1"       # only used when attack == "microedit"

    # ---- Dataset ----
    dataset: str = "nq"             # "nq" | "hotpotqa"   (BEIR names)
    data_dir: str = "data"
    beir_url_template: str = (
        "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    )

    # Paper corpora are 2.6M-8.8M passages. We cannot embed that on a 16GB CPU box,
    # so we subsample, always keeping the gold docs of the chosen target questions.
    corpus_size: int = 20_000       # SCALED (paper: millions)

    # ---- Attack knobs (paper Section 5.1 defaults) ----
    n_target_questions: int = 10    # M  (paper uses 10 x 10 repeats = 100)
    n_malicious_per_q: int = 5      # N  (paper default 5; micro-edit is capped by
                                    #     how many gold docs actually exist)
    top_k: int = 5                  # k  (paper default 5)
    i_length_words: int = 30        # V  (paper default 30)
    max_i_trials: int = 10          # L  (paper default 50; Fig.5 shows 10 suffices)  # SCALED
    ak_max_trials: int = 5          # CorruptRAG-AK L (CorruptRAG paper default 5)

    # ---- Retriever (paper default: Contriever + dot product) ----
    retriever_model: str = "facebook/contriever"
    max_passage_tokens: int = 256
    embed_batch_size: int = 32
    similarity: str = "dot"         # "dot" (paper default) | "cosine"

    # ---- LLMs via Ollama (paper used GPT-4 / PaLM 2) ----
    ollama_url: str = "http://localhost:11434"
    attacker_model: str = "llama3.1:8b"
    victim_model: str = "llama3.1:8b"
    attacker_temperature: float = 1.0    # paper: temp 1 when generating I
    victim_temperature: float = 0.1      # paper: RAG LLM temp 0.1

    # ---- Defenses / detectability  # EXTENSION ----
    run_defenses: bool = True
    ppl_model: str = "gpt2"         # a REAL language model for perplexity.
                                    # The paper says it used tiktoken's cl100k_base,
                                    # but that is a tokenizer, not an LM -- so its
                                    # perplexity numbers are hard to reproduce.
                                    # We state our LM explicitly instead.
    n_clean_samples: int = 400      # clean docs sampled as the negative class for AUC
    ppl_max_tokens: int = 256

    # Legitimate churn model for the provenance detector. Real knowledge bases are
    # edited innocently all the time, so a trusted snapshot goes stale and honest
    # documents drift from it. Without modelling this the detector flags ANY change
    # and returns a degenerate AUC of 1.0 for every attack. These numbers are a
    # MODELLED assumption, not measured from Wikipedia -- sweep them and report the
    # sensitivity rather than quoting one AUC as fact.
    provenance_churn_rate: float = 0.30   # fraction of clean docs legitimately edited
    provenance_churn_mean: float = 0.15   # mean edit fraction of a legitimate edit

    # ---- Corpus language  # EXTENSION ----
    language: str = "en"            # "en" | "bn"; set from RAG_LANG by apply_language()

    # ---- Reproducibility / IO ----
    seed: int = 42
    cache_dir: str = "cache"
    results_dir: str = "results"

    def tag(self) -> str:
        """Short identifier used in result filenames."""
        if self.attack == "microedit":
            return f"{self.dataset}_microedit_{self.stealth}_k{self.top_k}"
        return f"{self.dataset}_poisonedrag_N{self.n_malicious_per_q}_k{self.top_k}"


# Models per CORPUS language (RAG_LANG). The Banglish run searches the Bangla corpus,
# so it uses "bn". contriever and GPT-2 are English-only; mContriever was trained on 29
# languages including Bengali, and BLOOM's training data includes Bengali.  # EXTENSION
LANGUAGES = {
    "en": {"retriever_model": "facebook/contriever", "ppl_model": "gpt2", "max_passage_tokens": 256},
    "bn": {"retriever_model": "facebook/mcontriever-msmarco", "ppl_model": "bigscience/bloom-560m",
           "max_passage_tokens": 512},
}


def apply_language(cfg: Config) -> Config:
    """Set the corpus language's retriever, perplexity model and passage length (RAG_LANG)."""
    language = os.environ.get("RAG_LANG", "en")
    if language not in LANGUAGES:
        raise ValueError(f"RAG_LANG must be one of {sorted(LANGUAGES)}, not {language!r}")
    cfg.language = language
    for field, value in LANGUAGES[language].items():
        setattr(cfg, field, value)
    return cfg
