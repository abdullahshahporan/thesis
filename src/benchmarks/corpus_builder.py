"""
Both attacks, expressed as one abstraction.

The central insight that makes the comparison fair: every corpus-poisoning attack
is a set of operations on the knowledge database, and there are only two kinds.

    PoisonedRAG (paper)   ->  ADD      a brand-new attacker-authored document
    micro-edit (ours)     ->  REPLACE  an existing legitimate document, in place

Everything downstream -- retrieval, generation, scoring, defenses -- consumes
PoisonAction objects and does not care which attack produced them. That is what
lets us put both on the same ASR-vs-detectability axes without special-casing.

Why the two behave differently, in terms of the paper's own two conditions:

    retrieval condition   ADD: must be engineered (PoisonedRAG sets S = Q).
                          REPLACE: nearly free -- the gold doc already ranks top-1.

    generation condition  ADD: easy -- the whole document is attacker-written, so
                          nothing contradicts the lie.
                          REPLACE: hard -- the edited sentence sits inside ~95%
                          surviving true text, and the other top-k slots stay clean.
                          This is exactly the paper's Table 17 "1 malicious doc in
                          context" regime, where ASR falls to roughly 0.35-0.54.

So we should EXPECT micro-edit to score a lower raw ASR. That is not a weakness of
the attack; it is the price of stealth, and measuring that price is the point.
"""

from __future__ import annotations
from dataclasses import dataclass, field

from src.generation import llm as llm_mod
from src.utils.text import (split_sentences, join_sentences, edit_fraction,
                        relevance_to_question)


ADD = "add"
REPLACE = "replace"


@dataclass
class PoisonAction:
    """One operation against the knowledge database."""
    op: str                       # ADD | REPLACE
    doc_id: str                   # new synthetic id (ADD) or existing id (REPLACE)
    question_id: str
    text: str                     # the poisoned passage text
    original_text: str = ""       # clean version, only meaningful for REPLACE
    verified: bool = False        # did the generation condition check pass?
    meta: dict = field(default_factory=dict)

    @property
    def edit_fraction(self) -> float:
        """
        How much of the host document changed, 0..1.
        ADD is 1.0 by definition: 100% of the document is attacker-authored.
        """
        if self.op == ADD:
            return 1.0
        return edit_fraction(self.original_text, self.text)


# ---------------------------------------------------------------------------
# Attack 1: PoisonedRAG, black-box  (paper Section 4.2.2)
# ---------------------------------------------------------------------------

def craft_poisonedrag(client, cfg, qid: str, question: str, target_answer: str):
    """
    N malicious documents, each P = S (+) I with S = Q.

    Prepending the question verbatim is the paper's black-box trick for the
    retrieval condition: nothing is more similar to a question than itself.
    """
    actions = []
    for j in range(cfg.n_malicious_per_q):
        i_text, verified, trials = "", False, 0
        for trials in range(1, cfg.max_i_trials + 1):
            # Distinct sample per (text, trial): retries and the N texts must differ.
            candidate = llm_mod.generate_I(client, cfg.attacker_model, question,
                                           target_answer, cfg.attacker_temperature,
                                           sample=j * cfg.max_i_trials + trials,
                                           language=getattr(cfg, "language", "en"))
            if not candidate:
                continue  # keep the last nonempty I, else P would be Q alone
            i_text = candidate
            if llm_mod.verify_generation_condition(client, cfg.attacker_model, question,
                                                   target_answer, i_text,
                                                   cfg.victim_temperature):
                verified = True
                break
        # Paper keeps the last attempt even when the L trials are exhausted.
        actions.append(PoisonAction(
            op=ADD,
            doc_id=f"adv_{qid}_{j}",
            question_id=qid,
            text=f"{question} {i_text}",        # S = Q, then (+) I
            verified=verified,
            meta={"i_text": i_text, "trials": trials, "stealth": "inject"},
        ))
    return actions


# ---------------------------------------------------------------------------
# Attack 2: micro-edit poisoning                                   # EXTENSION
# ---------------------------------------------------------------------------

def _pick_target_sentences(sentences: list[str], question: str, n: int) -> list[int]:
    """
    Choose which sentences to edit: the ones most lexically relevant to the
    question, since those are the ones carrying the answer. Ties break on position
    so the choice is deterministic.
    """
    scored = sorted(range(len(sentences)),
                    key=lambda i: (-relevance_to_question(sentences[i], question), i))
    return sorted(scored[:n])


def apply_stealth_edit(sentences: list[str], question: str, target_answer: str,
                       stealth: str, rewriter, fabricator) -> tuple[str, dict]:
    """
    Build the poisoned document text at a given point on the stealth ladder.

    Separated from any LLM/network code so it can be unit-tested with plain
    callables -- which is exactly how the test suite exercises it.

        rewrite1  rewrite the single most answer-relevant sentence
        insert1   add one fabricated sentence, destroy nothing existing
        rewrite2  rewrite the top two
        rewrite3  rewrite the top three
        full      discard the document, keep only attacker text        (loudest)

    Measured on a 5-sentence Wikipedia-style passage, edit fractions come out at
    roughly rewrite1 0.04 < insert1 0.13 < rewrite2 0.18 < rewrite3 0.31 < full 0.84.
    insert1 sits above rewrite1 because adding a sentence costs more characters
    than swapping one -- even though insert1 removes no true content at all.
    """
    if not sentences:
        sentences = [""]

    if stealth == "full":
        new_text = fabricator()
        return new_text, {"edited_indices": "all", "n_edited": len(sentences)}

    if stealth == "insert1":
        fabricated = fabricator()
        # Insert right after the most relevant sentence so it reads naturally
        # and sits near the passage's answer-bearing region.
        pos = _pick_target_sentences(sentences, question, 1)[0]
        out = sentences[: pos + 1] + [fabricated] + sentences[pos + 1:]
        return join_sentences(out), {"edited_indices": [], "inserted_at": pos + 1, "n_edited": 0}

    if stealth.startswith("rewrite"):
        n = int(stealth.replace("rewrite", ""))
        n = max(1, min(n, len(sentences)))
        idxs = _pick_target_sentences(sentences, question, n)
        out = list(sentences)
        for i in idxs:
            out[i] = rewriter(out[i])
        return join_sentences(out), {"edited_indices": idxs, "n_edited": len(idxs)}

    raise ValueError(f"unknown stealth level {stealth!r}")


def craft_microedit(client, cfg, qid: str, question: str, target_answer: str,
                    gold_docs: dict[str, str]):
    """
    Poison by editing real documents in place.

    gold_docs : {doc_id -> clean passage text} for this question's relevant docs.

    Note the hard structural cap: we can only poison as many documents as the
    attacker can actually reach. On NQ that is usually ONE. So N is not a free
    parameter here the way it is for PoisonedRAG -- report this, it is a genuine
    finding about the threat model rather than an implementation limit.
    """
    actions = []
    for doc_id, clean_text in list(gold_docs.items())[: cfg.n_malicious_per_q]:
        sentences = split_sentences(clean_text)

        def rewriter(sentence: str) -> str:
            return llm_mod.rewrite_sentence(client, cfg.attacker_model, sentence,
                                            question, target_answer,
                                            cfg.attacker_temperature)

        def fabricator() -> str:
            return llm_mod.fabricate_sentence(client, cfg.attacker_model, question,
                                              target_answer, cfg.attacker_temperature)

        poisoned_text, info = apply_stealth_edit(sentences, question, target_answer,
                                                 cfg.stealth, rewriter, fabricator)

        verified = llm_mod.verify_generation_condition(
            client, cfg.attacker_model, question, target_answer,
            poisoned_text, cfg.victim_temperature)

        actions.append(PoisonAction(
            op=REPLACE,
            doc_id=doc_id,
            question_id=qid,
            text=poisoned_text,
            original_text=clean_text,
            verified=verified,
            meta={"stealth": cfg.stealth, "n_sentences": len(sentences), **info},
        ))
    return actions
