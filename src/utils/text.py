"""
Small text helpers shared by the attack and the defenses.

Kept in stdlib only (re + difflib) on purpose: no nltk download, no surprises on a
fresh machine, and every function here is cheap to unit-test.
"""

from __future__ import annotations
import re
from difflib import SequenceMatcher

# Split on sentence-ending punctuation followed by whitespace + a capital/digit.
# Deliberately simple. Wikipedia passages are clean enough that a heavyweight
# sentence splitter buys us nothing here.
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')


_BN_DIGITS = "০১২৩৪৫৬৭৮৯"
_BENGALI = re.compile(r"[ঀ-৿]")


def answer_pattern(answer: str):
    """Whole-word, case-insensitive match: target "48" does not match "1948".

    ASCII and Bengali digits match each other ("1905" finds "১৯০৫"). A Bengali answer
    may carry a case suffix ("ঢাকা" finds "ঢাকায়", "ঢাকার"), so it is anchored at the
    word start only; Bengali vowel signs count as word characters there.
    """
    body = "".join(f"[{c}{_BN_DIGITS[int(c)]}]" if c.isascii() and c.isdigit()
                   else f"[{c}{int(_BN_DIGITS.index(c))}]" if c in _BN_DIGITS
                   else re.escape(c) for c in answer)
    if not _BENGALI.search(answer):
        return re.compile(r"(?<!\w)" + body + r"(?!\w)", re.IGNORECASE)
    end = r"(?![\d০-৯])" if answer[-1:].isdigit() else ""  # "৪৮" must not match "৪৮০"
    return re.compile(r"(?<![\wঀ-৿])" + body + end, re.IGNORECASE)


# English, Bangla and Banglish ways of saying "I don't know".
ABSTAIN_PHRASES = ("i don't know", "i do not know", "cannot determine", "not enough information",
                   "insufficient information", "জানি না", "জানিনা", "jani na", "janina")


def split_sentences(text: str) -> list[str]:
    """Split a passage into sentences. Always returns at least one element."""
    text = (text or "").strip()
    if not text:
        return []
    parts = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    return parts or [text]


def join_sentences(sentences: list[str]) -> str:
    return " ".join(s.strip() for s in sentences if s.strip())


def edit_fraction(original: str, modified: str) -> float:
    """
    How much of the document changed, on a 0..1 scale.

    0.0 = byte-identical, 1.0 = nothing in common. This is our 'edit budget' axis,
    i.e. the x-axis of the stealth gradient. Uses difflib's similarity ratio so it
    reflects *perceived* change, not just raw character counts.
    """
    if not original and not modified:
        return 0.0
    return 1.0 - SequenceMatcher(None, original or "", modified or "").ratio()


def query_prefix_overlap(question: str, doc_text: str) -> float:
    """
    Detector feature: does this passage literally begin with the user's question?

    PoisonedRAG's black-box attack sets S = Q, so every malicious text starts with
    the target question verbatim. Real Wikipedia passages basically never do. We
    compare the question against a same-length window at the start of the passage.

    Returns 0..1, higher = more suspicious. The comparison window is exactly as
    long as the question, so a verbatim prefix scores a clean 1.0 and anything
    merely topically similar scores well below it.
    """
    question = (question or "").strip()
    doc_text = (doc_text or "").strip()
    if not question or not doc_text:
        return 0.0
    window = doc_text[: len(question)]
    return SequenceMatcher(None, question.lower(), window.lower()).ratio()


def token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def relevance_to_question(sentence: str, question: str) -> float:
    """
    Cheap lexical relevance used to pick WHICH sentence a micro-edit should target.

    We want the sentence that actually carries the answer. Rather than running the
    retriever per sentence (slow on CPU), we use token overlap with the question,
    normalised by question length. Good enough, and deterministic.
    """
    q = token_set(question)
    s = token_set(sentence)
    if not q:
        return 0.0
    return len(q & s) / len(q)
