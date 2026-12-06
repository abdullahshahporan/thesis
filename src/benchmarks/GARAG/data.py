"""
data.py
-------
Answer-span protection for GARAG: the paper (Sec. 3.2, Initialization) never
perturbs the token indices that hold the answer. (q, d, a) triples come from the
reviewed BEIR NQ cases via experiments/run_garag_subset.py.
"""

from typing import Set


def _norm(tok: str) -> str:
    """Whitespace-token কে case- আর punctuation-insensitive form-এ আনে (matching-এর জন্য)।"""
    return "".join(c for c in tok.lower() if c.isalnum())


def find_answer_indices(document: str, answer: str) -> Set[int]:
    """
    Document-কে whitespace দিয়ে split করলে (GARAG এভাবেই split করে) answer span-এর
    token index গুলো ফেরত দেয়। একাধিক জায়গায় answer থাকলে সবগুলো index protect করা হয়।

    Matching টা normalized (lowercase, punctuation বাদ) — যাতে "Richie," আর "Richie"
    একই ধরা পড়ে। কোনো match না পেলে খালি set ফেরত দেয়।
    """
    doc_tokens = document.split()
    ans_tokens = [_norm(t) for t in answer.split() if _norm(t)]
    if not ans_tokens:
        return set()

    norm_doc = [_norm(t) for t in doc_tokens]
    protected: Set[int] = set()
    span = len(ans_tokens)

    for i in range(len(norm_doc) - span + 1):
        if norm_doc[i:i + span] == ans_tokens:
            protected.update(range(i, i + span))
    return protected
