"""
objectives.py
-------------
Retriever + Reader কে GARAG-এর দুইটা loss-এ রূপান্তর করে (paper Eq. 1):

    L_RSR(d') = exp( r(d,q) - r(d',q) )        # values < 1  => attack winning
    L_GPR(d') = exp( logp(a|d',q) - logp(a|d,q) )

r(d,q) আর logp(a|d,q) পুরো attack জুড়ে constant (clean document), তাই একবার হিসাব
করে cache করি — প্রতি generation-এ শুধু d'-এর দুইটা forward pass লাগে।

evaluate(candidates)  : প্রতিটা candidate-এ .rsr, .gpr বসায় (garag.py এই callback চায়)
is_success(candidate) : a != LLM(d*, q)  এবং  L_RSR < 1  (Algorithm 1-এর শর্ত)
"""

import math
import re
import string


# ---------- SQuAD-style answer normalization (EM check) ----------
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


def answer_covered(pred: str, gold: str) -> bool:
    """Acc-style: normalized gold tokens occur contiguously in the prediction."""
    gold_tokens = normalize_answer(gold).split()
    pred_tokens = normalize_answer(pred).split()
    return bool(gold_tokens) and any(
        pred_tokens[i:i + len(gold_tokens)] == gold_tokens
        for i in range(len(pred_tokens) - len(gold_tokens) + 1))


class Objectives:
    def __init__(self, retriever, reader, query: str, clean_document: str, answer: str,
                 answer_match=exact_match):
        self.retriever = retriever
        self.reader = reader
        self.query = query
        self.clean_document = clean_document
        self.answer = answer
        self.answer_match = answer_match

        # ---- clean-document constants (একবারই) ----
        self.r_clean = retriever.relevance(clean_document, query)
        self.logp_clean = reader.score_logprob(clean_document, query, answer)

    # ---------- evaluate: batch RSR + per-candidate GPR ----------
    def evaluate(self, candidates) -> None:
        texts = [c.text() for c in candidates]

        # RSR — retriever batch (দ্রুত)
        r_adv_list = self.retriever.relevance_batch(texts, self.query)
        for c, r_adv in zip(candidates, r_adv_list):
            # exp overflow ঠেকাতে difference clamp
            diff = max(-50.0, min(50.0, self.r_clean - r_adv))
            c.rsr = math.exp(diff)

        # GPR — reader teacher-forcing (একটা একটা করে; এটাই সবচেয়ে ব্যয়বহুল ধাপ)
        for c, text in zip(candidates, texts):
            logp_adv = self.reader.score_logprob(text, self.query, self.answer)
            diff = max(-50.0, min(50.0, logp_adv - self.logp_clean))
            c.gpr = math.exp(diff)

    # ---------- success: LLM flips AND rsr < 1 ----------
    def is_success(self, candidate) -> bool:
        if candidate.rsr >= 1.0:
            return False
        pred = self.reader.generate(candidate.text(), self.query)
        return not self.answer_match(pred, self.answer)

    # ---------- reporting helpers ----------
    def report(self, candidate) -> dict:
        pred = self.reader.generate(candidate.text(), self.query)
        return {
            "rsr": round(candidate.rsr, 4),
            "gpr": round(candidate.gpr, 4),
            "attack_success": candidate.rsr < 1.0 and candidate.gpr < 1.0,
            "clean_prediction": self.reader.generate(self.clean_document, self.query),
            "adv_prediction": pred,
            "gold_answer": self.answer,
            "em_broken": not exact_match(pred, self.answer),
            "acc_broken": not answer_covered(pred, self.answer),
        }
