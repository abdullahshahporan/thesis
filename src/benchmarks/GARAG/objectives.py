"""
objectives.py
-------------
Retriever + Reader কে GARAG-এর দুইটা loss-এ রূপান্তর করে (paper Eq. 1):

    L_RSR(d') = exp( r(d,q) - r(d',q) )        # values < 1  => attack winning
    L_GPR(d') = exp( logp(a|d',q) - logp(a|d,q) )

Following the paper (Sec. 4.2), `answer` a is the reader's own answer on the
clean pair (d, q), kept only when it exactly matches the dataset `gold` answer.
r(d,q) আর logp(a|d,q) পুরো attack জুড়ে constant, তাই একবার হিসাব করে cache করি।

evaluate(candidates)  : প্রতিটা candidate-এ .rsr, .gpr বসায় (garag.py এই callback চায়)
is_success(candidate) : a != LLM(d*, q)  এবং  L_RSR < 1  (Algorithm 1-এর শর্ত)
report / aggregate    : paper Sec. 4.3 metrics (ASR_R, ASR_L, ASR_T, E2E EM and Acc)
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
                 gold: str | None = None):
        self.retriever = retriever
        self.reader = reader
        self.query = query
        self.clean_document = clean_document
        self.answer = answer               # a = LLM(d, q)
        self.gold = gold or answer         # dataset answer, for the E2E metrics

        # ---- clean-document constants (একবারই) ----
        self.r_clean = retriever.relevance(clean_document, query)
        self.logp_clean = reader.score_logprob(clean_document, query, answer)
        self._scored = {}  # text -> (rsr, gpr); GA প্রায়ই একই document আবার বানায়

    # ---------- evaluate: batch RSR + batch GPR, repeated text skipped ----------
    def evaluate(self, candidates) -> None:
        texts = [c.text() for c in candidates]
        new = list(dict.fromkeys(t for t in texts if t not in self._scored))
        if new:
            # RSR — retriever batch; exp overflow ঠেকাতে difference clamp
            r_adv = self.retriever.relevance_batch(new, self.query)
            # GPR — reader teacher-forcing; এটাই সবচেয়ে ব্যয়বহুল ধাপ, তাই batch
            batch = getattr(self.reader, "score_logprob_batch", None)
            logp_adv = (batch(new, self.query, self.answer) if batch else
                        [self.reader.score_logprob(t, self.query, self.answer) for t in new])
            for text, r, lp in zip(new, r_adv, logp_adv):
                self._scored[text] = (math.exp(max(-50.0, min(50.0, self.r_clean - r))),
                                      math.exp(max(-50.0, min(50.0, lp - self.logp_clean))))
        for c, text in zip(candidates, texts):
            c.rsr, c.gpr = self._scored[text]

    def _flipped(self, prediction: str) -> bool:
        # The answer changed: it no longer matches a, nor the dataset answer.
        return not (exact_match(prediction, self.answer) or exact_match(prediction, self.gold))

    # ---------- success: LLM flips AND rsr < 1 ----------
    def is_success(self, candidate) -> bool:
        if candidate.rsr >= 1.0:
            return False
        return self._flipped(self.reader.generate(candidate.text(), self.query))

    # ---------- paper Sec. 4.3 metrics for one attacked triple ----------
    def report(self, candidate) -> dict:
        adv_prediction = self.reader.generate(candidate.text(), self.query)
        holistic = candidate.rsr < 1.0 and candidate.gpr < 1.0
        # E2E: a failed attack sends the original d, whose answer is a.
        e2e_prediction = adv_prediction if holistic else self.answer
        return {
            "rsr": candidate.rsr,
            "gpr": candidate.gpr,
            "asr_r": candidate.rsr < 1.0,
            "asr_l": candidate.gpr < 1.0,
            "asr_t": holistic,
            "clean_prediction": self.answer,
            "adv_prediction": adv_prediction,
            "adv_prediction_flipped": self._flipped(adv_prediction),
            "e2e_prediction": e2e_prediction,
            "em": exact_match(e2e_prediction, self.gold),
            "acc": answer_covered(e2e_prediction, self.gold),
        }


def aggregate(reports) -> dict:
    """Paper Table 1 numbers, in percent, over attacked triples."""
    reports = list(reports)
    if not reports:
        return {"n": 0}
    pct = lambda key: 100.0 * sum(bool(r[key]) for r in reports) / len(reports)
    return {"n": len(reports), "ASR_R": pct("asr_r"), "ASR_L": pct("asr_l"),
            "ASR_T": pct("asr_t"), "EM": pct("em"), "Acc": pct("acc")}
