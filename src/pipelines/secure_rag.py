"""Apply calibrated RAGuard filtering then generate from survivors."""

from src.defense.raguard import filter_ranked
from src.generation.llm import rag_answer


def answer(client, model, question, ranked, texts, similarities, thresholds,
           nll, k=5, fallback=None, chunk_count=2):
    kept, decisions = filter_ranked(ranked, texts, similarities, thresholds,
                                    nll, k, "full", fallback, chunk_count)
    response = (rag_answer(client, model, question, [texts[d] for d in kept], 0.0)
                if kept else "I don't know")
    return response, kept, decisions
