"""Generate from a fixed retrieved context without filtering."""

from src.generation.llm import rag_answer


def answer(client, model, question, passages, temperature=0.0):
    return rag_answer(client, model, question, passages, temperature)
