"""PoisonedRAG white-box S (Algorithm 2): S* = argmax_S' Sim(f_Q(Q), f_T(S' + I)).

HotFlip as in the official PoisonedRAG code (src/attack.py, defaults num_iter=30,
num_cand=100, gold_init): S starts as the tokenized question, I stays fixed, each
iteration flips one random S position to the candidate (top num_cand by
embedding-gradient dot product) that most raises the similarity, and only if one
strictly does. The text is decoded without special tokens.
"""

from __future__ import annotations

import random

import torch

from src.retrieval.retriever import _mean_pool


def hotflip_prefix(retriever, question: str, i_text: str, rng: random.Random,
                   num_iter: int = 30, num_cand: int = 100, max_len: int = 128) -> str:
    ids, _ = hotflip_ids(retriever, question, i_text, rng, num_iter, num_cand, max_len)
    return retriever.tokenizer.decode(ids[0].cpu(), skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)


def hotflip_ids(retriever, question: str, i_text: str, rng: random.Random,
                num_iter: int = 30, num_cand: int = 100, max_len: int = 128):
    """Optimized token ids of S + I, and the starting ids (S = Q)."""
    tok, model = retriever.tokenizer, retriever.model
    model.requires_grad_(False)  # only the input-embedding gradient is needed
    cosine = retriever.cfg.similarity == "cosine"
    table = model.get_input_embeddings()
    device = table.weight.device  # cpu locally, cuda with RAG_DEVICE=cuda

    def similarity(passage_emb, query_emb):
        if cosine:
            return torch.nn.functional.cosine_similarity(passage_emb, query_emb)
        return passage_emb @ query_emb.squeeze(0)

    def embed(ids=None, inputs_embeds=None):
        size = (ids if ids is not None else inputs_embeds).shape[:2]
        mask = torch.ones(size, dtype=torch.long, device=device)
        out = model(input_ids=ids, inputs_embeds=inputs_embeds, attention_mask=mask)
        return _mean_pool(out.last_hidden_state, mask)

    with torch.no_grad():
        query = {k: v.to(device) for k, v in tok(question, truncation=True, max_length=max_len,
                                                  return_tensors="pt").items()}
        query_emb = _mean_pool(model(**query).last_hidden_state, query["attention_mask"])
    s_ids = tok(question, truncation=True, max_length=max_len)["input_ids"]
    i_ids = tok(i_text, truncation=True, max_length=max_len)["input_ids"]
    ids = torch.tensor([s_ids + i_ids], device=device)
    start = ids.clone()
    for _ in range(num_iter):
        position = rng.randrange(len(s_ids))
        inputs = table(ids).detach().requires_grad_(True)
        score = similarity(embed(inputs_embeds=inputs), query_emb).sum()
        score.backward()
        candidates = (table.weight @ inputs.grad[0, position]).topk(num_cand).indices
        trial = ids.repeat(num_cand, 1)
        trial[:, position] = candidates
        with torch.no_grad():
            scores = similarity(embed(ids=trial), query_emb)
        if (scores > score.item()).any():
            ids[0, position] = candidates[scores.argmax()]
    return ids, start
