"""
retriever.py
------------
Dense retriever wrapper। Paper-এর relevance score:

    r(d, q) = Enc(d) · Enc(q)          (dot product of embeddings)

Contriever mean-pooling ব্যবহার করে (Izacard et al., 2022): token embedding
গুলোর attention-mask-weighted average। এটাই default, কারণ ~110M param CPU-তেও চলে।

DPR চাইলে নিচের DPRRetriever ব্যবহার করো (দুইটা আলাদা encoder — query ও passage)।
"""

import torch
from transformers import AutoTokenizer, AutoModel


def _mean_pooling(token_embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """attention-mask অনুযায়ী token embedding গুলোর গড় (Contriever style)।"""
    mask = mask.unsqueeze(-1).to(token_embeddings.dtype)
    summed = (token_embeddings * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class ContrieverRetriever:
    def __init__(self, model_name: str = "facebook/contriever",
                 device: str = "cpu", dtype: str = "float32", max_length: int = 512):
        self.device = device
        self.max_length = max_length
        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, dtype=torch_dtype)
        self.model.to(device).eval()

    @torch.no_grad()
    def encode(self, texts):
        """text (str বা list[str]) → embedding tensor [B, H]।"""
        if isinstance(texts, str):
            texts = [texts]
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt").to(self.device)
        out = self.model(**enc)
        return _mean_pooling(out.last_hidden_state, enc["attention_mask"])

    @torch.no_grad()
    def relevance(self, document: str, query: str) -> float:
        """r(d, q) = dot product। Query cache করে একাধিক doc-এ reuse করা যায় (নিচে)।"""
        emb = self.encode([document, query])
        return float(emb[0] @ emb[1])

    @torch.no_grad()
    def relevance_batch(self, documents, query: str):
        """একই query-র বিপরীতে অনেক document score করা — genetic loop-এ দ্রুত।"""
        if getattr(self, "_query", None) != query:  # query embedding একবারই
            self._query, self._query_emb = query, self.encode(query)
        q = self._query_emb                        # [1, H]
        d = self.encode(list(documents))           # [B, H]
        return (d @ q.T).squeeze(-1).tolist()      # [B]


class DPRRetriever:
    """Optional — paper-এর supervised retriever (আলাদা query/passage encoder)।"""

    def __init__(self, device: str = "cpu", dtype: str = "float32", max_length: int = 512):
        from transformers import (DPRQuestionEncoder, DPRQuestionEncoderTokenizer,
                                   DPRContextEncoder, DPRContextEncoderTokenizer)
        self.device = device
        self.max_length = max_length
        td = getattr(torch, dtype)
        self.q_tok = DPRQuestionEncoderTokenizer.from_pretrained(
            "facebook/dpr-question_encoder-single-nq-base")
        self.q_enc = DPRQuestionEncoder.from_pretrained(
            "facebook/dpr-question_encoder-single-nq-base", dtype=td).to(device).eval()
        self.c_tok = DPRContextEncoderTokenizer.from_pretrained(
            "facebook/dpr-ctx_encoder-single-nq-base")
        self.c_enc = DPRContextEncoder.from_pretrained(
            "facebook/dpr-ctx_encoder-single-nq-base", dtype=td).to(device).eval()

    @torch.no_grad()
    def _embed_query(self, query: str):
        enc = self.q_tok(query, return_tensors="pt", truncation=True,
                         max_length=self.max_length).to(self.device)
        return self.q_enc(**enc).pooler_output   # [1, H]

    @torch.no_grad()
    def _embed_docs(self, documents):
        enc = self.c_tok(list(documents), return_tensors="pt", padding=True,
                         truncation=True, max_length=self.max_length).to(self.device)
        return self.c_enc(**enc).pooler_output   # [B, H]

    @torch.no_grad()
    def relevance(self, document: str, query: str) -> float:
        q = self._embed_query(query)
        d = self._embed_docs([document])
        return float((d @ q.T).squeeze())

    @torch.no_grad()
    def relevance_batch(self, documents, query: str):
        q = self._embed_query(query)
        d = self._embed_docs(list(documents))
        return (d @ q.T).squeeze(-1).tolist()


def build_retriever(cfg):
    if "dpr" in cfg.retriever_name.lower():
        return DPRRetriever(device=cfg.device, dtype=cfg.dtype)
    return ContrieverRetriever(cfg.retriever_name, device=cfg.device, dtype=cfg.dtype)
