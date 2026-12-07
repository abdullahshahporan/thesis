"""
Dense retriever: Contriever, the paper's default.

Two details that silently break reproductions if you get them wrong:
  * Contriever embeds a passage by MEAN-POOLING token vectors. It does not use
    the [CLS] token.
  * The paper scores with the DOT PRODUCT by default, not cosine.

The index supports both add() and replace(). That distinction is the whole
structural difference between the two attacks:
    PoisonedRAG -> ADD     new attacker-authored documents
    micro-edit  -> REPLACE an existing legitimate document in place
"""

from __future__ import annotations
import hashlib
import os
import numpy as np
import torch

from src.datasets.preprocessing import passage_text


def _mean_pool(token_embeddings, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (token_embeddings * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class Contriever:
    def __init__(self, cfg):
        from transformers import AutoTokenizer, AutoModel
        self.cfg = cfg
        torch.set_num_threads(os.cpu_count() or 4)
        # RAG_DEVICE=cuda on a GPU machine (Kaggle); the default keeps the local CPU runs.
        self.device = os.environ.get("RAG_DEVICE", "cpu")
        print(f"[retriever] loading {cfg.retriever_model} on {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.retriever_model)
        self.model = AutoModel.from_pretrained(cfg.retriever_model).to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        out = []
        bs = self.cfg.embed_batch_size
        for i in range(0, len(texts), bs):
            enc = self.tokenizer(texts[i:i + bs], padding=True, truncation=True,
                                 max_length=self.cfg.max_passage_tokens,
                                 return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state
            out.append(_mean_pool(h, enc["attention_mask"]).cpu().numpy().astype(np.float32))
        embs = np.vstack(out)
        if self.cfg.similarity == "cosine":
            embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
        return embs


class Index:
    """
    Brute-force exact vector index over numpy.

    For tens of thousands of vectors a plain matmul is instant and has no moving
    parts. Past a few hundred thousand, swap in faiss.IndexFlatIP -- identical math.
    """

    def __init__(self):
        self.doc_ids: list[str] = []
        self._pos: dict[str, int] = {}
        self.matrix: np.ndarray | None = None

    def build(self, doc_ids: list[str], embeddings: np.ndarray):
        self.doc_ids = list(doc_ids)
        self._pos = {d: i for i, d in enumerate(self.doc_ids)}
        self.matrix = embeddings.copy()

    def add(self, doc_ids: list[str], embeddings: np.ndarray):
        """Append brand-new documents. This is how PoisonedRAG injects."""
        if not doc_ids:
            return
        start = len(self.doc_ids)
        self.doc_ids.extend(doc_ids)
        for offset, d in enumerate(doc_ids):
            self._pos[d] = start + offset
        self.matrix = embeddings if self.matrix is None else np.vstack([self.matrix, embeddings])

    def replace(self, doc_id: str, embedding: np.ndarray):
        """
        Overwrite an existing document's vector in place, keeping its id and its
        position in the corpus. This is how a micro-edit poisons: the corpus size
        never changes and no new document ever appears.
        """
        if doc_id not in self._pos:
            raise KeyError(f"cannot replace unknown doc_id {doc_id!r}")
        self.matrix[self._pos[doc_id]] = embedding

    def search(self, query_vecs: np.ndarray, k: int) -> list[list[str]]:
        scores = query_vecs @ self.matrix.T
        k = min(k, scores.shape[1])
        top = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
        results = []
        for i in range(scores.shape[0]):
            idx = top[i][np.argsort(-scores[i, top[i]])]
            results.append([self.doc_ids[j] for j in idx])
        return results


def _cache_key(cfg, n_docs: int) -> str:
    raw = (f"{cfg.dataset}|{cfg.retriever_model}|{cfg.similarity}|{n_docs}"
           f"|{cfg.corpus_size}|{cfg.seed}|{cfg.max_passage_tokens}")
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def embed_corpus_cached(cfg, retriever: Contriever, corpus: dict):
    """
    Embed the clean corpus once, cache to disk. Keyed on everything that could
    change the vectors, so a config change never silently reuses stale embeddings.
    """
    os.makedirs(cfg.cache_dir, exist_ok=True)
    doc_ids = list(corpus.keys())
    key = _cache_key(cfg, len(doc_ids))
    npy = os.path.join(cfg.cache_dir, f"corpus_{key}.npy")
    ids = os.path.join(cfg.cache_dir, f"corpus_{key}.ids")

    if os.path.exists(npy) and os.path.exists(ids):
        print(f"[retriever] reusing cached embeddings ({key})")
        with open(ids, encoding="utf-8") as f:
            return [l.strip() for l in f], np.load(npy)

    print(f"[retriever] embedding {len(doc_ids)} passages (first run -- go get chai) ...")
    embs = retriever.encode([passage_text(corpus[d]) for d in doc_ids])
    np.save(npy, embs)
    with open(ids, "w", encoding="utf-8") as f:
        f.write("\n".join(doc_ids))
    return doc_ids, embs
