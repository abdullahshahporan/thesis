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

        # RAG_EMBED_DTYPE=float16 runs the encoder under CUDA autocast (Kaggle T4 tensor cores).
        self.fp16 = self.device == "cuda" and os.environ.get("RAG_EMBED_DTYPE") == "float16"
        self._parallel = None

    @torch.no_grad()
    def encode(self, texts: list[str], bulk: bool = False) -> np.ndarray:
        embs = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        model, bs = self.model, self.cfg.embed_batch_size
        if bulk and self.device == "cuda":  # corpus encoding: bigger batches, every GPU
            bs *= 8
            if torch.cuda.device_count() > 1:
                self._parallel = self._parallel or torch.nn.DataParallel(self.model)
                model = self._parallel
        # Texts of similar length share a batch, so little compute goes to padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = self.tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                                 max_length=self.cfg.max_passage_tokens,
                                 return_tensors="pt").to(self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                h = model(**enc).last_hidden_state
            embs[idx] = _mean_pool(h.float(), enc["attention_mask"]).cpu().numpy()
        if self.cfg.similarity == "cosine":
            embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
        return embs


class Index:
    """
    Brute-force exact vector index over numpy.

    The base matrix can be shared between indexes (`copy=False`): added documents go
    into a small separate matrix, so injecting poison never copies a corpus of
    millions of vectors. replace() writes into the base, so it needs its own copy.
    """

    def __init__(self):
        self.doc_ids: list[str] = []
        self._pos: dict[str, int] = {}        # base documents; may be shared, never mutated
        self._extra_pos: dict[str, int] = {}  # documents added to this index only
        self.matrix: np.ndarray | None = None
        self.extra: np.ndarray | None = None

    def build(self, doc_ids: list[str], embeddings: np.ndarray, copy: bool = True,
              positions: dict[str, int] | None = None):
        """copy=False shares the vectors and id list; `positions` shares the id lookup."""
        self.doc_ids = list(doc_ids) if copy else doc_ids
        self._pos = positions if positions is not None else {d: i for i, d in enumerate(doc_ids)}
        self._extra_pos = {}
        self.matrix = embeddings.copy() if copy else embeddings
        self.extra = None

    def add(self, doc_ids: list[str], embeddings: np.ndarray):
        """Append brand-new documents. This is how PoisonedRAG injects."""
        if not doc_ids:
            return
        start = len(self.doc_ids)
        self.doc_ids = self.doc_ids + list(doc_ids)  # a new list: the base list may be shared
        if self.matrix is None:
            self._pos = {d: i for i, d in enumerate(self.doc_ids)}
            self.matrix = embeddings
            return
        for offset, d in enumerate(doc_ids):
            self._extra_pos[d] = start + offset
        self.extra = embeddings if self.extra is None else np.vstack([self.extra, embeddings])

    def replace(self, doc_id: str, embedding: np.ndarray):
        """
        Overwrite an existing document's vector in place, keeping its id and its
        position in the corpus. This is how a micro-edit poisons: the corpus size
        never changes and no new document ever appears.
        """
        if doc_id not in self._pos and doc_id not in self._extra_pos:
            raise KeyError(f"cannot replace unknown doc_id {doc_id!r}")
        pos = self.position(doc_id)
        _BASE_SCORES.clear()  # cached scores of this matrix are stale now
        if pos < len(self.matrix):
            self.matrix[pos] = embedding
        else:
            self.extra[pos - len(self.matrix)] = embedding

    def position(self, doc_id: str) -> int:
        pos = self._extra_pos.get(doc_id)
        return self._pos[doc_id] if pos is None else pos

    def scores(self, query_vecs: np.ndarray) -> np.ndarray:
        """Scores of every document, in doc_ids order (one row per query).

        Indexes that share a base matrix share its scores: with millions of passages the
        clean, attacked and reference indexes of one question cost one product, not four.
        """
        key = (id(self.matrix), query_vecs.tobytes())
        cached = _BASE_SCORES.get(key)
        if cached is None or cached[0] is not self.matrix:
            cached = (self.matrix, query_vecs @ self.matrix.T)
            _BASE_SCORES.clear()
            _BASE_SCORES[key] = cached
        scores = cached[1]
        return scores if self.extra is None else np.hstack([scores, query_vecs @ self.extra.T])

    def search(self, query_vecs: np.ndarray, k: int) -> list[list[str]]:
        scores = self.scores(query_vecs)
        return [[self.doc_ids[j] for j in top_order(row, k)] for row in scores]


_BASE_SCORES: dict = {}  # one entry: (matrix, scores) of the latest query


def top_order(scores: np.ndarray, n: int) -> np.ndarray:
    """Indices of the n best scores, best first; equal scores keep corpus order."""
    n = min(n, len(scores))
    if n < len(scores):  # every score tied with the n-th best stays, so ties are broken by index
        nth = -np.partition(-scores, n - 1)[n - 1]
        top = np.flatnonzero(scores >= nth)
    else:
        top = np.arange(len(scores))
    return top[np.lexsort((top, -scores[top]))][:n]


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
