"""Model factories: Nebius (OpenAI-compatible) when a key is set, local fallbacks otherwise."""
from __future__ import annotations

import pickle
from functools import lru_cache
from typing import List

from langchain_core.embeddings import Embeddings

from . import config


class LSAEmbeddings(Embeddings):
    """Offline fallback: TF-IDF + truncated SVD (latent semantic analysis).

    Not as good as a neural embedder, but it is deterministic, needs no network,
    and still captures some synonymy ("rent" ~ "house property"), which is what
    the dense half of hybrid search is for.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.vectorizer = None
        self.svd = None

    def fit(self, texts: List[str]) -> "LSAEmbeddings":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1,
                                          stop_words="english")
        x = self.vectorizer.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(self.dim, x.shape[1] - 1, x.shape[0] - 1),
                                random_state=42)
        self.svd.fit(x)
        return self

    def _embed(self, texts: List[str]) -> List[List[float]]:
        import numpy as np

        v = self.svd.transform(self.vectorizer.transform(texts))
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        return v.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump((self.dim, self.vectorizer, self.svd), f)

    @classmethod
    def load(cls, path) -> "LSAEmbeddings":
        with open(path, "rb") as f:
            dim, vec, svd = pickle.load(f)
        e = cls(dim)
        e.vectorizer, e.svd = vec, svd
        return e


@lru_cache(maxsize=1)
def nebius_embeddings() -> Embeddings:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=config.EMBED_MODEL,
        dimensions=config.EMBED_DIM,
        api_key=config.NEBIUS_API_KEY,
        base_url=config.NEBIUS_BASE_URL,
        check_embedding_ctx_length=False,  # non-OpenAI model: send raw strings
        chunk_size=64,
        max_retries=1,
        timeout=60,
    )


@lru_cache(maxsize=512)
def _embed_query_cached(text: str) -> tuple:
    from .latency import hedged
    emb = nebius_embeddings()
    return tuple(hedged(lambda: emb.embed_query(text), config.EMBED_DEADLINE_S, config.EMBED_HEDGE_S,
                        copies=config.EMBED_COPIES))


class QueryEmbeddings(Embeddings):
    """Query-time embedder: cached, hedged and deadline-bound (errors are not cached)."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return nebius_embeddings().embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return list(_embed_query_cached(text))


@lru_cache(maxsize=16)
def chat_model(model: str | None = None, temperature: float = 0.0, max_tokens: int = 350,
               timeout: float = 30, max_retries: int = 0):
    """Cached so the HTTPS connection is reused across calls."""
    from langchain_openai import ChatOpenAI

    extra = {"reasoning_effort": config.CHAT_REASONING} if model is None and config.CHAT_REASONING else {}

    return ChatOpenAI(
        model=model or config.CHAT_MODEL,
        api_key=config.NEBIUS_API_KEY,
        base_url=config.NEBIUS_BASE_URL,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=max_retries,
        **extra,
    )
