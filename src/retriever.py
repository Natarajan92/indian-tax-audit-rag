"""Hybrid retriever: BM25 (exact section numbers) + dense Pinecone, fused with weighted RRF."""
from __future__ import annotations

import logging
import pickle
import re
from functools import lru_cache

from . import config
from .latency import hedged

log = logging.getLogger(__name__)

try:  # LangChain >= 1.0 moved the classic retrievers
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:  # pragma: no cover
    from langchain.retrievers import EnsembleRetriever

STOP = set("""a an the of to in on for and or is are was were be by with from as at it this that
what which who whom how when where why can could should would will shall do does did i my me we our
you your he she they them his her its if under any all than then there their about into also not
no yes may much many more most get got have has had being been per""".split())

# Keeps tax references together: 80c, 80ttb, 234b, 10(13a), 2(1a), 115bac
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\([0-9a-z]+\))*")


def tokenize(text: str) -> list[str]:
    toks = TOKEN_RE.findall(text.lower())
    out = []
    for t in toks:
        if t in STOP:
            continue
        out.append(t)
        if "(" in t:  # also index the bare section, e.g. 10(13a) -> 10
            out.append(t.split("(")[0])
    return out


@lru_cache(maxsize=1)
def load_chunks():
    with open(config.INDEX_DIR / "chunks.pkl", "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def get_retriever():
    from langchain_community.retrievers import BM25Retriever

    chunks = load_chunks()
    bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize, k=config.CANDIDATE_K)

    if config.USE_LLM:
        from .vectorstore import get_store
        from .models import QueryEmbeddings
        vs = get_store(embedding=QueryEmbeddings())
    else:
        from langchain_community.vectorstores import FAISS
        from .models import LSAEmbeddings
        emb, path = LSAEmbeddings.load(config.INDEX_DIR / "lsa.pkl"), config.INDEX_DIR / "faiss_lsa"
        vs = FAISS.load_local(str(path), emb, allow_dangerous_deserialization=True)
    dense = vs.as_retriever(search_kwargs={"k": config.CANDIDATE_K})

    # EnsembleRetriever = weighted Reciprocal Rank Fusion (c=60)
    return EnsembleRetriever(retrievers=[bm25, dense],
                             weights=[config.BM25_WEIGHT, 1 - config.BM25_WEIGHT])


def retrieve(question: str, k: int | None = None):
    return retrieve_with_status(question, k)[0]


def retrieve_with_status(question: str, k: int | None = None):
    """Returns (docs, fallback). fallback is "bm25_only" if the embedding call failed or timed out."""
    r, fallback = get_retriever(), None
    try:
        docs = hedged(lambda: r.invoke(question), config.RETRIEVE_DEADLINE_S, 99, copies=1)
    except Exception as e:
        log.warning("dense retrieval failed (%s); using BM25 only", type(e).__name__)
        docs, fallback = r.retrievers[0].invoke(question), "bm25_only"
    return docs[: (k or config.TOP_K)], fallback
