"""Pinecone dense store: create the index if needed, idempotent upsert, and the query-time store."""
from __future__ import annotations

import time

from . import config


def _client():
    from pinecone import Pinecone

    if not config.PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY is not set. Add it to .env (see .env.example).")
    return Pinecone(api_key=config.PINECONE_API_KEY)


def ensure_index():
    """Create the serverless index if it doesn't exist; refuse to use one with the wrong shape."""
    from pinecone import ServerlessSpec

    pc, name = _client(), config.PINECONE_INDEX
    if not pc.has_index(name):
        print(f"Creating Pinecone index {name} ({config.EMBED_DIM}, cosine)")
        pc.create_index(name=name, dimension=config.EMBED_DIM, metric="cosine",
                        spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION))
    d = pc.describe_index(name)
    if d.dimension != config.EMBED_DIM or d.metric != "cosine":
        raise RuntimeError(f"Pinecone index {name} is {d.dimension}-d/{d.metric}; expected "
                           f"{config.EMBED_DIM}-d/cosine. Set EMBED_DIM or use another PINECONE_INDEX.")
    return pc.Index(host=d.host)


def get_store(index=None, embedding=None):
    from langchain_pinecone import PineconeVectorStore
    from .models import nebius_embeddings

    index = index or _client().Index(config.PINECONE_INDEX)
    return PineconeVectorStore(index=index, embedding=embedding or nebius_embeddings(), namespace=config.PINECONE_NAMESPACE)


def upsert_chunks(chunks) -> None:
    """Upsert under stable chunk ids, then delete ids that no longer exist. Safe to re-run."""
    index, ns = ensure_index(), config.PINECONE_NAMESPACE
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(set(ids)) == len(ids), "chunk ids must be unique"
    # embedding_chunk_size matches the embedder's batch; the store writes to its namespace.
    get_store(index).add_documents(chunks, ids=ids, batch_size=16, embedding_chunk_size=64)  # 16: request size limit
    # Stats are eventually consistent: wait until every new vector is visible before pruning.
    for _ in range(30):
        count = getattr(index.describe_index_stats().namespaces.get(ns), "vector_count", 0)
        if count >= len(ids):
            break
        time.sleep(2)
    stale = sorted({i for page in index.list(namespace=ns) for i in page} - set(ids))
    for k in range(0, len(stale), 500):
        index.delete(ids=stale[k:k + 500], namespace=ns)
    print(f"Pinecone {config.PINECONE_INDEX}/{ns}: {len(ids)} chunks upserted, {len(stale)} stale deleted")
