"""Load the cleaned FAQ corpus, chunk it, and load it into Pinecone (dense) and chunks.pkl (BM25).

Run:  python -m src.ingest
"""
from __future__ import annotations

import json
import pickle
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .models import LSAEmbeddings


def clean(text: str) -> str:
    text = text.replace("​", "").replace("\xa0", " ")
    text = re.sub(r"Relevant Content\n(?:(?:Section|Rule) - [^\n]+\n?)+", "", text)
    text = re.sub(r"(?m)^[ \t]*View More[ \t]*$\n?", "", text)  # leftover accordion buttons
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_numbering(text: str) -> str:
    """Turn "28. Is there...?" / "Q28." into "Q: ", so the model can't cite FAQ numbers as [28]."""
    text = re.sub(r"(?:(?<=\s)|^)Q\.?\s*\d{1,3}\s*[.:)]\s*", "\nQ: ", text)
    return re.sub(r"(?:(?<=\s)|^)\d{1,3}\.\s+(?=[A-Z][^?\n]{8,400}(?:\n[^?\n]{1,300}){0,4}\?)", "\nQ: ", text)


def load_documents() -> list[Document]:
    docs = []
    for path in sorted(config.RAW_DIR.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        docs.append(Document(
            page_content=clean(strip_numbering(d["text"]) if path.stem.startswith(("gst_", "itp_", "efiling_"))
                               else d["text"]),
            metadata={k: d[k] for k in ("title", "source", "url", "law", "retrieved", "domain")}
            | {"doc_id": path.stem, "doc_type": d.get("doc_type", "income-tax"),
               "date": d.get("date", d["retrieved"])},
        ))
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    # FAQ answers are separated by blank lines and each question ends in "?",
    # so prefer to break there before falling back to sentences/words.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "?\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    seen: dict[str, int] = {}
    for c in chunks:
        # Numbered per document, so ids stay the same when other documents are added or removed.
        n = seen[c.metadata["doc_id"]] = seen.get(c.metadata["doc_id"], -1) + 1
        c.metadata["chunk_id"] = f"{c.metadata['doc_id']}#{n}"
        # Prefix the chapter title so both BM25 and the embedder see the topic.
        c.page_content = f"[{c.metadata['title']}]\n{c.page_content}"
    return chunks


def build():
    docs = load_documents()
    chunks = chunk_documents(docs)
    print(f"{len(docs)} documents -> {len(chunks)} chunks")
    config.INDEX_DIR.mkdir(exist_ok=True)

    mode = "nebius" if config.USE_LLM else "lsa"
    if mode == "nebius":
        from .vectorstore import upsert_chunks
        upsert_chunks(chunks)
    else:  # offline fallback stays local: no key, no network
        from langchain_community.vectorstores import FAISS
        emb = LSAEmbeddings().fit([c.page_content for c in chunks])
        emb.save(config.INDEX_DIR / "lsa.pkl")
        FAISS.from_documents(chunks, emb).save_local(str(config.INDEX_DIR / "faiss_lsa"))
    with open(config.INDEX_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    print(f"Saved chunks for BM25 to {config.INDEX_DIR} (dense store: {mode})")


if __name__ == "__main__":
    build()
