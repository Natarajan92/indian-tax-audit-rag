"""LangGraph flow:  retrieve -> rerank -> (generate | refuse).

generate can still fall back to refuse if the LLM says NOT_FOUND.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import List, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

from . import config
from .latency import hedged, stream_hedged
from .prompts import ANSWER_TEMPLATE, RERANK_PROMPT, SYSTEM_PROMPT
from .retriever import retrieve, tokenize

log = logging.getLogger(__name__)


class RAGState(TypedDict, total=False):
    question: str
    started: float                 # time.monotonic() at the start, for the hard limit
    on_text: object                # optional callback(text_so_far) while the answer is written
    candidates: List[Document]     # fused pool, before reranking
    documents: List[Document]      # top-k after reranking (fused order if reranking is off)
    scores: dict                   # chunk_id -> rerank score
    relevant: List[Document]       # documents passed to the generator
    answer: str
    citations: List[dict]
    refused: bool
    timed_out: bool
    truncated: bool
    fallbacks: List[str]           # degraded paths taken, shown in the UI and the eval
    mode: str
    timings: dict


def format_context(docs: List[Document]) -> str:
    return "\n\n".join(f"[{i}] ({d.metadata['title']})\n{d.page_content}" for i, d in enumerate(docs, 1))


# ---------------------------------------------------------------- nodes
def _remaining(state: RAGState) -> float:
    return config.HARD_LIMIT_S - (time.monotonic() - state["started"])


def retrieve_node(state: RAGState) -> RAGState:
    t = time.time()
    mode, failed, docs = "nebius" if config.USE_LLM else "offline", {}, []
    try:
        docs = retrieve(state["question"], config.RERANK_POOL)
    except Exception as e:  # never answer from half of the hybrid search
        log.error("hybrid retrieval failed (%s: %s)", type(e).__name__, str(e)[:200])
        failed = {"answer": config.TIMEOUT_MSG, "refused": False, "timed_out": True, "citations": []}
    return {"candidates": docs, "documents": docs[: config.TOP_K], "fallbacks": [],
            "timings": {"retrieve_s": round(time.time() - t, 2)}, "mode": mode, **failed}


def _lexical_relevance(question: str, doc: Document) -> float:
    q = set(tokenize(question))
    if not q:
        return 0.0
    d = set(tokenize(doc.page_content))
    # Exact section-number match is a strong signal (e.g. "80TTB", "234C").
    if any(re.search(r"\d", t) and t in d for t in q):
        return 1.0
    return len(q & d) / len(q)


def parse_scores(raw: str, n: int) -> dict:
    """Parse [[excerpt, score], ...] -> {index: score}; drops duplicates and out-of-range numbers."""
    out = {}
    for i, s in json.loads(re.search(r"\[\s*\]|\[\s*\[.*\]\s*\]", raw, re.S).group(0)):
        if 1 <= int(i) <= n and int(i) - 1 not in out:
            out[int(i) - 1] = float(s)
    return out


def rerank_node(state: RAGState) -> RAGState:
    """One LLM call that both reranks the fused pool and filters out irrelevant chunks."""
    t, q = time.time(), state["question"]
    pool = state["candidates"] if config.RERANK else state["documents"]
    fallbacks, scores = list(state.get("fallbacks", [])), {}
    documents = state["documents"]
    if config.USE_LLM and pool:
        from .models import chat_model
        prompt = RERANK_PROMPT.format(question=q, context=format_context(pool))

        def call():
            return parse_scores(chat_model(max_tokens=120).invoke(prompt).content, len(pool))
        try:
            scores = hedged(call, min(config.RERANK_DEADLINE_S, _remaining(state)), config.RERANK_HEDGE_S)
            order = sorted(scores, key=lambda i: -scores[i]) if config.RERANK else sorted(scores)
            relevant = [pool[i] for i in order if scores[i] >= config.RERANK_MIN_SCORE][: config.TOP_K]
            if config.RERANK:
                rest = [d for i, d in enumerate(pool) if i not in scores]
                documents = ([pool[i] for i in order] + rest)[: config.TOP_K]
        except Exception as e:
            log.warning("rerank failed (%s); using fused order", type(e).__name__)
            fallbacks.append("rerank_failed")
            relevant = documents  # the generator can still say NOT_FOUND
    else:
        relevant = [d for d in documents if _lexical_relevance(q, d) >= 0.6]
    timings = dict(state.get("timings", {}), rerank_s=round(time.time() - t, 2))
    return {"documents": documents, "relevant": relevant, "fallbacks": fallbacks, "timings": timings,
            "scores": {pool[i].metadata["chunk_id"]: s for i, s in scores.items()}}


def _extractive_answer(question: str, docs: List[Document]) -> tuple[str, int]:
    """Offline fallback: return the FAQ answer block that best matches the question."""
    q = set(tokenize(question))
    best = (0.0, "", 1)
    for n, d in enumerate(docs, 1):
        lines = d.page_content.split("\n")[1:]  # drop [title] line
        blocks, cur_q, cur_a = [], None, []
        for line in lines:
            if line.strip().endswith("?") and len(line) < 300:
                if cur_q is not None:
                    blocks.append((cur_q, " ".join(cur_a)))
                cur_q, cur_a = line.strip(), []
            elif line.strip():
                cur_a.append(line.strip())
        if cur_q is not None:
            blocks.append((cur_q, " ".join(cur_a)))
        for bq, ba in blocks:
            if not ba:
                continue
            score = 2 * len(q & set(tokenize(bq))) + len(q & set(tokenize(ba))) * 0.5
            if score > best[0]:
                best = (score, f"{ba[:900]}{'...' if len(ba) > 900 else ''}", n)
    if not best[1]:
        return "", 1
    return f"{best[1]} [{best[2]}]", best[2]


def normalize_citations(answer: str, n_docs: int) -> str:
    """Some models write fullwidth brackets or [1, 2]; make both [n] and drop numbers that don't exist."""
    if "NOT_FOUND" not in answer[:20]:  # the marker is internal; never show it inside an answer
        answer = re.sub(r"\s*NOT_FOUND\b[^.\n]*\.?", "", answer)
    answer = re.sub(r"\u3010(\d+)[^\u3011]*\u3011", r"[\1]", answer)
    answer = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]",
                    lambda m: "".join(f"[{x.strip()}]" for x in m.group(1).split(",")), answer)
    return re.sub(r" ?\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_docs else "", answer)


def generate_node(state: RAGState) -> RAGState:
    t = time.time()
    docs, q = state["relevant"], state["question"]
    truncated, fallbacks = False, list(state.get("fallbacks", []))
    if config.USE_LLM:
        from langchain_core.messages import HumanMessage, SystemMessage
        from .models import chat_model
        msgs = [SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=ANSWER_TEMPLATE.format(context=format_context(docs), question=q))]

        def stream(model):
            def start():
                for c in chat_model(model, max_tokens=config.ANSWER_MAX_TOKENS).stream(msgs):
                    yield c.content, (c.response_metadata or {}).get("finish_reason")
            return start

        starters = [stream(None)]
        if config.FALLBACK_MODEL and config.FALLBACK_MODEL != config.CHAT_MODEL:
            starters.append(stream(config.FALLBACK_MODEL))
        else:
            starters.append(stream(None))
        show = state.get("on_text")

        def on_text(text):  # hold back the first characters so NOT_FOUND is never shown
            if show and len(text) > 20 and "NOT_FOUND" not in text[:20]:
                show(normalize_citations(text, len(docs)))
        try:
            text, finish, used = stream_hedged(starters, _remaining(state), config.GEN_HEDGE_S, on_text)
        except Exception as e:
            log.error("generation failed (%s: %s) after %s", type(e).__name__, str(e)[:200], state.get("timings"))
            timings = dict(state.get("timings", {}), generate_s=round(time.time() - t, 2))
            return {"answer": config.TIMEOUT_MSG, "refused": False, "timed_out": True, "citations": [],
                    "timings": timings}
        if used:
            log.warning("answer came from the backup request (%s)", config.FALLBACK_MODEL)
            fallbacks.append("fallback_model")
        answer = normalize_citations(text.strip(), len(docs))
        truncated = finish == "length"
    else:
        answer, _ = _extractive_answer(q, docs)
        answer = answer or "NOT_FOUND"
    timings = dict(state.get("timings", {}), generate_s=round(time.time() - t, 2))
    if "NOT_FOUND" in answer[:20]:
        return {"answer": config.REFUSAL, "refused": True, "citations": [], "timings": timings,
                "fallbacks": fallbacks}
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 0 < int(n) <= len(docs)})
    citations = [{"n": n, "title": docs[n - 1].metadata["title"], "url": docs[n - 1].metadata["url"],
                  "chunk_id": docs[n - 1].metadata["chunk_id"],
                  "excerpt": docs[n - 1].page_content[:400]} for n in cited]
    return {"answer": answer, "refused": False, "truncated": truncated, "citations": citations,
            "timings": timings, "fallbacks": fallbacks}


def refuse_node(state: RAGState) -> RAGState:
    return {"answer": config.REFUSAL, "refused": True, "citations": []}


def route_after_retrieve(state: RAGState) -> str:
    return "stop" if state.get("timed_out") else "rerank"


def route_after_rerank(state: RAGState) -> str:
    return "generate" if state.get("relevant") else "refuse"


# ---------------------------------------------------------------- graph
def build_graph():
    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("rerank", rerank_node)
    g.add_node("generate", generate_node)
    g.add_node("refuse", refuse_node)
    g.set_entry_point("retrieve")
    g.add_conditional_edges("retrieve", route_after_retrieve, {"stop": END, "rerank": "rerank"})
    g.add_conditional_edges("rerank", route_after_rerank, {"generate": "generate", "refuse": "refuse"})
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()


_APP = None


def ask(question: str, on_text=None) -> RAGState:
    global _APP
    if _APP is None:
        _APP = build_graph()
    t = time.time()
    out = _APP.invoke({"question": question, "started": time.monotonic(), "on_text": on_text})
    out.setdefault("timings", {})["total_s"] = round(time.time() - t, 2)
    return out


def warm_up() -> None:
    """Load the index and open the API connections so the first question isn't a cold start."""
    from .retriever import get_retriever
    get_retriever()
    if config.USE_LLM:
        from .models import chat_model
        for fn in (lambda: retrieve("advance tax"),
                   lambda: chat_model(max_tokens=config.ANSWER_MAX_TOKENS).invoke("Reply OK"),
                   lambda: chat_model(max_tokens=120).invoke("Reply OK")):
            try:
                fn()
            except Exception as e:
                log.warning("warm-up call failed (%s)", type(e).__name__)


if __name__ == "__main__":
    import sys
    r = ask(" ".join(sys.argv[1:]) or "How much deduction is allowed under section 80TTB?")
    print(r["answer"])
    for c in r["citations"]:
        print(f"  [{c['n']}] {c['title']} ({c['chunk_id']})")
    print(r["timings"])
