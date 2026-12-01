"""Eval: retrieval, reranking, answers, refusals, citations, faithfulness, latency + failure analysis.

Run:  python -m eval.run_eval      (writes eval/results_<mode>.json and eval/report_<mode>.md)

Faithfulness uses JUDGE_MODEL, which should be a different model family from CHAT_MODEL: a model
grading its own answers is far too generous. Answers the judge fails to score are reported as
unscored and left out of the mean; they are never silently replaced by word matching.
"""
from __future__ import annotations

import json
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src import config
from src.graph import ask, format_context, warm_up
from src.prompts import FAITHFULNESS_PROMPT
from src.retriever import tokenize

HERE = Path(__file__).parent
LATENCY_TARGET_S = config.LATENCY_TARGET_S


def faithfulness(answer: str, docs) -> tuple[float | None, list[str]]:
    """(share of claims supported, unsupported claims); (None, [reason]) if the judge gave no verdict."""
    if config.USE_LLM:
        from src.models import chat_model
        reason = ""
        for _ in range(2):
            try:
                m = chat_model(config.JUDGE_MODEL, max_tokens=config.JUDGE_MAX_TOKENS, timeout=400).invoke(
                    FAITHFULNESS_PROMPT.format(context=format_context(docs), answer=answer))
                j = json.loads(re.search(r"\{.*\}", m.content, re.S).group(0))
                return j["supported"] / max(j["claims"], 1), [str(u) for u in j.get("unsupported", [])]
            except Exception as e:
                reason = type(e).__name__
        return None, [f"judge gave no verdict ({reason})"]
    # Offline: lexical proxy. A sentence is supported if >= 80% of its content tokens are in the context.
    ctx = set(tokenize(" ".join(d.page_content for d in docs)))
    sents = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[\d+\]", "", answer)) if tokenize(s)]
    ok = [len(set(tokenize(s)) & ctx) / len(set(tokenize(s))) >= 0.8 for s in sents]
    return sum(ok) / max(len(sents), 1), [s for s, o in zip(sents, ok) if not o]


def rank_of(expected, ids):
    return next((r for r, i in enumerate(ids, 1) if i in expected), None)


def diagnose(r: dict) -> list[tuple[str, str]]:
    """(stage, what went wrong) for one result row. Empty if nothing did."""
    out = []
    if r["timed_out"]:
        out.append(("latency", "no answer returned (retrieval failed, hard limit or both models failed)"))
    if r["answerable"]:
        if r["rank_fused"] is None:
            out.append(("retrieval", "no expected document in the fused candidates"))
        elif not r["retrieval_hit@5"]:
            out.append(("reranking", f"expected document was #{r['rank_fused']} in the pool but not in the top 5"))
        if r["refused"]:
            out.append(("over-refusal", "refused although the corpus has the answer"))
        elif not r["timed_out"] and not r["keywords_ok"]:
            out.append(("incomplete answer", "missing: " + ", ".join(r["missing_keywords"])))
    elif not r["refused"] and not r["timed_out"]:
        out.append(("missed refusal", "answered a question labelled unanswerable"))
    if not r["refused"] and not r["timed_out"]:
        if not r["citations"]:
            out.append(("citations", "answer has no valid source"))
        if r["truncated"]:
            out.append(("truncated", "answer hit the token limit"))
        if r["faithfulness"] is None:
            out.append(("unscored", r["unsupported"][0] if r["unsupported"] else "no verdict"))
        elif r["faithfulness"] < 1:
            out.append(("unsupported claim", "; ".join(r["unsupported"]) or "judge listed no claim"))
    if r["latency_s"] > LATENCY_TARGET_S:
        out.append(("latency", f"{r['latency_s']} s, over the {LATENCY_TARGET_S:g} s target"))
    for f in r["fallbacks"]:
        out.append(("degraded", f))
    return out


def main():
    qs = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    warm_up()
    outs = []
    for q in qs:  # one at a time, so latency is what a single user would see
        o = ask(q["question"])
        outs.append(o)
        print(f"Q{q['id']:>2} [{q['type']:<12}] refused={bool(o.get('refused'))} {o['timings']} {o.get('fallbacks') or ''}")

    def judge(o):
        if o.get("refused") or o.get("timed_out"):
            return None, []
        return faithfulness(o["answer"], o.get("relevant") or o.get("documents", []))
    with ThreadPoolExecutor(8) as ex:
        verdicts = list(ex.map(judge, outs))

    rows = []
    for q, o, (faith, unsupported) in zip(qs, outs, verdicts):
        exp, ids = set(q["expected_docs"]), [d.metadata["doc_id"] for d in o.get("documents", [])]
        fused = [d.metadata["doc_id"] for d in o.get("candidates", o.get("documents", []))]
        refused, timed_out = bool(o.get("refused")), bool(o.get("timed_out"))
        missing = [k for k in q["expected_keywords"] if k.lower() not in o["answer"].lower()]
        r = {
            "id": q["id"], "type": q["type"], "question": q["question"], "answerable": bool(exp),
            "answer": o["answer"], "refused": refused, "timed_out": timed_out, "truncated": bool(o.get("truncated")),
            "correct_refusal": refused == (not exp),
            "retrieval_hit@5": (rank_of(exp, ids[:5]) is not None) if exp else None,
            "rank_fused": rank_of(exp, fused) if exp else None,
            "rank_reranked": rank_of(exp, ids) if exp else None,
            "keywords_ok": (not missing) if exp and not refused and not timed_out else None, "missing_keywords": missing,
            "faithfulness": faith, "unsupported": unsupported,
            "retrieved": ids, "citations": [c["chunk_id"] for c in o.get("citations", [])],
            "fallbacks": o.get("fallbacks", []), "timings": o["timings"], "latency_s": o["timings"]["total_s"],
        }
        r["problems"] = diagnose(r)
        rows.append(r)

    ans, una = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    given = [r for r in rows if not r["refused"] and not r["timed_out"]]
    faiths = [r["faithfulness"] for r in given if r["faithfulness"] is not None]
    lat = sorted(r["latency_s"] for r in rows)
    mrr = lambda k: round(sum(1 / r[k] for r in ans if r[k]) / len(ans), 3)
    summary = {
        "mode": "nebius" if config.USE_LLM else "offline (LSA embeddings + extractive answers)",
        "chat_model": config.CHAT_MODEL if config.USE_LLM else None,
        "judge_model": config.JUDGE_MODEL if config.USE_LLM else "lexical proxy",
        "n_questions": len(rows),
        "retrieval_hit_rate@5": round(sum(r["retrieval_hit@5"] for r in ans) / len(ans), 3),
        "doc_MRR_before_rerank": mrr("rank_fused"), "doc_MRR_after_rerank": mrr("rank_reranked"),
        "answered_when_answerable": round(sum(not r["refused"] and not r["timed_out"] for r in ans) / len(ans), 3),
        "keyword_accuracy": round(sum(bool(r["keywords_ok"]) for r in ans) / len(ans), 3),
        "refusal_accuracy_unanswerable": round(sum(r["refused"] for r in una) / max(len(una), 1), 3),
        "answers_with_valid_citation": round(sum(bool(r["citations"]) for r in given) / max(len(given), 1), 3),
        "mean_faithfulness": round(statistics.mean(faiths), 3) if faiths else None,
        "faithfulness_unscored": len(given) - len(faiths),
        "p50_latency_s": statistics.median(lat), "max_latency_s": lat[-1],
        "over_8s": sum(x > LATENCY_TARGET_S for x in lat), "timed_out": sum(r["timed_out"] for r in rows),
        "degraded_answers": sum(bool(r["fallbacks"]) for r in rows),
    }
    tag = "nebius" if config.USE_LLM else "offline"
    (HERE / f"results_{tag}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    cell = lambda s: str(s).replace("\n", " ").replace("|", "/")
    md = [f"# Eval report ({summary['mode']})", "", "| Metric | Value |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in summary.items() if k != "mode"]
    md += ["", "## Failure analysis", "", "Generated from the rows below. Every row with any problem is listed.", ""]
    bad = [r for r in rows if r["problems"]]
    if bad:
        md += ["| # | Question | Stage | What went wrong |", "|---|---|---|---|"]
        md += [f"| {r['id']} | {cell(r['question'])} | {s} | {cell(w)} |" for r in bad for s, w in r["problems"]]
    else:
        md += ["No problems found."]
    md += ["", "## All questions", "",
           "| # | Type | Question | Hit@5 | Rank before/after rerank | Refused | Keywords | Faithful | Time | Answer (truncated) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = "" if r["faithfulness"] is None else f"{r['faithfulness']:.2f}"
        md.append(f"| {r['id']} | {r['type']} | {cell(r['question'])} | {r['retrieval_hit@5']} | "
                  f"{r['rank_fused']}/{r['rank_reranked']} | {r['refused']} | {r['keywords_ok']} | {f} | "
                  f"{r['latency_s']} s | {cell(r['answer'])[:160]} |")
    (HERE / f"report_{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for r in bad:
        for s, w in r["problems"]:
            print(f"  Q{r['id']} {s}: {w[:220]}")


if __name__ == "__main__":
    main()
