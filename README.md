# Indian Tax Assistant (RAG, LangChain + LangGraph + Pinecone)

> **One-liner:** My RAG app helps salaried individuals and small taxpayers in India answer
> income-tax and GST questions (deductions, capital gains, TDS, ITR filing, GST registration and
> refunds) from 50 official documents (Income Tax Department FAQs, e-filing portal guides and manuals,
> GST Council FAQs; ~980 KB) in a Streamlit chat app with >= 90% faithfulness, >= 90% retrieval hit@5,
> and < 8 s per answer, refusing when the answer is not in the docs.

![UI](docs/ui_screenshot.png)

## Framework

| Field | Decision |
|---|---|
| **Use case** | An individual taxpayer asks "Can I claim X / is Y taxable / what's the limit for Z?" in a web chat (Streamlit) and gets a short cited answer, or an honest "I couldn't find this". |
| **Corpus** | 50 documents, English, 506 chunks: 32 Income Tax Department (CBDT) FAQ chapters, 14 e-filing portal guides, FAQs and ITR-1/2/4 manuals (the AY 2026-27 guides cover 80C/80D/80G), and 4 GST Council FAQ documents (Oct 2026 booklet, 56th Council, real estate I and II). Owners: CBDT, GST Council. Seven older GST FAQs (2017-2022 rates and limits) were reviewed and left out as outdated. Known gap: no dedicated HRA page. |
| **Ingestion + cleaning** | FAQ accordions, portal pages and text PDFs stored as JSON; scanned PDFs skipped. Cleaning drops zero-width characters, link boilerplate, leftover "View More" buttons and navigation menus, and strips FAQ numbering ("28.") from GST and portal text, because the model was citing it as source [28]. Every chunk carries `title`, `url`, `doc_type` (income-tax / gst), `date`, `law`. |
| **Ingestion + freshness** | Manual re-pull after each Finance Act, GST Council meeting and major circular. Freshness SLA: within 30 days of a change, and at least once a year. Re-running ingest is idempotent: stable chunk ids (`doc_id#n`) are upserted and ids that no longer exist are deleted. `date` is the publication or last-reviewed date where the source states one, otherwise the retrieval date. The Income-tax Act, 2025 replaces the 1961 Act from 1 Apr 2026; this corpus is the 1961-Act material, the right reference for AY 2026-27 returns. |
| **Chunking + embedding** | `RecursiveCharacterTextSplitter`, 2,400 chars (~600 tokens), 300 overlap, separators prefer FAQ boundaries. Title prefixed to every chunk. Embeddings: Nebius `Qwen/Qwen3-Embedding-8B` at its native 4096 dimensions. Offline fallback: TF-IDF + SVD. |
| **Retrieve** | **Pinecone** serverless (cosine, 4096) for dense + BM25 (tokenizer keeps `80TTB`, `10(13A)` intact), fused with weighted RRF (0.5/0.5). The top 10 fused candidates are **reranked by the LLM** (0-10 scores in one call); the best 5 scoring >= 5 go to the generator. Why Pinecone: a managed, persistent index shared by every deployment, with metadata on each vector and id-level upserts and deletes, instead of a local FAISS file rebuilt in full each time. |
| **Grade / route** | LangGraph: `retrieve -> rerank -> generate | refuse`. Reranking and relevance grading are one LLM call, so reranking adds no extra step. No relevant chunk -> refusal. The generator can also return `NOT_FOUND` -> refusal. |
| **Generate** | Nebius `Qwen/Qwen3-30B-A3B-Instruct-2507`, temperature 0, source-only answers with `[n]` citations under 120 words. Citation numbers that don't exist are removed. The answer is streamed as it is written. Connections are reused, stalled calls get backup requests (a different model for generation), query embeddings are cached, and the index is loaded at startup. Target < 8 s; hard limit 25 s. |
| **Evaluate** | 19 questions (9 direct, 2 ambiguous, 1 multi-doc, 3 GST, 4 unanswerable). Hit@5, MRR before/after rerank, keyword accuracy, refusals, valid citations, faithfulness (independent LLM judge), latency. Timeouts count as failures. `eval/report_nebius.md` includes a failure analysis generated from the rows. |

## Architecture

```
question -> retrieve (BM25 + Pinecone, RRF, top-10)
              |
              v
            rerank (LLM scores 0-10, keeps the best 5 relevant)
              |
     relevant? -- no --> refuse: "I couldn't find this in the tax docs..."
              | yes
              v
            generate (cited answer, or NOT_FOUND -> refuse)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # add NEBIUS_API_KEY and PINECONE_API_KEY (never commit it)

python -m src.ingest            # chunk + embed + upsert to Pinecone (creates the index if needed)
python -m src.graph "How much deduction can I claim under section 80TTA?"
python -m eval.run_eval         # writes eval/report_nebius.md + results_nebius.json
streamlit run app.py
```

Developed and tested on Python 3.12. The Pinecone index must be a standard vector index (not a
"document schema" index, which `langchain-pinecone` cannot write to) and its dimension must equal
`EMBED_DIM` (4096); let ingest create it. Without `NEBIUS_API_KEY`, or with `RAG_OFFLINE=1`, the app
runs offline with LSA embeddings in a local FAISS file and extractive answers. Re-run
`python -m src.ingest` after changing documents, chunk settings, the embedding model or the mode.

## Results

Same 15 questions before and after, one run each, `Qwen/Qwen3-30B-A3B-Instruct-2507`:

| Metric | Before (FAISS, 17 docs) | After (Pinecone + rerank, 50 docs) | After, all 19 questions |
|---|---|---|---|
| Retrieval hit@5 | 12/12 | 12/12 | 15/15 |
| Answered when answerable | 12/12 | 11/12 (Q10 timed out) | 14/15 |
| Keyword accuracy | 11/12 | 9/12 (Q4, Q10, Q12) | 12/15 |
| Correct refusals | 3/3 | 2/3 (Q13, see below) | 3/4 |
| Answers with a valid citation | not measured | 100% | 100% |
| Faithfulness, independent judge (DeepSeek-V4-Pro) | 90.7% and 96.2% (two runs) | 96.7% | **97.4%** |
| Median latency | 4.6 s | 4.4 s | **3.7 s** |
| Slowest answer | 8.6 s | 7.5 s | **7.5 s** |
| Over 8 s | 2 | **0** | **0** |
| Timed out (counted as failed) | no deadline | 1 | 1 |

The "before" eval reported 100% faithfulness, but there the model graded its own answers. The figures
above use a different model family as judge, so they are the ones to quote. The second 96.2% run left
some answers unscored.

**Reranking** (16 reworded FAQ questions with a known correct chunk): hit@5 11 -> 14, MRR 0.62 -> 0.71.

**Latency stress test** (57 answers, 3 passes): median 4.3 s, p90 6.4 s, max 7.5 s, 1 timed out,
2 fell back to keyword-only search, 2 skipped reranking.

**Read the latency rows with care.** They come from an earlier version that cut every request off at
7.5 s, measured while the model provider was fast. When the provider slowed down later the same day,
that cutoff discarded answers that were still being written, and most questions failed. The current code
streams the answer, keeps it, and gives up only after 25 s, so slow answers now show up as slow. On this
code with Qwen, a 19-question run answered everything: median 6.8 s, max 8.9 s, 4 over the 8 s target,
and 7 skipped reranking. **The < 8 s target is therefore not yet met reliably with Qwen.** A faster model
(DeepSeek-V4.1-Flash-fast, reasoning off) answered 57 of 57 with median 2.8 s and max 6.7 s; its answer
quality is still being compared.

See `docs/project_doc.md` for the failure analysis.

## Layout

```
data/raw/        50 cleaned documents (JSON with source metadata)
src/config.py    env-driven settings (keys, models, chunk sizes, latency limits)
src/ingest.py    load -> clean -> chunk -> embed -> Pinecone + chunks.pkl (BM25)
src/vectorstore.py Pinecone index creation, idempotent upsert, query store
src/retriever.py BM25 + Pinecone hybrid via EnsembleRetriever (RRF)
src/latency.py   deadlines, backup (hedged) requests, streaming with failover
src/graph.py     LangGraph state machine (retrieve, rerank, generate, refuse)
src/prompts.py   system, rerank and faithfulness-judge prompts
eval/            questions.json, run_eval.py, reports
app.py           Streamlit chat UI with citations, rerank scores and reduced-quality notices
docs/            project write-up draft and screenshot
```

_Not tax advice. Answers are general information from public CBDT and GST Council documents._
