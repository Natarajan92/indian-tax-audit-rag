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
| **Retrieve** | **Pinecone** serverless (cosine, 4096) for dense + BM25 (tokenizer keeps `80TTB`, `10(13A)` intact), fused with weighted RRF (0.5/0.5). The top 10 fused candidates are **reranked by the LLM** (0-10 scores in one call); the best 5 scoring >= 5 go to the generator. Every answer uses both searches: if either fails, the app asks the user to try again instead of answering from one. Why Pinecone: a managed, persistent index shared by every deployment, with metadata on each vector and id-level upserts and deletes, instead of a local FAISS file rebuilt in full each time. |
| **Grade / route** | LangGraph: `retrieve -> rerank -> generate | refuse`, stopping after `retrieve` if hybrid search fails. Reranking and relevance grading are one LLM call, so reranking adds no extra step. No relevant chunk -> refusal. The generator can also return `NOT_FOUND` -> refusal. |
| **Generate** | Nebius `DeepSeek-V4.1-Flash-1017-fast` (reasoning off), temperature 0, with `Qwen3-30B-A3B` as backup; source-only answers with `[n]` citations under 120 words. Citation numbers that don't exist are removed. The answer is streamed as it is written. Connections are reused, stalled calls get backup requests (a different model for generation), query embeddings are cached, and the index is loaded at startup. Target < 8 s; hard limit 25 s. Retrieval may use up to 14 s of that (embedding 12 s), so a slow embedding call makes the answer slower rather than dropping semantic search. |
| **Evaluate** | 19 questions (9 direct, 2 ambiguous, 1 multi-doc, 3 GST, 4 unanswerable). Hit@5, MRR before/after rerank, keyword accuracy, refusals, valid citations, faithfulness (independent LLM judge), latency. Timeouts count as failures. `eval/report_nebius.md` includes a failure analysis generated from the rows. |

## Architecture

```
question -> retrieve (BM25 + Pinecone, RRF, top-10) -- a search fails --> "please try again"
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

Faithfulness is scored by GLM-5.3, a different model family from the answer model.

### Before and after

| Metric | First version: FAISS, 17 docs, Qwen | Final: Pinecone, rerank, 50 docs, DeepSeek (same 15 questions) | Final, all 19 |
|---|---|---|---|
| Retrieval hit@5 | 12 of 12 | 12 of 12 | 15 of 15 |
| Answered when answerable | 12 of 12 | 12 of 12 | 15 of 15 |
| Expected keywords present | 11 of 12 | 11 of 12 | 14 of 15 |
| Correct refusals | 3 of 3 | 2 of 3 | 3 of 4 |
| Faithfulness (GLM judge) | 94.4% | 100% | 100% |
| Median time | 4.6 s | 4.0 s | 4.0 s |
| Slowest answer | 8.6 s | 8.9 s | 8.9 s |
| Over 8 s | 2 | 1 | 1 |

The first version's faithfulness was measured in a separate run of the same pipeline.

### Choosing the model (held-out questions, GLM judge)

| | Qwen3-30B | DeepSeek-V4.1-Flash-fast |
|---|---|---|
| Faithfulness | 91.1% (3 answers unscored) | 96.4% (1 unscored) |
| Faithfulness on the 12 questions scored for both | 91.4% | 100% |
| Retrieval hit@5 | 14 of 16 | 16 of 16 |
| Median and slowest time | 5.3 s and 8.1 s | 2.6 s and 4.4 s |
| Price per million tokens (in / out) | $0.10 / $0.30 | $0.60 / $2.40 |

Qwen also made errors that matter to a taxpayer. It said a return can be corrected only once; the source says any number of times.

### Reranking and latency

- **Reranking** (exact chunk, 16 reworded questions, Qwen as reranker): hit@5 rose from 11 to 14 and MRR from 0.62 to 0.71.
- **Hybrid search on every answer** (final version): in the evaluation, no answer used keyword search only, median 4.0 s, slowest 8.9 s. A second run of the same 19 questions: both searches returned results on all 19, median 5.2 s, slowest 11.4 s. Across both runs, 2 of 38 answers took over 8 s and none failed.
- **What limits speed:** the Nebius embedding call. Without backup requests, 6 of 12 calls took over 3 s (slowest 16.4 s). After the first query, Pinecone took 0.3 to 0.5 s.
- **Earlier latency stress test** (57 answers with DeepSeek, before the keyword-only fallback was removed): median 2.8 s, 90th percentile 3.9 s, slowest 6.7 s, none over 8 s, none failed. One used keyword search only because an embedding call was slow.

See [docs/project_doc.md](docs/project_doc.md) for the failure analysis and iterations.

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
