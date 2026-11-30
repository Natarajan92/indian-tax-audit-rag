# Week 2 Project: Indian Tax Assistant (RAG)

_Draft for the Google Doc submission. One [TODO] is left for the author, in section 8._

## 1. Project overview

**One-liner:** My RAG app helps salaried individuals and small taxpayers in India answer income-tax
and GST questions from 50 official Income Tax Department, e-filing portal and GST Council documents in
a Streamlit chat app with >= 90% faithfulness, >= 90% retrieval hit@5 and < 8 s per answer, refusing
when the answer is not in the docs.

**Why this problem:** Income-tax questions are frequent, high-stakes and full of exact references
(section 80TTB, 234C, 54EC, ITR-1). A generic chatbot will confidently answer from stale or invented
rules. A RAG app that cites the official FAQ, and says "I couldn't find this" otherwise, is both more
useful and safer.

**Track:** Code-heavy, LangChain + LangGraph (Python), Nebius AI for embeddings and generation, Pinecone for the dense store.

**What it does:** You type a question; hybrid search (BM25 + Pinecone) fetches 10 candidate chunks, an
LLM reranks them and drops irrelevant ones, and the generator writes a short answer with `[n]`
citations linking to the source. If nothing relevant is found, or the generator can't answer from the
sources, it refuses.

## 2. Dataset

50 documents, ~980 KB of text, 506 chunks, collected 30 Nov 2026.

| Source | Docs | What |
|---|---|---|
| Income Tax Department (CBDT) FAQs | 32 | Salary, house property, capital gains and exemptions, 80TTA/80TTB, TDS, 234A-D interest, returns, PAN/TAN, gifts, clubbing, losses, advance tax, penalties, presumptive tax, assessments, and others |
| Income Tax e-filing portal | 14 | AY 2026-27 guides by taxpayer type (80C/80D/80G limits), ITR-1/2/4 FAQs and manuals, e-verify, Form 10E, refunds, rectification |
| GST Council | 4 | FAQs on GST Law and Procedures (Oct 2026), 56th Council decisions (Sep 2025), real estate I and II (2019) |

- **Metadata per chunk:** title, URL, doc type (income-tax / gst), date, governing law, chunk id.
- **Cleaning:** zero-width characters, link boilerplate, "View More" buttons, portal menus and FAQ
  numbering removed. Scanned PDFs skipped.
- **Left out on purpose:** 7 older GST FAQs (2017-2022 rates, composition limits, e-way bill rules),
  the 1,000-question 2018 GST FAQ, and old-year ITR instructions. Wrong-year tax data is worse than
  none. The 2019 real-estate FAQs are kept, so check their date before relying on them.
- **Known gaps:** no dedicated HRA page; 80C/80D/80G come from the AY 2026-27 guides, not separate pages;
  no ITR-3 manual for the current year.

## 3. Pipeline design (framework)

| Layer | Choice | Why |
|---|---|---|
| Chunking | Recursive, 2,400 chars (~600 tokens), 300 overlap, title prefixed | FAQ answers are 1-5 paragraphs; this keeps a few Q&As per chunk and rarely cuts one mid-way. |
| Embeddings | Nebius `Qwen/Qwen3-Embedding-8B`, 4096 dimensions | Strong on legal-style text. 1024 dimensions cost a little recall in a test (11 vs 12 of 16 hit@5). |
| Store | Pinecone serverless, cosine (was FAISS) | Managed and persistent, shared across deployments, metadata on each vector, and id-level upserts and deletes make re-ingest idempotent. Trade-off: a network call per query. |
| Sparse | BM25 keeping `80ttb`, `234c`, `10(13a)` as single tokens | Section numbers are the most important exact-match signal in tax questions. |
| Fusion | Weighted RRF 0.5/0.5, 10 candidates | Dense catches paraphrases, BM25 catches "80TTB". |
| Rerank | One LLM call scores candidates 0-10; keep the best 5 scoring >= 5 | Also replaces the old relevance grader, so it adds no extra step. |
| Orchestration | LangGraph: retrieve -> rerank -> generate / refuse | Makes the "I don't know" path an explicit branch. |
| Generator | Nebius `Qwen/Qwen3-30B-A3B-Instruct-2507`, temperature 0 | The original choice, Llama-3.3-70B, isn't available to our API key. |
| Latency | Reused connections, cached query embeddings, backup requests, streaming with a backup model, warm start | Embedding calls usually took 0.4 s but sometimes over 5 s. |

## 4. Prompts

**Generator (system):**
```
You are an Indian tax assistant (income tax and GST). You answer ONLY from the numbered
source excerpts provided, which come from official Income Tax Department FAQs and e-filing portal
pages (Income-tax Act, 1961, as updated by the Finance Act, 2026) and GST Council FAQs.

Rules:
1. Use only facts stated in the sources. Do not use outside knowledge, even if you are sure.
2. Cite every factual sentence with the source number in square brackets, e.g. [2]. Cite several if needed: [1][3].
3. Quote section numbers, limits and amounts exactly as written in the sources.
4. If the sources do not contain the answer, reply with exactly: NOT_FOUND
5. If the question is ambiguous (e.g. it depends on old vs new tax regime, age, or residency),
   say what it depends on and give the answer for each case the sources cover.
6. Answer every part of the question. If a rule or an exception decides a part, state it.
7. Keep each limit, rate, period and date attached to the exact category and condition the source gives
   it. A specific rule or exception overrides the general rule. Say which option is the default if the source does.
8. Do not bring in details of a source's worked example that the question does not mention.
9. Be brief: under 120 words. No disclaimer; the app adds one.
```

**Reranker:**
```
You are ranking search results for an Indian income-tax Q&A system.
Question: {question}

Excerpts:
{context}

Score how well each excerpt helps answer the question: 10 = states the answer or part of it,
5 = states a rule or exception needed for it, 0 = unrelated or only shares words.
Reply with ONLY a JSON list of [excerpt number, score] pairs for excerpts scoring 3 or more,
best first, at most 6, e.g. [[4, 10], [1, 6]]. Reply [] if none help.
```

**Faithfulness judge:** "Count the factual claims in the answer, and how many are directly supported
by the sources. Reply with ONLY JSON: {claims, supported, unsupported[]}."

**Refusal text:** "I couldn't find this in the tax docs I have (official Income Tax Department and GST
Council FAQs). Please check incometaxindia.gov.in or gst.gov.in, or consult a tax professional."

## 5. Evaluation

19 questions: 9 direct, 2 ambiguous, 1 multi-document, 3 GST and 4 unanswerable (restaurant GST rate,
which mutual fund to buy, Maharashtra stamp duty, GSTR-9 late fee). Metrics: hit@5, MRR before and after
reranking, keyword accuracy, refusals, valid citations, faithfulness and latency. Timeouts count as failures.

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

### Failure analysis

| # | Stage | What went wrong | Why | Next step |
|---|---|---|---|---|
| 1 | Generation | Says 80TTA is unavailable to "senior citizens" | The source says *resident* senior citizens; a qualifier was dropped | Stronger model, or a check that conditions are kept |
| 2 | Generation, **missed by every metric** | Omits that 80TTB is unavailable under the default new regime | The rule was retrieved but not used; the eval has no keyword for it | Add the regime condition to the expected answer |
| 4 | Generation | Correct on buying a house, omits the three-year construction rule | The question says "buy"; the keyword expects both | Arguable; kept as a failure |
| 9 | Generation | Gives the right Aadhaar fees, then contradicts itself ("all cases... Rs. 1,000") | Unneeded summary sentence | Stronger model |
| 10 | Latency | Hit the 7.5 s deadline, no answer | Slow rerank (2.4 s) left too little time for a long answer | Fixed afterwards: the answer is streamed and no longer cut off |
| 12 | Generation | Right conclusion, never says the spouse is a "relative", the reason the gift is exempt | The rule was retrieved but not stated | Stronger model |
| 13 | Eval label | Labelled unanswerable, but answered "5%" | The GST booklet added later mentions 5% restaurant services, so the label is out of date; the answer is also oversimplified | Relabel, and add a source on restaurant rates |

**Patterns**
- **Most failures are now in generation, not retrieval.** Hit@5 is 100%, and the errors come from the model
  dropping conditions that were in its sources.
- **Metrics hide problems.** Q2 passes every check. Before FAQ numbering was stripped, two GST answers
  cited [28] and [56] and showed no sources, while scoring perfectly. A citation check was added.
- **Near-duplicate guides crowd the results.** The four AY 2026-27 guides repeat the same deductions and
  can fill four of the five slots on 80C/80D questions.
- **Two of the 16 reworded questions still miss** the right chunk in all 10 candidates, which reranking can't fix.
- **Small sample.** These are single runs on 19 questions, so one answer moves a score by about 5 points.

## 6. Iterations

1. **Corpus collection:** scripted downloads from the cloud sandbox were blocked for .gov.in sites,
   so the FAQ accordions were expanded in a real browser and the text extracted per chapter.
2. **Scope cut:** GST dropped after the CBIC FAQ page turned out to be about Central Excise; kept the
   project to income tax to finish in the time box.
3. **Tokenizer:** the default BM25 tokenizer splits `10(13A)` into `10`, `13a`; a custom regex keeps
   section references whole (and also indexes the bare section).
4. **Chunk boundaries:** added `?\n` as a separator and a `[chapter title]` prefix so chunks start at
   a question and carry their topic.
5. **Offline mode:** added an LSA-embedding + extractive path so the full pipeline and eval run with
   no key; useful for CI and for showing the value the LLM adds.
6. **Model:** Llama-3.3-70B returned 403 for our API key, so generation moved to Qwen3-30B. Of three
   alternatives tried on the original pipeline, gpt-oss-120b wrote citations the app couldn't read, Nemotron
   returned blank answers, and Gemma-3-27B scored 100% on 12 answers but was slower and wasn't
   confirmed on held-out questions.
7. **Judge:** the model was grading itself and scored 100%. Independent judges gave the same pipeline
   90.7% and 94.4% and found real errors, so the judge is now a different model family.
8. **FAISS -> Pinecone:** the first index was created as a "document schema" index, which
   `langchain-pinecone` can't write to, so it was recreated as a standard 4096-dimension index.
9. **Corpus 17 -> 50 documents**, with GST added and outdated GST FAQs left out.
10. **Latency:** a first 2 s embedding deadline met the target only by dropping semantic search on 6 of 15
    questions. Sending up to three staggered requests cut that to 2 of 57.
11. **Timeouts:** the 7.5 s cutoff passed the eval, then failed on most questions in real use when the
    provider slowed down. Replaced with streaming, a backup model and a 25 s limit.
12. **Reranking:** added in the grading call; hit@5 11 -> 14 of 16 on reworded questions.

## 7. Learnings

- **Don't let a model grade itself.** Self-graded faithfulness was 100%; independent judges disagreed.
- **A latency fix can quietly lower quality.** Track fallbacks, and count timeouts as failures.
- **Faithful is not the same as complete or correct.** An answer can score 100% by leaving things out.
- **Exact identifiers matter** in legal and tax text; hybrid search with a domain tokenizer is cheap and effective.
- **Freshness is a first-class problem.** Many official GST FAQs still online give superseded rates.
- **Test when the provider is slow, too.** A latency result measured in a fast spell is not a guarantee.
- **Read the answers.** Reading them found problems that every metric passed.

## 8. How AI coding tools were used

Claude (Claude Code in a project thread) scoped the project against the handout framework, collected
and cleaned the corpus through the browser, wrote the LangChain/LangGraph code, eval harness and
Streamlit UI, migrated the store to Pinecone, added reranking and
the latency work, ran the evals, and drafted this document. [TODO: add your own steps/edits.]
