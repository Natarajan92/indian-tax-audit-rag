# Indian Tax Assistant: Week 2 RAG Project

**Author:** [TODO: your name]
**Track:** Code-heavy, LangChain + LangGraph (own use case)
**Code:** https://github.com/Natarajan92/indian-tax-audit-rag
**Video demo:** [TODO: paste your video link]

## 1. Project overview

> My RAG app helps salaried individuals and small taxpayers in India answer income-tax and GST questions from 50 official Income Tax Department, e-filing portal and GST Council documents in a Streamlit chat app with at least 90% faithfulness, at least 90% retrieval hit@5 and under 8 seconds per answer, refusing when the answer is not in the documents.

**The problem.** Tax questions are frequent, high-stakes and full of exact references such as section 80TTB, 234C or ITR-1. A general chatbot can answer confidently from outdated or invented rules.

**What I built.** A chat assistant that answers only from official documents, cites its source for every answer, and says "I couldn't find this" when the documents don't cover the question.

**Results at a glance** (19-question evaluation, final version):

| Target | Goal | Result |
|---|---|---|
| Retrieval hit@5 | at least 90% | 100% (15 of 15) |
| Faithfulness, independent judge | at least 90% | 100% on the evaluation, 96.4% on held-out questions |
| Time per answer | under 8 s | median 4.0 s, slowest 8.9 s (18 of 19 under 8 s) |
| Answers with a valid citation | - | 100% |
| Correct refusals | - | 3 of 4 (the fourth is explained in section 6) |

![The app answering a question about section 80TTB](ui_screenshot.png)

## 2. The RAG framework

| Field | Decision |
|---|---|
| Use case | An individual taxpayer asks "Can I claim X?", "Is Y taxable?" or "What is the limit for Z?" in a web chat and gets a short cited answer, or an honest refusal. |
| Corpus | 50 official documents in English, about 980 KB. Owners of the source of truth: the Income Tax Department (CBDT) and the GST Council. |
| Ingestion and cleaning | Web pages and text PDFs stored as JSON. Removed: link boilerplate, "View More" buttons, portal menus, hidden characters and FAQ numbering. Scanned PDFs skipped. |
| Ingestion and freshness | Manual refresh after each Finance Act, GST Council meeting and major circular. Proposed SLA: within 30 days of a change. Every chunk carries a date and the governing law. |
| Chunking and embedding | Recursive splitting, 2,400 characters (about 600 tokens) with 300 overlap, preferring question boundaries, with the document title added to each chunk. 506 chunks. Nebius Qwen3-Embedding-8B, 4096 dimensions. |
| Retrieve | Hybrid: Pinecone (dense) and BM25 (exact terms), fused with reciprocal rank fusion, then 10 candidates reranked by an LLM to the best 5. Every answer uses both searches. |

## 3. Datasets used

| Source | Documents | Content |
|---|---|---|
| Income Tax Department (CBDT) FAQs | 32 | Salary, house property, capital gains, TDS, interest under 234A-D, returns, PAN and TAN, gifts, clubbing, losses, advance tax, penalties, presumptive tax and others |
| Income Tax e-filing portal | 14 | AY 2026-27 guides by taxpayer type (80C, 80D and 80G limits), ITR-1, 2 and 4 FAQs and manuals, e-verification, Form 10E, refunds, rectification |
| GST Council | 4 | FAQs on GST Law and Procedures (October 2026), 56th Council decisions (September 2025), real estate I and II (2019) |

Each chunk stores its title, source URL, document type (income-tax or gst), date, governing law and a stable ID.

**Left out on purpose.** Seven older GST FAQs (2017 to 2022), the 1,000-question 2018 GST FAQ and old-year ITR instructions. Many official FAQs still online give superseded rates, and wrong-year tax data is worse than none.

**Known gaps.** There is no dedicated HRA page and no current ITR-3 manual, and the two real-estate GST FAQs date from 2019. 80C, 80D and 80G come from the AY 2026-27 guides rather than dedicated pages.

## 4. How it works

```
question
   |
retrieve    BM25 + Pinecone, rank fusion, top 10
   |
   +-- either search fails --> stop    "please try again"
   |
rerank      LLM scores each chunk 0-10, keeps the best 5 that are relevant
   |
   +-- nothing relevant --> refuse    "I couldn't find this in the tax docs"
   |
generate    cited answer, streamed (or NOT_FOUND --> refuse)
```

| Layer | Choice | Why |
|---|---|---|
| Orchestration | LangGraph state machine with 4 nodes and 2 conditional edges | "I don't know" is an explicit path, not something the prompt hopes for |
| Components | LangChain splitter, embeddings, Pinecone store, BM25 and ensemble retriever | Standard parts that can be swapped |
| Dense store | Pinecone serverless, cosine (replaced FAISS) | Managed and persistent; stable IDs make re-ingesting safe to repeat |
| Sparse search | BM25 that keeps 80TTB, 234C and 10(13A) as whole terms | Section numbers are the strongest exact-match signal in tax questions |
| Reranking | One LLM call that also filters irrelevant chunks | Adds ranking without adding a step |
| Answer model | DeepSeek-V4.1-Flash-fast, reasoning off, temperature 0 | More faithful and faster than the alternatives tested (section 6) |
| Backup model | Qwen3-30B-A3B | Takes over if the main model stalls, fails or returns nothing |
| Speed | Streaming, reused connections, cached query embeddings, staggered backup requests, warm start | Provider speed varies a lot during the day |
| Interface | Streamlit chat with sources, rerank scores and a notice when quality is reduced | The user can check every answer |

## 5. Prompts

**Answer prompt (system):**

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

**Reranking prompt:**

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

**Faithfulness judge prompt:**

```
You are checking whether an answer is fully supported by its sources.

Sources:
{context}

Answer:
{answer}

Count the factual claims in the answer, and how many are directly supported by the sources.
Reply with ONLY JSON: {"claims": <int>, "supported": <int>, "unsupported": ["<claim>", ...]}
```

**Refusal text:** "I couldn't find this in the tax docs I have (official Income Tax Department and GST Council FAQs). Please check incometaxindia.gov.in or gst.gov.in, or consult a tax professional."

## 6. Evaluation

**Test set:** 19 questions: 9 direct, 2 ambiguous, 1 spanning two documents, 3 on GST and 4 that the documents were not expected to answer. A separate held-out set of 16 reworded FAQ questions, plus 1 unanswerable, was not used for tuning prompts.

**Independent judge.** Faithfulness is the share of an answer's claims supported by its sources. It is scored by GLM-5.3, a different model family from the answer model, because a model grading itself was far too generous.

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

### Failure analysis

| Case | Stage | What went wrong | Why and next step |
|---|---|---|---|
| Q12, gift to spouse | Generation | Correctly says the interest is clubbed with the giver, but wrongly says the sources don't cover whether the gift is taxable | Both documents were retrieved, but the answer used only one. Next: check that every part of a question is answered |
| Q13, restaurant GST | Test label | Labelled unanswerable, but the GST booklet added later mentions restaurant services. The answer explains the booklet and says the rate isn't stated | Update the label and add a source on restaurant rates |
| Q11, holding period for shares | Latency | Passed the quality checks, but took 8.9 s, over the 8 s target | The embedding call was slow (retrieval took 7.0 s) and the app waits for it. Next: a faster query embedder, which means re-ingesting |
| Held-out, "My father is 70, must he file?" | Retrieval | The right chunk wasn't among the 10 candidates, and the answer leaves out the basic income limit | Reranking can't fix what wasn't retrieved. Next: query rewriting |
| Held-out, agricultural income | Generation | Added a condition the source does not state that way | Flagged by the judge |
| Held-out, savings interest in new regime | Generation | Calls 80TTA a "Chapter VI-A" deduction, which the retrieved sources don't say | The conclusion is supported; the detail came from outside the sources |

**Patterns**

- **Faithful does not mean complete.** Q12 scored 100% because it made no false claim that the judge recognised, yet it missed half the question.
- **Near-duplicate guides crowd the results.** The four AY 2026-27 guides repeat the same deductions and can fill most of the five slots.
- **Small sample.** These are single runs on 19 and 17 questions, so one answer moves a score by about 5 points. Speed also depends on the provider at that moment: two runs of the same code had medians of 4.0 s and 5.2 s.

## 7. Iterations

1. **Offline baseline.** A local pipeline with extractive answers proved retrieval worked (100% hit@5) but reached only 50% on keywords.
2. **Nebius models.** The planned Llama-3.3-70B was not available to my API key, so I moved to Qwen3-30B.
3. **Independent judge.** Qwen grading itself scored 100%. Judges from other model families scored it 90.7% and 94.4% and found real tax errors.
4. **Other models tried.** gpt-oss-120b wrote citations the app couldn't read, Nemotron returned blank answers, and Gemma-3-27B was accurate but slow.
5. **FAISS to Pinecone.** The first index was created with a document schema that langchain-pinecone can't write to, so it was recreated as a standard 4096-dimension index.
6. **Corpus from 17 to 50 documents,** adding GST and leaving out outdated FAQs.
7. **Broken citations.** Two GST answers cited [28] and [56], the FAQ's own question numbers, and showed no sources while passing every metric. Numbering is now stripped, and the evaluation checks citations.
8. **Reranking,** built into the relevance-grading call so it adds no step.
9. **Latency, first attempt.** A 2 s embedding limit met the target only by dropping semantic search on 6 of 15 questions. Staggered backup requests cut that to 2 of 57.
10. **Latency, second attempt.** A 7.5 s cutoff passed the evaluation, then failed on most questions in real use when the provider slowed down, because it threw away answers still being written. Replaced by streaming and a backup model.
11. **Final model.** DeepSeek-V4.1-Flash-fast with reasoning off, chosen on held-out questions for both quality and speed.
12. **Hybrid search on every answer.** When embedding calls took over 3 s, the app fell back to keyword search only. Timing each step showed that the calls were slow rather than failing, so the limits were raised (embedding 3 s to 12 s, retrieval 3.8 s to 14 s) and the fallback was removed. Quality scores did not change; the median rose from 3.3 s to 4.0 s and the slowest answer from 5.5 s to 8.9 s.

## 8. Learnings

- **Don't let a model grade itself.** It gave itself 100% while independent judges found errors.
- **Read the answers.** Several problems passed every metric and were found only by reading.
- **A speed fix can quietly lower quality.** Track degraded answers and count timeouts as failures. The final version accepts slower answers rather than dropping semantic search.
- **Test when the provider is slow, too.** A result from a fast spell is not a guarantee.
- **Most late failures were in generation, not retrieval.** Hit@5 was already 100% in the first version.
- **Exact identifiers matter.** Hybrid search with a tokenizer that understands section numbers is cheap and effective.
- **Freshness is a first-class problem.** Official FAQs with superseded rates are still online.
- **Design the refusal first.** In tax, a wrong answer costs more than no answer.

## 9. How AI coding tools were used

Claude Code wrote most of the code: the LangChain and LangGraph pipeline, the Pinecone migration, reranking, the latency work, the evaluation and the Streamlit interface. It also ran the evaluations and drafted this document.

[TODO: why you chose Indian tax, and who you built it for]

[TODO: your key decisions, for example moving to Pinecone, adding GST, adding reranking, the 8-second target]

[TODO: what you tested yourself, for example finding the "too slow to answer" failures that the evaluation missed]

[TODO: work you did outside Claude Code, and your main takeaway about working with AI tools]

## 10. Run it

```
python -m venv .venv            (Python 3.12)
.venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          (then add the Nebius and Pinecone keys)
python -m src.ingest
python -m eval.run_eval
streamlit run app.py
```

General information from public CBDT and GST Council documents. Not tax advice.
