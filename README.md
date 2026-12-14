# RAG Evaluation: Dense vs. Hybrid vs. Reranked Retrieval

A LangChain RAG system over a 717-page computer networking textbook, plus an evaluation pipeline that
measures **which retrieval design works best** and **why**. Three architectures answer the same
120-question benchmark and are scored with 4 LLM-as-judge metrics and 1 label-based retrieval metric.
Everything can run for free on a laptop with local models (Ollama), and every run is tracked in LangSmith.

## Results

Full benchmark (120 questions per architecture), local models (`gpt-oss:20b` answers, `qwen3:8b` judges),
0 crashed runs and 0 judge failures. Scores are means from 0 to 1. Source: the run of 2026-12-07,
[comparison tables](results/2026-12-07_193125_comparison.md) and
[every question with its answer, pages, scores and judge comments](results/2026-12-07_193125.json).

### Overall

| architecture                      | correctness | evidence recall | groundedness | relevance | retrieval relevance |
| --------------------------------- | ----------- | --------------- | ------------ | --------- | ------------------- |
| baseline (dense)                  | 0.842       | 0.755           | 0.844        | 0.837     | 0.941               |
| hybrid (dense + BM25)             | 0.911       | 0.833           | **0.927**    | 0.920     | 0.948               |
| reranked (hybrid + cross-encoder) | **0.922**   | **0.844**       | 0.920        | **0.931** | **0.986**           |

### By question type

Each type has 24 questions. The best value in each column is **bold**.

**Correctness**

| architecture | factual | keyword | paraphrase | multi_chunk | unanswerable |
|---|---|---|---|---|---|
| baseline | 0.778 | 0.833 | 0.708 | 0.889 | **1.000** |
| hybrid | **0.944** | 0.944 | 0.722 | **0.944** | **1.000** |
| reranked | 0.917 | **1.000** | **0.819** | 0.875 | **1.000** |

**Evidence recall** (unanswerable questions have no evidence page)

| architecture | factual | keyword | paraphrase | multi_chunk |
|---|---|---|---|---|
| baseline | 0.708 | 0.917 | 0.667 | 0.729 |
| hybrid | **0.958** | 0.958 | **0.708** | 0.708 |
| reranked | **0.958** | **1.000** | 0.667 | **0.750** |

### What the numbers show

- **Adding BM25 gives the biggest gain.** Overall evidence recall goes from 0.755 to 0.833, and correctness
  from 0.842 to 0.911. Most of it comes from factual questions: evidence recall 0.708 → 0.958 and
  correctness 0.778 → 0.944.
- **The reranker adds a smaller gain on top.** It is best on 4 of 5 overall metrics. It is strongest on
  keyword questions (evidence recall and correctness both 1.000) and on paraphrased questions
  (correctness 0.819 vs. 0.722 for hybrid). Hybrid is slightly better on groundedness (0.927 vs. 0.920).
- **Paraphrased questions stay the hardest.** Evidence recall is only 0.667–0.708 for all three: when a
  question avoids the textbook's own words, the retrievers miss the right page more often.
- **Unanswerable questions: correctness 1.000 for all three.** The prompt makes the model answer only from
  the retrieved context, so it says "I don't know" instead of answering from its own knowledge.

The other per-type tables (groundedness, relevance, retrieval relevance) are in the
[comparison file](results/2026-12-07_193125_comparison.md), and in the Results tab of the
[web demo](#web-demo). With 24 questions per type and a small
local judge, differences of a few points are noise.

## How it works

```
question ─► retrieval (4 chunks) ─► prompt + chunks ─► LLM ─► answer
                                                                  │
            benchmark.json ─► LangSmith dataset ─► evaluate ──────┴─► 5 metrics ─► results/*.json + *_comparison.md
```

**Preparation** (`rag/preparation.py`): the PDF is loaded with PyMuPDF, split into 2,358 chunks
(1,024 characters, 100 overlap), embedded with `all-MiniLM-L6-v2`, and stored in FAISS.

**Three architectures** (`rag/architectures.py`), all giving the LLM the top 4 chunks:

| architecture | retrieval |
|---|---|
| `baseline` | dense search in FAISS |
| `hybrid` | dense (top 4) + BM25 (top 4), fused with Reciprocal Rank Fusion (k = 60, equal weights) |
| `reranked` | hybrid with 20 chunks from each side, fused to 20 candidates; the cross-encoder `ms-marco-MiniLM-L6-v2` picks the best 4 |

**Generation** (`rag/generation.py`): `gpt-oss-20b`, temperature 0, low reasoning effort, with a strict
prompt: answer only from the context, otherwise reply *"I don't know. The document does not cover this."*

## Benchmark

`evaluation/benchmark.json` holds 120 questions, 24 of each type:

| type | what it tests |
|---|---|
| factual | one clear fact stated in one place |
| keyword | an exact number or name; BM25 should do well |
| paraphrase | the question avoids the textbook's words; dense search should do well |
| multi_chunk | the answer needs two different places in the book |
| unanswerable | the topic is not in the book; the right answer is "I don't know" |

Every answerable question has **labeled evidence**: the page that holds the answer and a short phrase
from that page. A validator checks the whole benchmark against the real PDF: every phrase must appear on
its page, and no term of an unanswerable question may appear anywhere in the book.

```bash
venv/bin/python -m evaluation.examples
```

## Metrics

| metric              | question it answers                               | how                 |
| ------------------- | ------------------------------------------------- | ------------------- |
| correctness         | Does the answer match the reference?              | LLM judge, 0–3      |
| relevance           | Does the answer address the question?             | LLM judge, 0–3      |
| groundedness        | Is every claim supported by the retrieved chunks? | LLM judge, 0–3      |
| retrieval relevance | Are the retrieved chunks on topic?                | LLM judge, 0–3      |
| evidence recall     | Did retrieval find the labeled evidence page?     | page labels, no LLM |

Judge scores are divided by 3 to get 0–1. On unanswerable questions, only correctness is scored: the other
metrics have nothing to measure when the right answer is "I don't know".

## Design choices

- **A failure is never a zero.** If the RAG chain crashes or the judge's reply can't be parsed, the score
  is `None` (left out of the average), not 0. After each run the script counts crashes and judge failures
  and prints `INCOMPLETE` when the averages should not be compared.
- **The dataset is versioned by content.** The LangSmith dataset name ends with a hash of the questions,
  so editing the benchmark creates a new dataset, and old experiments stay attached to the old one.
- **All architectures use the same dataset snapshot**, and each run records its settings (models,
  k values, chunk size, prompt hash) in LangSmith and in the results file.
- **Runs locally for free.** With `LLM_PROVIDER=ollama` both the generator and the judge run on the laptop,
  with no API limits. The Groq API is still supported.
- **Answer first, judge later.** The two local models don't fit in memory together, so the eval first answers
  every question with every architecture, then judges everything. Ollama loads each model once instead of
  switching for every question. The full run above took 85 minutes on a MacBook Pro (M4 Pro, 24 GB),
  against an estimated 2.5 hours with switching.
- **`--limit N`** runs the first N questions of each type, for quick checks during development.

## Setup

Requires Python 3.11.

```bash
python3.11 -m venv venv
venv/bin/pip install -r requirements.txt
```

Copy the example settings and fill in your keys:

```bash
cp .env.example .env
```

[`.env.example`](.env.example) explains every setting. The important ones:

| variable | needed | what it does |
|---|---|---|
| `LANGSMITH_API_KEY` | always | key from a free account at smith.langchain.com |
| `LLM_PROVIDER` | always | `ollama` (local, free) or `groq` (API) |
| `GROQ_API_KEY` | only with `groq` | key from console.groq.com |

For local models, install [Ollama](https://ollama.com) and download the two models (about 18 GB):

```bash
brew install ollama
brew services start ollama
ollama pull gpt-oss:20b
ollama pull qwen3:8b
```

Optional settings in `.env`: `OLLAMA_GEN_MODEL`, `OLLAMA_JUDGE_MODEL` and `JUDGE_MODEL` (Groq) change the
models; `OLLAMA_HOST` points to another Ollama server.

## Usage

```bash
# Full comparison (about 85 minutes locally)
venv/bin/python eval_rag.py --architectures baseline hybrid reranked

# Quick check: 5 questions of each type per architecture)
venv/bin/python eval_rag.py --architectures baseline hybrid reranked --limit 5
```

Each run prints the LangSmith links and a failure report, and saves (git ignores new runs; only the 2026-12-07 run above is committed):
- `results/<date>_<time>.json`: every question with its answer, retrieved pages, scores and judge comments
- `results/<date>_<time>_comparison.md`: the comparison tables only

## Web demo

A small FastAPI server with a plain HTML/JS page (no build step):

```bash
venv/bin/uvicorn api.app:app --port 8000
```

Then open http://localhost:8000. Start-up takes a moment because it loads the PDF and builds the index.

- **Ask**: one question, one architecture. Shows the answer and the 4 retrieved chunks with their page numbers.
- **Compare**: one question, all 3 architectures side by side.
- **Results**: the saved runs from `results/` as tables, starting with the 2026-12-07 run; each new
  `eval_rag.py` run is added to the list.

The API docs are at http://localhost:8000/docs. Questions asked in the demo are traced in the
LangSmith project `RAG_langchain-demo`, apart from the evaluation runs.

Offline tests for the API (no PDF, LLM or network needed):

```bash
venv/bin/python -m pytest tests/test_api.py
```

## Project structure

```
rag/
  preparation.py      load PDF, split, embed, build FAISS
  retrieval.py        dense, BM25, hybrid (RRF) and cross-encoder reranking retrievers
  generation.py       prompt and LLM (Groq or Ollama)
  architectures.py    the 3 architectures and their settings
evaluation/
  benchmark.json      120 questions with labeled evidence
  examples.py         loads and validates the benchmark against the PDF
  dataset.py          creates the versioned LangSmith dataset
  evaluators.py       the 5 metrics
  runner.py           LangSmith evaluate() wrapper with retries for temporary errors
  comparison.py       answer phase, then judge phase, for all architectures
eval_rag.py           command line: run, report failures, save results
api/
  service.py          builds the chains once; ask, compare, saved runs
  app.py              FastAPI routes, serves the frontend
frontend/             index.html, style.css, app.js (the web demo)
tests/
  test_api.py           offline tests for the API
  check_temperature.py  live check: are answers repeatable at temperature 0? (calls the LLM)
src/                  the source PDF
results/              saved runs (only the 2026-12-07 run is committed)
```

## Limitations

- One document only. The results may not hold for other domains or for many documents.
- The judge is an 8B local model, not a human grader. Its scores were not checked against human
  grades, so small score differences are noise.
- Every architecture passes exactly 4 chunks to the LLM. Multi-chunk questions (evidence recall 0.708–0.750)
  would likely gain from more chunks; this is not tested here.
- Retrieval settings (chunk size, k, fusion weights) were chosen once and not tuned.
