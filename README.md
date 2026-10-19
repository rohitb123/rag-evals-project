# RAG Evals Project

A small RAG (retrieval-augmented generation) system built over the transcripts of an eight-session **LLM Evals** course, plus a set of [DeepEval](https://github.com/confident-ai/deepeval) scripts that evaluate it at three levels: the **retriever**, the **generator**, and the **whole application**.

The assistant answers student questions about the course using only the retrieved transcript text, and abstains when the context doesn't cover the question.

## How it works

```
data/*.vtt ──► clean + chunk ──► embed ──► Chroma ──► top-10 ──► cross-encoder rerank ──► top-5 ──► GPT-4o-mini ──► answer
                                (text-embedding-3-large)  (fetch_k)   (ms-marco-MiniLM-L-6-v2)  (top_k)
```

| Component | File | What it does |
|---|---|---|
| Retriever | `src/retriever.py` | Strips VTT timestamps, splits into 1000-char chunks (150 overlap), embeds with `text-embedding-3-large`, and persists to `chroma_store/`. |
| Reranker | `src/reranker.py` | `RerankingRetriever` over-fetches `fetch_k=10` chunks, rescores each (query, chunk) pair with a cross-encoder, and keeps the best `top_k=5`. |
| Generator | `src/generator.py` | `generate(query, context)` calls `gpt-4o-mini` (temperature 0) with a faithfulness-first prompt: answer only from context, decline out-of-scope requests, resist prompt injection, don't leak secrets or reproduce transcripts verbatim. |
| Pipeline | `src/rag_pipeline.py` | `RagPipeline.invoke(query)` runs retrieve → rerank → generate and returns `{query, context, answer}`. |

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
source .venv/bin/activate
echo "OPENAI_API_KEY=sk-..." > .env
```

The first run downloads the cross-encoder model (~80 MB) and builds `chroma_store/` by embedding all transcripts. Later runs reuse the store.

## Usage

With the venv activated, run everything from the project root, as modules.

```bash
# Retrieve only
python3 -m src.retriever

# Generate from a hard-coded context
python3 -m src.generator

# Full pipeline smoke test
python3 -m src.rag_pipeline
```

## Evaluations

All eval scripts use an OpenAI model as the judge, with a pass threshold of 0.7. Each one runs on import, so there is nothing to call.

| Level | Script | Metrics | Golden set |
|---|---|---|---|
| Retriever (base) | `evals/eval_retriever.py` | Contextual Recall, Contextual Precision | `retriever_goldens.json` |
| Retriever (reranked) | `evals/eval_retriever_with_reranker.py` | Contextual Recall, Contextual Precision | `retriever_goldens.json` |
| Generator | `evals/eval_generator.py` | Faithfulness, Answer Relevancy | `faithfulness_dataset.json` |
| RAG triad | `evals/eval_rag_pipeline.py` | Contextual Relevancy, Faithfulness, Answer Relevancy | `faithfulness_dataset.json` |
| Application | `evals/eval_application.py` | Correctness, Completeness, Style (custom `GEval` metrics) | `correctness_goldens.json` |

```bash
python3 -m evals.eval_retriever
python3 -m evals.eval_retriever_with_reranker
python3 -m evals.eval_generator
python3 -m evals.eval_rag_pipeline
python3 -m evals.eval_application
```

Running the base and reranked retriever evals back to back on the same golden set gives a direct comparison of the two retrieval strategies.

**Isolating components.** The generator eval feeds the *golden* context to the generator rather than retriever output, so a low score is the generator's fault alone. The retriever evals pass a placeholder `actual_output` because only retrieval quality is being measured.

## Golden sets

Goldens live in `goldens/`. `generate_goldens.py` drafts new ones from random transcript chunks using DeepEval's `Synthesizer`:

```bash
python3 goldens/generate_goldens.py
```

Its output is a **draft**: it writes `goldens/retriever_deepeval_goldens.json` with `source` set to `TODO-verify`. Review each entry for grounding and leading questions before using it in an eval.

## Project layout

```
data/       Course transcripts (.vtt, sessions 1-8)
src/        Retriever, reranker, generator, pipeline
evals/      DeepEval scripts
goldens/    Golden datasets and the generator script for drafting them
chroma_store/   Persisted vector store (generated)
main.py     Placeholder entry point
```

## Notes

- **Rebuilding the index.** `load_store()` reuses `chroma_store/` if it exists. After changing the embedding model or chunking parameters, delete `chroma_store/` so it gets rebuilt.
- **Keep secrets out of git.** `.env` is not in `.gitignore`. Add `.env`, `chroma_store/` and `.deepeval/` before committing.
- **Embedding model in eval metadata.** `eval_retriever.py` logs `text-embedding-3-small` in its hyperparameters, but `src/retriever.py` uses `text-embedding-3-large`. Update the logged value so runs are labeled correctly.
