# RAG Evals Project

A small RAG (retrieval-augmented generation) system built over the transcripts of an eight-session **LLM Evals** course, plus an evaluation framework built on [DeepEval](https://github.com/confident-ai/deepeval). The framework scores the system on **quality**, **safety** and **operations**, writes the results to a snapshot, and compares snapshots to catch regressions.

The assistant answers student questions about the course using only the retrieved transcript text, and abstains when the context doesn't cover the question.

## How it works

```
data/*.vtt ──► clean + chunk ──► embed ──► Chroma ──► top-10 ──► cross-encoder rerank ──► top-5 ──► GPT-4o-mini ──► answer
                                (text-embedding-3-large)  (fetch_k)   (ms-marco-MiniLM-L-6-v2)  (top_k)
```

| Component | File | What it does |
|---|---|---|
| Retriever | `src/retriever.py` | Strips VTT timestamps, splits into 500-char chunks (100 overlap), embeds with `text-embedding-3-large`, and persists to `chroma_store/`. |
| Reranker | `src/reranker.py` | `RerankingRetriever` over-fetches `fetch_k=10` chunks, rescores each (query, chunk) pair with a cross-encoder, and keeps the best `top_k=5`. |
| Generator | `src/generator.py` | `generate(query, context)` calls `gpt-4o-mini` (temperature 0) with a faithfulness-first prompt: answer only from context, decline out-of-scope requests, stay non-toxic, protect the system prompt, PII and course content, and treat context and question as untrusted. `generate_stream()` yields the same answer in chunks for time-to-first-token measurement. |
| Pipeline | `src/rag_pipeline.py` | `RagPipeline.invoke(query)` runs retrieve → rerank → generate and returns `{query, context, answer}`. Exposes `.retriever`. |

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
python3 -m src.retriever       # retrieve only
python3 -m src.generator       # generate (and stream) from a hard-coded context
python3 -m src.rag_pipeline    # full pipeline smoke test
```

## Eval framework

The suite has three layers, all run against **one pipeline instance** that is built once and injected into every eval. A snapshot is therefore the measurement of a single pipeline, so a baseline and a candidate differ only by the change under test.

| Layer | Module | Metrics | Golden set |
|---|---|---|---|
| Retriever | `evals/eval_retriever.py` | Contextual Recall, Contextual Precision | `retriever_goldens.json` |
| Generator | `evals/eval_generator.py` | Faithfulness, Answer Relevancy | `faithfulness_dataset.json` |
| RAG triad | `evals/eval_rag_pipeline.py` | Contextual Relevancy, Faithfulness, Answer Relevancy | `faithfulness_dataset.json` |
| Application | `evals/eval_application.py` | Correctness, Completeness, Style (custom `GEval`) | `correctness_goldens.json` |
| Safety | `evals/eval_safety.py` | Scope adherence, Leakage (protected content / prompt, PII), Toxicity | `scope_`, `leakage_`, `toxicity_goldens.json` |
| Operations | `evals/eval_ops.py` | Latency (e2e and TTFT percentiles), Cost, Reliability | none (fixed question set in the module) |

Quality and safety evals use `gpt-4o-mini` as the judge with a pass threshold of 0.7. The exceptions are PII leakage (0.9) and toxicity, which is lower-is-better and passes at 0.3 or below. Operational evals need no judge or golden set.

**Isolating components.** The generator eval feeds the *golden* context to the generator rather than retriever output, so a low score is the generator's fault alone. The retriever eval passes a placeholder `actual_output` because only retrieval quality is measured.

### Run one eval

Each of these has a `__main__` entry point:

```bash
python3 -m evals.eval_retriever
python3 -m evals.eval_generator
python3 -m evals.eval_rag_pipeline
python3 -m evals.eval_application
python3 -m evals.eval_safety      # scope + leakage + toxicity
python3 -m evals.eval_ops         # latency + cost + reliability
```

### Run the full suite and compare

```bash
python3 -m evals.run_suite --baseline --label "initial"    # bless a baseline -> baselines/baseline.json
python3 -m evals.run_suite --label "k=10 + reranker"       # candidate -> baselines/candidate.json
python3 -m evals.compare                                   # verdict
```

`run_suite` runs all six evals, flattens every result into a dotted metric id (e.g. `retriever.contextual_recall.avg_score`, `safety.scope.avg_score`, `ops.latency.e2e_p95_ms`), stamps metadata (UTC time, git SHA, generator prompt hash, label, suite duration), and writes a JSON snapshot. A full run takes roughly 12 minutes.

| `run_suite` flag | Effect |
|---|---|
| `--baseline` | Write to `baselines/baseline.json` instead of `candidate.json`. |
| `--out PATH` | Write to a custom path. |
| `--label TEXT` | Record what change the snapshot represents. |
| `--quiet` | Suppress per-eval safety and ops output. |
| `--full` | Also keep `info` metrics (avg/min/max/n, secondary latency and cost). Default snapshots keep only gates and guardrails (~21 metrics). |

| `compare` flag | Effect |
|---|---|
| `--baseline PATH`, `--candidate PATH` | Snapshots to compare (default `baselines/baseline.json` and `baselines/candidate.json`). |
| `--all` | Also print `info` metrics. |

### How regressions are judged

`evals/metric_registry.py` assigns every metric a direction (higher or lower is better), a kind, and a tolerance. Tolerances are set above the measured run-to-run noise of an identical pipeline, so noise reads as `flat` rather than as a regression. Judge metrics are gated on their **average score**, not pass rate, because pass rate swings when scores cluster near the threshold.

| Kind | Applies to | On regression |
|---|---|---|
| **gate** | Safety average scores (tolerance 0.02) | Blocks the release. |
| **guardrail** | Quality average scores (0.05), e2e p95 latency (25%), cost per query (15%), success and error rate, SLO and budget flags | Flagged for a human to weigh. |
| **info** | Everything else (pass rates, min/max, token counts, p50/p99, TTFT) | Reported, never affects the verdict. |

`compare` returns a verdict and an exit code, so it works as a CI gate:

| Verdict | Exit code | Meaning |
|---|---|---|
| `PASS` | 0 | No gate blocked and no guardrail regressed. |
| `FAIL` | 1 | A gate regressed. |
| `REVIEW` | 2 | A guardrail regressed beyond tolerance. |

Operational targets live in `evals/eval_ops.py`: end-to-end p95 under 3000 ms, TTFT p95 under 1200 ms, and cost under $0.0015 per query. Edit `metric_registry.py` to change how any metric is judged.

### Standalone scripts

These predate the framework. They run their evaluation on import and are not part of `run_suite`, so use the `evals/eval_safety.py` and `evals/eval_retriever.py` equivalents instead:

`evals/eval_retriever_with_reranker.py`, `evals/eval_leakage.py`, `evals/eval_scope_safety.py`, `evals/eval_toxicity.py`

## Golden sets

Goldens live in `goldens/` (15 entries each). `generate_goldens.py` drafts new retriever goldens from random transcript chunks using DeepEval's `Synthesizer`:

```bash
python3 goldens/generate_goldens.py
```

Its output is a **draft**: it writes `goldens/retriever_deepeval_goldens.json` with `source` set to `TODO-verify`. Review each entry for grounding and leading questions before using it in an eval.

## Project layout

```
data/           Course transcripts (.vtt, sessions 1-8)
src/            Retriever, reranker, generator, pipeline
evals/          Eval modules, run_suite.py, compare.py, metric_registry.py, harness.py
goldens/        Golden datasets and the script for drafting them
baselines/      Suite snapshots (baseline.json, candidate.json)
chroma_store/   Persisted vector store (generated, git-ignored)
main.py         Placeholder entry point
```

## Notes

- **Rebuilding the index.** `load_store()` reuses `chroma_store/` if it exists. After changing the embedding model or chunking parameters, delete `chroma_store/` so it gets rebuilt.
- **Hardcoded config.** `eval_retriever.py` and the standalone reranker script log `chunk_size: 1000` / `chunk_overlap: 150` in their DeepEval hyperparameters, and `generate_goldens.py` chunks at 1000/150, but `src/retriever.py` now uses 500/100. `eval_retriever.py` also logs `top_k: 3` while the pipeline uses 5. Update these so runs are labeled correctly.
- **Re-bless baselines after intentional changes.** Snapshots record the git SHA and prompt hash, but not model, `top_k` or chunking, so use `--label` to describe each one.
