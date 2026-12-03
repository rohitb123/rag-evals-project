# online/triad_worker.py
import os
import time
from dotenv import load_dotenv
from langsmith import Client, agent_address

from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

load_dotenv()

JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7
SAMPLE_RATE = 1          # ~30% of traffic — 3 metrics × several calls each = expensive
POLL_SECONDS = 60

client = Client()

# traces are sent to an agent address (LANGSMITH_AGENT_*), not a named project,
# so resolve it to the project that holds the agent environment's runs
PROJECT_ID = client._resolve_address(
    agent_address(os.environ["LANGSMITH_AGENT_ID"], os.environ["LANGSMITH_AGENT_ENVIRONMENT"])
)


def _sampled(run):
    """Deterministic per-run sampling: same run always decided the same way."""
    return hash(str(run.id)) % 100 < SAMPLE_RATE * 100


def _existing_keys(run):
    """Which feedback keys this run already has — so we never re-judge a key."""
    fb = client.list_feedback(run_ids=[run.id])
    return {f.key for f in fb}


def score_recent_traces():
    """One pass: read recent RagPipeline traces, score any missing triad metric, push feedback."""
    runs = client.list_runs(
        project_id=PROJECT_ID,
        is_root=True,             # RagPipeline root only, not child spans
        run_type="chain",
    )

    for run in runs:
        if not _sampled(run):
            continue

        outputs = run.outputs or {}
        answer = outputs.get("answer")
        context = outputs.get("context")     # post-rerank chunks — same field offline uses
        query = (run.inputs or {}).get("query", "")

        if not answer or not context:
            continue                          # nothing to judge

        already = _existing_keys(run)

        # each metric: (feedback key, metric object, which inputs it needs)
        # built fresh per run so scores/reasons don't leak between traces
        jobs = [
            ("faithfulness",
             FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
             dict(input=query, actual_output=answer, retrieval_context=context)),

            ("answer_relevancy",
             AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
             dict(input=query, actual_output=answer)),

            ("contextual_relevancy",
             ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
             dict(input=query, actual_output=answer, retrieval_context=context)),
        ]

        for key, metric, tc_kwargs in jobs:
            if key in already:
                continue                      # per-key dedup: skip only what's already scored

            try:
                metric.measure(LLMTestCase(**tc_kwargs))
                client.create_feedback(
                    run_id=run.id,
                    key=key,
                    score=metric.score,
                    comment=metric.reason,
                )
            except Exception as e:
                # one metric failing shouldn't sink the other two for this trace
                print(f"[{key}] failed on run {run.id}: {e}")


if __name__ == "__main__":
    # live-in-a-terminal version. For production, delete the loop and let cron
    # call score_recent_traces() on a schedule instead.
    while True:
        score_recent_traces()
        time.sleep(POLL_SECONDS)