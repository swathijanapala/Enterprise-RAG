"""
Phase 2 — RAGAS metrics + Tool Correctness.

An LLM "judge" (settings.JUDGE_MODEL on Groq) scores each answer collected in Phase 1:
  1. Faithfulness        — is every claim in the answer supported by the retrieved chunks? (hallucination)
  2. Answer Relevancy    — does the answer address the question?
  3. Context Precision   — are the retrieved chunks relevant (and ranked well)?
  4. Context Recall      — do the retrieved chunks contain everything the reference answer needs?
  5. Answer Correctness  — how close is the answer to the reference (ground truth)?
  6. Tool Correctness    — did the planner pick the expected path? (no LLM; set overlap)

Rate limits: samples are scored one at a time, and the judge client automatically waits and
retries when Groq answers 429 (rate limited), instead of using long fixed sleeps.
"""
import asyncio
import math

import logfire
import pandas as pd
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from app.config import settings

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CONTEXT_LIMIT = 3          # retrieved chunks shown to the judge per sample
CONTEXT_TRUNCATE = 1000    # chars per chunk. Too small and the judge can't see the evidence,
                           # which makes Faithfulness look artificially low.
PAUSE_BETWEEN_SAMPLES = 3  # seconds; a small gap keeps bursts under Groq's tokens-per-minute limit

# Display order and titles, shared with the Streamlit app.
METRIC_TITLES = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "answer_correctness": "Answer Correctness",
    "tool_correctness": "Tool Correctness",
}


def _build_judge():
    # max_retries: the OpenAI SDK waits (honouring Groq's retry-after) and retries on 429/5xx.
    client = AsyncOpenAI(api_key=settings.JUDGE_API_KEY, base_url=GROQ_BASE_URL, max_retries=8)
    # gpt-oss "thinks" before answering; low reasoning effort + a high token cap stop the
    # judge's structured answer from being cut off (IncompleteOutputException).
    llm = llm_factory(
        settings.JUDGE_MODEL, provider="openai", client=client,
        max_tokens=4096, reasoning_effort="low",
    )
    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2", use_api=False)
    return llm, embeddings


def _prep_samples(golden_dataset: dict) -> list:
    """Keep samples that got an answer in Phase 1, with contexts trimmed for the judge."""
    valid = []
    for s in golden_dataset["rag_samples"]:
        if not s.get("actual_response", "").strip():
            continue
        contexts = s.get("actual_contexts") or []
        valid.append({**s, "judge_contexts": [c[:CONTEXT_TRUNCATE] for c in contexts[:CONTEXT_LIMIT]]})
    return valid


def _llm_metrics(llm, embeddings) -> dict:
    """metric key -> (RAGAS metric, function building its inputs from a sample)."""
    return {
        "faithfulness": (
            Faithfulness(llm=llm),
            lambda s: {"user_input": s["question"], "response": s["actual_response"],
                       "retrieved_contexts": s["judge_contexts"]},
        ),
        "answer_relevancy": (
            AnswerRelevancy(llm=llm, embeddings=embeddings),
            lambda s: {"user_input": s["question"], "response": s["actual_response"]},
        ),
        "context_precision": (
            ContextPrecision(llm=llm),
            lambda s: {"user_input": s["question"], "reference": s["reference"],
                       "retrieved_contexts": s["judge_contexts"]},
        ),
        "context_recall": (
            ContextRecall(llm=llm),
            lambda s: {"user_input": s["question"], "reference": s["reference"],
                       "retrieved_contexts": s["judge_contexts"]},
        ),
        "answer_correctness": (
            AnswerCorrectness(llm=llm, embeddings=embeddings),
            lambda s: {"user_input": s["question"], "response": s["actual_response"],
                       "reference": s["reference"]},
        ),
    }


class JudgeQuotaExceeded(RuntimeError):
    """The judge model's daily token quota is used up; retrying won't help until it resets."""


async def _score_sample(metric, inputs: dict) -> float:
    """
    Score one sample. A one-off failure becomes NaN (shown as 'no score') instead of crashing
    the run, but a used-up DAILY quota stops the run: every remaining sample would fail too.
    """
    try:
        result = (await metric.abatch_score([inputs]))[0]
        return round(float(result.value), 3)
    except Exception as e:
        if "tokens per day" in str(e).lower():
            raise JudgeQuotaExceeded(
                f"Groq's daily token limit for the judge model '{settings.JUDGE_MODEL}' is used up. "
                "Set JUDGE_GROQ (a key from another Groq account) or JUDGE_MODEL "
                "(e.g. openai/gpt-oss-120b) in .env, or try again later."
            ) from e
        logfire.warning(f"⚠️ Judge failed on one sample: {type(e).__name__}: {e}")
        return math.nan


def tool_correctness(sample: dict) -> float:
    """Jaccard overlap between the paths taken and the expected ones (1.0 = exact match)."""
    called = set(sample.get("actual_tools_called") or [])
    expected = set(sample.get("expected_tools") or [])
    union = called | expected
    return round(len(called & expected) / len(union), 3) if union else 0.0


async def run_all_metrics(golden_dataset: dict, status_cb=None) -> dict:
    """
    Runs all 6 metrics. Returns {metric key: DataFrame(question, score)}.
    status_cb(message) is called for live progress updates.
    """
    def status(msg: str):
        if status_cb:
            status_cb(msg)

    samples = _prep_samples(golden_dataset)
    if not samples:
        raise ValueError("No samples with an actual_response. Run Phase 1 (live pipeline) first.")

    llm, embeddings = _build_judge()
    questions = [s["question"][:65] for s in samples]
    results = {}

    with logfire.span("🧪 Eval Phase 2 — All Metrics", total_samples=len(samples)):
        llm_metrics = _llm_metrics(llm, embeddings)
        for m_idx, (key, (metric, build_inputs)) in enumerate(llm_metrics.items(), start=1):
            with logfire.span(f"🧪 {METRIC_TITLES[key]}"):
                scores = []
                for i, sample in enumerate(samples):
                    status(f"🧪 Metric {m_idx}/6 — {METRIC_TITLES[key]}: sample {i + 1}/{len(samples)}")
                    scores.append(await _score_sample(metric, build_inputs(sample)))
                    await asyncio.sleep(PAUSE_BETWEEN_SAMPLES)
                results[key] = pd.DataFrame({"question": questions, key: scores})
                logfire.info(f"🧪 {METRIC_TITLES[key]} done", avg=results[key][key].mean())

        status("⚡ Metric 6/6 — Tool Correctness (no LLM calls)")
        results["tool_correctness"] = pd.DataFrame(
            {"question": questions, "tool_correctness": [tool_correctness(s) for s in samples]}
        )

    status("✅ All 6 metrics complete!")
    return results
