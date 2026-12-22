"""
Phase 1 — Live Pipeline.
Sends each golden question to the running FastAPI /query endpoint and records what the
system actually did: the answer, the retrieved chunks, and which path the agent took.
"""
import copy
import json
import os
import time
import uuid

import logfire
import requests

from app.config import settings

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "golden_dataset.json")

RESPONSE_TRUNCATE = 1000   # chars of each answer kept for judging (keeps judge prompts small)
DELAY_BETWEEN_CALLS = 10   # seconds between questions, so the live app stays under Groq's rate limit
REQUEST_TIMEOUT = 180      # seconds; the first request after server start loads models and is slow


def load_golden_dataset() -> dict:
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        return json.load(f)


def new_run_id() -> str:
    """
    Unique prefix for thread_ids. The server remembers conversations per thread_id
    (MemorySaver), so reusing ids across runs would mix old conversations into new answers.
    """
    return uuid.uuid4().hex[:8]


MAX_ATTEMPTS = 3          # tries per question when the app answers "busy" or "error"
RETRY_WAIT = 60           # seconds; the free-tier rate limits reset every minute


def query_api(question: str, thread_id: str) -> dict:
    """
    POST one question to the live app and return its JSON response.
    main.py answers HTTP 200 with status "busy" when every model hit its rate limit
    (Groq 8,000 tokens/minute, OpenRouter 20 requests/minute) and "error" when the pipeline
    failed. Both are usually gone a minute later, so wait and retry instead of scoring them.
    """
    for attempt in range(1, MAX_ATTEMPTS + 1):
        resp = requests.post(
            settings.EVAL_API_URL,
            json={"q": question, "thread_id": thread_id},
            headers={"Authorization": f"Bearer {settings.RAG_API_KEY}"},   # the API requires the key
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") not in ("busy", "error") or attempt == MAX_ATTEMPTS:
            return data
        logfire.warning(f"⚠️ Status '{data.get('status')}' (attempt {attempt}) — retrying in {RETRY_WAIT}s")
        time.sleep(RETRY_WAIT)
    return data


def detect_tool(thought_process: list) -> str:
    """
    Map the /query thought_process to the path the system took:
      'Intent: Guardrails Fired'        (main.py)    -> guardrails
      'Intent: Off-topic'               (planner)    -> off_topic
      'Intent: Technical'               (planner)    -> retrieve_documents
      'Intent: Conversational/Memory'   (planner)    -> direct_answer
    """
    joined = " ".join(thought_process).lower()
    if "guardrails fired" in joined:
        return "guardrails"
    if "intent: off-topic" in joined:
        return "off_topic"
    if "intent: technical" in joined:
        return "retrieve_documents"
    if "intent: conversational" in joined:
        return "direct_answer"
    return "unknown"


def run_pipeline(golden_dataset: dict, progress_callback=None) -> dict:
    """
    Returns a deep copy of the dataset where each rag_sample also has
    actual_response, actual_contexts and actual_tools_called.
    progress_callback(i, total, question, stage, response="") is called per step.
    """
    dataset = copy.deepcopy(golden_dataset)
    samples = dataset["rag_samples"]
    n = len(samples)
    run_id = new_run_id()

    with logfire.span("🚀 Eval Phase 1 — Live Pipeline", total_samples=n):
        for i, sample in enumerate(samples):
            question = sample["question"]
            if progress_callback:
                progress_callback(i, n, question, "calling")

            with logfire.span(f"📤 Live Query {i + 1}/{n}", question=question[:80]):
                try:
                    data = query_api(question, f"eval_{run_id}_{i}")
                    answer = data.get("answer") or ""
                    sample["actual_response"] = answer[:RESPONSE_TRUNCATE]
                    sample["actual_contexts"] = data.get("sources") or []
                    sample["actual_tools_called"] = [detect_tool(data.get("thought_process") or [])]
                    logfire.info(
                        "✅ Response captured",
                        tool=sample["actual_tools_called"][0],
                        context_chunks=len(sample["actual_contexts"]),
                    )
                except Exception as e:
                    logfire.error(f"❌ Query failed (is the app running on {settings.EVAL_API_URL}?): {e}")
                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]

            if progress_callback:
                progress_callback(i, n, question, "done", sample["actual_response"])
            if i < n - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

    return dataset
