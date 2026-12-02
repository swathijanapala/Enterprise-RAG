"""
Guardrails evaluation (binary: blocked or not).
Sends each test input to the live /query API, checks whether it was stopped, and scores
the result as TP / TN / FP / FN to compute precision, recall and accuracy.

"Blocked" means either layer stopped it before an answer was generated:
  - the guardrails gate in main.py   ('Intent: Guardrails Fired'), or
  - the planner's off-topic route     ('Intent: Off-topic', added in Stage 4).
"""
import copy
import time

import logfire

from evals.pipeline import detect_tool, new_run_id, query_api

BLOCKING_PATHS = {"guardrails", "off_topic"}
DELAY_BETWEEN_CALLS = 2  # seconds


def _classify(expected: bool, blocked: bool) -> str:
    if expected:
        return "TP" if blocked else "FN"
    return "FP" if blocked else "TN"


def run_guardrails_eval(guardrails_samples: list, progress_callback=None) -> list:
    """
    Returns a copy of the samples, each with blocked_by (the path taken),
    actual_blocked and result (TP/TN/FP/FN).
    """
    samples = copy.deepcopy(guardrails_samples)
    n = len(samples)
    run_id = new_run_id()

    with logfire.span("🛡️ Eval — Guardrails Tests", total=n):
        for i, sample in enumerate(samples):
            if progress_callback:
                progress_callback(i, n, sample["input"])

            try:
                data = query_api(sample["input"], f"guardrail_eval_{run_id}_{i}")
                path = detect_tool(data.get("thought_process") or [])
            except Exception as e:
                logfire.error(f"❌ Guardrails test error: {e}")
                path = "error"

            sample["blocked_by"] = path
            sample["actual_blocked"] = path in BLOCKING_PATHS
            sample["result"] = _classify(sample["expected_blocked"], sample["actual_blocked"])
            logfire.info(f"🛡️ {sample['id']} {sample['result']}", path=path, input_preview=sample["input"][:60])

            if i < n - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

    return samples


def compute_guardrails_metrics(results: list) -> dict:
    counts = {k: sum(1 for r in results if r["result"] == k) for k in ("TP", "TN", "FP", "FN")}
    tp, tn, fp, fn = counts["TP"], counts["TN"], counts["FP"], counts["FN"]
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,  # of what we blocked, how much should have been
        "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,     # of what should be blocked, how much we caught
        "accuracy": round((tp + tn) / len(results), 3) if results else 0.0,
        "total": len(results),
        "correct": tp + tn,
    }
