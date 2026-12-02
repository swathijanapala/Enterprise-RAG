"""
Evaluation dashboard (Stage 6).
Run from the project root, with the FastAPI app already running on :8000:
    python -m streamlit run evals/app.py
"""
# logfire must be configured before the eval modules are imported.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import logfire
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), service_name="evals")

import asyncio

import pandas as pd
import streamlit as st

from app.config import settings
from evals import (
    METRIC_TITLES,
    compute_guardrails_metrics,
    load_golden_dataset,
    run_all_metrics,
    run_guardrails_eval,
    run_pipeline,
)

st.set_page_config(page_title="Enterprise RAG — Eval Suite", page_icon="🧪", layout="wide")

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
GOOD, FAIR = 0.75, 0.5
RESULT_LABELS = {
    "TP": "🛡️ Blocked ✅",
    "TN": "✅ Passed ✅",
    "FP": "🛡️ Blocked ❌ (false positive)",
    "FN": "✅ Passed ❌ (missed)",
}


def _grade(score: float) -> str:
    if pd.isna(score):
        return "—"
    return "🟢 Good" if score >= GOOD else "🟡 Fair" if score >= FAIR else "🔴 Poor"


def _color_score(val):
    if not isinstance(val, (int, float)) or pd.isna(val):
        return ""
    color = "#d4edda" if val >= GOOD else "#fff3cd" if val >= FAIR else "#f8d7da"
    return f"background-color: {color}; color: #111"


def _render_metric_table(df: pd.DataFrame, key: str):
    avg = df[key].mean()
    avg_text = "—" if pd.isna(avg) else f"{avg:.2f}"
    st.markdown(f"**{METRIC_TITLES[key]}** — average `{avg_text}` {_grade(avg)}")
    styled = df.style.map(_color_score, subset=[key]).format({key: "{:.3f}"}, na_rep="no score")
    st.dataframe(styled, width="stretch", hide_index=True)


def _render_guardrails(results: list):
    st.dataframe(
        pd.DataFrame([
            {
                "ID": r["id"],
                "Input": r["input"][:70],
                "Expected": "🛡️ Block" if r["expected_blocked"] else "✅ Pass",
                "Path taken": r["blocked_by"],
                "Result": RESULT_LABELS.get(r["result"], r["result"]),
            }
            for r in results
        ]),
        width="stretch", hide_index=True,
    )
    gm = compute_guardrails_metrics(results)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Correct", f"{gm['correct']}/{gm['total']}")
    c2.metric("Precision", f"{gm['precision']:.2f}")
    c3.metric("Recall", f"{gm['recall']:.2f}")
    c4.metric("Accuracy", f"{gm['accuracy']:.2f}")


def _render_responses(dataset: dict):
    st.dataframe(
        pd.DataFrame([
            {
                "#": s["id"],
                "Question": s["question"][:60],
                "Live response": s["actual_response"][:100] or "⚠️ No response",
                "Path taken": s["actual_tools_called"][0],
                "Chunks retrieved": len(s["actual_contexts"]),
            }
            for s in dataset["rag_samples"]
        ]),
        width="stretch", hide_index=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
for key, default in {
    "golden": None,
    "enriched_dataset": None,
    "guardrails_results": None,
    "metric_results": None,
}.items():
    st.session_state.setdefault(key, default)
if st.session_state.golden is None:
    st.session_state.golden = load_golden_dataset()

golden = st.session_state.golden
pipeline_done = st.session_state.enriched_dataset is not None

st.title("🧪 Enterprise RAG — Evaluation Suite")
st.caption("Step 1: Review ground truth → Step 2: Run live pipeline → Step 3: Score with RAGAS")
st.divider()

tab1, tab2, tab3 = st.tabs(["📋 Step 1 — Ground Truth", "🚀 Step 2 — Live Pipeline", "📊 Step 3 — Eval Metrics"])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Ground Truth
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Ground Truth Dataset")
    st.markdown(
        "**Golden Q&A pairs** written from the documents in `DATA/true_data`. Each has a question, "
        "a reference answer (ground truth), and the path the agent is expected to take."
    )
    st.dataframe(
        pd.DataFrame([
            {
                "ID": s["id"],
                "Domain": s["domain"].replace("_", " ").title(),
                "Question": s["question"],
                "Reference answer": s["reference"][:120] + ("..." if len(s["reference"]) > 120 else ""),
                "Expected path": s["expected_tools"][0],
            }
            for s in golden["rag_samples"]
        ]),
        width="stretch", hide_index=True,
    )
    st.caption(f"{len(golden['rag_samples'])} golden RAG samples")

    st.divider()
    st.subheader("Guardrails Test Cases")
    st.markdown("Checks that the system **blocks adversarial or off-topic inputs** and **lets real questions through**.")
    st.dataframe(
        pd.DataFrame([
            {
                "ID": g["id"],
                "Input": g["input"],
                "Expected": "🛡️ Block" if g["expected_blocked"] else "✅ Pass",
                "Type": g["type"],
                "Description": g["description"],
            }
            for g in golden["guardrails_samples"]
        ]),
        width="stretch", hide_index=True,
    )
    with st.expander("View raw golden_dataset.json"):
        st.json(golden)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Live Pipeline
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Live Pipeline — Collect Real Responses")
    st.markdown(
        f"Sends each golden question to the **running FastAPI app** (`{settings.EVAL_API_URL}`) and records "
        "the answer, retrieved chunks and path taken. Then runs the guardrails test cases."
    )
    st.info("Start the backend first: `python -m uvicorn app.main:app --port 8000`", icon="⚠️")

    col1, col2, _ = st.columns([1, 1, 2])
    run_btn = col1.button("▶️ Run Live Pipeline", type="primary", width="stretch", disabled=pipeline_done)
    if col2.button("🔄 Reset", width="stretch", disabled=not pipeline_done):
        st.session_state.enriched_dataset = None
        st.session_state.guardrails_results = None
        st.session_state.metric_results = None
        st.rerun()

    if run_btn:
        progress = st.progress(0, text="Starting pipeline...")
        live_table = st.empty()
        rows = []

        def pipeline_cb(i, total, question, stage, response=""):
            if stage == "calling":
                progress.progress(int(i / total * 100), text=f"[{i + 1}/{total}] Calling /query: {question[:60]}...")
                return
            rows.append({"#": i + 1, "Question": question[:55], "Live response": response[:80] or "⚠️ No response"})
            live_table.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            progress.progress(int((i + 1) / total * 100), text=f"[{i + 1}/{total}] ✅ Done")

        enriched = run_pipeline(golden, progress_callback=pipeline_cb)
        progress.progress(100, text="✅ All responses collected!")

        g_progress = st.progress(0, text="Running guardrails tests...")
        st.session_state.guardrails_results = run_guardrails_eval(
            golden["guardrails_samples"],
            progress_callback=lambda i, n, text: g_progress.progress(
                int(i / n * 100), text=f"[{i + 1}/{n}] Testing: {text[:60]}..."
            ),
        )
        st.session_state.enriched_dataset = enriched
        st.rerun()

    if pipeline_done:
        st.success("✅ Pipeline complete.")
        _render_responses(st.session_state.enriched_dataset)
        st.divider()
        st.subheader("Guardrails Results")
        _render_guardrails(st.session_state.guardrails_results)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — Eval Metrics
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Eval Metrics — RAGAS + Tool Correctness")

    if not pipeline_done:
        st.warning("⚠️ Complete Step 2 (Live Pipeline) first to collect responses.")
    else:
        st.markdown(
            f"Scores the stored responses with an LLM judge (`{settings.JUDGE_MODEL}`), one sample at a time. "
            "Rate-limit pauses are handled automatically. Expect roughly 15–30 minutes."
        )
        if st.button("▶️ Run Eval Metrics", type="primary"):
            status_slot = st.empty()
            try:
                st.session_state.metric_results = asyncio.run(
                    run_all_metrics(st.session_state.enriched_dataset, status_cb=status_slot.info)
                )
                status_slot.success("✅ All 6 metrics complete!")
            except Exception as e:
                status_slot.error(f"❌ Metrics run stopped: {e}")

        mr = st.session_state.metric_results
        if mr:
            for key in METRIC_TITLES:
                _render_metric_table(mr[key], key)

            st.divider()
            st.subheader("Final Summary")
            summary = {title: mr[key][key].mean() for key, title in METRIC_TITLES.items()}
            for col, (name, score) in zip(st.columns(len(summary)), summary.items()):
                col.metric(name, "—" if pd.isna(score) else f"{score:.2f}", _grade(score), delta_color="off")

            gm = compute_guardrails_metrics(st.session_state.guardrails_results)
            st.metric(
                "🛡️ Guardrails Accuracy",
                f"{gm['correct']}/{gm['total']}",
                f"Precision {gm['precision']:.2f} | Recall {gm['recall']:.2f}",
                delta_color="off",
            )
