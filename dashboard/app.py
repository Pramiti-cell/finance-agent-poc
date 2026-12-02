"""
STEP 6 - The decision dashboard for the Finance team (open-source stand-in for Power BI / Power Apps).

    streamlit run dashboard/app.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from poc import db, llm, qa  # noqa: E402
from poc.config import DB_PATH, DECISION_QUARTER, USE_CASE  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3 (validated palette)
SEVERITY_ICON = {"BLOCK": "⛔ BLOCK", "WARN": "⚠️ WARN", "INFO": "ℹ️ INFO"}

st.set_page_config(page_title="Investment Insights Agent", page_icon="📊", layout="wide")


def run_pipeline():
    with st.spinner("Agent is running: reading documents, simulating scenarios, checking rules..."):
        for script in ("step4_run_agent.py", "step5_evaluate.py"):
            subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True, capture_output=True)
    st.cache_data.clear()


@st.cache_data
def load(table):
    return db.load(table)


# ------------------------------------------------------------------ header
st.title("📊 Workforce Investment Insights Agent")
st.caption(f"**Decision for {DECISION_QUARTER}:** {USE_CASE}")

if not DB_PATH.exists() or "memo" not in db.tables():
    st.warning("No agent run found yet. Run `python run_pipeline.py` first, or click below.")
    if st.button("Run the full agent now"):
        run_pipeline()
        st.rerun()
    st.stop()

memo, summary, rec = load("memo").iloc[0], load("recommendation_summary").iloc[0], load("recommendation")
findings = load("rule_findings").dropna(subset=["rule_id"])

top = st.columns([4, 1])
top[0].caption(f"Run `{memo.run_id}` · LLM: `{memo.llm}` · memo written by: {memo.memo_source}")
if top[1].button("🔄 Re-run agent", use_container_width=True):
    run_pipeline()
    st.rerun()

k = st.columns(4)
k[0].metric("Total hike cost", f"₹{summary.total_hike_cost_lakhs / 100:.1f} Cr",
            f"{summary.budget_used_pct}% of ₹{summary.budget_lakhs / 100:.1f} Cr budget", delta_color="off")
k[1].metric("Expected leavers (12 mo)", f"{summary.total_expected_leavers:.0f}",
            f"attrition cost ₹{summary.total_attrition_cost_lakhs / 100:.1f} Cr", delta_color="off")
k[2].metric("Projected EBITDA margin", f"{summary.projected_ebitda_margin_pct}%",
            f"{summary.projected_ebitda_margin_pct - summary.ebitda_floor_pct:+.2f} pp vs {summary.ebitda_floor_pct}% guidance")
k[3].metric("Rule findings", f"{(findings.severity == 'WARN').sum()} warnings",
            f"{(findings.severity == 'BLOCK').sum()} blocking", delta_color="off")

tabs = st.tabs(["✅ Recommendation", "🔍 What-if explorer", "⚖️ Rules & risks", "🤖 Agent trace",
                "💬 Ask the documents", "📏 Quality KPIs"])

# ------------------------------------------------------------------ 1. recommendation
with tabs[0]:
    left, right = st.columns([3, 2])
    with left:
        r = rec.sort_values("market_movement_pct")
        fig = go.Figure()
        fig.add_bar(y=r.role_family, x=r.hike_pct, name="Recommended hike %", orientation="h", marker_color=BLUE,
                    text=[f"{v}%" for v in r.hike_pct], textposition="outside",
                    hovertemplate="%{y}<br>Recommended: %{x}%<extra></extra>")
        fig.add_bar(y=r.role_family, x=r.market_movement_pct, name="Market movement %", orientation="h",
                    marker_color=ORANGE, hovertemplate="%{y}<br>Market: %{x}%<extra></extra>")
        fig.update_layout(title="Recommended hike vs market movement", barmode="group", bargap=0.3,
                          bargroupgap=0.08, height=420, xaxis_title="% increase", legend_orientation="h",
                          legend_y=-0.15, margin=dict(l=10, r=30, t=50, b=10))
        fig.update_traces(marker_line_width=0)
        fig.update_xaxes(range=[0, max(r.hike_pct.max(), r.market_movement_pct.max()) * 1.15])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(rec[["role_family", "headcount", "hike_pct", "market_movement_pct", "demand_outlook",
                          "backfill_rate_pct", "predicted_attrition_pct", "expected_leavers", "hike_cost_lakhs",
                          "attrition_cost_lakhs", "total_cost_range_lakhs"]],
                     hide_index=True, use_container_width=True)
    with right:
        st.subheader("Memo to the CFO")
        st.markdown(memo.memo.replace("\n", "  \n"))
        st.caption(f"Groundedness {memo.groundedness:.0%} · citation accuracy {memo.citation_accuracy:.0%}")
        with st.expander("📎 Evidence behind the citations"):
            for ev in json.loads(memo.evidence):
                st.markdown(f"**[{ev['id']}]** — {ev['source']}, page {ev['page']}")
                st.caption(ev["text"][:600])

# ------------------------------------------------------------------ 2. what-if
with tabs[1]:
    scen = load("scenarios")
    fam = st.selectbox("Role family", sorted(scen.role_family.unique()))
    s = scen[scen.role_family == fam]
    chosen = rec.set_index("role_family").loc[fam]
    fig = go.Figure()
    fig.add_scatter(x=pd.concat([s.hike_pct, s.hike_pct[::-1]]),
                    y=pd.concat([s.total_cost_p90, s.total_cost_p10[::-1]]) / 100,
                    fill="toself", fillcolor="rgba(37,125,224,0.15)", line_width=0, hoverinfo="skip",
                    name="Total cost P10–P90 range")
    fig.add_scatter(x=s.hike_pct, y=s.total_cost_lakhs / 100, name="Total cost (expected)", line=dict(color=BLUE, width=2))
    fig.add_scatter(x=s.hike_pct, y=s.hike_cost_lakhs / 100, name="Hike cost", line=dict(color=ORANGE, width=2))
    fig.add_scatter(x=s.hike_pct, y=s.attrition_cost_lakhs / 100, name="Attrition cost", line=dict(color=AQUA, width=2))
    fig.add_vline(x=chosen.hike_pct, line_dash="dot", annotation_text=f"Agent's pick {chosen.hike_pct}%")
    fig.update_layout(title=f"{fam}: cost of each hike option (₹ crore, annual)", hovermode="x unified",
                      xaxis_title="Hike %", yaxis_title="₹ crore", height=440, legend_orientation="h", legend_y=-0.2)
    st.plotly_chart(fig, use_container_width=True)
    st.info("**How to read this:** a bigger hike costs more (orange) but fewer people leave (aqua). "
            "The agent looks for the lowest point of the blue curve, within policy limits and the budget. "
            "The shaded band is the Monte Carlo range: how much the result could vary.")
    h = st.slider("Try your own hike %", 0.0, 15.0, float(chosen.hike_pct), 0.5)
    row = s[s.hike_pct == h].iloc[0]
    c = st.columns(4)
    c[0].metric("Hike cost", f"₹{row.hike_cost_lakhs / 100:.2f} Cr")
    c[1].metric("Predicted attrition", f"{row.predicted_attrition_rate:.1%}")
    c[2].metric("Expected leavers", f"{row.expected_leavers:.0f}")
    c[3].metric("Total cost vs agent's pick", f"₹{row.total_cost_lakhs / 100:.2f} Cr",
                f"{(row.total_cost_lakhs - chosen.total_cost_lakhs) / 100:+.2f} Cr", delta_color="inverse")

# ------------------------------------------------------------------ 3. rules
with tabs[2]:
    st.write("Business rules live in `config/policy_rules.yaml` (Drools-style). Each finding cites the policy behind it.")
    if findings.empty:
        st.success("No rules fired.")
    else:
        f = findings.assign(severity=findings.severity.map(SEVERITY_ICON))
        st.dataframe(f[["severity", "rule_id", "role_family", "message", "policy_ref"]], hide_index=True,
                     use_container_width=True)

# ------------------------------------------------------------------ 4. agent trace
with tabs[3]:
    st.write("Every step the agent took, in order. This is what makes it auditable.")
    st.dataframe(load("agent_trace")[["step", "tool", "detail", "seconds"]], hide_index=True, use_container_width=True)
    st.subheader("Facts the agent extracted from unstructured documents")
    st.dataframe(load("agent_extracted_params")[["name", "value", "source_chunk", "method", "llm_rejected",
                                                 "retrieval_score"]], hide_index=True, use_container_width=True)
    st.caption("method = llm → the LLM's answer passed the grounding check · regex_fallback → deterministic parser "
               "used (offline mode, or the LLM's answer was rejected) · llm_rejected = a hallucination was caught")

# ------------------------------------------------------------------ 5. ask
with tabs[4]:
    st.write(f"RAG question answering over the finance documents. LLM in use: `{llm.provider()}`.")
    q = st.text_input("Ask a question", "What is the replacement cost of an employee who leaves?")
    if q:
        a = qa.answer(q)
        st.markdown(f"**Answer:** {a['answer']}")
        st.caption(f"Groundedness {a['groundedness']:.0%} · citation accuracy {a['citation_accuracy']:.0%}"
                   + (f" · unsupported numbers: {a['unsupported_numbers']}" if a["unsupported_numbers"] else ""))
        st.write("Retrieved chunks (semantic similarity):")
        st.dataframe(pd.DataFrame(a["hits"])[["id", "score", "source", "page", "text"]], hide_index=True,
                     use_container_width=True)

# ------------------------------------------------------------------ 6. KPIs
with tabs[5]:
    if "kpis" not in db.tables():
        st.warning("Run `python step5_evaluate.py` to compute KPIs.")
    else:
        kp = load("kpis")
        kp = kp.assign(status=kp.status.map({"PASS": "✅ PASS", "REVIEW": "⚠️ REVIEW"}))
        st.dataframe(kp[["kpi_group", "metric", "value", "target", "status"]], hide_index=True, use_container_width=True)
        a, b = st.columns(2)
        with a:
            m = load("model_metrics").iloc[0]
            st.subheader(f"Attrition model on unseen quarter ({m.test_quarter})")
            cm = pd.DataFrame([[m.true_neg, m.false_pos], [m.false_neg, m.true_pos]],
                              index=["Actually stayed", "Actually left"], columns=["Predicted stay", "Predicted leave"])
            st.table(cm)
            st.caption("False positive = we predicted they'd leave but they stayed (wasted retention spend). "
                       "False negative = we missed a leaver (surprise attrition).")
        with b:
            imp = load("model_feature_importance").head(8).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp.mean_abs_shap, y=imp.feature, orientation="h", marker_color=BLUE,
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            fig.update_layout(title="What drives attrition (mean |SHAP|)", height=360, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with st.expander("Retrieval test details"):
            st.dataframe(load("eval_retrieval"), hide_index=True, use_container_width=True)
        with st.expander("RAG answer test details"):
            st.dataframe(load("eval_qa"), hide_index=True, use_container_width=True)
