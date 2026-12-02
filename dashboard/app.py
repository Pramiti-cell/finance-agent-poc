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
from finance_agent import db, decision_agent, llm, qa  # noqa: E402
from finance_agent.config import DB_PATH, DECISION_QUARTER, OUR_BU, USE_CASES  # noqa: E402

# categorical palette, fixed order (validated for colour-vision deficiency); a colour always follows its entity
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
BLUE, ORANGE, AQUA = PALETTE[:3]
SEVERITY_ICON = {"BLOCK": "⛔ BLOCK", "WARN": "⚠️ WARN", "INFO": "ℹ️ INFO"}
CHAT = "🤖 Ask the decision agent"
PAGES = [CHAT, "🏠 Portfolio overview", "💰 Salary hikes & bands", "🏢 Insource vs outsource", "🎓 Competency investment",
         "📈 Quarterly trends", "⚖️ Rules & risks", "🤖 Agent trace", "💬 Ask the documents", "📏 Quality KPIs"]

st.set_page_config(page_title="Investment Insights Agent", page_icon="📊", layout="wide")


def run_pipeline():
    with st.spinner("Agents are running: reading documents, simulating scenarios, checking rules..."):
        for script in ("step4_run_agent.py", "step5_evaluate.py"):
            subprocess.run([sys.executable, str(ROOT / "pipeline" / script)], cwd=ROOT, check=True, capture_output=True)
    st.cache_data.clear()


@st.cache_data
def load(table):
    return db.load(table)


def color_map(names):
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}


def layout(fig, title, height=380, **kw):
    fig.update_layout(title=title, height=height, legend_orientation="h", legend_y=-0.18,
                      margin=dict(l=10, r=20, t=50, b=10), **kw)
    return fig


def show_memo(agent):
    m = load("memo").set_index("agent").loc[agent]
    st.markdown(m.memo.replace("\n", "  \n"))
    st.caption(f"Written by: {m.memo_source} · groundedness {m.groundedness:.0%} · citation accuracy {m.citation_accuracy:.0%}")
    with st.expander("📎 Evidence behind the citations"):
        for ev in json.loads(m.evidence):
            st.markdown(f"**[{ev['id']}]** — {ev['source']}, page/slide/sheet {ev['page']}")
            st.caption(ev["text"][:600])


def show_findings(agent):
    f = load("rule_findings").dropna(subset=["rule_id"])
    f = f[f.agent == agent]
    if f.empty:
        st.success("No rules fired.")
    else:
        st.dataframe(f.assign(severity=f.severity.map(SEVERITY_ICON))[["severity", "rule_id", "item", "message", "policy_ref"]],
                     hide_index=True, use_container_width=True)


def cr(lakhs):
    return f"₹{lakhs / 100:,.1f} Cr"


EXAMPLES = ["Should we cut QA & Testing hikes to 1% to save money?",
            "The CFO wants to cut the salary budget to 1300 lakhs. What changes and is it wise?",
            "Should we outsource 70% of Application Development?",
            "Is it worth spending 130 lakhs on Generative AI training this quarter?",
            "Give me this quarter's investment decisions in 5 bullet points."]


def render_chat():
    st.title("🤖 Ask the decision agent")
    st.caption("An AI agent that answers investment questions by calling tools (plan data, simulations, policy search, "
               "re-planning) and gives a decision with reasons, risks and sources. Every number is checked against "
               "what the tools returned.")
    if llm.provider() == "offline":
        st.warning("The decision agent needs an LLM (its 'brain'), and none is switched on (`LLM_PROVIDER=offline`).")
        st.markdown("**Fastest way (free, local):** in the Codespace terminal run `bash setup_llm.sh`, then restart "
                    "the dashboard. Or use a hosted API key - see docs/GUIDE.md section 7.")
        st.stop()
    st.session_state.setdefault("chat", [])
    cols = st.columns(len(EXAMPLES))
    pressed = [c.button(q, use_container_width=True) for c, q in zip(cols, EXAMPLES)]   # draw all buttons
    clicked = next((q for q, hit in zip(EXAMPLES, pressed) if hit), None)
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"].replace("\n", "  \n"))
            if m.get("steps") is not None:
                if not m.get("verified", True):
                    st.warning("⚠️ Unverified answer: it failed the hallucination check.")
                show_steps(m)
    question = st.chat_input("Ask about salary hikes, outsourcing, training investment, budgets...") or clicked
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.status("Agent is working...", expanded=True) as status:
                on_step = lambda s: status.write(f"{'📥 auto' if s.get('auto') else '🔧 agent'} · `{s['tool']}` {s['arguments']}")
                history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat[-6:]]
                try:
                    r = decision_agent.ask(question, history, on_step)
                except Exception as e:
                    status.update(label="LLM call failed", state="error")
                    st.error(f"{type(e).__name__}: {e}. Is the LLM running? (Ollama: run `ollama serve &`)")
                    st.stop()
                status.update(label=f"Done - {len(r['steps'])} tool calls", state="complete", expanded=False)
            if not r["verified"]:
                reason = ("its decision contradicts the policy check: " + "; ".join(r["logic_issues"])) if r.get("logic_issues") \
                    else "it uses numbers no tool returned, or cites documents the agent did not read"
                st.warning(f"⚠️ Unverified: this answer failed the guardrails ({reason}). Do not use it for decisions; "
                           "rely on the verified numbers below, ask again, or use a larger model.")
            st.markdown(r["answer"].replace("\n", "  \n"))
            show_steps(r)
        st.session_state.chat += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": r["answer"], "steps": r["steps"], "verified": r["verified"],
                                   "groundedness": r["groundedness"], "citation_accuracy": r["citation_accuracy"],
                                   "unsupported_numbers": r["unsupported_numbers"], "llm": r["llm"]}]


def show_steps(r):
    badge = "✅" if r.get("verified", r["groundedness"] >= 0.9) else "⚠️"
    st.caption(f"{badge} groundedness {r['groundedness']:.0%} · citation accuracy {r['citation_accuracy']:.0%}"
               + (f" · unsupported numbers: {r['unsupported_numbers']}" if r["unsupported_numbers"] else "")
               + f" · LLM: {r['llm']}")
    for s in r["steps"]:
        if s["tool"].startswith("simulate_") and isinstance(s["result"], dict) and "error" not in s["result"]:
            st.caption(f"Verified numbers from `{s['tool']}` (computed by the ML model, not the LLM):")
            st.dataframe(pd.DataFrame({"value": {k: str(v) for k, v in s["result"].items()}}), use_container_width=True)
    with st.expander(f"How the agent worked this out ({len(r['steps'])} tool calls)"):
        for i, s in enumerate(r["steps"], 1):
            who = "automatic first lookup" if s.get("auto") else "chosen by the AI"
            st.markdown(f"**{i}. `{s['tool']}`** `{s['arguments']}` · _{who}_")
            st.json(s["result"], expanded=False)


# ------------------------------------------------------------------ guard: has the pipeline run?
if not DB_PATH.exists() or "portfolio_summary" not in db.tables():
    st.title("📊 Workforce Investment Insights Agent")
    st.warning("No agent run found yet. Run `python run_pipeline.py` first, or click below.")
    if st.button("Run the full pipeline now"):
        run_pipeline()
        st.rerun()
    st.stop()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("📊 Investment Insights")
    page = st.radio("Go to", PAGES, label_visibility="collapsed")
    st.divider()
    m = load("memo").iloc[0]
    st.caption(f"Decision quarter: **{DECISION_QUARTER}**  \nBusiness unit: **{OUR_BU}**  \n"
               f"Run: `{m.run_id}`  \nPlan written with LLM: `{m.llm}`  \nChat agent LLM: `{llm.model_name()}`")
    if st.button("🔄 Re-run agents", use_container_width=True):
        run_pipeline()
        st.rerun()

if page == CHAT:
    render_chat()
    st.stop()

p = load("portfolio_summary").iloc[0]

# ================================================================== 1. portfolio overview
if page == PAGES[1]:
    st.title("🏠 Portfolio investment plan")
    st.caption(f"Three specialist agents and one supervisor agent prepared this plan for {DECISION_QUARTER}.")
    k = st.columns(5)
    k[0].metric("Salary hikes (annual)", cr(p.salary_hike_cost_lakhs))
    k[1].metric("New-joiner bands (annual)", cr(p.new_joiner_band_cost_lakhs))
    k[2].metric("Sourcing saving (annual)", cr(p.sourcing_saving_lakhs), f"funds {p.funded_share_pct}% of hikes",
                delta_color="off")
    k[3].metric("Learning spend (quarter)", cr(p.learning_spend_lakhs),
                f"expected uplift {cr(p.learning_expected_return_lakhs)}", delta_color="off")
    k[4].metric("Projected EBITDA margin", f"{p.projected_ebitda_margin_pct}%",
                f"{p.projected_ebitda_margin_pct - p.ebitda_floor_pct:+.2f} pp vs {p.ebitda_floor_pct}% guidance")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Executive memo (supervisor agent)")
        show_memo("supervisor")
    with right:
        st.subheader("The three decisions")
        for title, q in [("💰 Salary hikes & bands", USE_CASES["compensation"]),
                         ("🏢 Insource vs outsource", USE_CASES["sourcing"]),
                         ("🎓 Competency investment", USE_CASES["competency"])]:
            st.markdown(f"**{title}**  \n{q}")
        f = load("rule_findings").dropna(subset=["rule_id"])
        st.metric("Findings for human review", f"{(f.severity == 'WARN').sum()} warnings",
                  f"{(f.severity == 'BLOCK').sum()} blocking", delta_color="off")
        st.info("Use the pages on the left to see each decision, the evidence, and the what-if explorers.")

# ================================================================== 2. salary hikes & bands (use case 3)
elif page == PAGES[2]:
    st.title("💰 Salary hikes & new-joiner bands")
    st.caption(USE_CASES["compensation"])
    rec, summ = load("comp_recommendation"), load("comp_summary").iloc[0]
    k = st.columns(4)
    k[0].metric("Total hike cost", cr(summ.total_hike_cost_lakhs), f"{summ.budget_used_pct}% of {cr(summ.budget_lakhs)} budget", delta_color="off")
    k[1].metric("Expected leavers (12 mo)", f"{summ.total_expected_leavers:.0f}", f"attrition cost {cr(summ.total_attrition_cost_lakhs)}", delta_color="off")
    k[2].metric("New-joiner band cost", cr(summ.new_joiner_extra_cost_lakhs))
    k[3].metric("EBITDA margin (hikes only)", f"{summ.projected_ebitda_margin_pct}%",
                f"{summ.projected_ebitda_margin_pct - summ.ebitda_floor_pct:+.2f} pp vs guidance")
    tabs = st.tabs(["Recommendation", "What-if explorer", "New-joiner bands", "Rules"])
    with tabs[0]:
        left, right = st.columns([3, 2])
        with left:
            r = rec.sort_values("market_movement_pct")
            fig = go.Figure()
            fig.add_bar(y=r["item"], x=r.hike_pct, name="Recommended hike %", orientation="h", marker_color=BLUE,
                        text=[f"{v}%" for v in r.hike_pct], textposition="outside",
                        hovertemplate="%{y}<br>Recommended: %{x}%<extra></extra>")
            fig.add_bar(y=r["item"], x=r.market_movement_pct, name="Market movement %", orientation="h", marker_color=ORANGE,
                        hovertemplate="%{y}<br>Market: %{x}%<extra></extra>")
            fig.update_xaxes(range=[0, max(r.hike_pct.max(), r.market_movement_pct.max()) * 1.18], title="% increase")
            st.plotly_chart(layout(fig, "Recommended hike vs market movement", 420, barmode="group", bargap=0.3),
                            use_container_width=True)
            st.dataframe(rec[["item", "headcount", "hike_pct", "market_movement_pct", "demand_outlook", "backfill_rate_pct",
                              "predicted_attrition_pct", "expected_leavers", "hike_cost_lakhs", "total_cost_range_lakhs"]],
                         hide_index=True, use_container_width=True)
        with right:
            st.subheader("Memo to the CFO")
            show_memo("compensation")
    with tabs[1]:
        scen = load("comp_scenarios")
        fam = st.selectbox("Role family", sorted(scen.role_family.unique()), key="comp_fam")
        s, chosen = scen[scen.role_family == fam], rec.set_index("item").loc[fam]
        fig = go.Figure()
        fig.add_scatter(x=pd.concat([s.hike_pct, s.hike_pct[::-1]]), y=pd.concat([s.total_cost_p90, s.total_cost_p10[::-1]]) / 100,
                        fill="toself", fillcolor="rgba(37,125,224,0.15)", line_width=0, hoverinfo="skip", name="Total cost P10–P90")
        fig.add_scatter(x=s.hike_pct, y=s.total_cost_lakhs / 100, name="Total cost (expected)", line=dict(color=BLUE, width=2))
        fig.add_scatter(x=s.hike_pct, y=s.hike_cost_lakhs / 100, name="Hike cost", line=dict(color=ORANGE, width=2))
        fig.add_scatter(x=s.hike_pct, y=s.attrition_cost_lakhs / 100, name="Attrition cost", line=dict(color=AQUA, width=2))
        fig.add_vline(x=chosen.hike_pct, line_dash="dot", annotation_text=f"Agent's pick {chosen.hike_pct}%")
        st.plotly_chart(layout(fig, f"{fam}: annual cost of each hike option (₹ crore)", 420, hovermode="x unified",
                               xaxis_title="Hike %", yaxis_title="₹ crore"), use_container_width=True)
        st.info("A bigger hike costs more (orange) but fewer people leave (aqua). The agent picks the lowest point of "
                "the blue curve within policy limits and the budget. The band shows the Monte Carlo range.")
        h = st.slider("Try your own hike %", 0.0, 15.0, float(chosen.hike_pct), 0.5)
        row = s[s.hike_pct == h].iloc[0]
        c = st.columns(4)
        c[0].metric("Hike cost", cr(row.hike_cost_lakhs))
        c[1].metric("Predicted attrition", f"{row.predicted_attrition_rate:.1%}")
        c[2].metric("Expected leavers", f"{row.expected_leavers:.0f}")
        c[3].metric("Total cost vs agent's pick", cr(row.total_cost_lakhs),
                    f"{(row.total_cost_lakhs - chosen.total_cost_lakhs) / 100:+.2f} Cr", delta_color="inverse")
    with tabs[2]:
        bands = load("comp_new_joiner_bands")
        st.write("Band midpoints move with the market only for in-demand roles (policy 4.2). Offers must sit between "
                 "0.90 and 1.10 of the new midpoint. **Inversion risk** = existing staff who, even after their hike, "
                 "would earn less than a new joiner's minimum offer.")
        fam = st.selectbox("Role family", sorted(bands.role_family.unique()), key="band_fam")
        b = bands[bands.role_family == fam]
        fig = go.Figure()
        fig.add_bar(x=[f"Band {x}" for x in b.band], y=b.current_midpoint_lakhs, name="Current midpoint", marker_color=ORANGE)
        fig.add_bar(x=[f"Band {x}" for x in b.band], y=b.new_midpoint_lakhs, name="New midpoint", marker_color=BLUE,
                    error_y=dict(type="data", symmetric=False, array=b.offer_max_lakhs - b.new_midpoint_lakhs,
                                 arrayminus=b.new_midpoint_lakhs - b.offer_min_lakhs, color="#888"),
                    hovertemplate="%{x}<br>New midpoint ₹%{y:.1f} L<extra></extra>")
        st.plotly_chart(layout(fig, f"{fam}: new-joiner salary bands (₹ lakhs a year; whiskers = offer range)", 400,
                               barmode="group"), use_container_width=True)
        st.dataframe(b.drop(columns=["run_id"]), hide_index=True, use_container_width=True)
    with tabs[3]:
        show_findings("compensation")

# ================================================================== 3. insource vs outsource (use case 1)
elif page == PAGES[3]:
    st.title("🏢 Insource vs outsource")
    st.caption(USE_CASES["sourcing"])
    rec, summ = load("src_recommendation"), load("src_summary").iloc[0]
    k = st.columns(4)
    k[0].metric("Annual saving vs today's mix", cr(summ.total_saving_lakhs))
    k[1].metric("Role families outsourcing more", int(summ.families_outsourcing_more))
    k[2].metric("Role families insourcing more", int(summ.families_insourcing_more))
    k[3].metric("Vendor spend change", cr(summ.vendor_spend_change_lakhs))
    tabs = st.tabs(["Recommendation", "What-if explorer", "Rules"])
    with tabs[0]:
        left, right = st.columns([3, 2])
        with left:
            fig = go.Figure()
            fig.add_bar(y=rec["item"], x=rec.current_share_pct, name="Outsourced today %", orientation="h", marker_color=ORANGE)
            fig.add_bar(y=rec["item"], x=rec.recommended_share_pct, name="Recommended %", orientation="h", marker_color=BLUE,
                        text=[f"{v}%" for v in rec.recommended_share_pct], textposition="outside")
            fig.add_scatter(y=rec["item"], x=rec.max_share_pct, mode="markers", name="Policy limit",
                            marker=dict(symbol="line-ns-open", size=18, color="#666", line_width=2))
            fig.update_xaxes(range=[0, 100], title="% of capacity outsourced")
            st.plotly_chart(layout(fig, "Share of capacity outsourced: today vs recommended", 420, barmode="group"),
                            use_container_width=True)
            st.dataframe(rec[["item", "direction", "current_share_pct", "recommended_share_pct", "predicted_quality",
                              "inhouse_cost_per_fte_lakhs", "vendor_cost_per_fte_lakhs", "ai_productivity_gain_pct",
                              "saving_lakhs", "total_cost_range_lakhs"]], hide_index=True, use_container_width=True)
        with right:
            st.subheader("Memo to the CFO")
            show_memo("sourcing")
    with tabs[1]:
        scen = load("src_scenarios")
        fam = st.selectbox("Role family", sorted(scen.role_family.unique()))
        s, chosen = scen[scen.role_family == fam], rec.set_index("item").loc[fam]
        a, b = st.columns(2)
        with a:
            fig = go.Figure()
            fig.add_scatter(x=pd.concat([s.outsource_share, s.outsource_share[::-1]]) * 100,
                            y=pd.concat([s.total_cost_p90, s.total_cost_p10[::-1]]) / 100, fill="toself",
                            fillcolor="rgba(37,125,224,0.15)", line_width=0, hoverinfo="skip", name="P10–P90")
            fig.add_scatter(x=s.outsource_share * 100, y=s.total_cost_lakhs / 100, name="Total cost incl. rework",
                            line=dict(color=BLUE, width=2))
            fig.add_vline(x=chosen.recommended_share_pct, line_dash="dot", annotation_text="Agent's pick")
            fig.add_vline(x=chosen.current_share_pct, line_dash="dash", line_color="#999", annotation_text="Today",
                          annotation_position="bottom right")
            st.plotly_chart(layout(fig, "Annual cost by outsourcing share (₹ crore)", 380, xaxis_title="% outsourced",
                                   hovermode="x unified"), use_container_width=True)
        with b:
            fig = go.Figure(go.Scatter(x=s.outsource_share * 100, y=s.predicted_quality, name="Predicted quality",
                                       line=dict(color=ORANGE, width=2)))
            fig.add_hline(y=chosen.min_quality_score, line_dash="dot", annotation_text="Quality floor")
            st.plotly_chart(layout(fig, "Predicted delivery quality (0–100)", 380, xaxis_title="% outsourced",
                                   hovermode="x unified"), use_container_width=True)
        st.info("Outsourcing is cheaper per person for some roles, but quality drops (more rework) and big moves in one "
                "quarter disrupt delivery. The agent balances cost, quality and policy limits.")
    with tabs[2]:
        show_findings("sourcing")

# ================================================================== 4. competency investment (use case 2)
elif page == PAGES[4]:
    st.title("🎓 Competency development investment")
    st.caption(USE_CASES["competency"])
    rec, summ, strat = load("skl_recommendation"), load("skl_summary").iloc[0], load("skl_strategies")
    k = st.columns(4)
    k[0].metric("Recommended spend (quarter)", cr(summ.total_spend_lakhs), f"budget {cr(summ.budget_lakhs)}", delta_color="off")
    k[1].metric("Expected margin uplift (4 qtrs)", cr(summ.expected_return_lakhs), f"ROI {summ.roi_pct}%", delta_color="off")
    k[2].metric("Current-business share", f"{summ.current_business_share_pct}%",
                f"policy min {summ.min_current_business_share_pct}%", delta_color="off")
    k[3].metric("Left unspent", cr(summ.unspent_lakhs), "would not pay back", delta_color="off")
    tabs = st.tabs(["Recommendation", "Strategy comparison", "Return curves", "Rules"])
    with tabs[0]:
        left, right = st.columns([3, 2])
        with left:
            fig = go.Figure()
            fig.add_bar(y=rec["item"], x=rec.last_quarter_spend_lakhs, name="Last quarter", orientation="h", marker_color=ORANGE)
            fig.add_bar(y=rec["item"], x=rec.recommended_spend_lakhs, name="Recommended", orientation="h", marker_color=BLUE,
                        text=rec.decision, textposition="outside")
            fig.update_xaxes(title="₹ lakhs per quarter", range=[0, rec.recommended_spend_lakhs.max() * 1.35])
            st.plotly_chart(layout(fig, "Learning spend by skill area: last quarter vs recommended", 420, barmode="group"),
                            use_container_width=True)
            st.dataframe(rec[["item", "skill_type", "demand_growth_pct", "decision", "last_quarter_spend_lakhs",
                              "recommended_spend_lakhs", "expected_return_lakhs", "return_range_lakhs", "roi_pct"]],
                         hide_index=True, use_container_width=True)
        with right:
            st.subheader("Memo to the CFO")
            show_memo("competency")
    with tabs[1]:
        st.write("**Invest more and be future-ready, or play conservative?** The agent tested three strategies "
                 "against 300 simulated demand futures.")
        fig = go.Figure(go.Bar(x=strat.strategy, y=strat.expected_net_gain_lakhs, marker_color=BLUE,
                               error_y=dict(type="data", symmetric=False,
                                            array=strat.net_gain_p90_lakhs - strat.expected_net_gain_lakhs,
                                            arrayminus=strat.expected_net_gain_lakhs - strat.net_gain_p10_lakhs, color="#888"),
                               hovertemplate="%{x}<br>Expected net gain ₹%{y:.1f} L<extra></extra>"))
        st.plotly_chart(layout(fig, "Expected net gain over 4 quarters (₹ lakhs; whiskers = P10–P90)", 400),
                        use_container_width=True)
        cols = ["strategy", "total_spend_lakhs", "current_business_share_pct", "expected_return_lakhs",
                "expected_net_gain_lakhs", "net_gain_p10_lakhs", "net_gain_p90_lakhs", "roi_pct"]
        st.dataframe(strat[cols], hide_index=True, use_container_width=True)
    with tabs[2]:
        scen = load("skl_scenarios")
        cmap = color_map(sorted(scen.skill_area.unique()))
        fig = go.Figure()
        for area, s in scen.groupby("skill_area"):
            fig.add_scatter(x=s.spend_lakhs, y=s.expected_return_lakhs, name=area, line=dict(color=cmap[area], width=2))
        fig.add_scatter(x=[0, 130], y=[0, 130], name="Break-even (return = spend)", line=dict(color="#999", dash="dot", width=1))
        st.plotly_chart(layout(fig, "Predicted 4-quarter margin uplift vs spend (₹ lakhs)", 460, xaxis_title="Spend per quarter",
                               hovermode="x unified"), use_container_width=True)
        st.caption("Above the dotted line = pays back within 4 quarters. Curves flatten: each extra lakh earns less "
                   "(diminishing returns), which is why the agent spreads the budget.")
    with tabs[3]:
        show_findings("competency")

# ================================================================== 5. quarterly trends (Q-o-Q)
elif page == PAGES[5]:
    st.title("📈 Quarter-on-quarter trends")
    st.caption("Historic patterns the agents learn from. Each chart has one measure, so scales are never mixed.")
    pnl = load("excel_pnl_quarterly")
    q = pnl.Quarter
    cols = st.columns(3)
    for c, (col, color) in zip(cols, [("Revenue (INR crore)", BLUE), ("EBITDA margin (%)", ORANGE),
                                      ("Voluntary attrition (%)", AQUA)]):
        fig = go.Figure(go.Scatter(x=q, y=pnl[col], mode="lines+markers", line=dict(color=color, width=2), name=col))
        c.plotly_chart(layout(fig, col, 280, showlegend=False), use_container_width=True)
    cols = st.columns(3)
    for c, (col, color) in zip(cols, [("Workforce cost (INR crore)", BLUE), ("Vendor spend (INR crore)", ORANGE),
                                      ("L&D spend (INR crore)", AQUA)]):
        fig = go.Figure(go.Scatter(x=q, y=pnl[col], mode="lines+markers", line=dict(color=color, width=2), name=col))
        c.plotly_chart(layout(fig, col, 280, showlegend=False), use_container_width=True)

    a, b = st.columns(2)
    with a:
        src = load("excel_sourcing_history")
        src = src[src.business_unit == OUR_BU]
        cmap = color_map(sorted(src.role_family.unique()))
        fig = go.Figure()
        for fam, s in src.groupby("role_family"):
            fig.add_scatter(x=s.quarter, y=s.outsource_share * 100, name=fam, line=dict(color=cmap[fam], width=2))
        st.plotly_chart(layout(fig, f"Outsourced share of capacity, {OUR_BU} (%)", 420, hovermode="x unified"),
                        use_container_width=True)
    with b:
        tr = load("excel_training_history")
        tr = tr[tr.business_unit == OUR_BU]
        cmap = color_map(sorted(tr.skill_area.unique()))
        fig = go.Figure()
        for area, s in tr.groupby("skill_area"):
            fig.add_scatter(x=s.quarter, y=s.demand_growth_pct, name=area, line=dict(color=cmap[area], width=2))
        st.plotly_chart(layout(fig, "Market demand growth by skill area (%)", 420, hovermode="x unified"),
                        use_container_width=True)
    hr = load("hr_attrition_history")
    att = hr.groupby(["quarter", "role_family"], sort=False).left_within_12m.mean().reset_index()
    cmap = color_map(sorted(att.role_family.unique()))
    fig = go.Figure()
    for fam, s in att.groupby("role_family"):
        fig.add_scatter(x=s.quarter, y=s.left_within_12m * 100, name=fam, line=dict(color=cmap[fam], width=2))
    st.plotly_chart(layout(fig, "Attrition rate by role family (% who left within 12 months)", 420, hovermode="x unified"),
                    use_container_width=True)

# ================================================================== 6. rules
elif page == PAGES[6]:
    st.title("⚖️ Rules & risks")
    st.write("Business rules live in `rules/*.yaml` (Drools-style) and can be edited without code changes. "
             "Each finding cites the policy behind it.")
    f = load("rule_findings").dropna(subset=["rule_id"])
    agents = st.multiselect("Agent", sorted(f.agent.unique()), default=sorted(f.agent.unique()))
    sev = st.multiselect("Severity", ["BLOCK", "WARN", "INFO"], default=["BLOCK", "WARN", "INFO"])
    f = f[f.agent.isin(agents) & f.severity.isin(sev)]
    st.dataframe(f.assign(severity=f.severity.map(SEVERITY_ICON))[["severity", "agent", "rule_id", "item", "message", "policy_ref"]],
                 hide_index=True, use_container_width=True)

# ================================================================== 7. agent trace
elif page == PAGES[7]:
    st.title("🤖 Agent trace")
    st.markdown("**Supervisor** → **compensation** → (hands its hikes to) **sourcing** → **competency** → "
                "**portfolio check** → executive memo. Every step is logged below, which makes the system auditable.")
    st.dataframe(load("agent_trace")[["agent", "step", "tool", "detail", "seconds"]], hide_index=True, use_container_width=True)
    st.subheader("Facts the agents extracted from unstructured documents")
    st.dataframe(load("agent_extracted_params")[["agent", "name", "value", "source_chunk", "method", "llm_rejected"]],
                 hide_index=True, use_container_width=True)
    st.caption("method = llm → the LLM's answer passed the grounding check · regex_fallback → deterministic parser "
               "(offline mode, or the LLM's answer was rejected) · llm_rejected = a hallucination was caught")

# ================================================================== 8. ask the documents
elif page == PAGES[8]:
    st.title("💬 Ask the documents")
    st.write(f"RAG question answering over all finance documents (hybrid search). LLM in use: `{llm.provider()}`.")
    q = st.text_input("Ask a question", "How much of our AI/ML capacity may be outsourced?")
    if q:
        a = qa.answer(q)
        st.markdown(f"**Answer:** {a['answer']}")
        st.caption(f"Groundedness {a['groundedness']:.0%} · citation accuracy {a['citation_accuracy']:.0%}"
                   + (f" · unsupported numbers: {a['unsupported_numbers']}" if a["unsupported_numbers"] else ""))
        st.write("Retrieved chunks:")
        st.dataframe(pd.DataFrame(a["hits"])[["id", "score", "source", "page", "text"]], hide_index=True,
                     use_container_width=True)

# ================================================================== 9. KPIs
elif page == PAGES[9]:
    st.title("📏 Quality KPIs")
    if "kpis" not in db.tables():
        st.warning("Run `python pipeline/step5_evaluate.py` to compute KPIs.")
        st.stop()
    kp = load("kpis")
    st.dataframe(kp.assign(status=kp.status.map({"PASS": "✅ PASS", "REVIEW": "⚠️ REVIEW"}))
                 [["kpi_group", "metric", "value", "target", "status"]], hide_index=True, use_container_width=True)
    mm = load("model_metrics").set_index("model")
    a, b = st.columns(2)
    with a:
        m = mm.loc["attrition"]
        st.subheader(f"Attrition model on unseen quarter ({m.test_quarter})")
        cm = pd.DataFrame([[int(m.true_neg), int(m.false_pos)], [int(m.false_neg), int(m.true_pos)]],
                          index=["Actually stayed", "Actually left"], columns=["Predicted stay", "Predicted leave"])
        st.table(cm)
        st.caption("False positive = predicted to leave but stayed (wasted retention spend). "
                   "False negative = a leaver we missed (surprise attrition).")
        st.dataframe(mm.loc[["sourcing", "training"], ["target", "mae", "r2", "target_mean"]], use_container_width=True)
    with b:
        model = st.selectbox("Explain model", ["attrition", "sourcing", "training"])
        imp = load("model_feature_importance")
        imp = imp[imp.model == model].head(8).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp.mean_abs_shap, y=imp.feature, orientation="h", marker_color=BLUE,
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        st.plotly_chart(layout(fig, f"What drives the {model} model (mean |SHAP|)", 360), use_container_width=True)
    with st.expander("Retrieval test details"):
        st.dataframe(load("eval_retrieval"), hide_index=True, use_container_width=True)
    with st.expander("Extraction test details"):
        st.dataframe(load("eval_extraction"), hide_index=True, use_container_width=True)
    with st.expander("RAG answer test details"):
        st.dataframe(load("eval_qa"), hide_index=True, use_container_width=True)
