"""The SUPERVISOR agent: orchestrates the three specialist agents and writes the executive summary.

Multi-agent pattern (supervisor / worker):
    supervisor ──► compensation agent  (use case 3: hikes + new-joiner bands)
               ──► sourcing agent      (use case 1: insource vs outsource)   <- receives the hikes as input
               ──► competency agent    (use case 2: learning investment)
               ──► portfolio check     (all three together vs EBITDA guidance)  -> executive memo

Hand-off example: the sourcing agent needs next quarter's in-house cost, which depends on the hikes the
compensation agent just recommended. The supervisor passes that result along - agents collaborating.
"""
import json
import time
from datetime import datetime

import pandas as pd

from finance_agent import agent_core, db, llm, rules
from finance_agent.agents import compensation, competency, sourcing
from finance_agent.config import DECISION_QUARTER

AGENT = "supervisor"
EXEC_DECISION = (f"Portfolio investment plan for {DECISION_QUARTER}: salary hikes and bands, sourcing mix, and "
                 "competency investment - and their combined effect on EBITDA.")


def portfolio_facts(comp, src, skl):
    c, s, k = comp["summary"], src["summary"], skl["summary"]
    extra_cost = (c["total_hike_cost_lakhs"] + c["new_joiner_extra_cost_lakhs"] - s["total_saving_lakhs"]
                  + 4 * (k["total_spend_lakhs"] - k["last_quarter_total_lakhs"]))     # annualised change vs today
    return {
        "decision_quarter": DECISION_QUARTER,
        "salary_hike_cost_lakhs": c["total_hike_cost_lakhs"],
        "new_joiner_band_cost_lakhs": c["new_joiner_extra_cost_lakhs"],
        "sourcing_saving_lakhs": s["total_saving_lakhs"],
        "funded_share_pct": round(s["total_saving_lakhs"] / c["total_hike_cost_lakhs"] * 100, 1),
        "learning_spend_lakhs": k["total_spend_lakhs"],
        "learning_change_annualised_lakhs": round(4 * (k["total_spend_lakhs"] - k["last_quarter_total_lakhs"]), 1),
        "learning_expected_return_lakhs": k["expected_return_lakhs"],
        "net_annual_cost_change_lakhs": round(extra_cost, 1),
        "current_ebitda_margin_pct": c["current_ebitda_margin_pct"],
        "projected_ebitda_margin_pct": round(c["current_ebitda_margin_pct"] - extra_cost / c["annual_revenue_lakhs"] * 100, 2),
        "ebitda_floor_pct": c["ebitda_floor_pct"],
        "expected_leavers": c["total_expected_leavers"],
    }


def template_memo(p, comp, src, skl):
    top_hike = max(comp["items"], key=lambda x: x["hike_pct"])
    low_hike = min(comp["items"], key=lambda x: x["hike_pct"])
    moves = [f"{i['item']} ({i['current_share_pct']}% -> {i['recommended_share_pct']}%)" for i in src["items"]
             if i["direction"] != "hold"]
    grow = [i["item"] for i in skl["items"] if i["decision"] == "INCREASE"]
    cut = [i["item"] for i in skl["items"] if i["decision"] == "DECREASE"]
    ebitda_id = agent_core.cite(comp["records"], "ebitda_floor_pct")
    return "\n".join([
        "Recommendation",
        f"- People: differentiated hikes from {low_hike['hike_pct']}% ({low_hike['item']}) to {top_hike['hike_pct']}% "
        f"({top_hike['item']}); total {p['salary_hike_cost_lakhs']} lakhs, plus {p['new_joiner_band_cost_lakhs']} lakhs "
        "for new-joiner bands.",
        f"- Sourcing: rebalance {', '.join(moves) or 'no role family'}, saving {p['sourcing_saving_lakhs']} lakhs a year.",
        f"- Competency: invest more in {', '.join(grow) or 'no area'}; reduce {', '.join(cut) or 'no area'}; "
        f"{p['learning_spend_lakhs']} lakhs this quarter for an expected {p['learning_expected_return_lakhs']} lakhs uplift.",
        "", "Why",
        f"- Sourcing savings fund {p['funded_share_pct']}% of the hike cost, so the business pays for retaining critical talent.",
        "", "Risks",
        f"- Combined, the plans take EBITDA margin from {p['current_ebitda_margin_pct']}% to "
        f"{p['projected_ebitda_margin_pct']}% against guidance of {p['ebitda_floor_pct']}% [{ebitda_id}].",
        f"- Expected leavers: {p['expected_leavers']}.",
        "", "Next steps",
        "- CFO to approve the three plans; HR, Procurement and L&D to execute; agents re-run next quarter."])


def run_all(overrides=None, save=True, quiet=False):
    """overrides: optional what-if inputs, e.g. {"hike_budget_lakhs": 1300, "ld_budget_lakhs": 200}.
    save=False runs a what-if without overwriting the official plan in the warehouse."""
    overrides = overrides or {}
    trace, run_id = agent_core.Trace(quiet), datetime.now().strftime("%Y%m%d-%H%M%S")
    if not quiet:
        print(f"SUPERVISOR: planning {DECISION_QUARTER} investments | LLM: {llm.provider()} / {llm.model_name()}\n")

    t = time.time()
    trace.log(AGENT, "Plan: delegate to 3 specialist agents", "planner",
              "compensation -> sourcing (needs hikes) -> competency -> portfolio check", t)
    comp = compensation.run(trace, overrides)
    hikes = {i["item"]: i["hike_pct"] for i in comp["items"]}
    t = time.time()
    trace.log(AGENT, "Hand-off: hikes to sourcing agent", "shared context", json.dumps(hikes), t)
    src = sourcing.run(trace, {"hike_pct_by_family": hikes})
    skl = competency.run(trace, overrides)

    t = time.time()
    p = portfolio_facts(comp, src, skl)
    findings = rules.evaluate("portfolio", [], p)
    trace.log(AGENT, "Portfolio check (all plans together)", "rules engine",
              f"projected EBITDA {p['projected_ebitda_margin_pct']}% vs floor {p['ebitda_floor_pct']}%", t)

    evidence = {}
    for r in (comp, src, skl):
        evidence.update({e["id"]: e for e in json.loads(r["memo"]["evidence"])})
    facts = {"portfolio": p, "compensation": comp["summary"], "sourcing": src["summary"], "competency": skl["summary"],
             "hikes_by_role_family": {i["item"]: i["hike_pct"] for i in comp["items"]},
             "sourcing_moves": {i["item"]: f"{i['current_share_pct']}% -> {i['recommended_share_pct']}%" for i in src["items"]},
             "learning_decisions": {i["item"]: f"{i['decision']} to {i['recommended_spend_lakhs']} lakhs" for i in skl["items"]},
             "rule_findings": [f["message"] for f in findings]}
    memo = agent_core.write_memo(AGENT, EXEC_DECISION, facts, evidence, template_memo(p, comp, src, skl), trace)

    results = (comp, src, skl)
    if not save:
        return {"portfolio": p, "compensation": comp, "sourcing": src, "competency": skl, "findings": findings}

    # ---- save everything to the warehouse (the dashboard reads these tables)
    for r in results:
        for name, df in r["tables"].items():
            db.save(df.assign(run_id=run_id), name)
    db.save(pd.DataFrame([p]).assign(run_id=run_id), "portfolio_summary")
    records = [rec | {"agent": r["agent"], "value": json.dumps(rec["value"]) if isinstance(rec["value"], dict) else rec["value"]}
               for r in results for rec in r["records"]]
    db.save(pd.DataFrame(records).assign(run_id=run_id), "agent_extracted_params")
    all_findings = [f for r in results for f in r["findings"]] + [f | {"agent": "portfolio"} for f in findings]
    db.save(pd.DataFrame(all_findings or [{"rule_id": None}]).assign(run_id=run_id), "rule_findings")
    db.save(pd.DataFrame(trace.steps).assign(run_id=run_id), "agent_trace")
    db.save(pd.DataFrame([r["memo"] for r in results] + [memo]).assign(run_id=run_id), "memo")
    return memo["memo"], p
