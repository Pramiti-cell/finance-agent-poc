"""Specialist agent for USE CASE 3: salary hikes + new-joiner salary bands.

Question: "Should we cut hikes because of AI trends and risk attrition, or be liberal? How should new-joiner
bands move?"  ->  hike % per role family + new-joiner offer range per band.
"""
import time

import numpy as np
import pandas as pd

from finance_agent import agent_core, db, models, rules
from finance_agent.config import DECISION_QUARTER, HIKE_OPTIONS, ROLE_FAMILIES, USE_CASES

AGENT = "compensation"
N_SIMULATIONS = 500
BAND_HIRE_MIX = {1: 0.45, 2: 0.35, 3: 0.15, 4: 0.05, 5: 0.0}   # new joiners are mostly junior

SPECS = [
    {"name": "min_hike_pct", "question": "What is the minimum annual salary increase every role family must get (cost-of-living floor)?",
     "regex": r"minimum annual increase of (\d+(?:\.\d+)?)%"},
    {"name": "max_hike_pct", "question": "What is the maximum average salary increase a role family can get in one cycle (cap)?",
     "regex": r"average increase above (\d+(?:\.\d+)?)%"},
    {"name": "replacement_cost_factor", "scale": 0.01,
     "question": "What is the replacement cost of an employee who leaves, as a percentage of annual salary?",
     "regex": r"estimated at (\d+(?:\.\d+)?)% of annual salary"},
    {"name": "ebitda_floor_pct", "question": "What minimum EBITDA margin percentage has management guided to investors for FY27?",
     "regex": r"EBITDA margin of at least (\d+(?:\.\d+)?)%"},
    {"name": "min_compa_ratio_new_joiner", "question": "What compa-ratio range must new-joiner offers fall within?",
     "regex": r"between a compa-ratio of (\d\.\d+)"},
    {"name": "max_compa_ratio_new_joiner", "question": "What compa-ratio range must new-joiner offers fall within?",
     "regex": r"compa-ratio of \d\.\d+ and (\d\.\d+)"},
    {"name": "backfill_rate", "scale": 0.01, "keys": ROLE_FAMILIES,
     "question": "What percentage of leavers will be backfilled (replaced) in each role family because of AI automation?",
     "patterns": [r"(\d+)% of {key} leavers", r"{key} leavers will be backfilled at (\d+)%"],
     "default_pattern": r"other role families are backfilled at (\d+)%"},
    {"name": "midpoint_adjust_factor", "scale": 0.01, "keys": ["Very high", "High", "Moderate", "Declining"],
     "question": "By how much of the market movement are new-joiner band midpoints revised for each demand level?",
     "patterns": [r"(\d+)% of the market movement for {key} demand"]},
]


# ------------------------------------------------------------------------------------- tools
def fetch_data():
    budget = db.load("excel_budget")
    pnl = db.load("excel_pnl_quarterly")
    return {
        "budget_lakhs": float(budget[budget.Item.str.contains("Salary increase budget")].Value.iloc[0]),
        "annual_revenue_lakhs": float(pnl["Revenue (INR crore)"].tail(4).sum() * 100),
        "current_ebitda_margin_pct": float(pnl["EBITDA margin (%)"].iloc[-1]),
        "market": db.load("market_benchmark").set_index("role_family"),
        "workforce": db.load("current_workforce"),
        "bands": db.load("excel_salary_bands"),
        "hiring": db.load("excel_hiring_plan").set_index("role_family")["planned_hires_q1_fy27"],
    }


def simulate(workforce, params, seed=0):
    """Price every hike option for every role family with the attrition model + Monte Carlo."""
    rng = np.random.default_rng(seed)
    rows = []
    for fam, emp in workforce.groupby("role_family"):
        emp = emp.copy()
        emp["market_movement_pct"] = params["market_movement_pct"][fam]       # value read from the benchmark
        salary = emp["annual_salary_lakhs"].to_numpy()
        leaver_cost = salary * params["replacement_cost_factor"] * params["backfill_rate"][fam]
        for h in HIKE_OPTIONS:
            emp["last_hike_pct"] = h
            p = models.predict("attrition", emp)
            sim = (rng.random((N_SIMULATIONS, len(p))) < p) @ leaver_cost    # 500 possible futures
            hike_cost = float(salary.sum() * h / 100)
            rows.append({"role_family": fam, "hike_pct": h, "headcount": len(emp), "hike_cost_lakhs": hike_cost,
                         "expected_leavers": float(p.sum()), "predicted_attrition_rate": float(p.mean()),
                         "attrition_cost_lakhs": float(p @ leaver_cost),
                         "total_cost_lakhs": hike_cost + float(p @ leaver_cost),
                         "total_cost_p10": hike_cost + float(np.percentile(sim, 10)),
                         "total_cost_p90": hike_cost + float(np.percentile(sim, 90))})
    return pd.DataFrame(rows)


def optimise(scen, min_hike, max_hike, budget):
    """Cheapest total cost per family within floor/cap; if over budget, penalise hike spend until it fits."""
    allowed = scen[(scen.hike_pct >= min_hike) & (scen.hike_pct <= max_hike)]
    for lam in np.arange(0, 5.01, 0.02):
        score = allowed.total_cost_lakhs + lam * allowed.hike_cost_lakhs
        pick = allowed.loc[score.groupby(allowed.role_family).idxmin()]
        if pick.hike_cost_lakhs.sum() <= budget:
            return pick.reset_index(drop=True), float(lam)
    return allowed[allowed.hike_pct == min_hike].reset_index(drop=True), None


def new_joiner_bands(plan, params, data):
    """New-joiner offer ranges per band, and the salary-inversion risk they create for existing staff."""
    rows = []
    wf = data["workforce"]
    hike = plan.set_index("role_family").hike_pct
    for _, b in data["bands"].iterrows():
        fam, band = b.role_family, int(b.band)
        mk = data["market"].loc[fam]
        adj = float(mk.market_movement_pct) * params["midpoint_adjust_factor"][mk.demand_outlook]
        new_mid = b.midpoint_lakhs * (1 + adj / 100)
        offer_min = new_mid * params["min_compa_ratio_new_joiner"]
        emp = wf[(wf.role_family == fam) & (wf.band == band)]
        post_hike = emp.annual_salary_lakhs * (1 + hike[fam] / 100)
        hires = data["hiring"][fam] * BAND_HIRE_MIX[band]
        rows.append({"role_family": fam, "band": band, "demand_outlook": mk.demand_outlook,
                     "current_midpoint_lakhs": round(b.midpoint_lakhs, 2), "midpoint_adjust_pct": round(adj, 2),
                     "new_midpoint_lakhs": round(new_mid, 2), "offer_min_lakhs": round(offer_min, 2),
                     "offer_max_lakhs": round(new_mid * params["max_compa_ratio_new_joiner"], 2),
                     "existing_employees": len(emp),
                     "below_new_min": int((post_hike < offer_min).sum()),
                     "planned_hires": round(hires, 1),
                     "extra_cost_lakhs": round(hires * b.midpoint_lakhs * adj / 100, 2)})
    return pd.DataFrame(rows)


def build_facts(plan, bands, params, data):
    items, wf = [], data["workforce"]
    for _, r in plan.iterrows():
        f = r.role_family
        mk = data["market"].loc[f]
        emp = wf[wf.role_family == f]
        fb = bands[bands.role_family == f]
        items.append({
            "item": f, "hike_pct": r.hike_pct, "headcount": int(r.headcount),
            "market_movement_pct": float(mk.market_movement_pct), "demand_outlook": mk.demand_outlook,
            "gap": round(float(mk.market_movement_pct) - r.hike_pct, 1),
            "backfill_rate_pct": round(params["backfill_rate"][f] * 100),
            "predicted_attrition_rate": round(r.predicted_attrition_rate, 3),
            "predicted_attrition_pct": round(r.predicted_attrition_rate * 100, 1),
            "expected_leavers": round(r.expected_leavers, 1),
            "hike_cost_lakhs": round(r.hike_cost_lakhs, 1), "attrition_cost_lakhs": round(r.attrition_cost_lakhs, 1),
            "total_cost_lakhs": round(r.total_cost_lakhs, 1),
            "total_cost_range_lakhs": f"{r.total_cost_p10:.1f} to {r.total_cost_p90:.1f}",
            "high_performers_below_095": int(((emp.performance_rating >= 4) & (emp.compa_ratio < 0.95)).sum()),
            "midpoint_adjust_pct": float(fb.midpoint_adjust_pct.iloc[0]),
            "inversion_risk_pct": round(fb.below_new_min.sum() / max(fb.existing_employees.sum(), 1) * 100, 1),
            "new_joiner_extra_cost_lakhs": round(float(fb.extra_cost_lakhs.sum()), 1),
            "min_hike_pct": params["min_hike_pct"], "max_hike_pct": params["max_hike_pct"],
        })
    total_hike = round(float(plan.hike_cost_lakhs.sum()), 1)
    glob = {
        "decision_quarter": DECISION_QUARTER,
        "total_hike_cost_lakhs": total_hike, "budget_lakhs": round(data["budget_lakhs"], 1),
        "budget_used_pct": round(total_hike / data["budget_lakhs"] * 100, 1),
        "total_expected_leavers": round(float(plan.expected_leavers.sum()), 1),
        "total_attrition_cost_lakhs": round(float(plan.attrition_cost_lakhs.sum()), 1),
        "new_joiner_extra_cost_lakhs": round(float(bands.extra_cost_lakhs.sum()), 1),
        "current_ebitda_margin_pct": data["current_ebitda_margin_pct"],
        "projected_ebitda_margin_pct": round(data["current_ebitda_margin_pct"]
                                             - total_hike / data["annual_revenue_lakhs"] * 100, 2),
        "ebitda_floor_pct": params["ebitda_floor_pct"],
        "replacement_cost_pct_of_salary": round(params["replacement_cost_factor"] * 100),
        "annual_revenue_lakhs": data["annual_revenue_lakhs"],
    }
    return items, glob


def template_memo(items, glob, records, evidence_ids):
    c = lambda n: agent_core.cite(records, n)
    budget_id = next(i for i in evidence_ids if i.endswith("#Budget"))
    market_id = next(i for i in evidence_ids if i.startswith("Market_Salary"))
    lines = ["Recommendation"]
    for f in sorted(items, key=lambda x: -x["hike_pct"]):
        lines.append(f"- {f['item']}: {f['hike_pct']}% hike (market {f['market_movement_pct']}%, predicted attrition "
                     f"{f['predicted_attrition_pct']}%); new-joiner midpoint +{f['midpoint_adjust_pct']}%")
    lines += ["", "Why",
              f"- Total hike cost {glob['total_hike_cost_lakhs']} lakhs uses {glob['budget_used_pct']}% of the "
              f"{glob['budget_lakhs']} lakh budget [{budget_id}].",
              f"- Losing an employee costs about {glob['replacement_cost_pct_of_salary']}% of salary "
              f"[{c('replacement_cost_factor')}], so paying near market for high-demand skills is cheaper than "
              f"replacing them [{market_id}].",
              f"- Lower-demand roles get smaller hikes because not every leaver is backfilled [{c('backfill_rate')}].",
              f"- New-joiner midpoints follow the market only for in-demand roles [{c('midpoint_adjust_factor')}]; "
              f"this adds {glob['new_joiner_extra_cost_lakhs']} lakhs a year.",
              "", "Risks",
              f"- Projected EBITDA margin {glob['projected_ebitda_margin_pct']}% vs guidance "
              f"{glob['ebitda_floor_pct']}% [{c('ebitda_floor_pct')}].",
              f"- Expected leavers: {glob['total_expected_leavers']} across the business unit.",
              "", "Next steps",
              "- HR to review WARN findings; Finance to approve the pool; re-run next quarter with fresh data."]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- the agent loop
def run(trace, context=None):
    params, records = agent_core.extract_all(AGENT, SPECS, trace)

    t = time.time()
    data = fetch_data()
    if (context or {}).get("hike_budget_lakhs"):            # what-if override from the decision agent
        data["budget_lakhs"] = float(context["hike_budget_lakhs"])
    params["market_movement_pct"] = data["market"].market_movement_pct.to_dict()
    trace.log(AGENT, "Fetch budget, P&L, market, workforce", "SQL warehouse",
              f"budget={data['budget_lakhs']:.0f} lakhs, employees={len(data['workforce'])}", t)

    t = time.time()
    scen = simulate(data["workforce"], params)
    trace.log(AGENT, "Simulate hike scenarios", "XGBoost + Monte Carlo", f"{len(scen)} scenarios priced", t)

    budget = data["budget_lakhs"]
    for attempt in range(1, 4):                       # plan -> check rules -> re-plan if a BLOCK fires
        t = time.time()
        plan, lam = optimise(scen, params["min_hike_pct"], params["max_hike_pct"], budget)
        bands = new_joiner_bands(plan, params, data)
        items, glob = build_facts(plan, bands, params, data)
        trace.log(AGENT, f"Optimise hikes + bands (attempt {attempt})", "cost minimiser",
                  f"hike cost {glob['total_hike_cost_lakhs']:.0f} / budget {glob['budget_lakhs']:.0f} lakhs", t)
        t = time.time()
        findings = rules.evaluate(AGENT, items, glob)
        blocks = [f for f in findings if f["severity"] == "BLOCK"]
        trace.log(AGENT, "Check business rules", "rules engine (Drools-style)",
                  f"{len(blocks)} BLOCK, {sum(f['severity'] == 'WARN' for f in findings)} WARN", t)
        if not blocks:
            break
        budget *= 0.97                                 # reflection: tighten and re-plan

    evidence = agent_core.evidence_for(records, [
        ("salary increase budget Q1 FY27", "Finance_Plan_FY27.xlsx"),
        ("expected market salary movement and demand outlook by role family", "Market_Salary_Benchmark_2026.pdf")])
    memo = agent_core.write_memo(AGENT, USE_CASES[AGENT],
                                 {"overall": glob, "by_role_family": items, "rule_findings": [f["message"] for f in findings]},
                                 evidence, template_memo(items, glob, records, list(evidence)), trace)
    return {"agent": AGENT, "params": params, "records": records, "items": items, "summary": glob,
            "findings": findings, "memo": memo,
            "tables": {"comp_scenarios": scen, "comp_recommendation": pd.DataFrame(items),
                       "comp_summary": pd.DataFrame([glob]), "comp_new_joiner_bands": bands}}
