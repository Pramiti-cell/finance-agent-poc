"""Specialist agent for USE CASE 1: insourcing vs outsourcing across the portfolio of role families.

Question: "What share of each role family's capacity should we outsource next quarter?"
Trade-off per role family: vendor rates vs in-house cost (after this quarter's salary hikes and AI productivity
gains) vs delivery quality (more outsourcing -> lower quality for IP-critical work -> rework cost).
"""
import time

import numpy as np
import pandas as pd

from finance_agent import agent_core, db, models, rules
from finance_agent.config import OUR_BU, OUTSOURCE_OPTIONS, ROLE_FAMILIES, USE_CASES

AGENT = "sourcing"
N_SIMULATIONS = 300

SPECS = [
    {"name": "max_outsource_share", "scale": 0.01, "keys": ROLE_FAMILIES, "k": 4,
     "question": "What is the maximum share of each role family's capacity that may be outsourced?",
     "patterns": [r"maximum of (\d+)% of {key} capacity"]},
    {"name": "max_quarterly_shift_pp", "question": "By how many percentage points may the outsourcing share change in one quarter?",
     "regex": r"more than (\d+) percentage points"},
    {"name": "rework_cost_factor", "scale": 0.01, "question": "How is rework costed for work that failed quality checks?",
     "regex": r"rework is costed at (\d+)%"},
    {"name": "min_quality_score", "question": "What minimum delivery quality score must every delivery stream maintain?",
     "regex": r"minimum delivery quality score of (\d+)"},
    {"name": "ai_productivity_gain", "scale": 0.01, "keys": ROLE_FAMILIES, "default_value": 0.0,
     "question": "By how much will AI-assisted tools reduce in-house effort in each role family?",
     "patterns": [r"(\d+)% in {key}"]},
]


def fetch_data():
    hist = db.load("excel_sourcing_history")
    now = hist[(hist.business_unit == OUR_BU) & (hist.quarter == hist.quarter.iloc[-1])].set_index("role_family")
    return {"current": now, "vendor_increase": db.load("vendor_rate_outlook").set_index("role_family")
            ["vendor_rate_increase_pct"].to_dict()}


def simulate(data, params, hikes, model_mae, seed=0):
    """Cost every outsourcing share for every role family, next quarter's prices, with quality risk."""
    rng = np.random.default_rng(seed)
    rows = []
    for fam in ROLE_FAMILIES:
        cur = data["current"].loc[fam]
        inhouse = cur.inhouse_cost_per_fte_lakhs * (1 + hikes.get(fam, 0) / 100) * (1 - params["ai_productivity_gain"][fam])
        vendor = cur.vendor_cost_per_fte_lakhs * (1 + data["vendor_increase"][fam] / 100)
        grid = pd.DataFrame({"role_family": fam, "outsource_share": OUTSOURCE_OPTIONS})
        grid["change_in_share_pp"] = (grid.outsource_share - cur.outsource_share) * 100
        quality = np.clip(models.predict("sourcing", grid), 0, 100)
        for (_, g), q in zip(grid.iterrows(), quality):
            s = g.outsource_share
            delivery = cur.capacity_fte * ((1 - s) * inhouse + s * vendor)
            sims = np.clip(q + rng.normal(0, model_mae * 1.25, N_SIMULATIONS), 0, 100)   # quality uncertainty
            rework = delivery * params["rework_cost_factor"] * (100 - sims) / 100
            rows.append({"role_family": fam, "outsource_share": s, "change_in_share_pp": round(g.change_in_share_pp, 1),
                         "current_share": cur.outsource_share, "predicted_quality": float(q),
                         "inhouse_cost_per_fte": inhouse, "vendor_cost_per_fte": vendor,
                         "delivery_cost_lakhs": delivery, "vendor_spend_lakhs": cur.capacity_fte * s * vendor,
                         "rework_cost_lakhs": float(rework.mean()),
                         "total_cost_lakhs": delivery + float(rework.mean()),
                         "total_cost_p10": delivery + float(np.percentile(rework, 10)),
                         "total_cost_p90": delivery + float(np.percentile(rework, 90))})
    return pd.DataFrame(rows)


def optimise(scen, params):
    """Per role family: cheapest share within the IP limit, the pace-of-change limit and the quality floor."""
    picks = []
    for fam, s in scen.groupby("role_family"):
        ok = s[(s.outsource_share <= params["max_outsource_share"][fam] + 1e-9)
               & (s.change_in_share_pp.abs() <= params["max_quarterly_shift_pp"] + 1e-9)]
        good = ok[ok.predicted_quality >= params["min_quality_score"]]
        pick = (good if len(good) else ok).sort_values("total_cost_lakhs").iloc[0]
        unconstrained = s[s.outsource_share <= params["max_outsource_share"][fam] + 1e-9]
        unconstrained = unconstrained[unconstrained.predicted_quality >= params["min_quality_score"]]
        best_any = unconstrained.sort_values("total_cost_lakhs").iloc[0] if len(unconstrained) else pick
        picks.append(pick.to_dict() | {"wants_more_shift": bool(abs(best_any.outsource_share - pick.outsource_share) > 1e-9)})
    return pd.DataFrame(picks)


def build_facts(plan, scen, params):
    items = []
    for _, r in plan.iterrows():
        f = r.role_family
        now = scen[(scen.role_family == f) & np.isclose(scen.outsource_share, r.current_share, atol=0.026)]
        now = now.iloc[(now.outsource_share - r.current_share).abs().argsort()].iloc[0]
        items.append({
            "item": f, "current_share_pct": round(r.current_share * 100), "recommended_share_pct": round(r.outsource_share * 100),
            "change_pp": round(r.change_in_share_pp, 1), "abs_change_pp": abs(round(r.change_in_share_pp, 1)),
            "direction": "outsource more" if r.change_in_share_pp > 0.5 else ("insource more" if r.change_in_share_pp < -0.5 else "hold"),
            "predicted_quality": round(r.predicted_quality, 1), "quality_at_current_mix": round(now.predicted_quality, 1),
            "inhouse_cost_per_fte_lakhs": round(r.inhouse_cost_per_fte, 1), "vendor_cost_per_fte_lakhs": round(r.vendor_cost_per_fte, 1),
            "ai_productivity_gain_pct": round(params["ai_productivity_gain"][f] * 100),
            "total_cost_lakhs": round(r.total_cost_lakhs, 1), "cost_at_current_mix_lakhs": round(now.total_cost_lakhs, 1),
            "saving_lakhs": round(now.total_cost_lakhs - r.total_cost_lakhs, 1),
            "total_cost_range_lakhs": f"{r.total_cost_p10:.1f} to {r.total_cost_p90:.1f}",
            "vendor_spend_change_lakhs": round(r.vendor_spend_lakhs - now.vendor_spend_lakhs, 1),
            "max_share_pct": round(params["max_outsource_share"][f] * 100), "max_shift_pp": params["max_quarterly_shift_pp"],
            "min_quality_score": params["min_quality_score"],
            "at_shift_limit": bool(abs(abs(r.change_in_share_pp) - params["max_quarterly_shift_pp"]) < 0.6),
            "wants_more_shift": bool(r.wants_more_shift),
        })
    df = pd.DataFrame(items)
    glob = {"total_cost_now_lakhs": round(df.cost_at_current_mix_lakhs.sum(), 1),
            "total_cost_recommended_lakhs": round(df.total_cost_lakhs.sum(), 1),
            "total_saving_lakhs": round(df.saving_lakhs.sum(), 1),
            "vendor_spend_change_lakhs": round(df.vendor_spend_change_lakhs.sum(), 1),
            "families_outsourcing_more": int((df.direction == "outsource more").sum()),
            "families_insourcing_more": int((df.direction == "insource more").sum()),
            "rework_cost_pct": round(params["rework_cost_factor"] * 100)}
    return items, glob


def template_memo(items, glob, records, evidence_ids):
    c = lambda n: agent_core.cite(records, n)
    vendor_id = next((i for i in evidence_ids if i.startswith("Market_Salary")), c("max_outsource_share"))
    lines = ["Recommendation"]
    for f in items:
        lines.append(f"- {f['item']}: {f['direction']} - outsourced share {f['current_share_pct']}% -> "
                     f"{f['recommended_share_pct']}% (predicted quality {f['predicted_quality']}, saving {f['saving_lakhs']} lakhs)")
    lines += ["", "Why",
              f"- Total sourcing cost falls from {glob['total_cost_now_lakhs']} to {glob['total_cost_recommended_lakhs']} "
              f"lakhs a year, a saving of {glob['total_saving_lakhs']} lakhs.",
              f"- AI tools cut in-house effort in some roles [{c('ai_productivity_gain')}], while vendor rates rise "
              f"fastest for scarce AI skills [{vendor_id}].",
              f"- IP-critical work stays in-house within policy limits [{c('max_outsource_share')}].",
              "", "Risks",
              f"- Quality must stay above {items[0]['min_quality_score']} [{c('min_quality_score')}]; rework is costed "
              f"at {glob['rework_cost_pct']}% of delivery cost [{c('rework_cost_factor')}].",
              f"- Moves are capped at {items[0]['max_shift_pp']} percentage points a quarter [{c('max_quarterly_shift_pp')}].",
              "", "Next steps",
              "- Procurement to re-tender vendor contracts for families moving to partners; HR to plan in-house moves."]
    return "\n".join(lines)


def run(trace, context=None):
    hikes = (context or {}).get("hike_pct_by_family", {})
    params, records = agent_core.extract_all(AGENT, SPECS, trace)

    t = time.time()
    data = fetch_data()
    mae = float(db.load("model_metrics").set_index("model").loc["sourcing", "mae"])
    trace.log(AGENT, "Fetch current mix, costs, vendor rates", "SQL warehouse",
              f"{len(data['current'])} role families; using hikes from compensation agent: {bool(hikes)}", t)

    t = time.time()
    scen = simulate(data, params, hikes, mae)
    trace.log(AGENT, "Simulate sourcing mixes", "XGBoost + Monte Carlo", f"{len(scen)} scenarios priced", t)

    t = time.time()
    plan = optimise(scen, params)
    items, glob = build_facts(plan, scen, params)
    trace.log(AGENT, "Optimise mix per role family", "cost minimiser",
              f"saving {glob['total_saving_lakhs']} lakhs/yr vs current mix", t)

    t = time.time()
    findings = rules.evaluate(AGENT, items, glob)
    trace.log(AGENT, "Check business rules", "rules engine (Drools-style)",
              f"{sum(f['severity'] == 'BLOCK' for f in findings)} BLOCK, {sum(f['severity'] == 'WARN' for f in findings)} WARN", t)

    evidence = agent_core.evidence_for(records, [
        ("expected increase in IT services vendor rates by role family", "Market_Salary_Benchmark_2026.pdf")])
    memo = agent_core.write_memo(AGENT, USE_CASES[AGENT],
                                 {"overall": glob, "by_role_family": items, "rule_findings": [f["message"] for f in findings]},
                                 evidence, template_memo(items, glob, records, list(evidence)), trace)
    return {"agent": AGENT, "params": params, "records": records, "items": items, "summary": glob,
            "findings": findings, "memo": memo,
            "tables": {"src_scenarios": scen, "src_recommendation": pd.DataFrame(items), "src_summary": pd.DataFrame([glob])}}
