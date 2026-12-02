"""Specialist agent for USE CASE 2: competency development investment.

Question: "Should we invest more in future technology skills, or play conservative for current business?"
The agent prices every spend level per skill area with the training-return model, simulates demand uncertainty,
then compares three strategies (conservative / balanced / future-ready) and recommends one allocation.
"""
import time

import numpy as np
import pandas as pd

from finance_agent import agent_core, db, models, rules
from finance_agent.config import CURRENT_BUSINESS_SKILLS, OUR_BU, SKILL_AREAS, TRAINING_SPEND_OPTIONS, USE_CASES

AGENT = "competency"
N_SIMULATIONS = 300
STEP = 5   # lakhs - the budget is allocated in steps of 5 lakhs

SPECS = [
    {"name": "min_current_business_share", "scale": 0.01,
     "question": "What minimum share of the learning budget must go to skills that serve current business?",
     "regex": r"At least (\d+)% of the quarterly learning budget"},
    {"name": "max_single_area_share", "scale": 0.01,
     "question": "What is the maximum share of the learning budget any single skill area may receive?",
     "regex": r"more than (\d+)% of the quarterly learning budget"},
    {"name": "payback_quarters", "question": "Within how many quarters must training programmes pay back?",
     "regex": r"pay back within (\d+) quarters"},
]


def fetch_data():
    budget = db.load("excel_budget")
    hist = db.load("excel_training_history")
    last = hist[(hist.business_unit == OUR_BU) & (hist.quarter == hist.quarter.iloc[-1])].set_index("skill_area")
    return {"budget_lakhs": float(budget[budget.Item.str.contains("Learning")].Value.iloc[0]),
            "last_spend": last.spend_lakhs.to_dict(),
            "demand": db.load("skill_demand_outlook").set_index("skill_area").demand_growth_pct.to_dict()}


def simulate(data, seed=0):
    """Expected 4-quarter margin uplift for every (skill area, spend) + Monte Carlo over demand uncertainty."""
    rng = np.random.default_rng(seed)
    rows, draws = [], {}
    for area in SKILL_AREAS:
        d = data["demand"][area]
        demand_draws = d + rng.normal(0, max(3.0, 0.3 * abs(d)), N_SIMULATIONS)   # the future is uncertain
        grid = pd.DataFrame({"skill_area": area, "spend_lakhs": np.repeat(TRAINING_SPEND_OPTIONS, N_SIMULATIONS),
                             "demand_growth_pct": np.tile(demand_draws, len(TRAINING_SPEND_OPTIONS))})
        ret = np.clip(models.predict("training", grid), 0, None).reshape(len(TRAINING_SPEND_OPTIONS), N_SIMULATIONS)
        ret[0] = 0                                                                # no spend -> no uplift
        expected = np.clip(models.predict("training", pd.DataFrame(
            {"skill_area": area, "spend_lakhs": TRAINING_SPEND_OPTIONS, "demand_growth_pct": d})), 0, None)
        expected[0] = 0
        for i, s in enumerate(TRAINING_SPEND_OPTIONS):
            draws[(area, s)] = ret[i]
            rows.append({"skill_area": area, "spend_lakhs": s, "demand_growth_pct": d,
                         "expected_return_lakhs": float(expected[i]),
                         "return_p10": float(np.percentile(ret[i], 10)), "return_p90": float(np.percentile(ret[i], 90)),
                         "roi_pct": (float(expected[i]) / s - 1) * 100 if s else None})
    return pd.DataFrame(rows), draws


def allocate(scen, budget, min_cb_share, max_area_share, mode):
    """Greedy allocation: put the next 5 lakhs where it earns the most, within policy.

    mode = "conservative" (protect current business, spend cautiously)
           "balanced"     (policy limits, only spend that pays back)
           "future_ready" (policy minimum for current business, everything else to growth skills by demand)
    """
    ret = scen.set_index(["skill_area", "spend_lakhs"]).expected_return_lakhs
    cap = min(max_area_share * budget, max(TRAINING_SPEND_OPTIONS))
    alloc = {a: 0 for a in SKILL_AREAS}

    def best_move(areas, room):
        """For each area, look ahead to every higher spend level that fits; score = net gain per extra lakh.
        Looking ahead (not just +5) matters because tree models give step-shaped return curves."""
        moves = []
        for a in areas:
            for s in TRAINING_SPEND_OPTIONS:
                extra = s - alloc[a]
                if 0 < extra <= room + 1e-9 and s <= cap + 1e-9:
                    moves.append(((ret[(a, s)] - ret[(a, alloc[a])] - extra) / extra, a, s))
        return max(moves) if moves else None

    # phase 1: meet the current-business minimum first
    min_cb = (0.70 if mode == "conservative" else min_cb_share) * budget
    while True:
        need = min_cb - sum(alloc[a] for a in CURRENT_BUSINESS_SKILLS)
        move = best_move(CURRENT_BUSINESS_SKILLS, need) if need >= STEP - 1e-9 else None
        if not move:
            break
        alloc[move[1]] = move[2]

    if mode == "future_ready":   # trend-chasing: split the rest across growth skills by demand growth
        growth = {a: max(scen[scen.skill_area == a].demand_growth_pct.iloc[0], 0) for a in SKILL_AREAS
                  if a not in CURRENT_BUSINESS_SKILLS}
        rest = budget - sum(alloc.values())
        for a, g in growth.items():
            alloc[a] = min(cap, STEP * int(rest * g / sum(growth.values()) // STEP))
        return alloc

    # phase 2: keep adding 5 lakhs to the best area while it pays back (and within the spend ceiling)
    ceiling = budget * (0.8 if mode == "conservative" else 1.0)
    while True:
        move = best_move(SKILL_AREAS, ceiling - sum(alloc.values()))
        if not move or move[0] <= 0:          # stop when no extra spend pays back
            break
        alloc[move[1]] = move[2]
    return alloc


def evaluate_strategy(name, alloc, scen, draws):
    ret = scen.set_index(["skill_area", "spend_lakhs"]).expected_return_lakhs
    spend = sum(alloc.values())
    sims = sum(draws[(a, s)] for a, s in alloc.items())
    exp = sum(ret[(a, s)] for a, s in alloc.items())
    return {"strategy": name, "total_spend_lakhs": spend,
            "current_business_share_pct": round(sum(alloc[a] for a in CURRENT_BUSINESS_SKILLS) / spend * 100, 1) if spend else 0,
            "expected_return_lakhs": round(exp, 1), "expected_net_gain_lakhs": round(exp - spend, 1),
            "net_gain_p10_lakhs": round(float(np.percentile(sims, 10)) - spend, 1),
            "net_gain_p90_lakhs": round(float(np.percentile(sims, 90)) - spend, 1),
            "roi_pct": round((exp / spend - 1) * 100, 1) if spend else 0,
            **{f"spend::{a}": alloc[a] for a in SKILL_AREAS}}


def build_facts(alloc, scen, data, params, strategies):
    ret = scen.set_index(["skill_area", "spend_lakhs"])
    budget, items = data["budget_lakhs"], []
    for a in SKILL_AREAS:
        s, last = alloc[a], data["last_spend"][a]
        r = ret.loc[(a, s)]
        change = (s - last) / last * 100 if last else 0
        items.append({"item": a, "skill_type": "current business" if a in CURRENT_BUSINESS_SKILLS else "future growth",
                      "demand_growth_pct": data["demand"][a], "last_quarter_spend_lakhs": round(last, 1),
                      "recommended_spend_lakhs": s, "change_pct": round(change, 1),
                      "decision": "INCREASE" if change > 10 else ("DECREASE" if change < -10 else "HOLD"),
                      "share_of_budget_pct": round(s / budget * 100, 1),
                      "expected_return_lakhs": round(r.expected_return_lakhs, 1),
                      "return_range_lakhs": f"{r.return_p10:.1f} to {r.return_p90:.1f}",
                      "roi_pct": round(r.roi_pct, 1) + 0.0 if s else 0.0,
                      "max_single_area_share_pct": round(params["max_single_area_share"] * 100),
                      "payback_quarters": int(params["payback_quarters"])})
    total = sum(alloc.values())
    rec = next(s for s in strategies if s["strategy"].startswith("Balanced"))
    glob = {"budget_lakhs": round(budget, 1), "total_spend_lakhs": total,
            "last_quarter_total_lakhs": round(sum(data["last_spend"].values()), 1),
            "unspent_lakhs": round(budget - total, 1),
            "current_business_share_pct": round(sum(alloc[a] for a in CURRENT_BUSINESS_SKILLS) / total * 100, 1),
            "min_current_business_share_pct": round(params["min_current_business_share"] * 100),
            "expected_return_lakhs": rec["expected_return_lakhs"], "expected_net_gain_lakhs": rec["expected_net_gain_lakhs"],
            "roi_pct": rec["roi_pct"], "payback_quarters": int(params["payback_quarters"])}
    return items, glob


def template_memo(items, glob, strategies, records, evidence_ids):
    c = lambda n: agent_core.cite(records, n)
    deck = next((i for i in evidence_ids if i.startswith("Investor_Presentation")), c("payback_quarters"))
    lines = ["Recommendation", "- Balanced strategy: invest in growth skills where they pay back, protect current business."]
    for f in sorted(items, key=lambda x: -x["recommended_spend_lakhs"]):
        lines.append(f"- {f['item']}: {f['decision']} to {f['recommended_spend_lakhs']} lakhs (last quarter "
                     f"{f['last_quarter_spend_lakhs']}; demand {f['demand_growth_pct']}%, ROI {f['roi_pct']}%)")
    lines += ["", "Why",
              f"- Expected 4-quarter margin uplift {glob['expected_return_lakhs']} lakhs on {glob['total_spend_lakhs']} lakhs "
              f"spent (ROI {glob['roi_pct']}%), using demand growth from the investor deck [{deck}].",
              f"- {glob['current_business_share_pct']}% stays on current-business skills, above the "
              f"{glob['min_current_business_share_pct']}% policy minimum [{c('min_current_business_share')}]; no area "
              f"exceeds the concentration limit [{c('max_single_area_share')}].",
              "- Strategy comparison (expected net gain, P10 to P90):"]
    for s in strategies:
        lines.append(f"  - {s['strategy']}: {s['expected_net_gain_lakhs']} lakhs ({s['net_gain_p10_lakhs']} to "
                     f"{s['net_gain_p90_lakhs']})")
    lines += ["", "Risks",
              f"- Programmes must pay back within {glob['payback_quarters']} quarters [{c('payback_quarters')}]; "
              "returns depend on the demand forecast holding.",
              "", "Next steps", "- L&D to launch the funded programmes; Finance to track margin uplift each quarter."]
    return "\n".join(lines)


def run(trace, context=None):
    params, records = agent_core.extract_all(AGENT, SPECS, trace)

    t = time.time()
    data = fetch_data()
    if (context or {}).get("ld_budget_lakhs"):              # what-if override from the decision agent
        data["budget_lakhs"] = float(context["ld_budget_lakhs"])
    trace.log(AGENT, "Fetch budget, last spend, demand outlook", "SQL warehouse",
              f"budget={data['budget_lakhs']:.0f} lakhs, demand from investor deck table", t)

    t = time.time()
    scen, draws = simulate(data)
    trace.log(AGENT, "Simulate spend levels", "XGBoost + Monte Carlo", f"{len(scen)} scenarios x {N_SIMULATIONS} demand futures", t)

    t = time.time()
    args = (scen, data["budget_lakhs"], params["min_current_business_share"], params["max_single_area_share"])
    allocs = {"Conservative (protect current business)": allocate(*args, "conservative"),
              "Balanced (recommended)": allocate(*args, "balanced"),
              "Future-ready (follow the trend)": allocate(*args, "future_ready")}
    strategies = [evaluate_strategy(n, a, scen, draws) for n, a in allocs.items()]
    alloc = allocs["Balanced (recommended)"]
    items, glob = build_facts(alloc, scen, data, params, strategies)
    trace.log(AGENT, "Compare 3 strategies, pick one", "greedy optimiser",
              ", ".join(f"{s['strategy'].split()[0]}={s['expected_net_gain_lakhs']}" for s in strategies), t)

    t = time.time()
    findings = rules.evaluate(AGENT, items, glob)
    trace.log(AGENT, "Check business rules", "rules engine (Drools-style)",
              f"{sum(f['severity'] == 'BLOCK' for f in findings)} BLOCK, {sum(f['severity'] == 'WARN' for f in findings)} WARN", t)

    evidence = agent_core.evidence_for(records, [
        ("technology demand outlook for the next 4 quarters", "Investor_Presentation_Q4_FY26.pptx"),
        ("learning and development budget Q1 FY27", "Finance_Plan_FY27.xlsx")])
    strat_facts = [{k: v for k, v in s.items() if not k.startswith("spend::")} for s in strategies]
    memo = agent_core.write_memo(AGENT, USE_CASES[AGENT],
                                 {"overall": glob, "by_skill_area": items, "strategies": strat_facts,
                                  "rule_findings": [f["message"] for f in findings]},
                                 evidence, template_memo(items, glob, strat_facts, records, list(evidence)), trace)
    return {"agent": AGENT, "params": params, "records": records, "items": items, "summary": glob,
            "findings": findings, "memo": memo,
            "tables": {"skl_scenarios": scen, "skl_recommendation": pd.DataFrame(items),
                       "skl_strategies": pd.DataFrame(strategies), "skl_summary": pd.DataFrame([glob])}}
