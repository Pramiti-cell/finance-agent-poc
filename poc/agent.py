"""The AI agent: plans the work, calls tools, checks its own output, and writes a recommendation.

This is a *plan-and-execute* agent with a fixed, auditable plan (what most enterprise "agentic workflows"
look like in finance, where every step must be explainable). The LLM is used where language understanding
is needed (reading policies, writing the memo). Numbers come from tools (SQL, ML, rules), never the LLM's guess.

    PLAN -> 1 read policies (RAG + LLM extraction + grounding check)
         -> 2 fetch structured data (budget, market, workforce)
         -> 3 simulate scenarios (XGBoost + Monte Carlo)
         -> 4 optimise within limits
         -> 5 check business rules (rules engine) -> if a BLOCK fires: adjust and retry (reflection loop)
         -> 6 write CFO memo with citations (LLM)
         -> 7 self-check memo for hallucinations
"""
import json
import re
import time
from datetime import datetime

import pandas as pd

from poc import db, guardrails, llm, retriever, rules, simulator
from poc.config import DECISION_QUARTER, ROLE_FAMILIES, USE_CASE

# What the agent must learn from the unstructured documents ------------------------------------
PARAM_SPECS = [
    {"name": "min_hike_pct", "scale": 1,
     "question": "What is the minimum annual salary increase every role family must get (cost-of-living floor)?",
     "regex": r"minimum annual increase of (\d+(?:\.\d+)?)%"},
    {"name": "max_hike_pct", "scale": 1,
     "question": "What is the maximum average salary increase a role family can get in one cycle (cap)?",
     "regex": r"average increase above (\d+(?:\.\d+)?)%"},
    {"name": "replacement_cost_factor", "scale": 0.01,
     "question": "What is the replacement cost of an employee who leaves, as a percentage of annual salary?",
     "regex": r"estimated at (\d+(?:\.\d+)?)% of annual salary"},
    {"name": "ebitda_floor_pct", "scale": 1,
     "question": "What minimum EBITDA margin percentage has management guided to investors for FY27?",
     "regex": r"EBITDA margin of at least (\d+(?:\.\d+)?)%"},
]
BACKFILL_QUESTION = "What percentage of leavers will be backfilled (replaced) in each role family because of AI automation?"

EXTRACT_SYSTEM = ("You extract facts from company documents. Use ONLY the context. Reply with JSON: "
                  '{"value": <the number exactly as written, e.g. 60 for 60%>, "chunk_id": "<id in square '
                  'brackets of the chunk that states it>", "quote": "<short exact quote>"}. '
                  'If the context does not state it, reply {"value": null}.')
BACKFILL_SYSTEM = ("You extract facts from company documents. Use ONLY the context. Reply with JSON mapping each of "
                   f"these role families {ROLE_FAMILIES} to the backfill percentage (number, e.g. 50 for 50%), plus "
                   '"chunk_id": "<id of the chunk that states it>". Families not named individually take the '
                   "'all other' percentage.")
MEMO_SYSTEM = ("You are a finance analyst AI agent writing a decision memo for the CFO. Use ONLY the FACTS and "
               "EVIDENCE given. Copy numbers exactly; never invent numbers. After any statement that comes from "
               "EVIDENCE, cite the chunk id in square brackets exactly as shown, e.g. [HR_Compensation_Policy_FY27#p1-c2]. "
               "Max 250 words. Use these headings: Recommendation, Why, Risks, Next steps.")


class Trace:
    """Records every step the agent takes - shown on the dashboard ("agent reasoning trace")."""

    def __init__(self):
        self.steps = []

    def log(self, step, tool, detail, started):
        self.steps.append({"step": step, "tool": tool, "detail": detail,
                           "seconds": round(time.time() - started, 2)})
        print(f"  [{len(self.steps)}] {step:<34} via {tool:<28} {detail}")


# ---------------------------------------------------------------------------------- tools
def extract_param(spec):
    hits = retriever.search(spec["question"], k=3)
    by_id = {h["id"]: h for h in hits}
    out = llm.chat(EXTRACT_SYSTEM, f"QUESTION: {spec['question']}\n\nCONTEXT:\n{retriever.format_context(hits)}",
                   json_mode=True)
    llm_rejected = False
    if out and out.get("value") is not None:
        cid = out.get("chunk_id", "").strip("[]")
        try:
            val = float(out["value"])
            # GUARDRAIL: accept the LLM's number only if it literally appears in the chunk it cites
            if cid in by_id and guardrails.number_in_text(val, by_id[cid]["text"]):
                return {"name": spec["name"], "value": val * spec["scale"], "source_chunk": cid,
                        "method": "llm", "llm_rejected": False, "retrieval_score": by_id[cid]["score"]}
        except (TypeError, ValueError):
            pass
        llm_rejected = True                       # hallucination (or bad citation) caught
    for h in hits:                                # deterministic fallback = regex over retrieved chunks
        m = re.search(spec["regex"], " ".join(h["text"].split()))
        if m:
            return {"name": spec["name"], "value": float(m.group(1)) * spec["scale"], "source_chunk": h["id"],
                    "method": "regex_fallback", "llm_rejected": llm_rejected, "retrieval_score": h["score"]}
    return {"name": spec["name"], "value": None, "source_chunk": None, "method": "not_found",
            "llm_rejected": llm_rejected, "retrieval_score": None}


def extract_backfill():
    hits = retriever.search(BACKFILL_QUESTION, k=3)
    by_id = {h["id"]: h for h in hits}
    out = llm.chat(BACKFILL_SYSTEM, f"CONTEXT:\n{retriever.format_context(hits)}", json_mode=True) or {}
    cid = str(out.get("chunk_id", "")).strip("[]")
    try:
        if cid in by_id and all(guardrails.number_in_text(float(out[f]), by_id[cid]["text"]) for f in ROLE_FAMILIES):
            return {f: float(out[f]) / 100 for f in ROLE_FAMILIES}, cid, "llm", False
    except (KeyError, TypeError, ValueError):
        pass
    llm_rejected = bool(out)
    for h in hits:
        t = " ".join(h["text"].split())
        named = dict(re.findall(r"(\d+)% of ([A-Za-z&/ ]+?) leavers", t))
        named = {v.strip(): float(k) / 100 for k, v in named.items()}
        m_app = re.search(r"([A-Za-z ]+?) leavers will be backfilled at (\d+)%", t)
        if m_app:
            named[m_app.group(1).strip()] = float(m_app.group(2)) / 100
        m_other = re.search(r"other role families are backfilled at (\d+)%", t)
        if named and m_other:
            other = float(m_other.group(1)) / 100
            return {f: named.get(f, other) for f in ROLE_FAMILIES}, h["id"], "regex_fallback", llm_rejected
    return {f: 1.0 for f in ROLE_FAMILIES}, None, "default_assumption", llm_rejected


def fetch_structured():
    budget = db.load("excel_budget")
    budget_lakhs = float(budget[budget.Item.str.contains("increase budget", case=False)].Value.iloc[0])
    pnl = db.load("excel_pnl_quarterly")
    market = db.load("market_benchmark")
    workforce = db.load("current_workforce")
    return {
        "budget_lakhs": budget_lakhs,
        "annual_revenue_lakhs": float(pnl["Revenue (INR crore)"].tail(4).sum() * 100),
        "current_ebitda_margin_pct": float(pnl["EBITDA margin (%)"].iloc[-1]),
        "market": market.set_index("role_family"),
        "workforce": workforce,
    }


def market_evidence():
    return retriever.search("expected market salary movement and demand outlook by role family", k=2,
                            source="Market_Salary_Benchmark_2026.pdf")


def build_facts(plan, params, data):
    fam_facts = []
    wf = data["workforce"]
    for _, r in plan.iterrows():
        f = r.role_family
        mk = data["market"].loc[f]
        emp = wf[wf.role_family == f]
        fam_facts.append({
            "role_family": f, "hike_pct": r.hike_pct, "headcount": int(r.headcount),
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
            "min_hike_pct": params["min_hike_pct"], "max_hike_pct": params["max_hike_pct"],
        })
    total_hike = round(float(plan.hike_cost_lakhs.sum()), 1)
    glob = {
        "decision_quarter": DECISION_QUARTER,
        "total_hike_cost_lakhs": total_hike, "budget_lakhs": round(data["budget_lakhs"], 1),
        "budget_used_pct": round(total_hike / data["budget_lakhs"] * 100, 1),
        "total_expected_leavers": round(float(plan.expected_leavers.sum()), 1),
        "total_attrition_cost_lakhs": round(float(plan.attrition_cost_lakhs.sum()), 1),
        "current_ebitda_margin_pct": data["current_ebitda_margin_pct"],
        "projected_ebitda_margin_pct": round(data["current_ebitda_margin_pct"]
                                             - total_hike / data["annual_revenue_lakhs"] * 100, 2),
        "ebitda_floor_pct": params["ebitda_floor_pct"],
        "replacement_cost_pct_of_salary": round(params["replacement_cost_factor"] * 100),
    }
    return fam_facts, glob


def template_memo(fam_facts, glob, cites):
    """Offline fallback for the memo - same structure the LLM is asked to produce."""
    lines = ["Recommendation"]
    for f in sorted(fam_facts, key=lambda x: -x["hike_pct"]):
        lines.append(f"- {f['role_family']}: {f['hike_pct']}% hike (market {f['market_movement_pct']}%, "
                     f"predicted attrition {f['predicted_attrition_pct']}%)")
    lines += ["", "Why",
              f"- Total hike cost {glob['total_hike_cost_lakhs']} lakhs uses {glob['budget_used_pct']}% of the "
              f"{glob['budget_lakhs']} lakh budget [{cites['budget']}].",
              f"- Losing an employee costs about {glob['replacement_cost_pct_of_salary']}% of salary "
              f"[{cites['replacement_cost_factor']}], so paying near market for high-demand skills is cheaper than "
              f"replacing them [{cites['market']}].",
              f"- Lower-demand roles get smaller hikes because not every leaver is backfilled [{cites['backfill']}].",
              "", "Risks",
              f"- Projected EBITDA margin {glob['projected_ebitda_margin_pct']}% vs guidance "
              f"{glob['ebitda_floor_pct']}% [{cites['ebitda_floor_pct']}].",
              f"- Expected leavers: {glob['total_expected_leavers']} across the business unit.",
              "", "Next steps",
              "- HR to review WARN findings; Finance to approve the pool; re-run next quarter with fresh data."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------- main loop
def run():
    trace, run_id = Trace(), datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"GOAL: {USE_CASE}\nLLM: {llm.provider()} / {llm.model_name()}\n")

    # 1. read policies -------------------------------------------------------------------------
    t = time.time()
    extracted = [extract_param(s) for s in PARAM_SPECS]
    params = {e["name"]: e["value"] for e in extracted}
    trace.log("Read policies & extract limits", "RAG + LLM + grounding check",
              ", ".join(f"{e['name']}={e['value']} ({e['method']})" for e in extracted), t)
    t = time.time()
    params["backfill_rate"], bf_chunk, bf_method, bf_rej = extract_backfill()
    extracted.append({"name": "backfill_rate", "value": json.dumps(params["backfill_rate"]),
                      "source_chunk": bf_chunk, "method": bf_method, "llm_rejected": bf_rej, "retrieval_score": None})
    trace.log("Read AI-automation backfill plan", "RAG + LLM + grounding check", f"{bf_method}", t)

    # 2. structured data ------------------------------------------------------------------------
    t = time.time()
    data = fetch_structured()
    params["market_movement_pct"] = data["market"].market_movement_pct.to_dict()
    trace.log("Fetch budget, P&L, market, workforce", "SQL warehouse",
              f"budget={data['budget_lakhs']:.0f} lakhs, employees={len(data['workforce'])}", t)

    # 3. simulate --------------------------------------------------------------------------------
    t = time.time()
    scen = simulator.simulate(data["workforce"], params)
    trace.log("Simulate hike scenarios", "XGBoost + Monte Carlo", f"{len(scen)} scenarios priced", t)

    # 4 + 5. optimise, check rules, reflect --------------------------------------------------------
    min_h, max_h, budget = params["min_hike_pct"], params["max_hike_pct"], data["budget_lakhs"]
    for attempt in range(1, 4):
        t = time.time()
        plan, lam = simulator.optimise(scen, min_h, max_h, budget)
        trace.log(f"Optimise plan (attempt {attempt})", "cost minimiser",
                  f"hike cost {plan.hike_cost_lakhs.sum():.0f} / budget {budget:.0f} lakhs, penalty={lam}", t)
        t = time.time()
        fam_facts, glob = build_facts(plan, params, data)
        findings = rules.evaluate(fam_facts, glob)
        blocks = [f for f in findings if f["severity"] == "BLOCK"]
        trace.log("Check business rules", "rules engine (Drools-style)",
                  f"{len(blocks)} BLOCK, {sum(f['severity'] == 'WARN' for f in findings)} WARN, "
                  f"{sum(f['severity'] == 'INFO' for f in findings)} INFO", t)
        if not blocks:
            break
        budget *= 0.97        # reflection: a hard rule failed -> tighten and re-plan

    # 6. memo ------------------------------------------------------------------------------------
    t = time.time()
    ext_by_name = {e["name"]: e for e in extracted}
    evidence = {h["id"]: h for h in market_evidence()}
    for h in retriever.get_chunks({e["source_chunk"] for e in extracted if e["source_chunk"]}):
        evidence[h["id"]] = h
    budget_hit = retriever.search("salary increase budget Q1 FY27", k=1, source="Finance_Plan_FY27.xlsx")[0]
    evidence[budget_hit["id"]] = budget_hit
    cites = {"budget": budget_hit["id"], "market": next(iter(market_evidence()))["id"], "backfill": bf_chunk,
             **{k: ext_by_name[k]["source_chunk"] for k in ("replacement_cost_factor", "ebitda_floor_pct")}}
    facts_json = json.dumps({"overall": glob, "by_role_family": fam_facts,
                             "rule_findings": [f["message"] for f in findings]}, indent=1)
    ev_text = retriever.format_context(list(evidence.values()))
    memo = llm.chat(MEMO_SYSTEM, f"DECISION: {USE_CASE}\n\nFACTS:\n{facts_json}\n\nEVIDENCE:\n{ev_text}",
                    temperature=0.2)
    memo_source = "llm"
    if not memo:
        memo, memo_source = template_memo(fam_facts, glob, cites), "template (offline)"
    trace.log("Write CFO memo", f"LLM ({llm.model_name()})" if memo_source == "llm" else "template",
              f"{len(memo.split())} words", t)

    # 7. self-check, with one retry (reflection) and a safe fallback ----------------------------------
    def check(text):
        g, bad_nums = guardrails.groundedness(text, facts_json + "\n" + ev_text)
        c, cited_ids = guardrails.citation_accuracy(text, set(evidence))
        return g, bad_nums, c, cited_ids

    t = time.time()
    g_score, unsupported, c_score, cited = check(memo)
    trace.log("Self-check memo", "guardrails",
              f"groundedness={g_score}, citation_accuracy={c_score}, unsupported numbers={unsupported}", t)
    if memo_source == "llm" and (g_score < 0.95 or c_score < 0.95):
        t = time.time()
        bad_cites = [c for c in cited if c not in evidence]
        feedback = (f"Your memo failed review. Numbers not found in FACTS/EVIDENCE: {unsupported}. "
                    f"Invalid citations: {bad_cites}. Valid ids: {list(evidence)}. Rewrite it fixing these.")
        retry = llm.chat(MEMO_SYSTEM, f"DECISION: {USE_CASE}\n\nFACTS:\n{facts_json}\n\nEVIDENCE:\n{ev_text}"
                                      f"\n\nPREVIOUS DRAFT:\n{memo}\n\nREVIEW FEEDBACK:\n{feedback}", temperature=0.0)
        if retry and min(check(retry)[0], check(retry)[2]) >= 0.95:
            memo, memo_source = retry, "llm (after self-correction)"
        else:
            memo, memo_source = template_memo(fam_facts, glob, cites), "template (LLM draft failed guardrails)"
        g_score, unsupported, c_score, cited = check(memo)
        trace.log("Reflect & rewrite memo", "LLM + guardrails",
                  f"{memo_source}: groundedness={g_score}, citation_accuracy={c_score}", t)

    # save everything ------------------------------------------------------------------------------
    db.save(pd.DataFrame(extracted).assign(run_id=run_id), "agent_extracted_params")
    db.save(scen.assign(run_id=run_id), "scenarios")
    db.save(pd.DataFrame(fam_facts).assign(run_id=run_id), "recommendation")
    db.save(pd.DataFrame([glob]).assign(run_id=run_id), "recommendation_summary")
    db.save(pd.DataFrame(findings or [{"rule_id": None}]).assign(run_id=run_id), "rule_findings")
    db.save(pd.DataFrame(trace.steps).assign(run_id=run_id), "agent_trace")
    db.save(pd.DataFrame([{"run_id": run_id, "memo": memo, "memo_source": memo_source, "llm": llm.model_name(),
                           "groundedness": g_score, "unsupported_numbers": json.dumps(unsupported),
                           "citation_accuracy": c_score, "citations": json.dumps(cited),
                           "evidence": json.dumps(list(evidence.values()))}]), "memo")
    return memo
