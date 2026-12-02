"""The DECISION AGENT you talk to: an autonomous, tool-using AI agent for the Finance team.

You ask a question in plain English ("Should we cut QA hikes to 1%?"). The LLM decides which tools to call,
reads the results, may call more tools, and then gives a DECISION with reasons, risks and citations.

    question -> LLM -> "call simulate_salary_hike(QA & Testing, 1.0)" -> we run it -> result back to LLM
             -> LLM -> "call search_documents('cost-of-living floor')" -> we run it -> result back to LLM
             -> LLM -> final answer  -> guardrails check every number against the tool results

Small local models are unreliable at choosing tools, so the agent first runs the obvious lookups for the question
itself (like the retrieval step of RAG); the LLM reasons over real data and can still call more tools.

This is the "ReAct" / function-calling pattern behind Copilot Studio, Azure AI Foundry agents and
OpenAI Assistants. The planning agents (finance_agent/agents/) prepared the official plan; this agent lets
the CFO interrogate, stress-test and change that plan.
"""
import json
import re

import pandas as pd

from finance_agent import db, guardrails, llm, retriever, rules
from finance_agent.config import DECISION_QUARTER, ROLE_FAMILIES, SKILL_AREAS

MAX_STEPS = 8

SYSTEM = f"""You are the Investment Decision Agent for the CFO of Acme Technologies (Digital Engineering business unit).
You make and defend quarter-on-quarter investment decisions for {DECISION_QUARTER} on three topics:
salary hikes and new-joiner bands, insourcing vs outsourcing, and competency (training) investment.

How you work:
- ALWAYS call tools to get numbers. Never guess or invent a number.
- Quote numbers EXACTLY as the tools return them: money stays in INR lakhs with the same decimals. Never convert to crores, never round, never do your own arithmetic.
- Cite only chunk ids that search_documents returned in this conversation.
- Simulation tools return a 'verdict' that already compares the option with the plan and checks policy. Base your decision on it. NEVER approve an option whose verdict says BREAKS POLICY: reject it or recommend the nearest compliant value.
- Start with get_current_plan for the topic, then use simulate_* tools to test the option the user asks about,
  search_documents for policies or strategy, and rerun_plan_with_budget for budget what-ifs.
- Compare the option against the agent's current plan (cost, risk, policy limits) before deciding.
- Answer in this format:
  Decision: <one clear sentence: approve / reject / modify, with the number you recommend>
  Why: 2-4 bullets with numbers copied exactly from tool results
  Risks: 1-2 bullets
  Sources: chunk ids from search_documents in square brackets, e.g. [HR_Compensation_Policy_FY27#p1-c3]
Keep it under 200 words. If a question is outside these topics, say so briefly.

Role families: {", ".join(ROLE_FAMILIES)}.
Skill areas: {", ".join(SKILL_AREAS)}."""

TOOLS = [
    {"type": "function", "function": {
        "name": "get_current_plan",
        "description": "The official plan the planning agents prepared for this quarter, with key numbers per role family or skill area.",
        "parameters": {"type": "object", "properties": {
            "topic": {"type": "string", "enum": ["compensation", "sourcing", "competency", "portfolio"]}},
            "required": ["topic"]}}},
    {"type": "function", "function": {
        "name": "simulate_salary_hike",
        "description": "Predict cost and attrition if a role family gets a given salary hike %. Compares with the plan.",
        "parameters": {"type": "object", "properties": {
            "role_family": {"type": "string", "enum": ROLE_FAMILIES},
            "hike_pct": {"type": "number", "description": "0 to 15"}},
            "required": ["role_family", "hike_pct"]}}},
    {"type": "function", "function": {
        "name": "simulate_outsourcing",
        "description": "Predict cost and delivery quality if a role family outsources a given % of its capacity.",
        "parameters": {"type": "object", "properties": {
            "role_family": {"type": "string", "enum": ROLE_FAMILIES},
            "outsource_pct": {"type": "number", "description": "0 to 95"}},
            "required": ["role_family", "outsource_pct"]}}},
    {"type": "function", "function": {
        "name": "simulate_training_spend",
        "description": "Predict the 4-quarter margin uplift and ROI of spending a given amount (INR lakhs per quarter) on a skill area.",
        "parameters": {"type": "object", "properties": {
            "skill_area": {"type": "string", "enum": SKILL_AREAS},
            "spend_lakhs": {"type": "number", "description": "0 to 130"}},
            "required": ["skill_area", "spend_lakhs"]}}},
    {"type": "function", "function": {
        "name": "rerun_plan_with_budget",
        "description": "Re-run all planning agents with a different salary-increase budget and/or learning budget (INR lakhs) and return the new plan.",
        "parameters": {"type": "object", "properties": {
            "salary_budget_lakhs": {"type": "number"}, "learning_budget_lakhs": {"type": "number"}}}}},
    {"type": "function", "function": {
        "name": "search_documents",
        "description": "Search company policies, market reports, investor documents and the finance plan. Returns chunks with ids to cite.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "check_policy_rules",
        "description": "Business-rule findings (BLOCK / WARN / INFO) raised on the current plan for a topic.",
        "parameters": {"type": "object", "properties": {
            "topic": {"type": "string", "enum": ["compensation", "sourcing", "competency", "portfolio"]}},
            "required": ["topic"]}}},
    {"type": "function", "function": {
        "name": "get_quarterly_trends",
        "description": "Last 8 quarters of revenue, workforce cost, vendor spend, L&D spend, EBITDA margin and attrition.",
        "parameters": {"type": "object", "properties": {}}}},
]


# ------------------------------------------------------------------------------------- tool implementations
def _match(name, options):
    """Forgiving name matching: 'QA' -> 'QA & Testing', 'genai' -> 'Generative AI'."""
    n = re.sub(r"[^a-z]", "", str(name).lower())
    for o in options:
        if re.sub(r"[^a-z]", "", o.lower()) == n:
            return o
    for o in options:
        oo = re.sub(r"[^a-z]", "", o.lower())
        if n and (n in oo or oo.startswith(n[:4])):
            return o
    if "genai" in n or "generative" in n:
        return "Generative AI"
    raise ValueError(f"Unknown name '{name}'. Use one of: {options}")


def _nearest(df, col, value):
    return df.iloc[(df[col] - value).abs().argsort()].iloc[0]


def _r(x, n=1):
    return round(float(x), n)


def get_current_plan(topic):
    if topic == "portfolio":
        return db.load("portfolio_summary").drop(columns=["run_id"]).iloc[0].to_dict()
    cols = {"compensation": ["item", "hike_pct", "market_movement_pct", "predicted_attrition_pct", "expected_leavers",
                             "hike_cost_lakhs", "total_cost_lakhs", "midpoint_adjust_pct", "inversion_risk_pct"],
            "sourcing": ["item", "direction", "current_share_pct", "recommended_share_pct", "predicted_quality",
                         "saving_lakhs", "max_share_pct"],
            "competency": ["item", "decision", "last_quarter_spend_lakhs", "recommended_spend_lakhs",
                           "demand_growth_pct", "expected_return_lakhs", "roi_pct"]}[topic]
    prefix = {"compensation": "comp", "sourcing": "src", "competency": "skl"}[topic]
    summary = db.load(f"{prefix}_summary").drop(columns=["run_id"]).iloc[0].to_dict()
    return {"summary": {k: (_r(v, 2) if isinstance(v, float) else v) for k, v in summary.items()},
            "plan": db.load(f"{prefix}_recommendation")[cols].to_dict("records")}


def simulate_salary_hike(role_family, hike_pct):
    fam = _match(role_family, ROLE_FAMILIES)
    scen = db.load("comp_scenarios")
    s = scen[scen.role_family == fam]
    row = _nearest(s, "hike_pct", hike_pct)
    plan = db.load("comp_recommendation").set_index("item").loc[fam]
    pick = s[s.hike_pct == plan.hike_pct].iloc[0]
    return {"role_family": fam, "hike_pct": _r(row.hike_pct), "headcount": int(row.headcount),
            "hike_cost_lakhs": _r(row.hike_cost_lakhs), "predicted_attrition_pct": _r(row.predicted_attrition_rate * 100),
            "expected_leavers": _r(row.expected_leavers), "attrition_cost_lakhs": _r(row.attrition_cost_lakhs),
            "total_cost_lakhs": _r(row.total_cost_lakhs),
            "total_cost_range_lakhs": f"{row.total_cost_p10:.1f} to {row.total_cost_p90:.1f}",
            "plan_hike_pct": _r(plan.hike_pct), "plan_total_cost_lakhs": _r(pick.total_cost_lakhs),
            "extra_total_cost_vs_plan_lakhs": _r(row.total_cost_lakhs - pick.total_cost_lakhs),
            "extra_leavers_vs_plan": _r(row.expected_leavers - pick.expected_leavers),
            "policy_floor_pct": _r(plan.min_hike_pct), "policy_cap_pct": _r(plan.max_hike_pct),
            "within_policy": bool(plan.min_hike_pct <= row.hike_pct <= plan.max_hike_pct)}


def simulate_outsourcing(role_family, outsource_pct):
    fam = _match(role_family, ROLE_FAMILIES)
    scen = db.load("src_scenarios")
    s = scen[scen.role_family == fam]
    row = _nearest(s, "outsource_share", outsource_pct / 100)
    plan = db.load("src_recommendation").set_index("item").loc[fam]
    pick = _nearest(s, "outsource_share", plan.recommended_share_pct / 100)
    now = _nearest(s, "outsource_share", plan.current_share_pct / 100)
    change = abs(row.outsource_share * 100 - plan.current_share_pct)
    return {"role_family": fam, "outsource_pct": _r(row.outsource_share * 100, 0),
            "predicted_quality": _r(row.predicted_quality), "total_cost_lakhs": _r(row.total_cost_lakhs),
            "total_cost_range_lakhs": f"{row.total_cost_p10:.1f} to {row.total_cost_p90:.1f}",
            "current_outsource_pct": int(plan.current_share_pct), "plan_outsource_pct": int(plan.recommended_share_pct),
            "plan_total_cost_lakhs": _r(pick.total_cost_lakhs), "today_total_cost_lakhs": _r(now.total_cost_lakhs),
            "saving_vs_today_lakhs": _r(now.total_cost_lakhs - row.total_cost_lakhs),
            "saving_vs_plan_lakhs": _r(pick.total_cost_lakhs - row.total_cost_lakhs),
            "policy_max_outsource_pct": int(plan.max_share_pct), "policy_max_change_pp_per_quarter": _r(plan.max_shift_pp),
            "quality_floor": _r(plan.min_quality_score),
            "within_policy": bool(row.outsource_share * 100 <= plan.max_share_pct + 1e-6 and change <= plan.max_shift_pp + 1e-6
                                  and row.predicted_quality >= plan.min_quality_score)}


def simulate_training_spend(skill_area, spend_lakhs):
    area = _match(skill_area, SKILL_AREAS)
    scen = db.load("skl_scenarios")
    s = scen[scen.skill_area == area]
    row = _nearest(s, "spend_lakhs", spend_lakhs)
    plan = db.load("skl_recommendation").set_index("item").loc[area]
    pick = s[s.spend_lakhs == plan.recommended_spend_lakhs].iloc[0]
    return {"skill_area": area, "spend_lakhs": _r(row.spend_lakhs), "demand_growth_pct": _r(row.demand_growth_pct),
            "expected_return_4q_lakhs": _r(row.expected_return_lakhs),
            "return_range_lakhs": f"{row.return_p10:.1f} to {row.return_p90:.1f}",
            "net_gain_lakhs": _r(row.expected_return_lakhs - row.spend_lakhs),
            "roi_pct": _r((row.expected_return_lakhs / row.spend_lakhs - 1) * 100) if row.spend_lakhs else 0.0,
            "pays_back_in_4_quarters": bool(row.expected_return_lakhs >= row.spend_lakhs),
            "plan_spend_lakhs": _r(plan.recommended_spend_lakhs), "plan_net_gain_lakhs": _r(pick.expected_return_lakhs - pick.spend_lakhs),
            "last_quarter_spend_lakhs": _r(plan.last_quarter_spend_lakhs),
            "policy_max_spend_lakhs": (cap := _r(db.load("skl_summary").budget_lakhs.iloc[0] * plan.max_single_area_share_pct / 100)),
            "within_policy": bool(row.spend_lakhs <= cap)}


def rerun_plan_with_budget(salary_budget_lakhs=None, learning_budget_lakhs=None):
    from finance_agent.agents import supervisor        # imported here to keep startup fast
    overrides = {k: v for k, v in {"hike_budget_lakhs": salary_budget_lakhs, "ld_budget_lakhs": learning_budget_lakhs}.items() if v}
    with llm.offline():                      # re-planning is pure maths; no need for LLM calls
        r = supervisor.run_all(overrides, save=False, quiet=True)
    comp, skl = r["compensation"], r["competency"]
    return {"new_plan": {
        "salary_budget_lakhs": comp["summary"]["budget_lakhs"],
        "hikes_pct": {i["item"]: i["hike_pct"] for i in comp["items"]},
        "total_hike_cost_lakhs": comp["summary"]["total_hike_cost_lakhs"],
        "expected_leavers": comp["summary"]["total_expected_leavers"],
        "attrition_cost_lakhs": comp["summary"]["total_attrition_cost_lakhs"],
        "learning_budget_lakhs": skl["summary"]["budget_lakhs"],
        "learning_spend_lakhs": {i["item"]: i["recommended_spend_lakhs"] for i in skl["items"]},
        "projected_ebitda_margin_pct": r["portfolio"]["projected_ebitda_margin_pct"],
        "warnings": [f["message"] for f in comp["findings"] + skl["findings"] + r["findings"] if f["severity"] in ("BLOCK", "WARN")]},
        "current_plan": {k: get_current_plan("portfolio")[k] for k in
                         ("salary_hike_cost_lakhs", "expected_leavers", "learning_spend_lakhs", "projected_ebitda_margin_pct")}}


def search_documents(query):
    return [{"id": h["id"], "source": h["source"], "page": h["page"], "text": " ".join(h["text"].split())[:500]}
            for h in retriever.search(query, k=4)]


def check_policy_rules(topic):
    f = db.load("rule_findings").dropna(subset=["rule_id"])
    f = f[f.agent == topic]
    return f[["severity", "item", "message", "policy_ref"]].to_dict("records") or [{"message": "No rules fired."}]


def get_quarterly_trends():
    return db.load("excel_pnl_quarterly").to_dict("records")


# ------------------------------------------------------------------------------------- verdicts
# The tools do the analysis in plain English, so even a small LLM only has to communicate it, not reason it out.
def _more_less(x, more="MORE", less="FEWER"):
    return f"{abs(round(x, 1))} {more if x > 0 else less}"


def verdict_salary(r):
    d, l = r["extra_total_cost_vs_plan_lakhs"], r["extra_leavers_vs_plan"]
    policy = (f"BREAKS POLICY: below the {r['policy_floor_pct']}% cost-of-living floor." if r["hike_pct"] < r["policy_floor_pct"]
              else f"BREAKS POLICY: above the {r['policy_cap_pct']}% cap." if r["hike_pct"] > r["policy_cap_pct"]
              else "Within policy.")
    return (f"{r['hike_pct']}% vs plan {r['plan_hike_pct']}%: total cost (hikes + attrition) "
            f"{_more_less(d, 'lakhs HIGHER', 'lakhs LOWER')} than the plan, {_more_less(l)} expected leavers, "
            f"predicted attrition {r['predicted_attrition_pct']}%. {policy}")


def verdict_outsourcing(r):
    breaks = []
    if r["outsource_pct"] > r["policy_max_outsource_pct"]:
        breaks.append(f"above the {r['policy_max_outsource_pct']}% outsourcing limit")
    if abs(r["outsource_pct"] - r["current_outsource_pct"]) > r["policy_max_change_pp_per_quarter"]:
        breaks.append(f"a move of more than {r['policy_max_change_pp_per_quarter']} points in one quarter")
    if r["predicted_quality"] < r["quality_floor"]:
        breaks.append(f"predicted quality below the {r['quality_floor']} floor")
    policy = "BREAKS POLICY: " + "; ".join(breaks) + "." if breaks else "Within policy."
    return (f"{r['outsource_pct']}% outsourced (today {r['current_outsource_pct']}%, plan {r['plan_outsource_pct']}%): "
            f"predicted quality {r['predicted_quality']}, saves {r['saving_vs_today_lakhs']} lakhs vs today and "
            f"{r['saving_vs_plan_lakhs']} lakhs vs the plan (negative = costs more). {policy}")


def verdict_training(r):
    policy = ("Within policy." if r["within_policy"]
              else f"BREAKS POLICY: above the {r['policy_max_spend_lakhs']} lakh limit for one skill area.")
    pays = "pays back within 4 quarters" if r["pays_back_in_4_quarters"] else "does NOT pay back within 4 quarters"
    return (f"{r['spend_lakhs']} lakhs on {r['skill_area']} (plan {r['plan_spend_lakhs']}): net gain "
            f"{r['net_gain_lakhs']} lakhs vs {r['plan_net_gain_lakhs']} for the plan, ROI {r['roi_pct']}%, {pays}. {policy}")


def verdict_rerun(r):
    n, c = r["new_plan"], r["current_plan"]
    att_now = float(db.load("comp_summary").total_attrition_cost_lakhs.iloc[0])
    return (f"Salary budget {n['salary_budget_lakhs']} lakhs: hike cost {n['total_hike_cost_lakhs']} vs "
            f"{c['salary_hike_cost_lakhs']} lakhs today; expected leavers {n['expected_leavers']} vs {c['expected_leavers']}; "
            f"attrition cost {n['attrition_cost_lakhs']} vs {round(att_now, 1)} lakhs; projected EBITDA "
            f"{n['projected_ebitda_margin_pct']}% vs {c['projected_ebitda_margin_pct']}%.")


VERDICTS = {"simulate_salary_hike": verdict_salary, "simulate_outsourcing": verdict_outsourcing,
            "simulate_training_spend": verdict_training, "rerun_plan_with_budget": verdict_rerun}


IMPLEMENTATIONS = {f.__name__: f for f in (get_current_plan, simulate_salary_hike, simulate_outsourcing,
                                            simulate_training_spend, rerun_plan_with_budget, search_documents,
                                            check_policy_rules, get_quarterly_trends)}


def run_tool(name, arguments):
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
        result = IMPLEMENTATIONS[name](**args)
        if name in VERDICTS:
            result = {"verdict": VERDICTS[name](result)} | result      # verdict first, so the model reads it first
        return result
    except Exception as e:                    # tell the LLM what went wrong so it can fix its call
        return {"error": f"{type(e).__name__}: {e}"}


# ------------------------------------------------------------------------------------- the agent loop
# ------------------------------------------------------------------------------------- automatic first lookups
# Small local models are unreliable at choosing tools. So, like a retrieval step in RAG, the agent first runs the
# obvious tools for the question itself; the LLM then reasons over real results and can still call more tools.
FAMILY_ALIASES = [("ai/ml", "AI/ML Engineering"), ("aiml", "AI/ML Engineering"), ("machine learning", "AI/ML Engineering"),
                  ("data eng", "Data Engineering"), ("cloud & devops", "Cloud & DevOps"), ("devops", "Cloud & DevOps"),
                  ("cloud", "Cloud & DevOps"), ("app dev", "Application Development"),
                  ("application", "Application Development"), ("qa", "QA & Testing"), ("testing", "QA & Testing"),
                  ("tester", "QA & Testing"), ("it support", "IT Support"), ("support", "IT Support"),
                  ("data", "Data Engineering")]
SKILL_ALIASES = [("generative", "Generative AI"), ("genai", "Generative AI"), ("gen ai", "Generative AI"),
                 ("analytics", "Data & Analytics"), ("data", "Data & Analytics"), ("cloud", "Cloud Native"),
                 ("cyber", "Cybersecurity"), ("security", "Cybersecurity"), ("core app", "Core App Development"),
                 ("legacy", "Legacy Platforms")]


def _find(q, aliases):
    return next((name for alias, name in aliases if re.search(r"(?<![a-z])" + re.escape(alias), q)), None)


def plan_first_lookups(question):
    """Pick the obvious tool calls for a question: [(tool_name, arguments_dict), ...]."""
    q = question.lower()
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
    amount = re.search(r"(\d+(?:\.\d+)?)\s*(crore|cr\b|lakh|lakhs|l\b)", q)
    lakhs = None if not amount else float(amount.group(1)) * (100 if amount.group(2).startswith("cr") else 1)
    if re.search(r"train|learn|upskill|reskill|competenc|skill|academy|l&d", q):
        topic = "competency"
    elif re.search(r"outsourc|insourc|vendor|sourcing|partner", q):
        topic = "sourcing"
    elif re.search(r"hike|salary|salaries|pay|increment|raise|band|attrition|compensation|joiner", q):
        topic = "compensation"
    else:
        topic = "portfolio"
    calls = [("get_current_plan", {"topic": topic})]
    if "budget" in q and lakhs:
        key = "learning_budget_lakhs" if topic == "competency" else "salary_budget_lakhs"
        calls.append(("rerun_plan_with_budget", {key: lakhs}))
    elif topic == "compensation" and pct and _find(q, FAMILY_ALIASES):
        calls.append(("simulate_salary_hike", {"role_family": _find(q, FAMILY_ALIASES), "hike_pct": float(pct.group(1))}))
    elif topic == "sourcing" and pct and _find(q, FAMILY_ALIASES):
        calls.append(("simulate_outsourcing", {"role_family": _find(q, FAMILY_ALIASES), "outsource_pct": float(pct.group(1))}))
    elif topic == "competency" and lakhs and _find(q, SKILL_ALIASES):
        calls.append(("simulate_training_spend", {"skill_area": _find(q, SKILL_ALIASES), "spend_lakhs": lakhs}))
    policy_query = {"compensation": "minimum salary increase floor, cap, replacement cost of attrition, backfill",
                    "sourcing": "maximum outsourcing share, pace of change, quality floor, rework cost",
                    "competency": "learning budget split, current business share, payback within quarters",
                    "portfolio": "EBITDA margin guidance FY27"}[topic]
    calls.append(("search_documents", {"query": policy_query}))
    return calls


def _run_first_lookups(question, messages, steps, state, on_step):
    calls = [{"id": f"auto_{i}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(plan_first_lookups(question))]
    messages.append({"role": "assistant", "content": None, "tool_calls": [
        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
    for c in calls:
        _record(c, messages, steps, state, on_step, auto=True)


def _record(c, messages, steps, state, on_step, auto=False):
    result = run_tool(c["name"], c["arguments"])
    payload = json.dumps(result, default=str)
    state["evidence"] += "\n" + payload
    if c["name"] == "search_documents" and isinstance(result, list):
        state["chunks"] |= {h["id"] for h in result}
    step = {"tool": c["name"], "arguments": c["arguments"], "result": result, "auto": auto}
    steps.append(step)
    if on_step:
        on_step(step)
    messages.append({"role": "tool", "tool_call_id": c["id"], "content": payload[:6000]})


NUDGE = ("You answered without calling any tool, so your numbers cannot be trusted. Call the tools now: start with "
         "get_current_plan for the topic, then the matching simulate_* tool with the values from the question "
         "(e.g. simulate_salary_hike with the role family and hike %), or rerun_plan_with_budget for budget changes. "
         "Do not answer until you have tool results.")
NO_TOOLS_ANSWER = ("I could not produce a verified answer: the language model did not use its tools, so any numbers "
                   "would be guesses. Please ask again, or switch to a larger model (docs/GUIDE.md section 7).")


def _loop(messages, steps, state, on_step, max_steps, nudges_left):
    """Think -> call tools -> read results, until the model answers. Returns the final text."""
    text = ""
    for _ in range(max_steps):
        text, calls = llm.chat_with_tools(messages, TOOLS)
        if not calls:
            if not steps and nudges_left > 0:          # answered without looking anything up -> push back
                nudges_left -= 1
                messages += [{"role": "assistant", "content": text or ""}, {"role": "user", "content": NUDGE}]
                continue
            return text
        messages.append({"role": "assistant", "content": text or None, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
        for c in calls:
            _record(c, messages, steps, state, on_step)
    return text or "I could not finish within the step limit. Please ask a narrower question."


APPROVE_WORDS = {"approve", "approved", "yes", "accept", "proceed", "go"}


def _logic_issues(text, steps):
    """LOGIC GUARDRAIL: the decision must not approve an option the tools flagged as breaking policy."""
    m = re.search(r"decision\W*\s*([a-z]+)", text.lower())
    if not m or m.group(1) not in APPROVE_WORDS:
        return []
    return [f"approves an option that breaks policy ({s['result']['verdict']})" for s in steps
            if isinstance(s["result"], dict) and "BREAKS POLICY" in s["result"].get("verdict", "")]


def _check(text, state, question):
    """GUARDRAILS: numbers must come from tool results; citations must be chunks the agent actually retrieved."""
    g, unsupported = guardrails.groundedness(text, state["evidence"] + "\n" + question)
    cited = guardrails.CITE.findall(text)
    c = 1.0 if not cited else round(sum(x in state["chunks"] for x in cited) / len(cited), 3)
    return g, unsupported, c, cited


def ask(question, history=None, on_step=None):
    """Run the agent on one question. history = earlier [{"role","content"}] turns (for follow-ups).
    on_step(step_dict) is called after each tool call so a UI can show progress live."""
    messages = [{"role": "system", "content": SYSTEM}] + (history or []) + [{"role": "user", "content": question}]
    steps, state = [], {"evidence": "", "chunks": set()}
    _run_first_lookups(question, messages, steps, state, on_step)     # real data before any reasoning
    text = _loop(messages, steps, state, on_step, MAX_STEPS, nudges_left=0)
    g, unsupported, c_score, cited = _check(text, state, question)
    issues = _logic_issues(text, steps)

    retries = 0
    while steps and (g < 0.9 or c_score < 1.0 or issues) and retries < 2:   # reflection: fix with feedback
        retries += 1
        problems = []
        if unsupported:
            problems.append(f"these numbers are not in any tool result: {unsupported}")
        bad = [x for x in cited if x not in state["chunks"]]
        if bad:
            problems.append(f"you cited documents you did not retrieve: {bad}")
        if issues:
            problems.append("your decision " + "; ".join(issues) + ". You must reject it or recommend a compliant value")
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": (
            "Review failed: " + " | ".join(problems) + ". Rewrite the answer using the tool verdicts and only numbers "
            "from the tool results.")}]
        retry = _loop(messages, steps, state, on_step, 3, nudges_left=0)
        g2, un2, c2, cited2 = _check(retry, state, question)
        issues2 = _logic_issues(retry, steps)
        if (not issues2, g2, c2) >= (not issues, g, c_score):
            text, g, unsupported, c_score, cited, issues = retry, g2, un2, c2, cited2, issues2

    draft = None
    if not steps:                                     # never used a tool -> refuse to present guesses as a decision
        draft, text = text, NO_TOOLS_ANSWER
        g, unsupported, c_score, cited = 0.0, unsupported, 0.0, []
    verified = bool(steps) and g >= 0.9 and c_score >= 1.0 and not issues
    return {"answer": text, "steps": steps, "groundedness": g, "unsupported_numbers": unsupported,
            "citation_accuracy": c_score, "citations": cited, "verified": verified, "logic_issues": issues, "unverified_draft": draft,
            "llm": llm.model_name()}
