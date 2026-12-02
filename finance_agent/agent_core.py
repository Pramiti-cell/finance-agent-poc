"""Shared building blocks that every specialist agent uses.

  Trace           - records every step (the audit trail shown on the dashboard)
  extract()       - TOOL: read a fact from documents (RAG -> LLM -> grounding check -> regex fallback)
  write_memo()    - TOOL: LLM writes a cited memo -> guardrails -> one self-correction -> safe template
"""
import json
import re
import time

from finance_agent import guardrails, llm, retriever

EXTRACT_SYSTEM = ("You extract facts from company documents. Use ONLY the context. Reply with JSON: "
                  '{"value": <the number exactly as written, e.g. 60 for 60%>, "chunk_id": "<id in square '
                  'brackets of the chunk that states it>"}. If the context does not state it, reply {"value": null}.')
EXTRACT_DICT_SYSTEM = ("You extract facts from company documents. Use ONLY the context. Reply with JSON mapping each "
                       "of these keys {keys} to its number exactly as written (e.g. 50 for 50%), plus \"chunk_id\": "
                       "\"<id of the chunk that states them>\". Keys the context groups under 'all other' take that value.")
MEMO_SYSTEM = ("You are a finance analyst AI agent writing a decision memo for the CFO. Use ONLY the FACTS and "
               "EVIDENCE given. Copy numbers exactly; never invent numbers. After any statement that comes from "
               "EVIDENCE, cite the chunk id in square brackets exactly as shown, e.g. [HR_Compensation_Policy_FY27#p1-c2]. "
               "Max 250 words. Use these headings: Recommendation, Why, Risks, Next steps.")


class Trace:
    """Records every step the agents take - shown on the dashboard ("agent reasoning trace")."""

    def __init__(self, quiet=False):
        self.steps, self.quiet = [], quiet

    def log(self, agent, step, tool, detail, started):
        self.steps.append({"agent": agent, "step": step, "tool": tool, "detail": detail,
                           "seconds": round(time.time() - started, 2)})
        if not self.quiet:
            print(f"  [{agent[:11]:<11}] {step:<36} via {tool:<30} {detail}")


def _norm(text):
    return " ".join(text.split())


# ------------------------------------------------------------------------------------- extraction
def extract(spec):
    """Read one fact from the documents.

    spec = {"name", "question", "scale", and either
            "regex" (one number)  or  "keys" + "patterns" (a dict of numbers, e.g. one per role family)}
    """
    hits = retriever.search(spec["question"], k=spec.get("k", 3))
    by_id = {h["id"]: h for h in hits}
    context = retriever.format_context(hits)
    all_text = _norm(" ".join(h["text"] for h in hits))
    scale = spec.get("scale", 1)
    is_dict = "keys" in spec
    record = {"name": spec["name"], "question": spec["question"]}

    # 1. ask the LLM (returns None in offline mode)
    if is_dict:
        out = llm.chat(EXTRACT_DICT_SYSTEM.format(keys=spec["keys"]), f"CONTEXT:\n{context}", json_mode=True)
    else:
        out = llm.chat(EXTRACT_SYSTEM, f"QUESTION: {spec['question']}\n\nCONTEXT:\n{context}", json_mode=True)

    llm_rejected = False
    if out:
        cid = str(out.get("chunk_id", "")).strip("[]")
        try:
            # 2. GUARDRAIL: accept only if the citation is real and every number appears in the retrieved text
            if is_dict:
                vals = {k: float(out[k]) for k in spec["keys"]}
                ok = cid in by_id and all(guardrails.number_in_text(v, all_text) for v in vals.values())
                value = {k: v * scale for k, v in vals.items()}
            else:
                v = float(out["value"])
                ok = cid in by_id and guardrails.number_in_text(v, by_id[cid]["text"])
                value = v * scale
            if ok:
                return record | {"value": value, "source_chunk": cid, "method": "llm", "llm_rejected": False,
                                 "retrieval_score": by_id[cid]["score"]}
        except (KeyError, TypeError, ValueError):
            pass
        llm_rejected = out.get("value", "x") is not None   # LLM gave an answer that failed the check

    # 3. deterministic fallback: regex over the retrieved chunks
    if not is_dict:
        for h in hits:
            m = re.search(spec["regex"], _norm(h["text"]))
            if m:
                return record | {"value": float(m.group(1)) * scale, "source_chunk": h["id"],
                                 "method": "regex_fallback", "llm_rejected": llm_rejected, "retrieval_score": h["score"]}
    else:
        value, used = {}, []
        for k in spec["keys"]:
            for h in hits:
                m = next((re.search(p.format(key=re.escape(k)), _norm(h["text"])) for p in spec["patterns"]
                          if re.search(p.format(key=re.escape(k)), _norm(h["text"]))), None)
                if m:
                    value[k] = float(m.group(1)) * scale
                    used.append(h["id"])
                    break
        if "default_pattern" in spec:
            for h in hits:
                m = re.search(spec["default_pattern"], _norm(h["text"]))
                if m:
                    value = {k: value.get(k, float(m.group(1)) * scale) for k in spec["keys"]}
                    used.append(h["id"])
                    break
        if "default_value" in spec:
            value = {k: value.get(k, spec["default_value"]) for k in spec["keys"]}
        if len(value) == len(spec["keys"]):
            used = list(dict.fromkeys(used))
            return record | {"value": value, "source_chunk": ",".join(used), "method": "regex_fallback",
                             "llm_rejected": llm_rejected, "retrieval_score": by_id[used[0]]["score"] if used else None}
    return record | {"value": None, "source_chunk": None, "method": "not_found", "llm_rejected": llm_rejected,
                     "retrieval_score": None}


def extract_all(agent, specs, trace):
    t = time.time()
    records = [extract(s) for s in specs]
    missing = [r["name"] for r in records if r["value"] is None]
    if missing:
        raise RuntimeError(f"{agent}: could not find {missing} in the documents")
    methods = {}
    for r in records:
        methods[r["method"]] = methods.get(r["method"], 0) + 1
    trace.log(agent, "Read policies & documents", "RAG + LLM + grounding check",
              f"{len(records)} facts extracted ({', '.join(f'{v} {k}' for k, v in methods.items())})", t)
    return {r["name"]: r["value"] for r in records}, records


def evidence_for(records, extra_queries=()):
    """The chunks the memo is allowed to cite: sources of the extracted facts + a few targeted searches."""
    ids = {cid for r in records if r["source_chunk"] for cid in r["source_chunk"].split(",")}
    evidence = {h["id"]: h for h in retriever.get_chunks(ids)}
    for q, source in extra_queries:
        for h in retriever.search(q, k=1, source=source):
            evidence[h["id"]] = h
    return evidence


def cite(records, name):
    """The chunk id to cite for an extracted fact (first one if several)."""
    r = next(r for r in records if r["name"] == name)
    return (r["source_chunk"] or "").split(",")[0]


# ------------------------------------------------------------------------------------- memo writing
def write_memo(agent, decision, facts, evidence, template_text, trace):
    """LLM writes the memo -> guardrails check it -> one rewrite with feedback -> else a safe template."""
    t = time.time()
    facts_json = json.dumps(facts, indent=1, default=str)
    ev_text = retriever.format_context(list(evidence.values()))
    prompt = f"DECISION: {decision}\n\nFACTS:\n{facts_json}\n\nEVIDENCE:\n{ev_text}"

    def check(text):
        g, bad = guardrails.groundedness(text, facts_json + "\n" + ev_text)
        c, cited = guardrails.citation_accuracy(text, set(evidence))
        return g, bad, c, cited

    memo, source = llm.chat(MEMO_SYSTEM, prompt, temperature=0.2), "llm"
    if not memo:
        memo, source = template_text, "template (offline)"
    g, bad, c, cited = check(memo)
    trace.log(agent, "Write memo + self-check", "LLM + guardrails" if source == "llm" else "template + guardrails",
              f"groundedness={g}, citation_accuracy={c}, unsupported={bad}", t)

    if source == "llm" and (g < 0.95 or c < 0.95):
        t = time.time()
        feedback = (f"Your memo failed review. Numbers not found in FACTS/EVIDENCE: {bad}. Invalid citations: "
                    f"{[x for x in cited if x not in evidence]}. Valid ids: {list(evidence)}. Rewrite it fixing these.")
        retry = llm.chat(MEMO_SYSTEM, f"{prompt}\n\nPREVIOUS DRAFT:\n{memo}\n\nREVIEW FEEDBACK:\n{feedback}")
        if retry and min(check(retry)[0], check(retry)[2]) >= 0.95:
            memo, source = retry, "llm (after self-correction)"
        else:
            memo, source = template_text, "template (LLM draft failed guardrails)"
        g, bad, c, cited = check(memo)
        trace.log(agent, "Reflect & rewrite memo", "LLM + guardrails", f"{source}: groundedness={g}, citations={c}", t)

    return {"agent": agent, "memo": memo, "memo_source": source, "llm": llm.model_name(), "groundedness": g,
            "unsupported_numbers": json.dumps(bad), "citation_accuracy": c, "citations": json.dumps(cited),
            "evidence": json.dumps(list(evidence.values()))}
