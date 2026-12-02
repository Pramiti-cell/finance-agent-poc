"""
STEP 5 - Measure quality: the open-source version of the Azure AI Foundry evaluation KPIs.

KPI (Foundry name)                 How we measure it here
---------------------------------  ----------------------------------------------------------------------
Retrieval relevance                Golden question set: is the right document/page in the top 3? (Hit@3, MRR)
% of relevant data scanned         Files ingested / files in landing zone; pages parsed / pages present
Reliability of extracted data      Agent-extracted policy values vs the known answer key (ground_truth.json)
Hallucination / groundedness       Share of numbers in an answer that do NOT appear in its sources
Citation accuracy                  Share of [citations] that point to a real chunk the model was shown
Accuracy (false pos / false neg)   XGBoost confusion matrix on an unseen quarter
"""
import json

import pandas as pd
from pypdf import PdfReader

from poc import db, qa, retriever
from poc.config import DATA, RAW_DOCS

# question, document + page that should be retrieved
GOLDEN = [
    ("What is the minimum salary increase floor?", "HR_Compensation_Policy_FY27.pdf", 1),
    ("Is there a cap on how much hike a role family can get?", "HR_Compensation_Policy_FY27.pdf", 1),
    ("How much does it cost us when an employee resigns?", "HR_Compensation_Policy_FY27.pdf", 2),
    ("Will we replace testers who leave, given AI automation?", "HR_Compensation_Policy_FY27.pdf", 2),
    ("What salary range can we offer new joiners?", "HR_Compensation_Policy_FY27.pdf", 2),
    ("How fast are AI/ML engineer salaries rising in the market?", "Market_Salary_Benchmark_2026.pdf", 1),
    ("What EBITDA margin did we promise investors for FY27?", "Investor_Update_Q4_FY26.pdf", 1),
    ("How much money is approved for salary increases this quarter?", "Finance_Plan_FY27.xlsx", "Budget"),
    ("What happened to attrition at companies that paid below market?", "Market_Salary_Benchmark_2026.pdf", 1),
    ("What is the talent strategy for testing and support staff?", "Investor_Update_Q4_FY26.pdf", 1),
]


def status(value, target, higher_is_better=True):
    ok = value >= target if higher_is_better else value <= target
    return "PASS" if ok else "REVIEW"


def main():
    kpis = []

    # 1. Retrieval relevance ------------------------------------------------------------------
    rows = []
    for q, src, page in GOLDEN:
        hits = retriever.search(q, k=3)
        rank = next((i + 1 for i, h in enumerate(hits) if h["source"] == src and str(h["page"]) == str(page)), None)
        rows.append({"question": q, "expected": f"{src} p{page}", "top_hit": f"{hits[0]['source']} p{hits[0]['page']}",
                     "rank": rank, "top_score": hits[0]["score"]})
    ret = pd.DataFrame(rows)
    hit3 = ret["rank"].notna().mean()
    mrr = ret["rank"].apply(lambda r: 1 / r if pd.notna(r) else 0).mean()
    kpis += [("Retrieval relevance", "Hit@3", hit3, 0.9, True),
             ("Retrieval relevance", "MRR", mrr, 0.7, True)]

    # 2. Coverage ------------------------------------------------------------------------------
    files = [f for f in RAW_DOCS.iterdir() if f.suffix in (".pdf", ".xlsx", ".csv")]
    cat = db.load("doc_catalog")
    pdf_pages = sum(len(PdfReader(f).pages) for f in files if f.suffix == ".pdf")
    parsed_pages = cat[cat.type == "pdf"].pages.sum()
    kpis += [("% relevant data scanned", "Files ingested", len(cat) / len(files), 1.0, True),
             ("% relevant data scanned", "PDF pages parsed", parsed_pages / pdf_pages, 1.0, True)]

    # 3. Extraction reliability -------------------------------------------------------------------
    truth = json.loads((DATA / "ground_truth.json").read_text())
    ext = db.load("agent_extracted_params")
    checks = []
    for _, e in ext.iterrows():
        exp = truth[e["name"]]
        got = json.loads(e["value"]) if e["name"] == "backfill_rate" else float(e["value"])
        ok = got == exp if isinstance(exp, dict) else abs(got - exp) < 1e-6
        checks.append({"param": e["name"], "expected": json.dumps(exp), "extracted": json.dumps(got),
                       "method": e["method"], "correct": ok, "llm_answer_rejected": bool(e["llm_rejected"])})
    ext_df = pd.DataFrame(checks)
    kpis += [("Reliability of data scanned", "Extraction accuracy", ext_df.correct.mean(), 1.0, True),
             ("Hallucination", "LLM extractions rejected by guardrail",
              ext_df.llm_answer_rejected.mean(), 0.2, False)]

    # 4 + 5. Groundedness & citations on RAG answers + the agent memo ---------------------------------
    answers = [qa.answer(q) | {"question": q} for q, _, _ in GOLDEN]
    qa_df = pd.DataFrame([{k: a[k] for k in ("question", "answer", "groundedness", "citation_accuracy")}
                          | {"unsupported_numbers": json.dumps(a["unsupported_numbers"])} for a in answers])
    memo = db.load("memo").iloc[0]
    hallucination_rate = (qa_df.groundedness < 1).mean()
    kpis += [("Hallucination", "Answers with an unsupported number", hallucination_rate, 0.1, False),
             ("Hallucination", "Groundedness (Q&A avg)", qa_df.groundedness.mean(), 0.95, True),
             ("Hallucination", "Groundedness (CFO memo)", memo.groundedness, 0.95, True),
             ("Citation accuracy", "Q&A citations valid", qa_df.citation_accuracy.mean(), 0.95, True),
             ("Citation accuracy", "CFO memo citations valid", memo.citation_accuracy, 0.95, True)]

    # 6. ML accuracy ---------------------------------------------------------------------------------
    m = db.load("model_metrics").iloc[0]
    fp_rate = m.false_pos / (m.false_pos + m.true_neg)
    fn_rate = m.false_neg / (m.false_neg + m.true_pos)
    kpis += [("Accuracy (FP / FN)", "AUC", m.auc, 0.75, True),
             ("Accuracy (FP / FN)", "Precision", m.precision, 0.4, True),
             ("Accuracy (FP / FN)", "Recall", m.recall, 0.5, True),
             ("Accuracy (FP / FN)", "False positive rate", fp_rate, 0.2, False),
             ("Accuracy (FP / FN)", "False negative rate", fn_rate, 0.5, False)]

    kpi_df = pd.DataFrame(kpis, columns=["kpi_group", "metric", "value", "target", "higher_is_better"])
    kpi_df["value"] = kpi_df.value.astype(float).round(3)
    kpi_df["status"] = [status(v, t, h) for v, t, h in zip(kpi_df.value, kpi_df.target, kpi_df.higher_is_better)]
    db.save(kpi_df, "kpis")
    db.save(ret, "eval_retrieval")
    db.save(ext_df, "eval_extraction")
    db.save(qa_df, "eval_qa")

    pd.set_option("display.width", 160, "display.max_colwidth", 70)
    print("Retrieval test:\n", ret.to_string(index=False), "\n")
    print("Extraction test:\n", ext_df[["param", "method", "correct", "llm_answer_rejected"]].to_string(index=False), "\n")
    print("KPI scorecard:\n", kpi_df[["kpi_group", "metric", "value", "target", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
