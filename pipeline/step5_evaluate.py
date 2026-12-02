"""
STEP 5 - Measure quality: the open-source version of the Azure AI Foundry evaluation KPIs.

KPI (Foundry name)                 How we measure it here
---------------------------------  ----------------------------------------------------------------------
Retrieval relevance                Golden question set: is the right document/page in the top 3? (Hit@3, MRR)
% of relevant data scanned         Files ingested / files in landing zone; pages + slides parsed / present
Reliability of extracted data      Facts the agents extracted vs the known answer key (ground_truth.json)
Hallucination / groundedness       Share of numbers in an answer that do NOT appear in its sources
Citation accuracy                  Share of [citations] that point to a real chunk the model was shown
Accuracy (false pos / false neg)   Attrition classifier: confusion matrix; regressors: MAE and R-squared
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so 'finance_agent' can be imported

import json

import pandas as pd
from pptx import Presentation
from pypdf import PdfReader

from finance_agent import db, qa, retriever
from finance_agent.config import DATA, RAW_DOCS

# question, document + page/slide/sheet that should be retrieved
GOLDEN = [
    ("What is the minimum salary increase floor?", "HR_Compensation_Policy_FY27.pdf", 1),
    ("Is there a cap on how much hike a role family can get?", "HR_Compensation_Policy_FY27.pdf", 1),
    ("How much does it cost us when an employee resigns?", "HR_Compensation_Policy_FY27.pdf", 2),
    ("Will we replace testers who leave, given AI automation?", "HR_Compensation_Policy_FY27.pdf", 2),
    ("What salary range can we offer new joiners?", "HR_Compensation_Policy_FY27.pdf", 2),
    ("How fast are AI/ML engineer salaries rising in the market?", "Market_Salary_Benchmark_2026.pdf", 1),
    ("How much will outsourcing partners raise their rates?", "Market_Salary_Benchmark_2026.pdf", 1),
    ("What EBITDA margin did we promise investors for FY27?", "Investor_Update_Q4_FY26.pdf", 1),
    ("How much money is approved for salary increases this quarter?", "Finance_Plan_FY27.xlsx", "Budget"),
    ("How much of our AI/ML work can we give to vendors?", "Sourcing_Vendor_Policy_FY27.pdf", 1),
    ("How quickly can we change the outsourcing mix?", "Sourcing_Vendor_Policy_FY27.pdf", 1),
    ("Which technology skills will be in demand next year?", "Investor_Presentation_Q4_FY26.pptx", 3),
    ("Will AI tools reduce the effort of our testing team?", "Investor_Presentation_Q4_FY26.pptx", 4),
    ("How much of the training budget must protect today's business?", "Learning_Development_Policy_FY27.pdf", 1),
    ("How soon must a training programme pay for itself?", "Learning_Development_Policy_FY27.pdf", 1),
    ("What happened to attrition at companies that paid below market?", "Market_Salary_Benchmark_2026.pdf", 1),
]


def status(value, target, higher_is_better=True):
    ok = value >= target if higher_is_better else value <= target
    return "PASS" if ok else "REVIEW"


def same(a, b):
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b) and all(abs(a[k] - b[k]) < 1e-6 for k in b)
    return abs(float(a) - float(b)) < 1e-6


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
    files = [f for f in RAW_DOCS.iterdir() if f.suffix in (".pdf", ".pptx", ".xlsx", ".csv")]
    cat = db.load("doc_catalog")
    present = (sum(len(PdfReader(f).pages) for f in files if f.suffix == ".pdf")
               + sum(len(Presentation(f).slides) for f in files if f.suffix == ".pptx"))
    parsed = cat[cat.type.isin(["pdf", "pptx"])].pages.sum()
    kpis += [("% relevant data scanned", "Files ingested", len(cat) / len(files), 1.0, True),
             ("% relevant data scanned", "PDF pages + slides parsed", parsed / present, 1.0, True)]

    # 3. Extraction reliability -------------------------------------------------------------------
    truth = json.loads((DATA / "ground_truth.json").read_text())
    checks = []
    for _, e in db.load("agent_extracted_params").iterrows():
        got = json.loads(e["value"]) if str(e["value"]).startswith("{") else float(e["value"])
        checks.append({"agent": e["agent"], "param": e["name"], "expected": json.dumps(truth[e["name"]]),
                       "extracted": json.dumps(got), "method": e["method"], "correct": same(got, truth[e["name"]]),
                       "llm_answer_rejected": bool(e["llm_rejected"])})
    ext_df = pd.DataFrame(checks)
    kpis += [("Reliability of data scanned", "Extraction accuracy", ext_df.correct.mean(), 1.0, True),
             ("Hallucination", "LLM extractions rejected by guardrail", ext_df.llm_answer_rejected.mean(), 0.2, False)]

    # 4 + 5. Groundedness & citations on RAG answers + the agents' memos --------------------------
    answers = [qa.answer(q) | {"question": q} for q, _, _ in GOLDEN]
    qa_df = pd.DataFrame([{k: a[k] for k in ("question", "answer", "groundedness", "citation_accuracy")}
                          | {"unsupported_numbers": json.dumps(a["unsupported_numbers"])} for a in answers])
    memos = db.load("memo")
    kpis += [("Hallucination", "Answers with an unsupported number", (qa_df.groundedness < 1).mean(), 0.1, False),
             ("Hallucination", "Groundedness (Q&A avg)", qa_df.groundedness.mean(), 0.95, True),
             ("Hallucination", "Groundedness (4 agent memos, min)", memos.groundedness.min(), 0.95, True),
             ("Citation accuracy", "Q&A citations valid", qa_df.citation_accuracy.mean(), 0.95, True),
             ("Citation accuracy", "Agent memo citations valid (min)", memos.citation_accuracy.min(), 0.95, True)]

    # 6. ML accuracy ---------------------------------------------------------------------------------
    mm = db.load("model_metrics").set_index("model")
    a = mm.loc["attrition"]
    kpis += [("Accuracy (FP / FN)", "Attrition model AUC", a.auc, 0.75, True),
             ("Accuracy (FP / FN)", "Attrition precision", a.precision, 0.4, True),
             ("Accuracy (FP / FN)", "Attrition recall", a.recall, 0.5, True),
             ("Accuracy (FP / FN)", "Attrition false positive rate", a.false_pos / (a.false_pos + a.true_neg), 0.2, False),
             ("Accuracy (FP / FN)", "Attrition false negative rate", a.false_neg / (a.false_neg + a.true_pos), 0.5, False),
             ("Accuracy (regression)", "Sourcing-quality model R-squared", mm.loc["sourcing"].r2, 0.8, True),
             ("Accuracy (regression)", "Training-return model R-squared", mm.loc["training"].r2, 0.7, True)]

    kpi_df = pd.DataFrame(kpis, columns=["kpi_group", "metric", "value", "target", "higher_is_better"])
    kpi_df["value"] = kpi_df.value.astype(float).round(3)
    kpi_df["status"] = [status(v, t, h) for v, t, h in zip(kpi_df.value, kpi_df.target, kpi_df.higher_is_better)]
    db.save(kpi_df, "kpis")
    db.save(ret, "eval_retrieval")
    db.save(ext_df, "eval_extraction")
    db.save(qa_df, "eval_qa")

    pd.set_option("display.width", 180, "display.max_colwidth", 60)
    print("Retrieval test:\n", ret.to_string(index=False), "\n")
    print("Extraction test:\n", ext_df[["agent", "param", "method", "correct", "llm_answer_rejected"]].to_string(index=False), "\n")
    print("KPI scorecard:\n", kpi_df[["kpi_group", "metric", "value", "target", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
