"""
STEP 1 - Create a realistic (but fake) set of enterprise finance documents.

In a real project these would already exist in SharePoint / a data lake.
We generate them so the PoC is fully self-contained and has no confidential data.

Output (data/raw_docs/):
  HR_Compensation_Policy_FY27.pdf      unstructured policy text  -> rules come from here
  Market_Salary_Benchmark_2026.pdf     PDF with a table          -> market movement per role
  Investor_Update_Q4_FY26.pdf          investor narrative        -> strategy / EBITDA guidance
  IT_Procurement_Guidelines.pdf        irrelevant "distractor"   -> tests that search ignores noise
  Finance_Plan_FY27.xlsx               budget + quarterly P&L    -> the hike budget
  HR_Attrition_History.csv             8 quarters of history     -> training data for XGBoost
  Current_Workforce.csv                today's employees         -> what we simulate on

Also writes data/ground_truth.json - the "answer key" we use later to measure extraction accuracy.
"""
import json

import numpy as np
import pandas as pd
from fpdf import FPDF

from poc.config import DATA, RAW_DOCS, ROLE_FAMILIES

rng = np.random.default_rng(42)

# ----------------------------------------------------------------------------------------------
# The hidden truth of our fake company. The AI pipeline must rediscover these from the documents.
# ----------------------------------------------------------------------------------------------
TRUTH = {
    "min_hike_pct": 2.0,                 # cost-of-living floor (policy)
    "max_hike_pct": 15.0,                # cap per role family (policy)
    "replacement_cost_factor": 0.60,     # cost of losing someone = 60% of annual salary (policy)
    "min_compa_ratio_new_joiner": 0.90,  # new-joiner offer band (policy)
    "max_compa_ratio_new_joiner": 1.10,
    "backfill_rate": {                   # AI trend: not every leaver is replaced (policy)
        "AI/ML Engineering": 1.0, "Data Engineering": 1.0, "Cloud & DevOps": 1.0,
        "Application Development": 0.8, "QA & Testing": 0.5, "IT Support": 0.4,
    },
    "market_movement_pct": {             # market benchmark report
        "AI/ML Engineering": 14.0, "Data Engineering": 10.0, "Cloud & DevOps": 9.0,
        "Application Development": 7.0, "QA & Testing": 4.0, "IT Support": 3.0,
    },
    "hike_budget_pct_of_payroll": 7.0,   # finance plan (Excel)
    "ebitda_floor_pct": 18.0,            # investor guidance
}
FAMILY_PROFILE = {   # headcount, avg salary (INR lakhs per annum)
    "AI/ML Engineering": (140, 30.0), "Data Engineering": (180, 22.0), "Cloud & DevOps": (170, 20.0),
    "Application Development": (380, 15.0), "QA & Testing": (190, 10.0), "IT Support": (140, 7.0),
}


# ---------------------------------------------------------------- employee data (CSV)
def attrition_probability(df):
    """The 'real world' behaviour we want XGBoost to learn. (A real project never sees this.)"""
    gap = df["market_movement_pct"] - df["last_hike_pct"]          # how far behind market we paid
    underpaid_star = ((df["performance_rating"] >= 4) & (gap > 0)) * gap * 0.12
    logit = (-2.1 + 0.20 * gap + 3.0 * (1 - df["compa_ratio"]) + underpaid_star
             - 0.07 * df["tenure_years"].clip(upper=10) + 0.015 * df["months_since_promotion"])
    return 1 / (1 + np.exp(-logit))


def make_employees(n, quarter_label, market_shift=0.0, historic=True):
    fam = rng.choice(ROLE_FAMILIES, size=n, p=np.array([FAMILY_PROFILE[f][0] for f in ROLE_FAMILIES]) / 1200)
    df = pd.DataFrame({"role_family": fam})
    df["band"] = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.30, 0.30, 0.22, 0.13, 0.05])
    df["compa_ratio"] = rng.normal(1.0, 0.10, n).clip(0.70, 1.30).round(2)
    midpoint = df["role_family"].map(lambda f: FAMILY_PROFILE[f][1]) * (0.6 + 0.25 * df["band"])
    df["annual_salary_lakhs"] = (midpoint * df["compa_ratio"]).round(2)
    df["performance_rating"] = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.04, 0.12, 0.50, 0.26, 0.08])
    df["tenure_years"] = rng.gamma(2.0, 1.8, n).clip(0.2, 20).round(1)
    df["months_since_promotion"] = rng.integers(0, 48, n)
    df["market_movement_pct"] = (df["role_family"].map(TRUTH["market_movement_pct"]) + market_shift
                                 + rng.normal(0, 0.8, n)).clip(1).round(1)
    if historic:   # past hike decisions varied a lot -> lets the model learn hike vs attrition
        df["last_hike_pct"] = (rng.uniform(0, 14, n) + (df["performance_rating"] - 3) * 1.0).clip(0, 16).round(1)
        df["left_within_12m"] = (rng.random(n) < attrition_probability(df)).astype(int)
    df.insert(0, "quarter", quarter_label)
    return df


# ---------------------------------------------------------------- PDF helpers
class Doc(FPDF):
    def __init__(self, title):
        super().__init__()
        self.doc_title = title
        self.set_auto_page_break(True, margin=18)

    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(110)
        self.cell(0, 8, f"Acme Technologies Ltd. | {self.doc_title} | CONFIDENTIAL (synthetic data)", align="L")
        self.ln(10)
        self.set_text_color(0)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "", 8)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def h1(self, t):
        self.set_font("Helvetica", "B", 15); self.multi_cell(0, 8, t); self.ln(2)

    def h2(self, t):
        self.set_font("Helvetica", "B", 12); self.ln(2); self.multi_cell(0, 7, t); self.ln(1)

    def p(self, t):
        self.set_font("Helvetica", "", 10.5); self.multi_cell(0, 5.6, t); self.ln(2)

    def table(self, rows, widths):
        for i, row in enumerate(rows):
            self.set_font("Helvetica", "B" if i == 0 else "", 10)
            for cell, w in zip(row, widths):
                self.cell(w, 7, str(cell), border=1)
            self.ln(7)
        self.ln(3)


def policy_pdf():
    d = Doc("HR Compensation Policy FY27"); d.add_page()
    d.h1("HR Compensation & Rewards Policy - FY27")
    d.p("Owner: Chief People Officer. Approved by the Board Remuneration Committee. Effective from Q1 FY27. "
        "This policy governs annual and quarterly salary revisions, new-joiner offers and workforce cost "
        "planning for all permanent employees in India.")
    d.h2("1. Purpose")
    d.p("The policy balances three goals: staying competitive for critical skills, protecting EBITDA margins "
        "committed to investors, and treating employees fairly and transparently.")
    d.h2("2. Salary revision guardrails")
    d.p(f"2.1 Cost-of-living floor: every role family receives a minimum annual increase of {TRUTH['min_hike_pct']}% "
        "so that real wages are protected against inflation, regardless of business performance.")
    d.p(f"2.2 Cap: no role family may receive an average increase above {TRUTH['max_hike_pct']}% in a single cycle. "
        "Exceptions require CEO and CFO approval.")
    d.p("2.3 The total cost of increases must stay within the compensation budget approved in the Finance Plan.")
    d.p("2.4 High performers (rating 4 or 5) must not be paid below a compa-ratio of 0.95.")
    d.add_page()
    d.h2("3. Cost of attrition")
    d.p(f"3.1 For workforce planning, the replacement cost of an employee who leaves is estimated at "
        f"{int(TRUTH['replacement_cost_factor'] * 100)}% of annual salary. This covers recruitment fees, notice-period "
        "buy-outs, onboarding and the productivity lost while a new hire ramps up.")
    d.p("3.2 AI-assisted automation is changing demand for some roles. Based on the FY27 workforce plan, only "
        f"{int(TRUTH['backfill_rate']['QA & Testing'] * 100)}% of QA & Testing leavers and "
        f"{int(TRUTH['backfill_rate']['IT Support'] * 100)}% of IT Support leavers will be backfilled. "
        f"Application Development leavers will be backfilled at {int(TRUTH['backfill_rate']['Application Development'] * 100)}%. "
        "All other role families are backfilled at 100%.")
    d.h2("4. New-joiner salary bands")
    d.p(f"4.1 Offers to new joiners must fall between a compa-ratio of {TRUTH['min_compa_ratio_new_joiner']:.2f} and "
        f"{TRUTH['max_compa_ratio_new_joiner']:.2f} of the band midpoint. Offers outside this range need HR Business "
        "Partner approval. Band midpoints are refreshed twice a year using the external market benchmark.")
    d.h2("5. Travel and allowances")
    d.p("5.1 Domestic travel is reimbursed at economy fare. Meal allowance is INR 1,500 per day in metro cities. "
        "These amounts are outside the scope of salary revision budgets.")
    d.output(RAW_DOCS / "HR_Compensation_Policy_FY27.pdf")


def market_pdf():
    d = Doc("Market Salary Benchmark 2026"); d.add_page()
    d.h1("India Technology Salary Benchmark 2026")
    d.p("Prepared by an independent compensation survey across 140 technology employers. The table shows the "
        "expected market salary movement for the next 12 months and the demand outlook for each role family.")
    rows = [["Role family", "Expected market movement", "Demand outlook"]]
    outlook = {14.0: "Very high", 10.0: "High", 9.0: "High", 7.0: "Moderate", 4.0: "Declining", 3.0: "Declining"}
    for f in ROLE_FAMILIES:
        m = TRUTH["market_movement_pct"][f]
        rows.append([f, f"{m:.1f}%", outlook[m]])
    d.table(rows, [70, 60, 50])
    d.h2("Key findings")
    d.p("Generative AI adoption is the single biggest driver of pay movement. Employers are competing hard for "
        "AI/ML engineers, with counter-offers common. Demand for manual testing and L1 support is declining as "
        "AI-assisted test generation and AI service-desk agents mature; pay movement there is close to inflation.")
    d.p("Companies that paid below market for critical skills in 2025 saw voluntary attrition of 22-28% in those "
        "roles, compared with 11-13% for those paying at or above market.")
    d.output(RAW_DOCS / "Market_Salary_Benchmark_2026.pdf")


def investor_pdf():
    d = Doc("Investor Update Q4 FY26"); d.add_page()
    d.h1("Investor Update - Q4 FY26")
    d.p("Revenue grew 11.4% year on year to INR 2,140 crore. EBITDA margin was 18.9%, ahead of guidance.")
    d.h2("FY27 guidance")
    d.p(f"Management guides to an EBITDA margin of at least {TRUTH['ebitda_floor_pct']}% for FY27 while continuing "
        "to invest in AI capabilities. Workforce cost is the largest expense line at roughly 58% of revenue.")
    d.h2("Talent strategy")
    d.p("We will reskill testing and support staff into AI-augmented roles and grow the AI/ML practice by 30%. "
        "Retention of critical AI talent is a board-level priority. Compensation decisions will be "
        "differentiated by skill demand rather than uniform across the company.")
    d.output(RAW_DOCS / "Investor_Update_Q4_FY26.pdf")


def distractor_pdf():
    d = Doc("IT Procurement Guidelines"); d.add_page()
    d.h1("IT Asset Procurement Guidelines")
    d.p("Laptops are refreshed every 4 years. Purchases above INR 5 lakh need three vendor quotes. "
        "Cloud spend is reviewed monthly by the FinOps team, with a target of 15% savings via reserved instances. "
        "Software licences must be approved by the CIO office.")
    d.output(RAW_DOCS / "IT_Procurement_Guidelines.pdf")


def finance_excel(current):
    payroll = current["annual_salary_lakhs"].sum()
    budget = payroll * TRUTH["hike_budget_pct_of_payroll"] / 100
    TRUTH["hike_budget_lakhs"] = round(budget, 1)
    budget_df = pd.DataFrame({
        "Item": ["Digital Engineering BU annual payroll (INR lakhs)", "Salary increase budget Q1 FY27 (INR lakhs, annualised)",
                 "Increase budget as % of payroll", "Target EBITDA margin FY27 (%)"],
        "Value": [round(payroll, 1), round(budget, 1), TRUTH["hike_budget_pct_of_payroll"], TRUTH["ebitda_floor_pct"]],
    })
    quarters = ["Q1 FY25", "Q2 FY25", "Q3 FY25", "Q4 FY25", "Q1 FY26", "Q2 FY26", "Q3 FY26", "Q4 FY26"]
    rev = np.round(np.linspace(440, 560, 8) + rng.normal(0, 6, 8), 1)
    pnl = pd.DataFrame({"Quarter": quarters, "Revenue (INR crore)": rev,
                        "Workforce cost (INR crore)": np.round(rev * rng.uniform(0.56, 0.60, 8), 1),
                        "EBITDA margin (%)": np.round(rng.uniform(17.8, 19.4, 8), 1),
                        "Voluntary attrition (%)": np.round(np.linspace(13, 17.5, 8) + rng.normal(0, 0.6, 8), 1)})
    hc = current.groupby("role_family").agg(headcount=("band", "size"),
                                            avg_salary_lakhs=("annual_salary_lakhs", "mean")).round(1).reset_index()
    with pd.ExcelWriter(RAW_DOCS / "Finance_Plan_FY27.xlsx") as xw:
        budget_df.to_excel(xw, sheet_name="Budget", index=False)
        pnl.to_excel(xw, sheet_name="PnL_Quarterly", index=False)
        hc.to_excel(xw, sheet_name="Headcount", index=False)


def main():
    history = pd.concat([make_employees(1200, q, market_shift=s) for q, s in
                         zip(["Q1 FY25", "Q2 FY25", "Q3 FY25", "Q4 FY25", "Q1 FY26", "Q2 FY26", "Q3 FY26", "Q4 FY26"],
                             [-4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5])], ignore_index=True)
    history.insert(1, "employee_id", [f"H{i:05d}" for i in range(len(history))])
    history.to_csv(RAW_DOCS / "HR_Attrition_History.csv", index=False)

    current = make_employees(1200, "Q1 FY27", historic=False)
    current.insert(1, "employee_id", [f"E{i:05d}" for i in range(len(current))])
    current.to_csv(RAW_DOCS / "Current_Workforce.csv", index=False)

    policy_pdf(); market_pdf(); investor_pdf(); distractor_pdf(); finance_excel(current)
    (DATA / "ground_truth.json").write_text(json.dumps(TRUTH, indent=2))

    print(f"History rows: {len(history):,}  (attrition rate {history['left_within_12m'].mean():.1%})")
    print(f"Current workforce: {len(current):,} employees")
    for f in sorted(RAW_DOCS.iterdir()):
        print(f"  created {f.name}")


if __name__ == "__main__":
    main()
