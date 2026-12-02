"""
STEP 1 - Create a realistic (but fake) set of enterprise finance documents.

In a real project these would already exist in SharePoint / a data lake.
We generate them so the PoC is fully self-contained and has no confidential data.

Output (data/raw_docs/):
  HR_Compensation_Policy_FY27.pdf        salary floor/cap, attrition cost, backfill, new-joiner bands   (use case 3)
  Sourcing_Vendor_Policy_FY27.pdf        outsourcing limits, quality floor, rework cost                 (use case 1)
  Learning_Development_Policy_FY27.pdf   learning budget split rules, payback target                    (use case 2)
  Market_Salary_Benchmark_2026.pdf       tables: salary movement + vendor rate increase by role
  Investor_Update_Q4_FY26.pdf            investor narrative, EBITDA guidance
  Investor_Presentation_Q4_FY26.pptx     investor deck: technology demand outlook, AI productivity, strategy
  IT_Procurement_Guidelines.pdf          irrelevant "distractor" -> tests that search ignores noise
  Finance_Plan_FY27.xlsx                 budgets, quarterly P&L, salary bands, hiring plan,
                                         sourcing history, training history (the "finance Excel calculations")
  HR_Attrition_History.csv               8 quarters of employee history  -> trains the attrition model
  Current_Workforce.csv                  today's employees               -> what we simulate on

Also writes data/ground_truth.json - the "answer key" we use later to measure extraction accuracy.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so 'finance_agent' can be imported

import json

import numpy as np
import pandas as pd
from fpdf import FPDF
from pptx import Presentation
from pptx.util import Inches, Pt

from finance_agent.config import (BUSINESS_UNITS, DATA, HISTORY_QUARTERS, OUR_BU, RAW_DOCS, ROLE_FAMILIES,
                        SKILL_AREAS)

rng = np.random.default_rng(42)

# ----------------------------------------------------------------------------------------------
# The hidden truth of our fake company. The AI pipeline must rediscover these from the documents.
# ----------------------------------------------------------------------------------------------
TRUTH = {
    # --- HR compensation policy (use case 3)
    "min_hike_pct": 2.0,
    "max_hike_pct": 15.0,
    "replacement_cost_factor": 0.60,
    "min_compa_ratio_new_joiner": 0.90,
    "max_compa_ratio_new_joiner": 1.10,
    "backfill_rate": {"AI/ML Engineering": 1.0, "Data Engineering": 1.0, "Cloud & DevOps": 1.0,
                      "Application Development": 0.8, "QA & Testing": 0.5, "IT Support": 0.4},
    "midpoint_adjust_factor": {"Very high": 1.0, "High": 0.75, "Moderate": 0.5, "Declining": 0.0},
    # --- market benchmark PDF (tables)
    "market_movement_pct": {"AI/ML Engineering": 14.0, "Data Engineering": 10.0, "Cloud & DevOps": 9.0,
                            "Application Development": 7.0, "QA & Testing": 4.0, "IT Support": 3.0},
    "vendor_rate_increase_pct": {"AI/ML Engineering": 12.0, "Data Engineering": 8.0, "Cloud & DevOps": 7.0,
                                 "Application Development": 5.0, "QA & Testing": 3.0, "IT Support": 2.0},
    # --- sourcing policy (use case 1)
    "max_outsource_share": {"AI/ML Engineering": 0.15, "Data Engineering": 0.30, "Cloud & DevOps": 0.50,
                            "Application Development": 0.70, "QA & Testing": 0.80, "IT Support": 0.90},
    "max_quarterly_shift_pp": 15.0,
    "rework_cost_factor": 0.50,
    "min_quality_score": 85.0,
    # --- investor deck (PPT)
    "ai_productivity_gain": {"AI/ML Engineering": 0.0, "Data Engineering": 0.0, "Cloud & DevOps": 0.0,
                             "Application Development": 0.10, "QA & Testing": 0.25, "IT Support": 0.20},
    "skill_demand_growth_pct": {"Generative AI": 35.0, "Data & Analytics": 18.0, "Cloud Native": 12.0,
                                "Cybersecurity": 15.0, "Core App Development": 4.0, "Legacy Platforms": -12.0},
    # --- learning & development policy (use case 2)
    "min_current_business_share": 0.40,
    "max_single_area_share": 0.35,
    "payback_quarters": 4.0,
    # --- finance plan (Excel) + investor guidance
    "hike_budget_pct_of_payroll": 7.0,
    "ld_budget_pct_of_payroll": 1.2,
    "ebitda_floor_pct": 18.0,
}
FAMILY_PROFILE = {   # headcount, avg salary (INR lakhs per annum)
    "AI/ML Engineering": (140, 30.0), "Data Engineering": (180, 22.0), "Cloud & DevOps": (170, 20.0),
    "Application Development": (380, 15.0), "QA & Testing": (190, 10.0), "IT Support": (140, 7.0),
}
DEMAND_OUTLOOK = {14.0: "Very high", 10.0: "High", 9.0: "High", 7.0: "Moderate", 4.0: "Declining", 3.0: "Declining"}
PLANNED_HIRES = {"AI/ML Engineering": 40, "Data Engineering": 25, "Cloud & DevOps": 20,
                 "Application Development": 30, "QA & Testing": 5, "IT Support": 3}

# hidden behaviour for use case 1 (sourcing) and use case 2 (training)
VENDOR_RATE = {"AI/ML Engineering": 52.0, "Data Engineering": 33.0, "Cloud & DevOps": 29.0,
               "Application Development": 17.0, "QA & Testing": 14.0, "IT Support": 7.0}   # lakhs / FTE / year
QUALITY_SENSITIVITY = {"AI/ML Engineering": 0.60, "Data Engineering": 0.45, "Cloud & DevOps": 0.30,
                       "Application Development": 0.18, "QA & Testing": 0.10, "IT Support": 0.08}
OUR_CURRENT_SHARE = {"AI/ML Engineering": 0.10, "Data Engineering": 0.25, "Cloud & DevOps": 0.35,
                     "Application Development": 0.45, "QA & Testing": 0.55, "IT Support": 0.60}
TRAINING_RETURN_K = {"Generative AI": 2.2, "Data & Analytics": 2.1, "Cloud Native": 2.0, "Cybersecurity": 2.0,
                     "Core App Development": 2.8, "Legacy Platforms": 2.4}
DEMAND_PATH = {"Generative AI": (5, 31), "Data & Analytics": (10, 16), "Cloud Native": (8, 12),   # start -> latest
               "Cybersecurity": (10, 14), "Core App Development": (6, 4), "Legacy Platforms": (0, -10)}


# ================================================================ HR data (CSV) - use case 3
def attrition_probability(df):
    """The 'real world' behaviour we want XGBoost to learn. (A real project never sees this.)"""
    gap = df["market_movement_pct"] - df["last_hike_pct"]          # how far behind market we paid
    underpaid_star = ((df["performance_rating"] >= 4) & (gap > 0)) * gap * 0.12
    logit = (-2.1 + 0.20 * gap + 3.0 * (1 - df["compa_ratio"]) + underpaid_star
             - 0.07 * df["tenure_years"].clip(upper=10) + 0.015 * df["months_since_promotion"])
    return 1 / (1 + np.exp(-logit))


def band_midpoint(family, band):
    return pd.Series(family).map(lambda f: FAMILY_PROFILE[f][1]).to_numpy() * (0.6 + 0.25 * np.asarray(band))


def make_employees(n, quarter_label, market_shift=0.0, historic=True):
    fam = rng.choice(ROLE_FAMILIES, size=n, p=np.array([FAMILY_PROFILE[f][0] for f in ROLE_FAMILIES]) / 1200)
    df = pd.DataFrame({"role_family": fam})
    df["band"] = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.30, 0.30, 0.22, 0.13, 0.05])
    df["compa_ratio"] = rng.normal(1.0, 0.10, n).clip(0.70, 1.30).round(2)
    df["annual_salary_lakhs"] = (band_midpoint(df["role_family"], df["band"]) * df["compa_ratio"]).round(2)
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


# ================================================================ sourcing history - use case 1
def sourcing_history(avg_salary):
    rows = []
    for bu in BUSINESS_UNITS:
        scale = 1.0 if bu == OUR_BU else rng.uniform(0.6, 1.4)
        for fam in ROLE_FAMILIES:
            if bu == OUR_BU:   # our BU drifted towards today's mix
                target = OUR_CURRENT_SHARE[fam]
                start = np.clip(target + rng.uniform(-0.25, 0.25), 0.02, 0.85)
                path = np.linspace(start, target, len(HISTORY_QUARTERS)) + rng.normal(0, 0.03, len(HISTORY_QUARTERS))
                path[-1] = target
            else:              # other BUs tried very different mixes -> rich training data
                path = rng.uniform(0.0, 0.85) + np.cumsum(rng.normal(0, 0.09, len(HISTORY_QUARTERS)))
            path = np.clip(path, 0, 0.92)
            prev = path[0] - rng.normal(0, 0.05)
            for qi, (q, share) in enumerate(zip(HISTORY_QUARTERS, path)):
                change_pp = (share - prev) * 100
                quality = (95 - QUALITY_SENSITIVITY[fam] * 100 * share ** 1.5 - 0.12 * abs(change_pp)
                           + rng.normal(0, 1.5))
                rows.append({
                    "business_unit": bu, "quarter": q, "role_family": fam,
                    "capacity_fte": round(FAMILY_PROFILE[fam][0] * scale / (1 - OUR_CURRENT_SHARE[fam])),
                    "outsource_share": round(float(share), 3), "change_in_share_pp": round(float(change_pp), 1),
                    "inhouse_cost_per_fte_lakhs": round(avg_salary[fam] * 1.35 * (1 + 0.025 * qi), 2),
                    "vendor_cost_per_fte_lakhs": round(VENDOR_RATE[fam] * (1 + 0.015 * qi), 2),
                    "quality_score": round(float(np.clip(quality, 50, 100)), 1),
                })
                prev = share
    return pd.DataFrame(rows)


# ================================================================ training history - use case 2
def training_history():
    rows = []
    for bu in BUSINESS_UNITS:
        for qi, q in enumerate(HISTORY_QUARTERS):
            for area in SKILL_AREAS:
                start, end = DEMAND_PATH[area]
                demand = start + (end - start) * qi / (len(HISTORY_QUARTERS) - 1) + rng.normal(0, 1.5)
                for prog in range(1 if bu == OUR_BU else 3):        # other BUs ran several programmes each
                    spend = rng.uniform(2, 130) if bu != OUR_BU else rng.uniform(25, 65)
                    ret = TRAINING_RETURN_K[area] * spend ** 0.75 * (1 + demand / 40) * rng.lognormal(0, 0.12)
                    rows.append({"business_unit": bu, "quarter": q, "skill_area": area, "programme": prog + 1,
                                 "spend_lakhs": round(spend, 1), "trainees": int(spend / rng.uniform(0.4, 0.6)),
                                 "demand_growth_pct": round(demand, 1),
                                 "margin_uplift_next_4q_lakhs": round(max(ret, 0), 1)})
    return pd.DataFrame(rows)


# ================================================================ PDF helpers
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


def pct(x):
    return f"{int(round(x * 100))}%"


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
        f"{pct(TRUTH['replacement_cost_factor'])} of annual salary. This covers recruitment fees, notice-period "
        "buy-outs, onboarding and the productivity lost while a new hire ramps up.")
    d.p("3.2 AI-assisted automation is changing demand for some roles. Based on the FY27 workforce plan, only "
        f"{pct(TRUTH['backfill_rate']['QA & Testing'])} of QA & Testing leavers and "
        f"{pct(TRUTH['backfill_rate']['IT Support'])} of IT Support leavers will be backfilled. "
        f"Application Development leavers will be backfilled at {pct(TRUTH['backfill_rate']['Application Development'])}. "
        "All other role families are backfilled at 100%.")
    d.h2("4. New-joiner salary bands")
    d.p(f"4.1 Offers to new joiners must fall between a compa-ratio of {TRUTH['min_compa_ratio_new_joiner']:.2f} and "
        f"{TRUTH['max_compa_ratio_new_joiner']:.2f} of the band midpoint. Offers outside this range need HR Business "
        "Partner approval.")
    f = TRUTH["midpoint_adjust_factor"]
    d.p(f"4.2 Band midpoints are refreshed every quarter using the external market benchmark. Midpoints are revised "
        f"by {pct(f['Very high'])} of the market movement for Very high demand roles, {pct(f['High'])} of the market "
        f"movement for High demand roles, {pct(f['Moderate'])} of the market movement for Moderate demand roles and "
        f"{pct(f['Declining'])} of the market movement for Declining demand roles.")
    d.p("4.3 New-joiner offers must not exceed the pay of existing employees in the same band and role by a "
        "wide margin (salary inversion). HR monitors the share of existing employees paid below the new-joiner minimum.")
    d.h2("5. Travel and allowances")
    d.p("5.1 Domestic travel is reimbursed at economy fare. Meal allowance is INR 1,500 per day in metro cities. "
        "These amounts are outside the scope of salary revision budgets.")
    d.output(RAW_DOCS / "HR_Compensation_Policy_FY27.pdf")


def sourcing_pdf():
    d = Doc("Sourcing & Vendor Policy FY27"); d.add_page()
    d.h1("Sourcing & Vendor Management Policy - FY27")
    d.p("Owner: Chief Procurement Officer and CFO. This policy sets how much delivery capacity may be outsourced "
        "to partners, by role family, and how sourcing changes are governed each quarter.")
    d.h2("1. Strategic limits on outsourcing")
    d.p("1.1 Intellectual-property-critical work stays in-house. The following limits apply to the share of each "
        "role family's delivery capacity that may be outsourced:")
    for fam in ROLE_FAMILIES:
        d.p(f"- a maximum of {pct(TRUTH['max_outsource_share'][fam])} of {fam} capacity may be outsourced.")
    d.h2("2. Pace of change")
    d.p(f"2.1 To protect delivery continuity, the outsourcing share of a role family may not change by more than "
        f"{TRUTH['max_quarterly_shift_pp']:.0f} percentage points in a single quarter. Larger moves are phased "
        "over several quarters.")
    d.h2("3. Quality and rework")
    d.p(f"3.1 Every delivery stream must maintain a minimum delivery quality score of {TRUTH['min_quality_score']:.0f} "
        "(on-time delivery and defect-free acceptance, scale 0-100).")
    d.p(f"3.2 For business cases, rework is costed at {pct(TRUTH['rework_cost_factor'])} of the delivery cost of the "
        "work that failed quality checks.")
    d.h2("4. Vendor governance")
    d.p("4.1 No single vendor may hold more than 40% of outsourced spend. Contracts above INR 2 crore need CFO approval.")
    d.output(RAW_DOCS / "Sourcing_Vendor_Policy_FY27.pdf")


def ld_pdf():
    d = Doc("Learning & Development Policy FY27"); d.add_page()
    d.h1("Learning & Development Investment Policy - FY27")
    d.p("Owner: Chief Learning Officer and CFO. This policy governs how the quarterly learning budget is split "
        "between future-facing skills and the skills that serve today's business.")
    d.h2("1. Budget split")
    d.p(f"1.1 At least {pct(TRUTH['min_current_business_share'])} of the quarterly learning budget must be spent on "
        "skills that serve current business (Core App Development and Legacy Platforms), so that existing client "
        "commitments are protected.")
    d.p(f"1.2 No single skill area may receive more than {pct(TRUTH['max_single_area_share'])} of the quarterly "
        "learning budget, to avoid concentration risk.")
    d.h2("2. Return on investment")
    d.p(f"2.1 Training programmes are expected to pay back within {TRUTH['payback_quarters']:.0f} quarters through "
        "margin uplift (higher billing rates, new project wins, lower subcontracting).")
    d.p("2.2 Programmes that do not pay back are reviewed by the CFO before the next funding cycle.")
    d.output(RAW_DOCS / "Learning_Development_Policy_FY27.pdf")


def market_pdf():
    d = Doc("Market Salary Benchmark 2026"); d.add_page()
    d.h1("India Technology Salary Benchmark 2026")
    d.p("Prepared by an independent compensation survey across 140 technology employers. The table shows the "
        "expected market salary movement for the next 12 months and the demand outlook for each role family.")
    rows = [["Role family", "Expected market movement", "Demand outlook"]]
    for f in ROLE_FAMILIES:
        m = TRUTH["market_movement_pct"][f]
        rows.append([f, f"{m:.1f}%", DEMAND_OUTLOOK[m]])
    d.table(rows, [70, 60, 50])
    d.h2("Key findings")
    d.p("Generative AI adoption is the single biggest driver of pay movement. Employers are competing hard for "
        "AI/ML engineers, with counter-offers common. Demand for manual testing and L1 support is declining as "
        "AI-assisted test generation and AI service-desk agents mature; pay movement there is close to inflation.")
    d.p("Companies that paid below market for critical skills in 2025 saw voluntary attrition of 22-28% in those "
        "roles, compared with 11-13% for those paying at or above market.")
    d.h2("Outsourcing partner rates")
    d.p("Expected increase in IT services vendor rates over the next 12 months, by role family:")
    rows = [["Role family", "Expected vendor rate increase"]]
    for f in ROLE_FAMILIES:
        rows.append([f, f"{TRUTH['vendor_rate_increase_pct'][f]:.1f}%"])
    d.table(rows, [70, 70])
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


# ================================================================ PowerPoint (investor deck)
def investor_ppt():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)

    def slide(title, bullets=None):
        s = prs.slides.add_slide(prs.slide_layouts[5])        # "title only" layout
        s.shapes.title.text = title
        if bullets:
            tb = s.shapes.add_textbox(Inches(0.7), Inches(1.6), Inches(12), Inches(5)).text_frame
            tb.word_wrap = True
            for i, b in enumerate(bullets):
                para = tb.paragraphs[0] if i == 0 else tb.add_paragraph()
                para.text, para.font.size = b, Pt(20)
        return s

    t = prs.slides.add_slide(prs.slide_layouts[0])
    t.shapes.title.text = "Acme Technologies - Investor Presentation Q4 FY26"
    t.placeholders[1].text = "Synthetic data for a proof of concept"
    slide("FY26 highlights", ["Revenue INR 2,140 crore, up 11.4% year on year.", "EBITDA margin 18.9%.",
                              "Voluntary attrition rose to 17% as AI skills became scarce."])
    s = slide("Technology demand outlook for the next 4 quarters")
    data = [("Skill area", "Expected demand growth")] + [
        (a, f"{TRUTH['skill_demand_growth_pct'][a]:+.0f}%") for a in SKILL_AREAS]
    tbl = s.shapes.add_table(len(data), 2, Inches(0.7), Inches(1.6), Inches(9), Inches(4)).table
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            tbl.cell(r, c).text = val
    g = TRUTH["ai_productivity_gain"]
    slide("Sourcing strategy and AI productivity", [
        "Keep intellectual-property-critical AI/ML and data work in-house; use partners for standardised work.",
        f"AI-assisted tools will reduce in-house effort by {pct(g['QA & Testing'])} in QA & Testing, "
        f"{pct(g['IT Support'])} in IT Support and {pct(g['Application Development'])} in Application Development.",
        "Vendor rates are rising fastest for scarce AI skills."])
    slide("Capability strategy", [
        "Launch a Generative AI Academy and reskill 600 engineers over FY27.",
        "Balance future-ready skills with the skills that earn today's revenue.",
        "Every learning rupee is tracked against margin uplift."])
    slide("FY27 guidance", [f"EBITDA margin of at least {TRUTH['ebitda_floor_pct']:.0f}%.",
                            "Revenue growth of 10-12%.", "Continued investment in AI capabilities."])
    prs.save(RAW_DOCS / "Investor_Presentation_Q4_FY26.pptx")


# ================================================================ Excel (finance plan)
def finance_excel(current, sourcing, training):
    payroll = current["annual_salary_lakhs"].sum()
    TRUTH["hike_budget_lakhs"] = round(payroll * TRUTH["hike_budget_pct_of_payroll"] / 100, 1)
    TRUTH["ld_budget_lakhs"] = round(payroll * TRUTH["ld_budget_pct_of_payroll"] / 100, 1)
    budget_df = pd.DataFrame({
        "Item": ["Digital Engineering BU annual payroll (INR lakhs)",
                 "Salary increase budget Q1 FY27 (INR lakhs, annualised)",
                 "Increase budget as % of payroll",
                 "Learning & development budget Q1 FY27 (INR lakhs)",
                 "Target EBITDA margin FY27 (%)"],
        "Value": [round(payroll, 1), TRUTH["hike_budget_lakhs"], TRUTH["hike_budget_pct_of_payroll"],
                  TRUTH["ld_budget_lakhs"], TRUTH["ebitda_floor_pct"]],
    })
    rev = np.round(np.linspace(440, 560, 8) + rng.normal(0, 6, 8), 1)
    pnl = pd.DataFrame({"Quarter": HISTORY_QUARTERS, "Revenue (INR crore)": rev,
                        "Workforce cost (INR crore)": np.round(rev * rng.uniform(0.56, 0.60, 8), 1),
                        "Vendor spend (INR crore)": np.round(rev * np.linspace(0.07, 0.09, 8), 1),
                        "L&D spend (INR crore)": np.round(rev * np.linspace(0.008, 0.011, 8), 1),
                        "EBITDA margin (%)": np.round(rng.uniform(17.8, 19.4, 8), 1),
                        "Voluntary attrition (%)": np.round(np.linspace(13, 17.5, 8) + rng.normal(0, 0.6, 8), 1)})
    hc = current.groupby("role_family").agg(headcount=("band", "size"),
                                            avg_salary_lakhs=("annual_salary_lakhs", "mean")).round(1).reset_index()
    bands = pd.DataFrame([{"role_family": f, "band": b, "midpoint_lakhs": round(FAMILY_PROFILE[f][1] * (0.6 + 0.25 * b), 2)}
                          for f in ROLE_FAMILIES for b in range(1, 6)])
    hiring = pd.DataFrame({"role_family": ROLE_FAMILIES,
                           "planned_hires_q1_fy27": [PLANNED_HIRES[f] for f in ROLE_FAMILIES]})
    TRUTH["planned_hires"] = PLANNED_HIRES
    with pd.ExcelWriter(RAW_DOCS / "Finance_Plan_FY27.xlsx") as xw:
        budget_df.to_excel(xw, sheet_name="Budget", index=False)
        pnl.to_excel(xw, sheet_name="PnL_Quarterly", index=False)
        hc.to_excel(xw, sheet_name="Headcount", index=False)
        bands.to_excel(xw, sheet_name="Salary_Bands", index=False)
        hiring.to_excel(xw, sheet_name="Hiring_Plan", index=False)
        sourcing.to_excel(xw, sheet_name="Sourcing_History", index=False)
        training.to_excel(xw, sheet_name="Training_History", index=False)


def main():
    history = pd.concat([make_employees(1200, q, market_shift=s) for q, s in
                         zip(HISTORY_QUARTERS, [-4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5])], ignore_index=True)
    history.insert(1, "employee_id", [f"H{i:05d}" for i in range(len(history))])
    history.to_csv(RAW_DOCS / "HR_Attrition_History.csv", index=False)

    current = make_employees(1200, "Q1 FY27", historic=False)
    current.insert(1, "employee_id", [f"E{i:05d}" for i in range(len(current))])
    current.to_csv(RAW_DOCS / "Current_Workforce.csv", index=False)

    avg_salary = current.groupby("role_family")["annual_salary_lakhs"].mean().to_dict()
    sourcing, training = sourcing_history(avg_salary), training_history()

    policy_pdf(); sourcing_pdf(); ld_pdf(); market_pdf(); investor_pdf(); distractor_pdf(); investor_ppt()
    finance_excel(current, sourcing, training)
    (DATA / "ground_truth.json").write_text(json.dumps(TRUTH, indent=2))

    print(f"HR history rows: {len(history):,}  (attrition rate {history['left_within_12m'].mean():.1%})")
    print(f"Sourcing history rows: {len(sourcing):,}   Training history rows: {len(training):,}")
    print(f"Current workforce: {len(current):,} employees")
    for f in sorted(RAW_DOCS.iterdir()):
        print(f"  created {f.name}")


if __name__ == "__main__":
    main()
