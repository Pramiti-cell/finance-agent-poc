# 2-Day PoC Guide: Agentic AI for Finance Investment Decisions

This guide assumes you know basic Python and have average knowledge of LLMs, RAG and agents.
By the end you will have run, understood and modified every part of the system, and be able to
explain it in an interview.

**Contents**
1. [What you are building](#1-what-you-are-building)
2. [Microsoft tools vs open-source: what we use and why](#2-microsoft-tools-vs-open-source)
3. [Set up your sandbox (30 min)](#3-set-up-your-sandbox)
4. [Concepts in plain English (read once, 45 min)](#4-concepts-in-plain-english)
5. [Day 1: documents, search, ML models](#5-day-1)
6. [Day 2: agents, rules, guardrails, dashboard, KPIs](#6-day-2)
7. [Switching on a real LLM](#7-switching-on-a-real-llm)
8. [Interview preparation](#8-interview-preparation)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. What you are building

A **multi-agent AI system** that prepares the Finance team's quarter-on-quarter investment plan for a
(fictional) company, *Acme Technologies*: 1,200 employees in the Digital Engineering business unit.
It covers **all three use cases** from the problem statement:

| Use case | Specialist agent | The question it answers |
|---|---|---|
| 1. Insourcing vs outsourcing | `finance_agent/agents/sourcing.py` | What share of each role family's capacity should we outsource next quarter? |
| 2. Competency development | `finance_agent/agents/competency.py` | Invest more in future skills or play conservative, and how should the learning budget be split? |
| 3. Salary hikes + new-joiner bands | `finance_agent/agents/compensation.py` | Cut hikes because of AI trends and risk attrition, or be liberal? How should new-joiner bands move? |

A **supervisor agent** (`finance_agent/agents/supervisor.py`) runs the three specialists, passes results between
them (the sourcing agent needs the hikes the compensation agent just chose), checks the combined plan
against the EBITDA promised to investors, and writes an executive memo for the CFO.

```mermaid
flowchart LR
    subgraph Sources["📁 Data lake (data/raw_docs)"]
        P[3 policy PDFs]:::u
        M[Market benchmark PDF]:::u
        I[Investor update PDF]:::u
        D[Investor deck PPTX]:::u
        X[Finance plan Excel<br/>7 sheets]:::s
        H[HR CSVs]:::s
    end
    P & M & I & D --> ING["Step 2: parse + chunk + embed<br/>+ table extraction"]
    X & H --> WH[("SQLite warehouse<br/>(= Postgres)")]
    ING --> VDB[("Vector DB + keyword index<br/>(= Azure AI Search, hybrid)")]
    ING --> WH
    WH --> ML["Step 3: 3 XGBoost models<br/>attrition · sourcing quality · training return"]
    subgraph Agents["🤖 Step 4: multi-agent system"]
        S((Supervisor)) --> C[Compensation agent]
        C -- hikes --> SO[Sourcing agent]
        S --> SO
        S --> K[Competency agent]
        C & SO & K --> PC[Portfolio check<br/>+ executive memo]
    end
    VDB --> Agents
    WH --> Agents
    ML --> Agents
    PC --> OUT[("Results tables")]
    OUT --> DB["📊 Dashboard, 9 pages<br/>(= Power BI)"]
    OUT --> E["📏 Step 5: KPIs<br/>(= AI Foundry eval)"]
    classDef u fill:#fde7d9,stroke:#f47230;
    classDef s fill:#dbeafb,stroke:#257de0;
```

**Two kinds of agents work together:**

| | Planning agents (`finance_agent/agents/`) | Decision agent (`finance_agent/decision_agent.py`) |
|---|---|---|
| What it is | Supervisor + 3 specialists that prepare the quarter's plan | The agent the CFO **talks to** (dashboard page "🤖 Ask the decision agent", or `python chat.py`) |
| How it decides what to do | A fixed, auditable plan (plan-and-execute) | **The LLM chooses which tools to call**, in what order, until it can answer (function calling / ReAct) |
| Example | "Prepare Q1 FY27 investments" → full plan, memos, dashboard | "Should we cut QA hikes to 1%?" → plan data → simulation → policy search → **Decision: reject** |
| Needs an LLM? | No (runs offline with fallbacks); better with one | **Yes**: the LLM is its brain |

The decision agent has 8 tools: `get_current_plan`, `simulate_salary_hike`, `simulate_outsourcing`,
`simulate_training_spend`, `rerun_plan_with_budget` (re-runs all planning agents with a new budget),
`search_documents`, `check_policy_rules`, `get_quarterly_trends`. Its final answer is checked by the
guardrails: every number must appear in a tool result. If not, it must rewrite.

**Every specialist agent follows the same 6-step loop.** Learn it once and you understand all three:

```
1. READ      policies & documents  -> RAG + LLM extraction + grounding check (+ regex fallback)
2. FETCH     numbers               -> SQL on the warehouse (budget, history, market tables)
3. SIMULATE  every option          -> XGBoost model + Monte Carlo (P10-P90 ranges)
4. OPTIMISE  pick the best option  -> within policy limits and budget
5. CHECK     business rules        -> YAML rules engine; BLOCK -> re-plan (reflection)
6. WRITE     memo with citations   -> LLM + guardrails; failing draft -> rewrite -> safe template
```

---

## 2. Microsoft tools vs open-source

**Can you get the Microsoft stack free for 2 days?** Partly, but not easily. Check current terms,
because these offers change:

| Microsoft tool | Free option (as of writing) | Catch for a 2-day PoC |
|---|---|---|
| Azure (AI Search, Document Intelligence, Azure OpenAI, Functions) | Azure free account: credit for the first 30 days + free tiers (AI Search "Free", Document Intelligence "F0") | Needs a credit/debit card and phone verification; model access and quotas vary by region |
| Power Apps / Power Automate cloud | Power Apps Developer Plan (free) | Needs a work or school Microsoft account, not a personal Gmail/Outlook |
| Power Automate Desktop | Free on Windows 10/11 | Windows only; desktop automation, not cloud flows |
| Power BI Desktop | Free | Windows only; publishing/sharing needs a paid licence |
| Azure AI Foundry evaluations | Uses your Azure credit | Same as Azure |

**Recommendation:** build the full flow with the open-source stack below (zero cost, no card). If you have
time and an Azure account, do the **optional stretch** on Day 2 and swap ONE piece for the Microsoft
version. In interviews you then say: *"I built it vendor-neutral; each component maps 1:1 to an Azure
service, and I swapped X to prove it."*

| Planned (Microsoft) | What we use | Why it is a fair stand-in |
|---|---|---|
| Power Automate (orchestration) | `run_pipeline.py` + the supervisor agent | Runs steps in order, stops on failure, re-runnable |
| AI Document Intelligence | `pypdf` (PDF), `python-pptx` (PowerPoint), `pandas` (Excel/CSV), regex table extraction | Same output: text per page/slide + structured tables |
| AI Search (semantic similarity) | **ChromaDB** embeddings + TF-IDF keywords, fused with RRF (**hybrid search**) | Same technique Azure AI Search calls "hybrid search" |
| Copilot / Foundry agents | `finance_agent/agents/*.py` (plain Python, no framework) | You see every step. Frameworks hide this |
| GPT-5.x | **Ollama** (local Llama 3.2), any OpenAI-compatible API, or offline mode | Same API format (OpenAI chat completions) |
| Drools | `rules/*.yaml` + `finance_agent/rules.py` | Same idea: rules kept out of code, when/then |
| XGBoost | **XGBoost** (the real one), 3 models | Identical |
| Postgres | SQLite | Same SQL; one-line swap (see `finance_agent/db.py`) |
| Power BI / Power Apps dashboard | **Streamlit** + Plotly, 9 pages | Interactive web dashboard in Python |
| AI Foundry KPIs | `pipeline/step5_evaluate.py` | Same metrics: groundedness, citations, retrieval, FP/FN |

---

## 3. Set up your sandbox

Pick **one** option.

### Option A: GitHub Codespaces (recommended: a free cloud sandbox, nothing installed on your laptop)

A Codespace is a Linux machine in the cloud with VS Code in your browser. Personal GitHub accounts
get a free monthly quota of core-hours (enough for this project on a 4-core machine; check
*GitHub → Settings → Billing* for your quota). **Stop the Codespace when you take a break.**

1. Open your repository on github.com.
2. **Code → Codespaces → ⋯ → New with options → Machine type: 4-core → Create codespace**.
3. Wait 3–5 minutes. The `.devcontainer` config installs all Python packages automatically.
4. In the terminal at the bottom: `python run_pipeline.py`
5. Then `streamlit run dashboard/app.py`. A popup offers **Open in Browser**. That's your dashboard.

### Option B: your own laptop (Windows / Mac / Linux)

1. Install **Python 3.11 or 3.12** from python.org (Windows: tick *"Add Python to PATH"*).
2. Install **VS Code** and its Python extension.
3. Open the project folder in VS Code, open a terminal, and run:

```bash
python -m venv .venv
```

Activate it. On Windows:

```bash
.venv\Scripts\activate
```

On Mac or Linux:

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python run_pipeline.py
```

```bash
streamlit run dashboard/app.py
```

The first run downloads an 80 MB embedding model. After that, everything works offline.

**Checkpoint ✅** The dashboard opens on "Portfolio investment plan" with 5 numbers at the top and a
menu of 9 pages on the left. If not, see [Troubleshooting](#9-troubleshooting).

---

## 4. Concepts in plain English

Read this once before Day 1. Each concept points to where you'll see it.

| Concept | Plain English | Where |
|---|---|---|
| **LLM** | A model that predicts the next word. Very good at reading and writing language; **bad at arithmetic and at knowing your private data**. | `finance_agent/llm.py` |
| **Embedding** | Turning text into a list of numbers (here 384) so that texts with similar *meaning* have similar numbers. | step 2 |
| **Vector database** | Stores embeddings and quickly finds the closest ones to a query. | ChromaDB, `data/vector_db` |
| **Semantic search** | Search by meaning: "pay rise floor" finds "minimum annual increase of 2.0%". | `finance_agent/retriever.py` |
| **Keyword search (TF-IDF)** | Classic search by exact words; rare words like "EBITDA" count more. Good where meaning search is fuzzy. | `finance_agent/retriever.py` |
| **Hybrid search + RRF** | Run both searches and merge their rankings: score = Σ 1/(60 + rank). Gets the best of both. | `finance_agent/retriever.py` |
| **Chunking** | Cutting documents into small pieces (~80 words) so search returns precise passages. | step 2 |
| **Table extraction** | Turning a table inside a PDF/slide into database rows. | step 2 |
| **RAG** | Search first, then give the found chunks to the LLM and tell it to answer *only from them*. | `finance_agent/qa.py` |
| **Citation** | Every chunk has an id like `[HR_Compensation_Policy_FY27#p2-c5]` or `[Investor_Presentation_Q4_FY26#s3-c3]` (s = slide). | everywhere |
| **Hallucination** | The LLM states something not in its sources (e.g. invents a number). | `finance_agent/guardrails.py` |
| **Guardrail** | Code that checks LLM output before it's trusted: every number must exist in the sources, every citation must be real. | `finance_agent/guardrails.py` |
| **AI agent** | A program that pursues a **goal** by running **steps** and calling **tools** (search, SQL, ML, rules), keeping a **trace**, checking its own work, and retrying on failure. | `finance_agent/agents/` |
| **Tool** | A normal function the agent calls. The LLM never does maths: tools do. | `finance_agent/agent_core.py` |
| **Multi-agent / supervisor pattern** | One supervisor splits the job across specialist agents and combines their results; agents pass outputs to each other (hand-off). | `finance_agent/agents/supervisor.py` |
| **Plan-and-execute vs autonomous** | Ours follows a fixed plan (auditable, which finance needs). An autonomous agent lets the LLM pick the next tool each turn. | section 8 |
| **Reflection / self-correction** | The agent checks its result and retries with feedback (a BLOCK rule → re-plan; a memo failing guardrails → rewrite). | `finance_agent/agent_core.py` |
| **XGBoost** | Hundreds of small decision trees, each fixing the previous trees' mistakes. The best default for tabular business data. | step 3 |
| **Classifier vs regressor** | A classifier predicts a yes/no probability (will this person leave?). A regressor predicts a number (quality score, ₹ return). We use both. | `finance_agent/models.py` |
| **SHAP** | Explains *why* the model predicted something: how much each feature pushed it up or down. | step 3 |
| **Precision / recall / FP / FN** | Classifier quality. FP = false alarm, FN = missed leaver. | step 3, step 5 |
| **MAE / R²** | Regressor quality. MAE = average error in the target's units; R² = share of variation explained (1.0 = perfect). | step 3, step 5 |
| **Monte Carlo** | Simulate hundreds of possible futures with random draws, then report the range (P10 to P90). | every agent |
| **Diminishing returns** | Each extra rupee earns less than the one before, so the best plan spreads money out. | competency agent |
| **Rules engine** | Business rules (if X then flag Y) in config files the business can edit, separate from code. Drools is the Java enterprise version. | `rules/*.yaml` |

---

## 5. Day 1

### 9:00–10:00: setup + run everything once
- Do section 3. Run `python run_pipeline.py` and read the console output top to bottom.
- Open the dashboard and click through all 9 pages. Don't try to understand everything yet.

### 10:00–11:00: Step 1, the data (`pipeline/step1_generate_data.py`)
**Run:** `python pipeline/step1_generate_data.py`
**Look:** open `data/raw_docs/`: 6 PDFs, 1 PowerPoint, 1 Excel workbook (7 sheets), 2 CSVs.

| Document | Feeds which agent |
|---|---|
| `HR_Compensation_Policy_FY27.pdf` | compensation (hike floor/cap, attrition cost, backfill, new-joiner bands) |
| `Sourcing_Vendor_Policy_FY27.pdf` | sourcing (outsourcing limits, pace of change, quality floor, rework) |
| `Learning_Development_Policy_FY27.pdf` | competency (budget split rules, payback target) |
| `Market_Salary_Benchmark_2026.pdf` | compensation + sourcing (2 tables: salary movement, vendor rate increase) |
| `Investor_Presentation_Q4_FY26.pptx` | competency + sourcing (skill demand table, AI productivity gains) |
| `Investor_Update_Q4_FY26.pdf` | supervisor (EBITDA guidance) |
| `Finance_Plan_FY27.xlsx` | all (budgets, P&L, salary bands, hiring plan, sourcing history, training history) |
| `HR_Attrition_History.csv`, `Current_Workforce.csv` | compensation (training data + today's employees) |
| `IT_Procurement_Guidelines.pdf` | nobody: deliberate noise, to test that search ignores it |

**Understand:** we generate the data so we know the *right answers* (`data/ground_truth.json`) and can
**measure** whether the AI got them right. The hidden behaviours are at the top of the file (e.g.
`attrition_probability`, `QUALITY_SENSITIVITY`, `TRAINING_RETURN_K`). The models must rediscover them.

**Try:** change `"hike_budget_pct_of_payroll": 7.0` to `5.0`, rerun `python run_pipeline.py`, and see the
hikes tighten. (Change it back afterwards.)

### 11:00–13:00: Step 2, ingestion and hybrid search (`pipeline/step2_ingest_documents.py`, `finance_agent/retriever.py`)
**Run:** `python pipeline/step2_ingest_documents.py`
**Understand:**
- PDF → text per **page**; PowerPoint → text per **slide** (including tables). Then chunks of ~450
  characters → ChromaDB embeds them.
- Excel: every sheet becomes a SQL table; small sheets *also* become a text chunk the LLM can quote.
  Big history sheets are SQL-only. Numbers belong in SQL; explanations belong in the vector DB.
- **Table extraction:** two tables from the benchmark PDF and one from the investor deck become SQL
  tables (`market_benchmark`, `vendor_rate_outlook`, `skill_demand_outlook`).

**Try hybrid search yourself.** Start Python with `python` and run:
```python
from finance_agent import retriever
for h in retriever.search("Will AI tools reduce testing effort?"):
    print(h["score"], h["id"], h["text"][:90])
```
Then compare vector-only vs keyword-only search:
```python
for h in retriever.vector_search("How much can we give to vendors?", 3): print("V", h["id"])
for h in retriever.keyword_search("How much can we give to vendors?", 3): print("K", h["id"])
```
**Key experiment (great interview story):** in `finance_agent/retriever.py`, set `HYBRID = False`, then run
`python pipeline/step5_evaluate.py | grep Hit@3`. Vector-only search scored **0.81**; hybrid with light stemming
scores **0.94**. Adding more documents made vector-only search worse, because similar chunks compete,
and hybrid search fixed it. Set it back to `True`.

### 14:00–16:30: Step 3, the three ML models (`pipeline/step3_train_model.py`, `finance_agent/models.py`)
**Run:** `python pipeline/step3_train_model.py`

| Model | Type | Predicts | Score on unseen quarter | Top driver (SHAP) |
|---|---|---|---|---|
| attrition | classifier | P(employee leaves within 12 months) | AUC 0.77 | pay gap vs market |
| sourcing | regressor | delivery quality (0–100) | R² 0.96 | outsourced share |
| training | regressor | margin uplift over 4 quarters (₹ lakhs) | R² 0.91 | spend, then demand growth |

**Understand:**
- **Time-based split:** train on 7 old quarters, test on the newest one. A random split would leak the
  future into training and look falsely good.
- **Threshold ≈ 0.29 for attrition:** only ~14–19% of people leave, so 0.5 would miss most leavers.
- **Monotonic constraints:** we *force* "more hike → never more attrition", "more outsourcing → never
  better quality", "more spend → never less return". Without them the optimisers exploit noisy wiggles.

**Try:** in `finance_agent/models.py`, set the training model's constraint dict to `{}`, retrain, and look at the
Competency → Return curves chart: the curves get bumpy. Restore it afterwards.

### 16:30–18:00: consolidate
In your own words, write 5 lines each on: embeddings, hybrid search, RAG, XGBoost (classifier vs
regressor), SHAP. If you can't explain one, re-read section 4 and the code comments.

---

## 6. Day 2

### 9:00–10:30: one specialist agent in depth (`finance_agent/agents/compensation.py`)
**Run:** `python pipeline/step4_run_agent.py`. Read the trace: each line is `[agent] step via tool: result`.

Read `compensation.py` from `run()` downward and match it to the 6-step loop in section 1:

| Step | What happens here |
|---|---|
| READ | 8 facts from the HR policy: floor 2%, cap 15%, attrition cost 60% of salary, backfill rates, new-joiner compa range 0.90–1.10, midpoint rules. Each answer is checked against its source (`agent_core.extract`) |
| FETCH | budget, P&L, market table, workforce, salary bands, hiring plan |
| SIMULATE | 6 role families × 31 hike options: the attrition model predicts each employee's P(leave); cost = hike + P(leave) × salary × 60% × backfill; Monte Carlo range |
| OPTIMISE | cheapest option per family within floor/cap; if over budget, add a penalty on spending until it fits. Then **new-joiner bands**: midpoints move by 100/75/50/0% of the market depending on demand |
| CHECK | `rules/compensation.yaml`, 8 rules including **salary inversion** (existing staff paid below a new joiner's minimum) |
| WRITE | CFO memo with citations → guardrails → rewrite or template |

**Read the result like a CFO:** AI/ML gets 14.5% (losing a ₹30-lakh AI engineer costs ~₹18 lakh to
replace), while QA and IT Support get 2–2.5% (only 40–50% of leavers are backfilled because of AI
automation). The bands rule raises a WARN: **24% of current AI/ML staff would earn less than a new
joiner's minimum offer.** That's a real insight HR would act on.

### 10:30–11:30: the other two agents (same loop, different models)
Read `sourcing.py` and `competency.py`. Only the tools differ:

**Sourcing agent (use case 1):** for each role family and each outsourcing share (0–95%), it computes
next quarter's in-house cost (**after this quarter's hikes**, received from the compensation agent,
and **AI productivity gains** read from the investor deck) vs the vendor cost (after the vendor rate
increases read from the benchmark PDF). The quality model predicts delivery quality, and low quality
adds rework cost. Policy limits: an IP-critical cap per family, max 15pp change per quarter, quality ≥ 85.
- **Result:** bring AI/ML (10%→5%) and **QA (55%→45%)** back in-house. With 25% AI productivity,
  in-house QA becomes cheaper than vendors. Outsource more App Dev (45%→60%), Cloud and IT Support.
  Saving: about **₹4.2 crore a year**.

**Competency agent (use case 2):** the training-return model prices every spend level per skill area,
across 300 simulated demand futures. It then compares **three strategies**:

| Strategy | Expected net gain (4 qtrs) | P10 (bad case) |
|---|---|---|
| Conservative (70% to current-business skills) | ₹12 L | ₹-5 L |
| **Balanced (recommended)** | **₹41 L** | **₹23 L** |
| Future-ready (follow the trend) | ₹24 L | ₹6 L |

This directly answers *"invest more to be ready, or play conservative?"*: **neither extreme**. Invest
heavily where demand and returns are high (Generative AI ↑), protect current business at the policy
minimum, cut declining skills (Legacy ↓), and leave about ₹50 L unspent because extra spend would not
pay back within 4 quarters.

### 11:30–12:30: the supervisor and multi-agent hand-off (`finance_agent/agents/supervisor.py`)
- It runs compensation → **hands the hikes to** sourcing → competency → portfolio check.
- **Portfolio check:** all plans together move EBITDA from 18.8% to 18.02%, just above the 18% guidance.
  Sourcing savings fund ~26% of the hike cost.
- **Guardrail story:** while building this, the guardrail caught the executive memo quoting numbers
  the supervisor hadn't been given. The fix was to pass the specialists' decisions in its facts.
  A real example of guardrails catching a bug.

**Try:**
1. In `rules/sourcing.yaml`, change `min_quality_score + 3` to `+ 6`, re-run step 4, and watch
   more warnings appear, with no Python change.
2. In step 1, change the QA vendor rate (`"QA & Testing": 14.0` in `VENDOR_RATE`) to `10.0`, re-run
   the whole pipeline, and see whether the agent still insources QA.

### 13:30–14:30: Step 5, quality KPIs (`pipeline/step5_evaluate.py`)

| Your KPI (problem statement) | Our metric | How |
|---|---|---|
| Hallucination | Groundedness; % answers with an unsupported number; % LLM extractions rejected | Numbers in answers vs sources |
| Reliability of data scanned | Extraction accuracy (16 facts across 3 agents) | Agents' values vs `ground_truth.json` |
| % of relevant data scanned | Files ingested; PDF pages + slides parsed | Catalog vs landing zone |
| Accuracy (false positives/negatives) | Attrition precision, recall, FP/FN rates, AUC; regressors' R² | Unseen quarter |
| Citation accuracy | % citations pointing to real, shown chunks | Regex on `[ids]` |
| (bonus) Retrieval relevance | Hit@3, MRR on 16 golden questions | Was the right page/slide in the top 3? |

**Honesty point:** in *offline* mode, answers come straight from the documents, so hallucination is
trivially 0. The KPIs become meaningful once a real LLM is on, which is next.

### 14:30–16:00: switch on the LLM and talk to the decision agent
1. Run `bash setup_llm.sh` (section 7). It takes about 5 minutes the first time.
2. Run `python chat.py` and ask:
   - *Should we cut QA & Testing hikes to 1% to save money?*
   - *The CFO wants to cut the salary budget to 1300 lakhs. What changes and is it wise?*
   - *Should we outsource 70% of Application Development?*
   - *Is it worth spending 130 lakhs on Generative AI training?*
   Watch the 🔧 lines: **the LLM chooses the tools itself**. That's what makes it an agent.
3. Check its reasoning. For the QA question, the tools show a 1% hike breaks the 2% policy floor, saves
   only ~₹7 lakh, and adds ~8 leavers, so a good answer is "reject". If a small model gets it wrong, that's
   a great interview story about why guardrails, tools and human review matter.
4. Restart the dashboard and use the **🤖 Ask the decision agent** page. Open *"How the agent worked this
   out"* under each answer to see every tool call and its result.
5. Optional: re-run `python run_pipeline.py --from 4` so the planning agents also use the LLM. Then look for
   `llm_rejected = 1` on the Agent trace page: each one is a caught hallucination.

### 16:00–16:30: dashboard tour (`dashboard/app.py`)
Practise presenting to a CFO: start with **Ask the decision agent** (live question), then **Portfolio overview** → **Salary hikes & bands** (what-if slider,
bands tab) → **Insource vs outsource** (cost vs quality charts) → **Competency** (strategy
comparison) → **Quarterly trends** (the Q-o-Q history the agents learned from) → **Rules** →
**Agent trace** → **Ask the documents** → **Quality KPIs**.

### Optional stretch (if you have an Azure account): swap one component
- **Power BI Desktop** (Windows, free): export with
  `python -c "from finance_agent import db; db.load('comp_recommendation').to_csv('rec.csv', index=False)"`,
  then *Get Data → Text/CSV* and build one chart.
- **Azure OpenAI / Foundry model:** set `LLM_PROVIDER=openai`, `OPENAI_BASE_URL` to your deployment's
  OpenAI-compatible endpoint, `OPENAI_MODEL` to the deployment name, and the key. No code changes.
- **Azure AI Search:** replace `vector_search`/`keyword_search` in `finance_agent/retriever.py` with the
  `azure-search-documents` SDK (its hybrid query does both). The `search(query, k)` interface stays the same.

### 16:30–18:00: interview prep (section 8)

---

## 7. Switching on a real LLM

Pick one:

**A. Ollama: free, local, private, one command (recommended to start)**
In the Codespace terminal, from the project folder:
```bash
bash setup_llm.sh
```
It installs Ollama, starts it, downloads `qwen2.5:3b` (~2 GB, a small model that is good at calling
tools), creates a `finance-agent` model with a bigger context window, and switches `.env` to use it.
- **Speed:** it runs on CPU, so expect **about 1–2 minutes per question** to the decision agent.
  That's fine for learning; use option B for snappy demos.
- **After a Codespace restart**, start the LLM again with `nohup ollama serve > /tmp/ollama.log 2>&1 &`
- On your own laptop, install Ollama from https://ollama.com first, then run the same script.

**B. A free hosted API (fast: a few seconds per answer; needs a sign-up)**
Any OpenAI-compatible provider works, e.g. Groq, OpenRouter, or your Azure OpenAI deployment (check
current free tiers in their consoles). **Pick a model that supports "tool use" / "function calling"**:
the decision agent needs it. In `.env`:
```
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=<a model name from the provider's console>
OPENAI_API_KEY=<your key>
```
Never commit `.env` to GitHub; `.gitignore` already excludes it.

Small local models will sometimes return bad JSON or wrong numbers. **That's useful**: you'll watch the
guardrails reject them and the fallback take over.

---

## 8. Interview preparation

### 60-second pitch
> "Finance teams struggled to decide quarter-on-quarter workforce investments because the evidence
> sits in scattered PDFs, decks, Excel models and HR data. I built a multi-agent AI PoC that covers three
> decisions: salary hikes and new-joiner bands, insourcing versus outsourcing, and competency investment.
> A supervisor agent coordinates three specialist agents. Each one reads policies through hybrid RAG,
> verifying every extracted number against its source, then pulls budgets and history from a warehouse.
> It simulates options with an XGBoost model and Monte Carlo ranges, optimises within policy and budget,
> checks Drools-style rules, and writes a cited memo. The agents hand results to each other: salary hikes
> feed the sourcing cost model. A portfolio check tests the combined plan against EBITDA guidance. Quality
> is tracked with Foundry-style KPIs. The insight was 'neither cut nor be liberal across the board':
> pay near market for AI talent, bring QA back in-house because AI tools made it cheaper, invest in
> GenAI skills where it pays back, and fund part of it with sourcing savings."

### Architecture walkthrough (3 minutes)
Draw section 1's diagram: **sources → ingestion (vectors + SQL + table extraction) → 3 models →
supervisor + 3 agents (same 6-step loop) → results → dashboard + KPIs.** Name the Azure equivalent of each box.

### Likely questions, with strong answers

**Q: Why not just ask GPT for the recommendation?**
LLMs are unreliable at arithmetic, can't see private data unless you give it to them, and can invent
facts. The LLM does what it's good at (reading policies, writing memos); deterministic tools do the
numbers (SQL, XGBoost, optimisers, rules). Every LLM output is verified.

**Q: What makes this "agentic", and why multi-agent?**
Each agent has a goal, uses tools, keeps a trace, checks its own work and changes course (re-plans on
a BLOCK rule, rewrites a memo that fails guardrails). Multi-agent because the three decisions need
different data, models and rules. Separate specialists stay simple and testable, and the supervisor
handles dependencies (hikes → sourcing cost) and the portfolio-level check.

**Q: Is it autonomous, or a fixed workflow?**
Both, deliberately. The quarterly **planning** agents follow a fixed plan, because finance needs a
repeatable, auditable plan. The **decision agent** the CFO talks to is autonomous: the LLM picks from 8
tools via function calling, loops until it can answer, and can even re-run the planning agents with a
new budget. Autonomy where flexibility helps, fixed process where auditability matters, and guardrails on both.

**Q: What did you learn running it on a small local model?**
The 3-billion-parameter model sometimes answered without calling any tool, or converted lakhs to crores and
got the comparison backwards. The guardrails caught every case (groundedness 0%, flagged as unverified). I then
made the agent robust: it runs the obvious lookups itself first (current plan, the matching simulation, the
relevant policy), the same idea as the retrieval step in RAG. It pushes back if the model skips tools, rejects
citations to documents it never read, and shows the verified numbers from the ML model next to every answer.
Then it got the numbers right but the logic wrong: it *approved* a 1% hike while admitting 1% breaks the 2%
policy floor. Groundedness only proves numbers are real, not that the reasoning is. So I added (a) **tool
verdicts**: each simulation returns a plain-English conclusion ("7.1 lakhs LOWER total cost, 8.3 MORE leavers,
BREAKS POLICY: below the 2% floor"), so the LLM communicates analysis instead of inventing it; and (b) a
**logic guardrail**: an answer that approves a policy-breaking option is sent back, and if it still does, it is
marked unverified. Lesson: with small models, put determinism around the LLM, check facts AND logic, and
measure everything. Bigger models need less scaffolding.

**Q: How does function calling work?**
I send the LLM the conversation plus a JSON schema for each tool (name, description, parameters). Instead
of answering, it can reply "call simulate_salary_hike with role_family=QA & Testing, hike_pct=1". My
code runs the function and sends the result back as a `tool` message, and the LLM continues. This repeats
until it answers (max 8 steps). The same API works with Ollama, Groq, OpenAI and Azure OpenAI.

**Q: How do you prevent hallucinations?**
Four layers: (1) RAG: answer only from retrieved chunks; (2) citations, validated against the chunks
actually shown; (3) numeric grounding: every number in the output must exist in the facts or evidence;
(4) fallbacks: regex extraction or a template memo, plus human review of WARN findings. Then we measure
it. And it worked in practice: the guardrail caught my supervisor memo quoting numbers it hadn't been given.

**Q: How does your search work, and how did you improve it?**
Hybrid: embeddings (MiniLM, cosine similarity) for meaning plus TF-IDF for exact words, fused with
Reciprocal Rank Fusion. When I added more documents, vector-only Hit@3 dropped to 0.81 because similar
chunks competed. Hybrid search plus light stemming brought it to 0.94. Next steps would be a re-ranker
and metadata filters (e.g. search only policies for policy questions).

**Q: Why XGBoost, and how did you validate the three models?**
It's the strongest default for tabular data, handles non-linear effects, and SHAP makes it explainable.
Time-based split on an unseen quarter: attrition AUC 0.77 with a tuned threshold for the imbalanced class;
sourcing-quality R² 0.96; training-return R² 0.91. Monotonic constraints keep simulations sensible.

**Q: What's the "confidence score"?**
XGBoost outputs probabilities (attrition) or point predictions (quality, return). Decision confidence
comes from Monte Carlo P10–P90 ranges, e.g. the Balanced learning strategy still gains ₹23 L in the bad
case while Conservative can lose money. In production I'd add probability calibration and drift monitoring.

**Q: How did you answer "invest more or play conservative"?**
By testing three strategies against 300 simulated demand futures. Balanced beat both extremes on
expected gain *and* downside risk: trend-chasing over-invests past diminishing returns, and conservative
over-invests in skills with falling demand.

**Q: Why a rules engine if you have ML?**
ML predicts; rules govern. Policies like "max 15% of AI/ML capacity outsourced" or "40% of the learning
budget protects current business" are hard constraints owned by the business. Keeping them in editable
YAML (Drools in Java shops) means no code release to change them, and every finding cites its clause.

**Q: Limitations?**
Synthetic data; uniform hike within a role family (no merit split by performance); simple greedy and
penalty optimisers (a solver like OR-Tools would be the next step); market inputs come from documents,
not a live feed; a fixed agent plan; no authentication or PII controls.

**Q: How would you take it to production on Azure?**
Document Intelligence for parsing; AI Search with hybrid search and a semantic ranker; Azure OpenAI via
Foundry agents; models in Azure ML with drift monitoring; rules in Drools (KIE server) or Azure Functions;
Postgres Flexible Server; Power Automate for the quarterly trigger and approval flow; Power BI for
dashboards; Foundry evaluations in CI; Entra ID access control; PII masking before anything reaches the LLM;
a live market-data API feeding the benchmark tables.

### Resume bullet
*Built a multi-agent AI PoC for quarterly workforce investment decisions (salary hikes and bands,
insourcing vs outsourcing, competency investment): hybrid RAG over PDFs/PPT/Excel (ChromaDB + TF-IDF,
Hit@3 0.94), three XGBoost models with SHAP, Monte Carlo scenario simulation, Drools-style policy rules
and hallucination guardrails; Streamlit dashboard with Foundry-style quality KPIs.*

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: poc` | Run commands from the project root folder (where `run_pipeline.py` is) |
| `pip install` fails on Windows | Use Python 3.11 or 3.12, and upgrade pip: `python -m pip install --upgrade pip` |
| Dashboard says "No agent run found" | Run `python run_pipeline.py` first |
| Dashboard shows an old error after code changes | Stop Streamlit (Ctrl+C) and start it again |
| Embedding model download fails | Check your internet or proxy; it downloads once to `~/.cache/chroma` |
| LLM calls fail | The console prints `[llm] call failed` and the fallback is used. Check that Ollama is running (`ollama list`) or check your API key |
| Ollama is very slow | Use a smaller model (`qwen2.5:1.5b`) or a 4-core+ machine |
| Want to start fresh | Delete the `data/` folder and run `python run_pipeline.py` |
