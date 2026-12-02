# 2-Day PoC Guide: Agentic AI for Finance Investment Decisions

This guide assumes you know basic Python and have average knowledge of LLMs, RAG and agents.
By the end you will have run, understood and modified every part of the system, and be able to
explain it in an interview.

**Contents**
1. [What you are building](#1-what-you-are-building)
2. [Microsoft tools vs open-source: what we use and why](#2-microsoft-tools-vs-open-source)
3. [Set up your sandbox (30 min)](#3-set-up-your-sandbox)
4. [Concepts in plain English (read once, 45 min)](#4-concepts-in-plain-english)
5. [Day 1: data, documents, RAG, ML](#5-day-1)
6. [Day 2: agent, rules, guardrails, dashboard, KPIs](#6-day-2)
7. [Switching on a real LLM](#7-switching-on-a-real-llm)
8. [Interview preparation](#8-interview-preparation)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. What you are building

**The one use case (picked from the three in the problem statement):**

> *"Should we cut salary hikes because of AI trends and risk attrition, or be liberal?"*
> The agent answers: **what hike % to give each role family this quarter**, so that
> *hike cost + cost of people leaving* is as low as possible, within policy and budget.

Why this one? It touches every part of the planned stack: unstructured documents (policies),
structured data (budget, HR history), ML prediction (attrition), rules (policy guardrails),
an LLM (reading and writing), and a dashboard. The other two use cases (insourcing vs outsourcing,
competency investment) follow the same pattern with different data.

**The fake company.** *Acme Technologies*, Digital Engineering business unit, 1,200 employees in
6 role families. AI is pushing AI/ML salaries up 14% while demand for QA and IT Support is falling.

```mermaid
flowchart LR
    subgraph Sources["📁 Data lake (data/raw_docs)"]
        P[Policy PDF]:::u
        M[Market benchmark PDF]:::u
        I[Investor update PDF]:::u
        X[Finance plan Excel]:::s
        H[HR history CSV]:::s
    end
    P & M & I --> ING["Step 2: Parse + chunk + embed<br/>(pypdf, ChromaDB)"]
    X & H --> WH[("SQLite warehouse<br/>(= Postgres)")]
    ING --> VDB[("Vector DB<br/>(= Azure AI Search)")]
    H --> ML["Step 3: XGBoost<br/>attrition model"]
    subgraph Agent["🤖 Step 4: Agent (poc/agent.py)"]
        A1[1 Read policies<br/>RAG + LLM] --> A2[2 Fetch numbers<br/>SQL] --> A3[3 Simulate<br/>ML + Monte Carlo] --> A4[4 Optimise] --> A5[5 Rules check] --> A6[6 Write memo<br/>LLM] --> A7[7 Self-check<br/>guardrails]
        A5 -. BLOCK? retry .-> A4
    end
    VDB --> A1
    WH --> A2
    ML --> A3
    A7 --> OUT[("Results tables")]
    OUT --> D["📊 Dashboard<br/>(= Power BI)"]
    OUT --> E["📏 Step 5: KPIs<br/>(= AI Foundry eval)"]
    classDef u fill:#fde7d9,stroke:#f47230;
    classDef s fill:#dbeafb,stroke:#257de0;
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

**Recommendation:** build the full flow with the open-source stack below (zero cost, no card, runs
anywhere). Then, if you have time and an Azure account, do the **optional stretch** in Day 2 and swap
ONE piece for the Microsoft version. In interviews you then say: *"I built it vendor-neutral; each
component maps 1:1 to the Azure service, and I swapped X to prove it."* That is a strong answer.

| Planned (Microsoft) | What we use | Why it is a fair stand-in |
|---|---|---|
| Power Automate (orchestration) | `run_pipeline.py` | Same job: run steps in order, stop on failure, re-runnable |
| AI Document Intelligence | `pypdf` + `pandas` + regex table extraction | Same output: text per page + structured tables |
| AI Search (semantic similarity) | **ChromaDB** + `all-MiniLM-L6-v2` embeddings | Same technique: vector index + cosine similarity |
| Copilot / Foundry agents | `poc/agent.py` (plain Python, no framework) | You see every step. Frameworks hide this |
| GPT-5.x | **Ollama** (local Llama 3.2), or any OpenAI-compatible API, or offline mode | Same API format (OpenAI chat completions) |
| Drools | YAML rules + `poc/rules.py` | Same idea: rules separate from code, when/then |
| XGBoost | **XGBoost** (the real one) | Identical |
| Postgres | SQLite | Same SQL; one-line swap (see `poc/db.py`) |
| Power BI / Power Apps dashboard | **Streamlit** + Plotly | Interactive web dashboard in Python |
| AI Foundry KPIs | `step5_evaluate.py` | Same metrics: groundedness, citations, retrieval, FP/FN |

---

## 3. Set up your sandbox

Pick **one** option.

### Option A: GitHub Codespaces (recommended: a free cloud sandbox, nothing installed on your laptop)

A Codespace is a Linux machine in the cloud with VS Code in your browser. Personal GitHub accounts
get a free monthly quota of core-hours (enough for this project on a 4-core machine; check
*GitHub → Settings → Billing* for your current quota). **Stop the Codespace when you take a break**
so you don't burn hours.

1. Create a free account at github.com if you don't have one.
2. Create a new **private** repository, e.g. `finance-agent-poc`.
3. Upload this project folder to it (drag-and-drop on the repo page works, or `git push`).
   Do not upload `.venv/` or `data/`; the `.gitignore` already excludes them.
4. On the repo page: **Code → Codespaces → ⋯ → New with options → Machine type: 4-core → Create**.
5. Wait about 3 minutes. The `.devcontainer` config installs all Python packages automatically.
6. In the terminal at the bottom: `python run_pipeline.py`
7. Then `streamlit run dashboard/app.py`. A popup offers **Open in Browser**. That's your dashboard.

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

**Checkpoint ✅** The dashboard shows "Workforce Investment Insights Agent" with 4 numbers at the top.
If not, see [Troubleshooting](#9-troubleshooting).

---

## 4. Concepts in plain English

Read this once before Day 1. Each concept points to the file where you'll see it.

| Concept | Plain English | Where |
|---|---|---|
| **LLM** | A model that predicts the next word. Very good at reading and writing language; **bad at arithmetic and at knowing your private data**. | `poc/llm.py` |
| **Embedding** | Turning text into a list of numbers (here 384) so that texts with similar *meaning* have similar numbers. | step 2 |
| **Vector database** | Stores embeddings and quickly finds the closest ones to a query. | ChromaDB, `data/vector_db` |
| **Semantic search** | Search by meaning: "pay rise floor" finds "minimum annual increase of 2.0%" even with no shared words. | `poc/retriever.py` |
| **Chunking** | Cutting documents into small pieces (~80 words) so search returns precise passages, not whole files. | step 2 |
| **RAG** (Retrieval-Augmented Generation) | Search first, then give the found chunks to the LLM and tell it to answer *only from them*. This is how an LLM can use your private documents. | `poc/qa.py` |
| **Citation** | Every chunk has an id like `[HR_Compensation_Policy_FY27#p2-c5]`; the LLM must quote it so a human can verify. | everywhere |
| **Hallucination** | The LLM states something not in its sources (e.g. invents a number). | `poc/guardrails.py` |
| **Guardrail** | Code that checks LLM output before it's trusted. Ours: every number must exist in the sources; every citation must be real. | `poc/guardrails.py` |
| **AI agent** | An LLM-driven program that pursues a **goal** by running **steps** and calling **tools** (search, SQL, ML, rules), keeping a **trace**, checking its own work, and retrying when something fails. | `poc/agent.py` |
| **Tool** | A normal function the agent can call. The LLM never does math: tools do. | `poc/agent.py` |
| **Plan-and-execute vs autonomous agent** | Ours follows a fixed plan (auditable, which finance needs). An autonomous agent lets the LLM pick the next tool each turn (flexible, but less predictable). | section 8 |
| **Reflection / self-correction** | The agent checks its result and retries with feedback (rules BLOCK → re-plan; memo fails guardrail → rewrite). | `poc/agent.py` |
| **XGBoost** | Hundreds of small decision trees, each fixing the previous trees' mistakes. The best default for tabular business data. | step 3 |
| **Probability, not "confidence score"** | XGBoost outputs P(employee leaves) between 0 and 1. | step 3 |
| **SHAP** | Explains *why* the model predicted something: how much each feature pushed the prediction up or down. | step 3 |
| **Precision / recall / FP / FN** | Of those we flagged as leavers, how many actually left (precision)? Of those who left, how many did we catch (recall)? FP = false alarm, FN = missed leaver. | step 3, step 5 |
| **Monte Carlo** | Simulate 500 possible futures by "rolling dice" with the predicted probabilities, then report the range (P10 to P90). | `poc/simulator.py` |
| **Rules engine** | Business rules (if X then flag Y) kept in a config file that the business can edit, separate from code. Drools is the Java enterprise version. | `config/policy_rules.yaml` |

---

## 5. Day 1

### Morning (9:00–10:00): setup + run everything once
- Do section 3. Run `python run_pipeline.py` and read the console output top to bottom.
- Open the dashboard and click through all 6 tabs. Don't try to understand everything yet.

### 10:00–11:00: Step 1, the data (`step1_generate_data.py`)
**Run:** `python step1_generate_data.py`
**Look:** open `data/raw_docs/`. Open each PDF, the Excel file (3 sheets) and the CSVs.
**Understand:**
- Real projects never get clean data. We generate it so we know the *right answer*
  (`data/ground_truth.json`), which lets us **measure** whether the AI got it right.
- `attrition_probability()` is the hidden "real world" behaviour: underpaying vs market makes people
  leave, especially high performers. The ML model must rediscover this from examples alone.
- `IT_Procurement_Guidelines.pdf` is deliberate noise, to test that search ignores irrelevant files.

**Try:** change `"hike_budget_pct_of_payroll": 7.0` to `5.0`, then rerun `python run_pipeline.py`.
Watch how the recommendation tightens. (Change it back afterwards.)

### 11:00–13:00: Step 2, ingestion and semantic search (`step2_ingest_documents.py`, `poc/retriever.py`)
**Run:** `python step2_ingest_documents.py`
**Understand:**
- PDF → text *per page* (page numbers make citations possible) → chunks of ~450 characters with
  80 characters of overlap → ChromaDB embeds and stores them.
- Excel sheets become **both** a text chunk (so the LLM can quote it) **and** a SQL table (so code
  can compute on it). Numbers belong in SQL; explanations belong in the vector DB.
- `extract_market_table()` turns a table inside a PDF into rows. This is what Document Intelligence does.

**Try semantic search yourself.** Start Python with `python` and run:
```python
from poc.retriever import search
for h in search("Do we replace testers who quit?"):
    print(h["score"], h["id"], h["text"][:100])
```
Notice that it finds the backfill paragraph although the words differ. Try 5 questions of your own.
Then change `CHUNK_CHARS` to 1500, re-run step 2, and repeat the searches. Bigger chunks give
vaguer matches. This is the **chunk-size trade-off** (a common interview question).

### 14:00–16:30: Step 3, the ML model (`step3_train_model.py`)
**Run:** `python step3_train_model.py`
**Understand the output:**
- **Time-based split:** train on 7 old quarters, test on the newest one. A random split would leak the
  future into training and look falsely good.
- **AUC ≈ 0.77:** the model ranks a random leaver above a random stayer 77% of the time.
- **Threshold ≈ 0.29, not 0.5:** only ~14–19% of people leave, so a 0.5 cut-off would miss most of them.
  We pick the threshold with the best F1 (balance of precision and recall).
- **Monotonic constraint:** we *force* "more hike → never more attrition". Without it, the model can
  learn noisy wiggles, and the optimiser would exploit them ("give 6.5% but not 7%").
- **SHAP:** top driver = `pay_gap_vs_market`. The model rediscovered the hidden rule. 🎉

**Try:** in `step3_train_model.py`, set `monotone_constraints=None`, retrain, and open the What-if tab:
the cost curves get bumpier. Restore it afterwards.

### 16:30–18:00: consolidate
Write, in your own words in a notebook, a 5-line explanation of: embeddings, chunking, RAG,
XGBoost, SHAP. If you can't explain one, re-read its row in section 4 and the code comments.

---

## 6. Day 2

### 9:00–11:30: Step 4, the agent (`poc/agent.py`)
**Run:** `python step4_run_agent.py`. Read the numbered trace it prints: that's the agent thinking out loud.

Read `poc/agent.py` from `run()` downward. Map each trace line to code:

| Trace step | What happens | Why it matters |
|---|---|---|
| 1. Read policies | For each needed number (floor, cap, replacement cost, EBITDA floor): semantic search → LLM extracts it as JSON with a chunk id → **guardrail** checks the number really appears in that chunk → otherwise a regex fallback | The LLM *reads*; code *verifies*. A hallucinated number never reaches the model |
| 2. Read backfill plan | Same, for "what % of leavers get replaced" (the AI-automation effect) | This is how the AI trend enters the maths |
| 3. Fetch numbers | SQL on budget, P&L, market table, workforce | Exact numbers come from tables, never from the LLM |
| 4. Simulate | For 6 families × 31 hike options: XGBoost predicts each employee's P(leave); cost = hike + P(leave) × salary × 60% × backfill; Monte Carlo range | The "what-if" engine |
| 5. Optimise | Choose the cheapest option per family within floor/cap; if over budget, add a penalty on spending until it fits | Simple constrained optimisation |
| 6. Rules check | YAML rules fire BLOCK / WARN / INFO with policy references; a BLOCK triggers a re-plan | Drools-style governance |
| 7. Memo | LLM writes a CFO memo from facts + evidence, with citations | Language is the LLM's strength |
| 8. Self-check (+ reflect) | Groundedness and citation checks; on failure: rewrite with feedback, else a safe template | Hallucination control |

**Read the result like a CFO would:** AI/ML gets about 14.5% (above market, because losing a
₹30-lakh AI engineer costs about ₹18 lakh to replace), while QA and IT Support get 2–2.5% (the
floor, since only 40–50% of leavers will be replaced). Projected EBITDA dips below the 18% guidance,
so the agent raises a WARN for a human to decide. **That's the "tactical yet practical" answer
the problem statement asks for.**

**Try:**
1. In `config/policy_rules.yaml`, change `predicted_attrition_rate > 0.20` to `> 0.15` and re-run step 4.
   More warnings appear, with no Python change. That's the point of a rules engine.
2. Add your own rule, e.g. WARN if `hike_pct > market_movement_pct` (paying above market).
3. Change `min_hike_pct` text in the policy PDF generator (step 1) to 3.0%, re-run the full pipeline,
   and confirm the agent *read* the new value from the PDF.

### 11:30–13:00: Step 5, quality KPIs (`step5_evaluate.py`)
**Run:** `python step5_evaluate.py`

| Your KPI (problem statement) | Our metric | How |
|---|---|---|
| Hallucination | Groundedness; % answers with an unsupported number; % LLM extractions rejected | Compare numbers in answers vs sources |
| Reliability of data scanned | Extraction accuracy | Agent's values vs `ground_truth.json` |
| % of relevant data scanned | Files ingested, pages parsed | Catalog vs landing zone |
| Accuracy (false positives/negatives) | Precision, recall, FP rate, FN rate, AUC | Confusion matrix on the unseen quarter |
| Citation accuracy | % citations pointing to real, shown chunks | Regex on `[ids]` |
| (bonus) Retrieval relevance | Hit@3, MRR on 10 golden questions | Was the right page in the top 3? |

**Important honesty point:** in *offline* mode, answers are copied from the documents, so
hallucination is trivially 0. The KPIs become meaningful once a real LLM is on (section 7).
Do that now.

### 14:00–15:30: switch on a real LLM and compare
Follow section 7, re-run `python run_pipeline.py --from 4`, and compare the KPI tab before and after.
Note any extraction where `llm_rejected = 1`. That's a caught hallucination: a great interview story.

### 15:30–16:30: dashboard tour (`dashboard/app.py`)
Walk through each tab and practise explaining it aloud, as if presenting to a CFO:
Recommendation → What-if (move the slider) → Rules → Agent trace → Ask the documents → KPIs.

### Optional stretch (if you have an Azure account): swap one component
- **Power BI Desktop** (Windows, free): *Get Data → Text/CSV*, after exporting with
  `python -c "from poc import db; db.load('recommendation').to_csv('rec.csv', index=False)"`.
  Build one bar chart. Now you've "connected the agent output to Power BI".
- **Azure OpenAI / Foundry model:** set `LLM_PROVIDER=openai`, `OPENAI_BASE_URL` to your
  deployment's OpenAI-compatible endpoint, `OPENAI_MODEL` to the deployment name, and the key. No code changes.
- **Azure AI Search free tier:** replace the 15 lines in `poc/retriever.py` with the
  `azure-search-documents` SDK. The interface `search(query, k)` stays the same.

### 16:30–18:00: interview prep (section 8)

---

## 7. Switching on a real LLM

Edit `.env` (copy it from `.env.example` if missing). Pick one:

**A. Ollama: free, local, private (recommended for learning)**
1. Install from https://ollama.com (Mac/Windows installer). On Linux or Codespaces, use the install
   command shown on that site.
2. Run `ollama pull llama3.2:3b` (about 2 GB). On a slow machine, try a smaller model such as `qwen2.5:1.5b`.
3. In `.env`: `LLM_PROVIDER=ollama`
4. Run `python run_pipeline.py --from 4`. Expect 1–3 minutes on CPU.

**B. A free hosted API (faster, needs a sign-up)**
Any OpenAI-compatible provider works, e.g. Groq or OpenRouter (both have had free tiers; check
current terms and model names in their consoles). In `.env`:
```
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=<a model name from the provider's console>
OPENAI_API_KEY=<your key>
```
Never commit `.env` to GitHub; `.gitignore` already excludes it.

Small local models will sometimes return bad JSON or wrong numbers. **That's useful**: you'll watch the
guardrails reject them and the fallback take over (`method=regex_fallback, llm_rejected=1`).

---

## 8. Interview preparation

### 60-second pitch (memorise the shape, not the words)
> "Finance teams struggled to decide quarter-on-quarter workforce investments because the evidence
> sits in scattered PDFs, Excel models and HR data. I built an agentic AI PoC for one decision:
> salary-hike allocation by role family under AI-driven market shifts. An agent reads policy and market
> documents through RAG, with every extracted number verified against its source. It pulls budget and HR
> data from a warehouse, uses an XGBoost attrition model to simulate 186 hike scenarios with Monte Carlo
> ranges, optimises within budget, checks Drools-style policy rules, and writes a cited CFO memo. Quality
> is tracked with Foundry-style KPIs: groundedness, citation accuracy, retrieval hit rate, and
> precision/recall. The result was differentiated hikes: near-market for AI/ML, the floor for roles
> being automated, with an explicit EBITDA-guidance warning for the CFO to decide on."

### Architecture walkthrough (2–3 minutes)
Draw the diagram from section 1 on a whiteboard: **sources → ingestion (two paths: vectors and SQL) →
agent (7 steps) → results → dashboard + KPIs**. Then name the Azure equivalent of each box.

### Likely questions, with strong answers

**Q: Why not just ask GPT to recommend the hike?**
LLMs are unreliable at arithmetic, can't see private data unless you give it to them, and can invent
facts. So the LLM does what it's good at (reading policies, writing the memo), and deterministic
tools do the numbers (SQL, XGBoost, optimiser, rules). Every LLM output is verified.

**Q: What makes this "agentic" rather than a pipeline?**
It has a goal, uses multiple tools, keeps a trace, evaluates its own intermediate results, and changes
course: it re-plans when a BLOCK rule fires and rewrites the memo when guardrails fail. I chose a
*plan-and-execute* design with a fixed plan because finance needs auditability and repeatability.
The next step would be letting the LLM choose tools via function calling for open-ended questions,
while keeping the guardrails.

**Q: How do you prevent hallucinations?**
Four layers: (1) RAG: answer only from retrieved chunks; (2) mandatory citations, validated against
the chunks actually shown; (3) a numeric grounding check: every number in the output must exist in
the facts or evidence; (4) fallbacks: regex extraction or a template memo when the LLM fails, plus
human review for WARN findings. Then we measure it as KPIs.

**Q: How does semantic search work?**
Each chunk is embedded into a 384-dimension vector with a sentence-transformer (MiniLM). The query is
embedded the same way, and the vector DB returns the chunks with the highest cosine similarity.
It matches meaning rather than keywords. Production would use hybrid search (keyword + vector) plus a
re-ranker, which Azure AI Search offers as "semantic ranker".

**Q: How did you choose the chunk size?**
Trade-off: small chunks are precise but lose context; big chunks keep context but dilute the match.
I used about 450 characters with 80 characters of overlap, measured with Hit@3 and MRR on a golden
question set, and compared it with larger chunks.

**Q: Why XGBoost, and how did you validate it?**
It's the strongest default for tabular data, it handles non-linear effects, and it's fast and
explainable with SHAP. I validated with a time-based split (train on past quarters, test on the
latest), reported AUC, precision, recall and FP/FN, tuned the threshold for an imbalanced class, and
added a monotonic constraint on hike % so simulations behave sensibly.

**Q: What's the "confidence score"?**
XGBoost gives a probability of leaving per employee. I turn that into decision confidence in two ways:
Monte Carlo P10–P90 cost ranges per scenario, and model quality metrics. In production, I'd also
calibrate the probabilities (isotonic or Platt scaling) and track drift.

**Q: Why a rules engine if you have ML?**
ML predicts; rules govern. Policies such as "minimum 2% hike" or "stay within budget" are hard
constraints owned by HR and Finance. Keeping them in an editable rules file (Drools in Java shops,
YAML here) means the business can change them without a code release, and every finding cites the
policy clause behind it.

**Q: What are the limitations?**
Synthetic data; one decision only; uniform hike within a family (no merit split by performance);
attrition cost doesn't include project-delivery risk; a fixed agent plan; no authentication or PII
controls. Being upfront about these shows maturity.

**Q: How would you take it to production on Azure?**
Document Intelligence for parsing; AI Search with hybrid search and a semantic ranker; Azure OpenAI
via a Foundry agent; XGBoost in Azure ML with a registered model and drift monitoring; rules in Drools
(KIE server) or Azure Functions; Postgres Flexible Server; Power Automate for the quarterly trigger and
the approval flow; Power BI for the dashboard; Foundry evaluations in CI; Entra ID for access control;
masking of employee PII before anything reaches the LLM.

**Q: How would the other two use cases fit?**
Same skeleton, different model and tools. Insourcing vs outsourcing: regress cost per delivered unit
and quality by sourcing mode, then optimise the mix. Competency development: model the RoI of training
spend against skill-demand trends. The agent, RAG, rules, guardrails and dashboard are reused.

### Resume bullet
*Built an agentic AI PoC that recommends quarterly salary-hike allocation: RAG over finance PDFs/Excel
(ChromaDB), XGBoost attrition model (AUC 0.77, SHAP explainability), Monte Carlo scenario simulation,
Drools-style policy rules, and hallucination guardrails; delivered via a Streamlit dashboard with
Foundry-style quality KPIs (groundedness, citation accuracy, Hit@3).*

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: poc` | Run commands from the project root folder (where `run_pipeline.py` is) |
| `pip install` fails on Windows | Use Python 3.11 or 3.12 (not 3.13+), and upgrade pip: `python -m pip install --upgrade pip` |
| Dashboard says "No agent run found" | Run `python run_pipeline.py` first |
| Embedding model download fails | Check your internet or proxy; it downloads once to `~/.cache/chroma` |
| LLM calls fail | The console prints `[llm] call failed` and the fallback is used. Check that Ollama is running (`ollama list`) or check your API key |
| Ollama is very slow | Use a smaller model (`qwen2.5:1.5b`) or a 4-core+ machine |
| Want to start fresh | Delete the `data/` folder and run `python run_pipeline.py` |
