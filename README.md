# 📊 Workforce Investment Insights: an Agentic AI PoC for Finance

**A multi-agent AI system that helps a Finance team decide quarter-on-quarter workforce investments:
salary hikes, insourcing vs outsourcing, and competency development. It reads policies, investor decks
and Excel models, predicts outcomes with machine learning, checks company rules, and answers the CFO's
questions with a cited decision.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%2B%20SHAP-EB5E28)
![RAG](https://img.shields.io/badge/RAG-ChromaDB%20hybrid%20search-6A4CE2)
![Agents](https://img.shields.io/badge/Agents-multi--agent%20%2B%20function%20calling-00B894)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20any%20OpenAI--compatible-555)

![Portfolio overview](docs/images/portfolio.png)

**Ask it a question → it calls tools, checks policy, and decides (running on a free local LLM):**

![Decision agent answering](docs/images/decision-agent.png)

---

## The problem

Finance teams must decide every quarter **where to invest in the workforce**, but the evidence is scattered
across policy PDFs, P&L and EBITDA statements, Excel models and investor presentations. Reading it manually
is slow and error-prone, and the market (especially AI-driven skill demand) moves faster than the planning cycle.

This PoC tackles three questions from that brief:

| # | Decision | The question |
|---|---|---|
| 1 | **Insourcing vs outsourcing** | What share of each role family's capacity should be outsourced next quarter? |
| 2 | **Competency development** | Invest more in emerging skills to be future-ready, or play conservative for current business? |
| 3 | **Salary hikes & new-joiner bands** | Cut hikes because of AI trends and risk attrition, or be liberal? How should new-joiner bands move? |

## What it does

- **Reads unstructured documents.** It parses PDFs, PowerPoint (including slide tables) and Excel, then uses
  hybrid semantic + keyword search to extract 16 policy facts (hike floor/cap, outsourcing limits,
  budget rules…). **Each extracted number is verified against its source text**, so a hallucinated
  value is rejected.
- **Predicts outcomes with ML.** Three XGBoost models, trained on 8 quarters of history: attrition
  (classifier), delivery quality vs outsourcing (regressor), and margin uplift from training spend
  (regressor). Monte Carlo simulation turns predictions into P10–P90 ranges.
- **Plans with a multi-agent system.** A **supervisor agent** runs three specialist agents and passes
  results between them (salary hikes feed next quarter's in-house cost in the sourcing model). It checks
  the combined plan against the EBITDA margin promised to investors.
- **Governs with rules.** Business rules live in editable YAML (Drools-style), and every finding cites
  the policy clause behind it.
- **Answers questions as a decision agent.** The CFO asks in plain English. The LLM picks from 8 tools
  (simulations, document search, re-planning with a new budget) via **function calling** and replies with
  *Decision / Why / Risks / Sources*. Guardrails check every number against the tool results.
- **Measures quality.** KPIs modelled on Azure AI Foundry evaluations: groundedness/hallucination,
  citation accuracy, retrieval Hit@3, extraction accuracy, false positives/negatives, and R².

## Key results (synthetic data)

| Decision | What the agents recommended |
|---|---|
| Salary hikes | Differentiated by skill demand: **14.5%** for AI/ML (near market), **2–2.5%** for QA and IT Support, where AI automation means only 40–50% of leavers are replaced |
| New-joiner bands | Midpoints follow the market only for in-demand roles. Flagged that **24% of current AI/ML staff would earn less than a new joiner's minimum** (salary inversion) |
| Sourcing | Bring AI/ML and **QA back in-house** (AI tools make in-house QA cheaper than vendors); outsource more App Dev, Cloud and Support. **~₹4.2 Cr/year saving** |
| Competency | A **balanced** strategy beats both extremes: **₹41 L** expected gain vs ₹24 L trend-chasing and ₹12 L conservative, and it stays positive in the downside case |
| Portfolio | All plans together keep EBITDA at **18.02%** vs the 18% guidance; sourcing savings fund **26%** of the hike cost |

| Quality KPI | Score |
|---|---|
| Extraction accuracy (16 facts from PDFs / PPT / Excel) | **100%** |
| Retrieval Hit@3: vector-only → hybrid search | **0.81 → 0.94** |
| Attrition model (unseen quarter) | AUC **0.77**, recall 0.54, precision 0.46 |
| Sourcing-quality model / training-return model | R² **0.96** / **0.91** |
| Guardrails on a small local LLM (3B) | Caught skipped tool calls, invented numbers, fake citations and a policy-breaking "approve"; agent corrected itself to a verified decision |

## Screenshots

| What-if explorer (hike vs attrition cost) | Insource vs outsource |
|---|---|
| ![Salary what-if](docs/images/salary-whatif.png) | ![Sourcing](docs/images/sourcing.png) |
| **Competency: 3 strategies × 300 simulated futures** | **Quarter-on-quarter trends** |
| ![Competency strategies](docs/images/competency-strategies.png) | ![Trends](docs/images/trends.png) |

**Quality KPIs (Foundry-style evaluation)**

![Quality KPIs](docs/images/quality-kpis.png)

**Agent trace: every step of the multi-agent run is logged and auditable**

![Agent trace](docs/images/agent-trace.png)

**Historic patterns the agents learn from: outsourcing mix, skill demand, attrition by role family**

![Trend detail](docs/images/trends-detail.png)

## Architecture

```mermaid
flowchart LR
    subgraph Sources["📁 Documents (data lake)"]
        P[Policy PDFs]:::u
        M[Market benchmark PDF]:::u
        D[Investor deck PPTX]:::u
        X[Finance plan Excel]:::s
        H[HR history CSV]:::s
    end
    P & M & D --> ING["Parse · chunk · embed<br/>+ table extraction"]
    X & H --> WH[("SQL warehouse")]
    ING --> VDB[("Vector + keyword index<br/>hybrid search")]
    ING --> WH
    WH --> ML["3 XGBoost models"]
    subgraph Agents["🤖 Multi-agent planning"]
        S((Supervisor)) --> C[Compensation]
        C -- hikes --> SO[Sourcing]
        S --> SO
        S --> K[Competency]
        C & SO & K --> PC[Portfolio check]
    end
    VDB & WH & ML --> Agents
    PC --> UI["📊 Dashboard"]
    UI <--> DA["💬 Decision agent<br/>LLM + 8 tools"]
    DA --> VDB & WH & Agents
    classDef u fill:#fde7d9,stroke:#f47230;
    classDef s fill:#dbeafb,stroke:#257de0;
```

Each specialist agent runs the same loop: **read** (RAG + LLM extraction + grounding check) → **fetch**
(SQL) → **simulate** (XGBoost + Monte Carlo) → **optimise** (within policy and budget) → **check rules**
(re-plan on BLOCK) → **write** a cited memo (guardrails, then self-correction, then a safe fallback).

## Tech stack, and how it maps to the Microsoft stack

The PoC was designed for Power Platform + Azure AI and built vendor-neutral with open-source tools, so it
runs anywhere for free. Every component maps to an Azure service:

| Layer | This PoC | Azure / Microsoft equivalent |
|---|---|---|
| Orchestration | Python pipeline + supervisor agent | Power Automate |
| Document parsing | pypdf, python-pptx, pandas | AI Document Intelligence |
| Search | ChromaDB (MiniLM embeddings) + TF-IDF, fused with RRF | AI Search (hybrid) |
| LLM | Ollama (qwen2.5) or any OpenAI-compatible API | Azure OpenAI |
| Agents | Plain-Python agents + function calling | Foundry Agent Service / Copilot Studio |
| ML | XGBoost + SHAP | Azure Machine Learning |
| Rules | YAML rules engine | Drools |
| Storage | SQLite (Postgres-ready) | Azure Database for PostgreSQL |
| Dashboard | Streamlit + Plotly | Power BI / Power Apps |
| Evaluation | Custom KPI suite | AI Foundry evaluations |

## Run it

Runs in **GitHub Codespaces** (*Code → Codespaces → Create*; setup is automatic) or locally with Python 3.11+.

```bash
pip install -r requirements.txt
cp .env.example .env
python run_pipeline.py              # generate data, ingest, train, run agents, evaluate (~30 s, no LLM needed)
streamlit run dashboard/app.py      # open the dashboard on port 8501
bash setup_llm.sh                   # one-time: free local LLM for the decision agent (Ollama)
python chat.py                      # or chat with the decision agent in the terminal
```

## How this repository is organised

```
finance-agent-poc/
│
├── README.md              ← you are here: what the project is and its results
├── run_pipeline.py        ← ONE command runs everything (steps 1-5)
├── chat.py                ← talk to the decision agent in the terminal
├── setup_llm.sh           ← one-time install of a free local AI model (Ollama)
├── requirements.txt       ← Python packages
│
├── pipeline/              ← the 5 steps, run in this order
│   ├── step1_generate_data.py     create the (synthetic) company documents
│   ├── step2_ingest_documents.py  read PDFs / PowerPoint / Excel, build the search index
│   ├── step3_train_model.py       train the 3 machine-learning models
│   ├── step4_run_agent.py         run the planning agents (supervisor + 3 specialists)
│   └── step5_evaluate.py          measure quality (hallucination, citations, accuracy)
│
├── finance_agent/         ← the AI system itself
│   ├── agents/                    supervisor + compensation, sourcing, competency agents
│   ├── decision_agent.py          the chat agent (LLM + 8 tools + guardrails)
│   ├── retriever.py               hybrid document search (RAG)
│   ├── models.py                  the 3 XGBoost models
│   ├── guardrails.py              hallucination and citation checks
│   ├── rules.py                   reads the business rules
│   └── agent_core.py, llm.py, db.py, qa.py, config.py   shared helpers
│
├── rules/                 ← business rules in plain YAML: edit without touching code
├── dashboard/app.py       ← the web dashboard (Streamlit)
└── docs/                  ← step-by-step guide + screenshots
```

Generated at run time and not stored in Git: `data/` (documents, search index, models, results database) and `.env` (your settings).

## Limitations and next steps

- **Synthetic data:** all documents and numbers are generated for the PoC (the answer key makes accuracy measurable).
- Market inputs come from documents; a live market-data feed would be the next integration.
- Uniform hike per role family (no merit split by performance); simple greedy/penalty optimisers
  (a solver such as OR-Tools would be next).
- The local free LLM is slow on CPU and small models occasionally skip tool calls. Guardrails catch made-up
  numbers, and larger models (or Azure OpenAI) improve reasoning.
- Production would add authentication, PII masking before any LLM call, drift monitoring, and Power BI / Power Automate integration.

---

📘 **[docs/GUIDE.md](docs/GUIDE.md)** explains every component step by step: concepts, design decisions and trade-offs.
