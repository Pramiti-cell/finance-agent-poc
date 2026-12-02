# Workforce Investment Insights Agent (PoC)

A multi-agent AI proof of concept that prepares a Finance team's quarter-on-quarter investment plan.
It covers three decisions:

1. **Insourcing vs outsourcing:** what share of each role family to outsource next quarter.
2. **Competency development:** invest more in future skills, or play conservative?
3. **Salary hikes + new-joiner bands:** cut because of AI trends and risk attrition, or be liberal?

A supervisor agent coordinates three specialist agents. Each one reads policies, decks and Excel
models via hybrid RAG (verifying every extracted number), simulates options with an XGBoost model and
Monte Carlo, optimises within policy and budget, checks Drools-style rules, and writes a cited memo.
Results appear on a dashboard with Foundry-style quality KPIs.

A **decision agent** lets the CFO ask questions in plain English ("Should we cut QA hikes to 1%?"):
the LLM chooses from 8 tools (plan data, simulations, document search, re-planning with a new budget)
and answers with a decision, reasons, risks and sources, with every number checked against tool results.

Built only with free, open-source tools, as stand-ins for the planned Microsoft stack
(Power Platform, Azure AI Search, Document Intelligence, Azure OpenAI, Power BI, AI Foundry).

**Start here → [GUIDE.md](GUIDE.md)**: a 2-day step-by-step plan, the concepts explained simply,
and interview preparation.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # Windows: copy .env.example .env
python run_pipeline.py                                 # ~30 seconds, works offline
streamlit run dashboard/app.py                         # opens the dashboard on port 8501
bash setup_llm.sh                                      # free local LLM for the decision agent (one time)
python chat.py                                         # talk to the decision agent in the terminal
```

## Project map

| File | What it does | Microsoft equivalent |
|---|---|---|
| `step1_generate_data.py` | Synthetic PDFs, PowerPoint, Excel (7 sheets), HR CSVs | SharePoint / data lake landing zone |
| `step2_ingest_documents.py` | Parse PDF/PPTX/Excel → chunk → embed; extract tables to SQL | Document Intelligence + AI Search |
| `poc/retriever.py` | Hybrid search: vectors + keywords, fused with RRF | AI Search hybrid query |
| `step3_train_model.py`, `poc/models.py` | 3 XGBoost models (attrition, sourcing quality, training return) + SHAP | Azure ML |
| `poc/agents/supervisor.py` | Orchestrates the specialists, hand-offs, portfolio check, executive memo | Foundry Agent Service / Copilot Studio |
| `poc/agents/compensation.py` | Use case 3: hikes + new-joiner bands | ″ |
| `poc/agents/sourcing.py` | Use case 1: insource vs outsource | ″ |
| `poc/agents/competency.py` | Use case 2: learning investment, 3 strategies | ″ |
| `poc/decision_agent.py`, `chat.py` | Chat agent: LLM picks tools (function calling), decision + guardrails | Copilot Studio / Foundry agent with actions |
| `setup_llm.sh` | One-command free local LLM (Ollama + qwen2.5:3b) | Azure OpenAI deployment |
| `poc/agent_core.py`, `poc/guardrails.py` | Shared tools: grounded extraction, memo writing, hallucination checks | Foundry guardrails |
| `config/rules_*.yaml`, `poc/rules.py` | Business rules engine | Drools |
| `step5_evaluate.py` | Hallucination, citation, retrieval, extraction, FP/FN, R² KPIs | AI Foundry evaluations |
| `run_pipeline.py` | Runs all steps in order | Power Automate flow |
| `dashboard/app.py` | Dashboard: chat with the decision agent + 9 insight pages incl. quarter-on-quarter trends | Power BI / Power Apps |
| `poc/db.py` | SQLite warehouse | Postgres |
