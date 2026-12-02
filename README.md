# Workforce Investment Insights Agent (PoC)

An agentic AI proof of concept that helps a Finance team decide **how much salary hike to give each
role family this quarter**. It reads finance and HR documents (PDF, Excel, CSV), predicts attrition
with XGBoost, applies business rules, and writes a cited recommendation to a dashboard.

Built only with free, open-source tools, as stand-ins for the planned Microsoft stack
(Power Platform, Azure AI Search, Document Intelligence, Azure OpenAI, Power BI, AI Foundry).

**Start here → [GUIDE.md](GUIDE.md)**: a 2-day step-by-step plan, the concepts explained simply,
and interview preparation.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # Windows: copy .env.example .env
python run_pipeline.py                                 # ~20 seconds, works offline
streamlit run dashboard/app.py                         # opens the dashboard on port 8501
```

## Project map

| File | What it does | Microsoft equivalent |
|---|---|---|
| `step1_generate_data.py` | Creates synthetic PDFs, Excel and HR CSVs | SharePoint / data lake landing zone |
| `step2_ingest_documents.py` | Parse → chunk → embed → vector DB; tables → SQL | Document Intelligence + AI Search |
| `step3_train_model.py` | XGBoost attrition model + SHAP explanations | Azure ML |
| `step4_run_agent.py` → `poc/agent.py` | The agent: plan, tools, guardrails, memo | Foundry Agent Service / Copilot Studio |
| `config/policy_rules.yaml` + `poc/rules.py` | Business rules engine | Drools |
| `poc/simulator.py` | What-if scenarios + Monte Carlo + optimiser | Python in Azure Functions |
| `step5_evaluate.py` | Hallucination, citation, retrieval, FP/FN KPIs | AI Foundry evaluations |
| `run_pipeline.py` | Runs all steps in order | Power Automate flow |
| `dashboard/app.py` | Decision dashboard (Streamlit) | Power BI / Power Apps |
| `poc/db.py` | SQLite warehouse | Postgres |
