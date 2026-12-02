"""
STEP 4 - Run the multi-agent system end to end: a supervisor agent delegates to three specialist agents.

    python pipeline/step4_run_agent.py                      # uses LLM_PROVIDER from .env (default: offline)
    LLM_PROVIDER=ollama python pipeline/step4_run_agent.py  # use a local Ollama model
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so 'finance_agent' can be imported

from finance_agent import db
from finance_agent.agents import supervisor

if __name__ == "__main__":
    memo, portfolio = supervisor.run_all()
    print("\n" + "=" * 100 + "\nEXECUTIVE MEMO (supervisor agent)\n" + "=" * 100 + "\n" + memo)
    print("\nSalary hikes (use case 3):")
    print(db.load("comp_recommendation")[["item", "hike_pct", "market_movement_pct", "predicted_attrition_pct",
                                          "midpoint_adjust_pct", "inversion_risk_pct"]].to_string(index=False))
    print("\nSourcing mix (use case 1):")
    print(db.load("src_recommendation")[["item", "direction", "current_share_pct", "recommended_share_pct",
                                         "predicted_quality", "saving_lakhs"]].to_string(index=False))
    print("\nLearning investment (use case 2):")
    print(db.load("skl_recommendation")[["item", "decision", "last_quarter_spend_lakhs", "recommended_spend_lakhs",
                                         "demand_growth_pct", "roi_pct"]].to_string(index=False))
    f = db.load("rule_findings")
    f = f[f.severity.isin(["BLOCK", "WARN"])]
    if len(f):
        print("\nRule findings needing human review:")
        print(f[["severity", "agent", "item", "message"]].to_string(index=False))
