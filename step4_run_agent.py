"""
STEP 4 - Run the AI agent end to end and print its recommendation.

    python step4_run_agent.py                      # uses LLM_PROVIDER from .env (default: offline)
    LLM_PROVIDER=ollama python step4_run_agent.py  # use a local Ollama model
"""
from poc import agent, db

if __name__ == "__main__":
    memo = agent.run()
    print("\n" + "=" * 90 + "\nCFO MEMO\n" + "=" * 90 + "\n" + memo)
    print("\nRecommended hikes:")
    print(db.load("recommendation")[["role_family", "hike_pct", "market_movement_pct", "predicted_attrition_pct",
                                     "expected_leavers", "hike_cost_lakhs", "total_cost_lakhs"]].to_string(index=False))
    f = db.load("rule_findings")
    if f.rule_id.notna().any():
        print("\nRule findings:")
        print(f[["severity", "rule_id", "role_family", "message"]].to_string(index=False))
