"""
The orchestrator - open-source stand-in for a Power Automate flow.

Runs every step in order and stops if one fails. In production, a scheduler (Power Automate,
Azure Data Factory, Airflow, or a simple cron job) would call this every quarter or when a new
document lands in the data lake.

    python run_pipeline.py              # everything
    python run_pipeline.py --from 4     # skip data generation / ingestion / training
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    (1, "Generate synthetic finance documents (PDF, PPTX, Excel, CSV)", "pipeline/step1_generate_data.py"),
    (2, "Ingest documents (parse, chunk, embed)", "pipeline/step2_ingest_documents.py"),
    (3, "Train 3 XGBoost models (attrition, sourcing, training)", "pipeline/step3_train_model.py"),
    (4, "Run the multi-agent system (supervisor + 3 agents)", "pipeline/step4_run_agent.py"),
    (5, "Evaluate quality KPIs", "pipeline/step5_evaluate.py"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    args = ap.parse_args()
    for n, name, script in STEPS:
        if n < args.start:
            continue
        print(f"\n{'#' * 90}\n# STEP {n}: {name}\n{'#' * 90}")
        t = time.time()
        result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"Step {n} failed - fix the error above and re-run with: python run_pipeline.py --from {n}")
        print(f"-- step {n} done in {time.time() - t:.1f}s")
    print("\nAll done. Open the dashboard with:  streamlit run dashboard/app.py")
