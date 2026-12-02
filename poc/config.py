"""Central settings for the PoC. Every other module imports paths and knobs from here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_DOCS = DATA / "raw_docs"          # the "finance documents" (PDF, Excel, CSV) = our data lake landing zone
VECTOR_DB = DATA / "vector_db"        # ChromaDB files      (stands in for Azure AI Search)
MODEL_DIR = DATA / "model"            # trained XGBoost     (stands in for an Azure ML model)
DB_PATH = DATA / "warehouse.sqlite"   # SQLite              (stands in for Postgres)

COLLECTION = "finance_docs"

# The one decision we automate end to end:
DECISION_QUARTER = "Q1 FY27"
USE_CASE = (
    "What salary-hike % should we approve for each role family this quarter, "
    "balancing hike cost against attrition risk, given AI-driven market changes?"
)

ROLE_FAMILIES = ["AI/ML Engineering", "Data Engineering", "Cloud & DevOps",
                 "Application Development", "QA & Testing", "IT Support"]

HIKE_OPTIONS = [x / 2 for x in range(0, 31)]   # 0.0%, 0.5%, ... 15.0%


def load_env():
    """Read a .env file (if present) into os.environ without needing python-dotenv."""
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()
for p in (DATA, RAW_DOCS, MODEL_DIR):
    p.mkdir(parents=True, exist_ok=True)
