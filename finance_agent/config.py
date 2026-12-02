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

DECISION_QUARTER = "Q1 FY27"
OUR_BU = "Digital Engineering"          # the business unit whose investments we decide
BUSINESS_UNITS = ["Digital Engineering", "Enterprise Apps", "Infrastructure Services", "Data & AI Services"]
HISTORY_QUARTERS = ["Q1 FY25", "Q2 FY25", "Q3 FY25", "Q4 FY25", "Q1 FY26", "Q2 FY26", "Q3 FY26", "Q4 FY26"]

# The three decisions (use cases) - one specialist agent each
USE_CASES = {
    "compensation": "What salary-hike % should each role family get this quarter, and how should new-joiner salary "
                    "bands move - cut back because of AI trends and risk attrition, or be liberal?",
    "sourcing": "What share of each role family's capacity should be insourced vs outsourced next quarter?",
    "competency": "Should we invest more in competency development for emerging technology, or play conservative "
                  "for current business - and how should the learning budget be split?",
}
USE_CASE = USE_CASES["compensation"]   # kept for backward compatibility

ROLE_FAMILIES = ["AI/ML Engineering", "Data Engineering", "Cloud & DevOps",
                 "Application Development", "QA & Testing", "IT Support"]
SKILL_AREAS = ["Generative AI", "Data & Analytics", "Cloud Native", "Cybersecurity",
               "Core App Development", "Legacy Platforms"]
CURRENT_BUSINESS_SKILLS = ["Core App Development", "Legacy Platforms"]   # skills that earn today's revenue

HIKE_OPTIONS = [x / 2 for x in range(0, 31)]                 # 0.0%, 0.5%, ... 15.0%
OUTSOURCE_OPTIONS = [x / 100 for x in range(0, 96, 5)]       # 0%, 5%, ... 95% of capacity outsourced
TRAINING_SPEND_OPTIONS = list(range(0, 131, 5))              # INR lakhs per skill area per quarter


def load_env():
    """Read a .env file (if present) into os.environ without needing python-dotenv."""
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip()   # .env wins (VS Code may pre-load an old copy into terminals)


load_env()
for p in (DATA, RAW_DOCS, MODEL_DIR):
    p.mkdir(parents=True, exist_ok=True)
