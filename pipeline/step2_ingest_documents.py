"""
STEP 2 - Ingest: read every document, cut it into chunks, embed the chunks, store them in a vector DB.

  Azure AI Document Intelligence  ->  pypdf (PDF), python-pptx (PowerPoint), pandas (Excel/CSV)
  Azure AI Search (vector index)  ->  ChromaDB with the all-MiniLM-L6-v2 embedding model (runs locally)
  Postgres data lake/warehouse    ->  SQLite tables (structured data goes here, not into the vector DB)

Rule of thumb you can say in an interview:
  * Unstructured text (policies, reports, slides) -> chunk + embed -> vector DB -> searched by MEANING (RAG)
  * Structured numbers (tables, HR data)          -> database tables -> queried with SQL / pandas (exact)
  * Tables INSIDE documents (a PDF table, a slide table) -> extracted into SQL rows ("table extraction")
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so 'finance_agent' can be imported

import re
import shutil

import chromadb
import pandas as pd
from pptx import Presentation
from pypdf import PdfReader

from finance_agent import db
from finance_agent.config import COLLECTION, DB_PATH, RAW_DOCS, ROLE_FAMILIES, SKILL_AREAS, VECTOR_DB

CHUNK_CHARS = 450      # ~70-90 words per chunk
OVERLAP_CHARS = 80     # overlap so a sentence cut at a boundary still appears whole in one chunk
MAX_SHEET_ROWS_TO_EMBED = 30   # big data sheets (history) are for SQL, not for the LLM to read


def chunk_text(text: str):
    """Split on paragraph boundaries, then pack paragraphs into chunks of about CHUNK_CHARS."""
    paras = [p.strip() for p in re.split(r"\n(?=[A-Z0-9-])", text) if p.strip()]
    chunks, cur = [], ""
    for para in paras:
        if len(cur) + len(para) > CHUNK_CHARS and cur:
            chunks.append(cur.strip())
            cur = cur[-OVERLAP_CHARS:]          # carry a little context forward
        cur += " " + para
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def read_pdf(path):
    """Yields (page_number, chunk_text). Page numbers are what make citations possible."""
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        text = "\n".join(l for l in text.splitlines() if "CONFIDENTIAL" not in l and not l.startswith("Page "))
        for c in chunk_text(text):
            yield page_no, c


def slide_text(slide):
    """All text on one slide: title, text boxes, and tables (one line per table row)."""
    lines = []
    for shape in slide.shapes:
        if shape.has_text_frame and shape.text_frame.text.strip():
            lines.append(shape.text_frame.text.strip())
        if shape.has_table:
            for row in shape.table.rows:
                lines.append(" ".join(c.text for c in row.cells))
    return "\n".join(lines)


def read_pptx(path):
    """Yields (slide_number, chunk_text). Each slide is cited like a page."""
    for n, slide in enumerate(Presentation(path).slides, start=1):
        for c in chunk_text(slide_text(slide)):
            yield n, c


def read_excel(path):
    """Every sheet becomes a SQL table (so code can compute on it). Small sheets also become a text chunk
    (so the LLM can quote them); big history sheets are only in SQL."""
    for sheet, df in pd.read_excel(path, sheet_name=None).items():
        db.save(df, f"excel_{sheet.lower()}")
        if len(df) <= MAX_SHEET_ROWS_TO_EMBED:
            yield sheet, f"Sheet '{sheet}' of {path.name}:\n" + df.to_string(index=False)


# ------------------------------------------------- "Document Intelligence"-style table extraction
def extract_market_table(text):
    rows = []
    for fam in ROLE_FAMILIES:
        m = re.search(re.escape(fam) + r"\s+(\d+(?:\.\d+)?)%\s+(Very high|High|Moderate|Declining)", text)
        if m:
            rows.append({"role_family": fam, "market_movement_pct": float(m.group(1)), "demand_outlook": m.group(2)})
    return pd.DataFrame(rows)


def extract_vendor_table(text):
    section = text.split("Expected vendor rate increase", 1)[-1]
    rows = []
    for fam in ROLE_FAMILIES:
        m = re.search(re.escape(fam) + r"\s+(\d+(?:\.\d+)?)%", section)
        if m:
            rows.append({"role_family": fam, "vendor_rate_increase_pct": float(m.group(1))})
    return pd.DataFrame(rows)


def extract_demand_table(text):
    rows = []
    for area in SKILL_AREAS:
        m = re.search(re.escape(area) + r"\s+([+-]?\d+(?:\.\d+)?)%", text)
        if m:
            rows.append({"skill_area": area, "demand_growth_pct": float(m.group(1))})
    return pd.DataFrame(rows)


def main():
    if VECTOR_DB.exists():
        shutil.rmtree(VECTOR_DB)                       # rebuild from scratch each run (idempotent)
    DB_PATH.unlink(missing_ok=True)                    # fresh warehouse too
    client = chromadb.PersistentClient(path=str(VECTOR_DB))
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    ids, texts, metas, catalog = [], [], [], []

    def add(chunk_id, text, source, page, doc_type):
        ids.append(chunk_id); texts.append(text)
        metas.append({"source": source, "page": page, "doc_type": doc_type})

    for path in sorted(RAW_DOCS.iterdir()):
        if path.suffix == ".pdf":
            n = 0
            for page, chunk in read_pdf(path):
                n += 1
                add(f"{path.stem}#p{page}-c{n}", chunk, path.name, page, "pdf")
            if "Benchmark" in path.name:
                full = "\n".join(p.extract_text() for p in PdfReader(path).pages)
                db.save(extract_market_table(full), "market_benchmark")
                db.save(extract_vendor_table(full), "vendor_rate_outlook")
                print("  extracted 2 tables from PDF -> market_benchmark, vendor_rate_outlook")
            catalog.append({"file": path.name, "type": "pdf", "pages": len(PdfReader(path).pages), "chunks": n})
        elif path.suffix == ".pptx":
            n = 0
            for slide_no, chunk in read_pptx(path):
                n += 1
                add(f"{path.stem}#s{slide_no}-c{n}", chunk, path.name, slide_no, "pptx")
            deck = "\n".join(slide_text(s) for s in Presentation(path).slides)
            db.save(extract_demand_table(deck), "skill_demand_outlook")
            print("  extracted 1 table from PowerPoint -> skill_demand_outlook")
            catalog.append({"file": path.name, "type": "pptx", "pages": len(Presentation(path).slides), "chunks": n})
        elif path.suffix == ".xlsx":
            n = 0
            for sheet, chunk in read_excel(path):
                n += 1
                add(f"{path.stem}#{sheet}", chunk, path.name, sheet, "excel")
            catalog.append({"file": path.name, "type": "excel",
                            "pages": len(pd.ExcelFile(path).sheet_names), "chunks": n})
        elif path.suffix == ".csv":
            df = pd.read_csv(path)
            db.save(df, path.stem.lower())               # structured HR data -> warehouse only
            catalog.append({"file": path.name, "type": "csv", "pages": 0, "chunks": 0, "rows": len(df)})

    # Chroma turns each text into a 384-number vector (embedding) and indexes it for similarity search
    col.add(ids=ids, documents=texts, metadatas=metas)
    db.save(pd.DataFrame(catalog), "doc_catalog")

    print(f"Indexed {col.count()} chunks into vector DB at {VECTOR_DB}")
    print(pd.DataFrame(catalog).to_string(index=False))
    print("Warehouse tables:", ", ".join(db.tables()))


if __name__ == "__main__":
    main()
