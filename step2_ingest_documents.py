"""
STEP 2 - Ingest: read every document, cut it into chunks, embed the chunks, store them in a vector DB.

  Azure AI Document Intelligence  ->  pypdf (PDF text, page by page) + pandas (Excel/CSV tables)
  Azure AI Search (vector index)  ->  ChromaDB with the all-MiniLM-L6-v2 embedding model (runs locally)
  Postgres data lake/warehouse    ->  SQLite tables (structured data goes here, not into the vector DB)

Rule of thumb you can say in an interview:
  * Unstructured text (policies, reports)  -> chunk + embed -> vector DB -> searched by MEANING (RAG)
  * Structured numbers (tables, HR data)   -> database tables -> queried with SQL / pandas (exact)
"""
import re
import shutil

import chromadb
import pandas as pd
from pypdf import PdfReader

from poc import db
from poc.config import COLLECTION, RAW_DOCS, ROLE_FAMILIES, VECTOR_DB

CHUNK_CHARS = 450      # ~70-90 words per chunk
OVERLAP_CHARS = 80     # overlap so a sentence cut at a boundary still appears whole in one chunk


def chunk_text(text: str):
    """Split on paragraph boundaries, then pack paragraphs into chunks of about CHUNK_CHARS."""
    paras = [p.strip() for p in re.split(r"\n(?=[A-Z0-9])", text) if p.strip()]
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


def read_excel(path):
    """Each sheet becomes one text chunk (so the LLM can quote it) AND a SQL table (so code can compute on it)."""
    for sheet, df in pd.read_excel(path, sheet_name=None).items():
        db.save(df, f"excel_{sheet.lower()}")
        yield sheet, f"Sheet '{sheet}' of {path.name}:\n" + df.to_string(index=False)


def extract_market_table(text):
    """'Document Intelligence' style table extraction: PDF table text -> structured rows."""
    rows = []
    for fam in ROLE_FAMILIES:
        m = re.search(re.escape(fam) + r"\s+(\d+(?:\.\d+)?)%\s+([A-Za-z ]+)", text)
        if m:
            rows.append({"role_family": fam, "market_movement_pct": float(m.group(1)),
                         "demand_outlook": m.group(2).strip()})
    return pd.DataFrame(rows)


def main():
    if VECTOR_DB.exists():
        shutil.rmtree(VECTOR_DB)                       # rebuild from scratch each run (idempotent)
    client = chromadb.PersistentClient(path=str(VECTOR_DB))
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    ids, texts, metas, catalog = [], [], [], []
    for path in sorted(RAW_DOCS.iterdir()):
        if path.suffix == ".pdf":
            n = 0
            for page, chunk in read_pdf(path):
                n += 1
                ids.append(f"{path.stem}#p{page}-c{n}")
                texts.append(chunk)
                metas.append({"source": path.name, "page": page, "doc_type": "pdf"})
            if "Benchmark" in path.name:
                full = "\n".join(p.extract_text() for p in PdfReader(path).pages)
                market = extract_market_table(full)
                db.save(market, "market_benchmark")
                print(f"  extracted table: {len(market)} rows -> market_benchmark")
            catalog.append({"file": path.name, "type": "pdf", "pages": len(PdfReader(path).pages), "chunks": n})
        elif path.suffix == ".xlsx":
            n = 0
            for sheet, chunk in read_excel(path):
                n += 1
                ids.append(f"{path.stem}#{sheet}")
                texts.append(chunk)
                metas.append({"source": path.name, "page": sheet, "doc_type": "excel"})
            catalog.append({"file": path.name, "type": "excel", "pages": n, "chunks": n})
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
