"""The "R" in RAG: semantic search over the chunks indexed in step 2.

How semantic search works (one-liner for interviews):
  question -> embedding vector -> find chunk vectors with the highest cosine similarity -> return those chunks.
It matches MEANING, not keywords: "pay rise floor" finds "minimum annual increase of 2.0%".
"""
from functools import lru_cache

import chromadb

from poc.config import COLLECTION, VECTOR_DB


@lru_cache(maxsize=1)
def _collection():
    return chromadb.PersistentClient(path=str(VECTOR_DB)).get_collection(COLLECTION)


def search(query: str, k: int = 4, source: str | None = None):
    where = {"source": source} if source else None
    res = _collection().query(query_texts=[query], n_results=k, where=where)
    hits = []
    for cid, text, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"id": cid, "text": text, "source": meta["source"], "page": meta["page"],
                     "score": round(1 - dist, 3)})        # cosine similarity: 1 = identical meaning
    return hits


def get_chunks(ids):
    """Fetch chunks directly by id (used to show the exact evidence behind a citation)."""
    res = _collection().get(ids=list(ids))
    return [{"id": i, "text": t, "source": m["source"], "page": m["page"], "score": None}
            for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])]


def format_context(hits):
    """How retrieved chunks are shown to the LLM: each one tagged with an id it must cite."""
    return "\n\n".join(f"[{h['id']}] (source: {h['source']}, page {h['page']})\n{h['text']}" for h in hits)
