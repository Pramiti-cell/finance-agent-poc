"""The "R" in RAG: HYBRID search (meaning + keywords) over the chunks indexed in step 2.

How it works (one-liner for interviews):
  1. Vector search : question -> embedding -> chunks with the highest cosine similarity (matches MEANING:
                     "pay rise floor" finds "minimum annual increase of 2.0%").
  2. Keyword search: TF-IDF / BM25-style scoring (matches exact WORDS: "EBITDA", "vendor", "budget").
  3. Fuse the two rankings with Reciprocal Rank Fusion (RRF): score = sum of 1 / (60 + rank).
This is the same idea as "hybrid search" in Azure AI Search. Set HYBRID = False to compare vector-only.
"""
import re
from functools import lru_cache

import chromadb
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from finance_agent.config import COLLECTION, VECTOR_DB

HYBRID = True
RRF_K = 60            # standard constant in Reciprocal Rank Fusion
CANDIDATES = 12       # how many results each method contributes before fusion


@lru_cache(maxsize=1)
def _collection():
    return chromadb.PersistentClient(path=str(VECTOR_DB)).get_collection(COLLECTION)


def _stem(text):
    """Very light stemming so 'vendors'/'vendor' and 'increases'/'increase' match."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words)


@lru_cache(maxsize=1)
def _keyword_index():
    allc = _collection().get()
    vec = TfidfVectorizer(stop_words=sorted({_stem(w) for w in ENGLISH_STOP_WORDS}), ngram_range=(1, 2), sublinear_tf=True, preprocessor=_stem)
    matrix = vec.fit_transform(allc["documents"])
    return vec, matrix, allc["ids"], allc["documents"], allc["metadatas"]


def _hit(cid, text, meta, score):
    return {"id": cid, "text": text, "source": meta["source"], "page": meta["page"], "score": score}


def vector_search(query, k, source=None):
    where = {"source": source} if source else None
    res = _collection().query(query_texts=[query], n_results=k, where=where)
    return [_hit(c, t, m, round(1 - d, 3))           # cosine similarity: 1 = identical meaning
            for c, t, m, d in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]


def keyword_search(query, k, source=None):
    vec, matrix, ids, docs, metas = _keyword_index()
    scores = (matrix @ vec.transform([query]).T).toarray().ravel()
    order = [i for i in np.argsort(-scores) if scores[i] > 0 and (source is None or metas[i]["source"] == source)]
    return [_hit(ids[i], docs[i], metas[i], round(float(scores[i]), 3)) for i in order[:k]]


def search(query: str, k: int = 4, source: str | None = None):
    vec_hits = vector_search(query, CANDIDATES if HYBRID else k, source)
    if not HYBRID:
        return vec_hits
    kw_hits = keyword_search(query, CANDIDATES, source)
    fused, by_id = {}, {}
    for hits in (vec_hits, kw_hits):
        for rank, h in enumerate(hits, start=1):
            fused[h["id"]] = fused.get(h["id"], 0) + 1 / (RRF_K + rank)
            by_id.setdefault(h["id"], h)
    vec_score = {h["id"]: h["score"] for h in vec_hits}
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    # report the cosine similarity as "score" (easy to read); the ranking itself comes from RRF
    return [by_id[i] | {"score": vec_score.get(i, 0.0), "rrf": round(fused[i], 4)} for i in top]


def get_chunks(ids):
    """Fetch chunks directly by id (used to show the exact evidence behind a citation)."""
    res = _collection().get(ids=list(ids))
    return [_hit(i, t, m, None) for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])]


def format_context(hits):
    """How retrieved chunks are shown to the LLM: each one tagged with an id it must cite."""
    return "\n\n".join(f"[{h['id']}] (source: {h['source']}, page {h['page']})\n{h['text']}" for h in hits)
