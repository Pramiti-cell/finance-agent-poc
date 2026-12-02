"""Classic RAG question answering: retrieve chunks -> give them to the LLM -> answer with citations."""
import re

from finance_agent import guardrails, llm, retriever

QA_SYSTEM = ("Answer the finance question using ONLY the context. Be brief (max 80 words). Cite the chunk id in "
             "square brackets after each fact, exactly as shown, e.g. [Finance_Plan_FY27#Budget]. If the context does "
             "not contain the answer, say 'Not found in the documents.'")


def answer(question: str, k: int = 3):
    hits = retriever.search(question, k=k)
    context = retriever.format_context(hits)
    text = llm.chat(QA_SYSTEM, f"QUESTION: {question}\n\nCONTEXT:\n{context}")
    if not text:   # offline: extractive answer = best-matching sentence of the top chunk
        q_words = set(re.findall(r"[a-z]{4,}", question.lower()))
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(hits[0]["text"].split()))
        best = max(sentences, key=lambda s: len(q_words & set(re.findall(r"[a-z]{4,}", s.lower()))))
        text = f"{best} [{hits[0]['id']}]"
    g, unsupported = guardrails.groundedness(text, context)
    c, cited = guardrails.citation_accuracy(text, {h["id"] for h in hits})
    return {"answer": text, "hits": hits, "groundedness": g, "unsupported_numbers": unsupported,
            "citation_accuracy": c, "citations": cited}
