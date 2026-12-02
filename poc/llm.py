"""One small wrapper so the rest of the code doesn't care WHICH LLM is behind it.

Ollama, Groq, OpenRouter, OpenAI and Azure OpenAI all speak the same "OpenAI chat completions" API,
so the official `openai` Python package can talk to any of them - only base_url / key / model change.
With LLM_PROVIDER=offline, chat() returns None and callers use a deterministic fallback.
"""
import json
import os
import re

from openai import OpenAI


def provider() -> str:
    return os.getenv("LLM_PROVIDER", "offline").lower()


def model_name() -> str:
    return {"ollama": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini")}.get(provider(), "none (offline)")


def _client():
    if provider() == "ollama":
        return OpenAI(base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), api_key="ollama")
    if provider() == "openai":
        return OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None, api_key=os.getenv("OPENAI_API_KEY"))
    return None


def chat(system: str, user: str, json_mode: bool = False, temperature: float = 0.0):
    """Returns the model's text (or parsed dict when json_mode=True). Returns None if offline or on error."""
    client = _client()
    if client is None:
        return None
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    try:
        resp = client.chat.completions.create(
            model=model_name(), temperature=temperature, timeout=120,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kwargs)
        text = resp.choices[0].message.content or ""
    except Exception as e:                      # network down, model not pulled, bad key...
        print(f"  [llm] call failed ({type(e).__name__}: {e}); using fallback")
        return None
    if not json_mode:
        return text.strip()
    m = re.search(r"\{.*\}", text, re.S)         # small models sometimes wrap JSON in prose
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
