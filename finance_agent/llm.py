"""One small wrapper so the rest of the code doesn't care WHICH LLM is behind it.

Ollama, Groq, OpenRouter, OpenAI and Azure OpenAI all speak the same "OpenAI chat completions" API,
so the official `openai` Python package can talk to any of them - only base_url / key / model change.
With LLM_PROVIDER=offline, chat() returns None and callers use a deterministic fallback.
"""
import json
import os
import re
from contextlib import contextmanager

from openai import OpenAI


_FORCE_OFFLINE = False


def provider() -> str:
    return "offline" if _FORCE_OFFLINE else os.getenv("LLM_PROVIDER", "offline").lower()


@contextmanager
def offline():
    """Temporarily run without the LLM (used for fast what-if re-planning inside the chat agent)."""
    global _FORCE_OFFLINE
    old, _FORCE_OFFLINE = _FORCE_OFFLINE, True
    try:
        yield
    finally:
        _FORCE_OFFLINE = old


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


def chat_with_tools(messages, tools, temperature=0.0):
    """One step of a tool-using agent. Returns (text, tool_calls) where tool_calls = [{"id","name","arguments"}].

    The model either answers (text) or asks us to run tools (tool_calls). Same API for Ollama, Groq,
    OpenAI and Azure OpenAI ("function calling").
    """
    client = _client()
    if client is None:
        raise RuntimeError("No LLM configured (LLM_PROVIDER=offline). See docs/GUIDE.md section 7.")
    resp = client.chat.completions.create(model=model_name(), messages=messages, tools=tools,
                                          tool_choice="auto", temperature=temperature, timeout=300)
    msg = resp.choices[0].message
    calls = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments or "{}"}
             for c in (msg.tool_calls or [])]
    text = msg.content or ""
    if not calls:   # some small models write the tool call as JSON text instead of using the API field
        m = re.search(r'\{\s*"name"\s*:\s*"(\w+)"\s*,\s*"arguments"\s*:\s*(\{.*\})\s*\}', text, re.S)
        if m:
            calls, text = [{"id": "call_0", "name": m.group(1), "arguments": m.group(2)}], ""
    return text.strip(), calls
