"""
Talk to the decision agent in the terminal.

    python chat.py

Needs an LLM: run `bash setup_llm.sh` once (free, local), or set an API in .env (docs/GUIDE.md section 7).
"""
import json

from finance_agent import decision_agent, llm

if __name__ == "__main__":
    if llm.provider() == "offline":
        raise SystemExit("No LLM switched on. Run:  bash setup_llm.sh   (or see docs/GUIDE.md section 7)")
    print(f"Decision agent ready (LLM: {llm.model_name()}). Ask a question, or type 'exit'.")
    print("Try: Should we cut QA & Testing hikes to 1% to save money?\n")
    history = []
    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit", ""):
            break
        r = decision_agent.ask(q, history, on_step=lambda s: print(f"   {'📥 auto ' if s.get('auto') else '🔧 agent'} {s['tool']}({s['arguments']})"))
        if not r["verified"]:
            print("\n   ⚠️  UNVERIFIED: this answer failed the guardrails - do not rely on it."
                  + (f" Logic problem: {r['logic_issues']}" if r.get("logic_issues") else ""))
        print(f"\nAgent:\n{r['answer']}\n")
        print(f"   [groundedness {r['groundedness']:.0%}, citations {r['citation_accuracy']:.0%}"
              + (f", unsupported numbers {r['unsupported_numbers']}" if r["unsupported_numbers"] else "") + "]\n")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r["answer"]}]
