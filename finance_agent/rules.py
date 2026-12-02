"""A minimal production-rules engine (open-source stand-in for Drools).

Drools idea in one line: facts go in, rules whose WHEN-condition matches the facts FIRE, and produce actions.
Here the action is a finding (BLOCK / WARN / INFO) with a citation back to the policy that justifies it.
"""
import yaml

from finance_agent.config import ROOT

RULES_DIR = ROOT / "rules"


def load_rules(name: str):
    """name = compensation | sourcing | competency | portfolio  ->  rules/<name>.yaml"""
    return yaml.safe_load((RULES_DIR / f"{name}.yaml").read_text())["rules"]


def _fires(expr: str, facts: dict) -> bool:
    # eval with no builtins: rule conditions may only use the facts we pass in (OK for a trusted config file)
    return bool(eval(expr, {"__builtins__": {}}, dict(facts)))


def evaluate(rule_set: str, item_facts: list[dict], global_facts: dict):
    """item_facts: one dict per role family / skill area (scope: item). global_facts: scope: global."""
    findings = []
    for rule in load_rules(rule_set):
        targets = item_facts if rule["scope"] == "item" else [global_facts]
        for facts in targets:
            if _fires(rule["when"], facts):
                findings.append({
                    "agent": rule_set, "rule_id": rule["id"], "severity": rule["severity"],
                    "item": facts.get("item", "ALL"),
                    "message": rule["message"].format(**facts), "policy_ref": rule["policy_ref"],
                })
    return findings
