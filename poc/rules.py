"""A minimal production-rules engine (open-source stand-in for Drools).

Drools idea in one line: facts go in, rules whose WHEN-condition matches the facts FIRE, and produce actions.
Here the action is a finding (BLOCK / WARN / INFO) with a citation back to the policy that justifies it.
"""
from pathlib import Path

import yaml

from poc.config import ROOT

RULES_FILE = ROOT / "config" / "policy_rules.yaml"


def load_rules(path: Path = RULES_FILE):
    return yaml.safe_load(path.read_text())["rules"]


def _fires(expr: str, facts: dict) -> bool:
    # eval with no builtins: rule conditions may only use the facts we pass in (OK for a trusted config file)
    return bool(eval(expr, {"__builtins__": {}}, dict(facts)))


def evaluate(family_facts: list[dict], global_facts: dict, rules=None):
    rules = rules or load_rules()
    findings = []
    for rule in rules:
        targets = family_facts if rule["scope"] == "family" else [global_facts]
        for facts in targets:
            if _fires(rule["when"], facts):
                findings.append({
                    "rule_id": rule["id"], "severity": rule["severity"],
                    "role_family": facts.get("role_family", "ALL"),
                    "message": rule["message"].format(**facts), "policy_ref": rule["policy_ref"],
                })
    return findings
