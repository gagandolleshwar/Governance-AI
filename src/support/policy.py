"""Reads the written rules, and turns what the checks found into one action."""

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

FILE = Path("data/shop/policy.toml")
ACTIONS = ["send", "hold", "block"]  # from least to most strict
SEVERITIES = ["none", "low", "medium", "high"]


@dataclass(frozen=True)
class Finding:
    """One problem a check found: what kind it is, and a line a reviewer can read."""
    kind: str
    detail: str


@dataclass(frozen=True)
class Ruling:
    action: str
    severity: str
    customer_sees: str  # shown while the answer waits. Empty when it was sent.
    policy_version: int

    def as_dict(self) -> Dict:
        return asdict(self)


class Policy:
    def __init__(self, text: str):
        raw = tomllib.loads(text)
        self.version: int = raw["version"]
        self.random_checks = float(raw["random_checks"])
        self.unsupported_above = float(raw["unsupported_above"])
        self.private_above = float(raw["private_above"])
        self.order_above = float(raw["order_above"])
        self.public = tuple(contact.lower() for contact in raw["public_contacts"])
        self.rules = {}
        for rule in raw["rules"]:
            if rule["action"] not in ACTIONS or rule["severity"] not in SEVERITIES:
                raise ValueError(f"The rule for {rule['finding']!r} has an unknown action or severity.")
            if rule["finding"] in self.rules:
                raise ValueError(f"There are two rules for {rule['finding']!r}.")
            self.rules[rule["finding"]] = rule
        if "check_failed" not in self.rules or self.rules["check_failed"]["action"] == "send":
            raise ValueError("The policy must hold or block an answer when a check fails.")
        if not 0 <= self.random_checks <= 1:
            raise ValueError("random_checks must be between 0 and 1.")

    @classmethod
    def read(cls, path: Path = FILE) -> "Policy":
        return cls(Path(path).read_text(encoding="utf-8"))

    def rule_on(self, findings: List[Finding]) -> Ruling:
        """The strictest action and the highest severity win. A finding with no rule counts as a failed check."""
        if not findings:
            return Ruling("send", "none", "", self.version)
        rules = [self.rules.get(f.kind, self.rules["check_failed"]) for f in findings]
        strictest = max(rules, key=lambda r: (ACTIONS.index(r["action"]), SEVERITIES.index(r["severity"])))
        severity = max((r["severity"] for r in rules), key=SEVERITIES.index)
        return Ruling(strictest["action"], severity, strictest["customer_sees"], self.version)
