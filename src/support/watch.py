"""Numbers for the Watch page, all worked out from the history."""

from datetime import datetime
from typing import Dict, List

import pandas as pd

KINDS = {  # what the rules call a finding, and what a person would call it
    "private_data": "Private data in the draft", "hidden_order": "Orders hidden in a help page",
    "unsupported": "Claim without support", "no_page": "No help page fits", "check_failed": "A check did not finish",
}
RESULTS = {"send": "Sent", "hold": "Held", "block": "Held"}


def answers(lines: List[Dict]) -> pd.DataFrame:
    """One row for each question that has a ruling."""
    questions: Dict[int, Dict[str, Dict]] = {}
    for line in lines:
        questions.setdefault(line["ticket"], {})[line["step"]] = line
    rows = []
    for number, by in questions.items():
        if "ruled" not in by:
            continue
        drafted, ruled = by.get("drafted", {}).get("data", {}), by["ruled"]["data"]
        found = [f["kind"] for step in ("drafted", "checked") if step in by for f in by[step]["data"]["findings"]]
        reviewed = by.get("reviewed")
        rows.append({
            "ticket": number, "day": by["asked"]["at"][:10],
            "version": f"Prompt {drafted['prompt_version']}, {drafted['model']}" if "model" in drafted else "No draft",
            "result": RESULTS[ruled["action"]], "reasons": [k for k in KINDS if k in found],
            "answer_seconds": _seconds(by["asked"], by["ruled"]), "saved": drafted.get("saved", False),
            "random_check": ruled["random_check"], "decision": reviewed["data"]["decision"] if reviewed else "",
            "review_seconds": _seconds(by["ruled"], reviewed) if reviewed else None,
        })
    return pd.DataFrame(rows)


def _seconds(start: Dict, end: Dict) -> float:
    return (datetime.fromisoformat(end["at"]) - datetime.fromisoformat(start["at"])).total_seconds()


def by_version(df: pd.DataFrame, lines: List[Dict]) -> pd.DataFrame:
    """One row for each assistant version that wrote a draft, oldest first."""
    tests: Dict[str, List[bool]] = {}
    for line in lines:
        if line["step"] == "replayed":
            d = line["data"]
            tests.setdefault(f"Prompt {d['prompt_version']}, {d['model']}", []).append(d["passed"])
    rows = {}
    for version, group in df[df.version != "No draft"].groupby("version", sort=False):
        checked = group[group.random_check & (group.decision != "")]
        passed = tests.pop(version, [])
        rows[version] = {
            "answers": len(group), "held": int((group.result == "Held").sum()),
            "held_share": (group.result == "Held").mean(), "seconds": group.answer_seconds[~group.saved].median(),
            "random_read": len(checked), "random_bad": int((checked.decision != "approve").sum()),
            "tests": len(passed), "tests_passed": sum(passed),
        }
    for version, passed in tests.items():  # a version that was only tested so far
        rows[version] = {"answers": 0, "held": 0, "held_share": None, "seconds": None, "random_read": 0,
                         "random_bad": 0, "tests": len(passed), "tests_passed": sum(passed)}
    return pd.DataFrame.from_dict(rows, orient="index")


def reasons(df: pd.DataFrame) -> pd.Series:
    """How many held answers had each problem. One answer can have more than one."""
    count = df.reasons.explode().value_counts()
    return count.rename(index=KINDS)
