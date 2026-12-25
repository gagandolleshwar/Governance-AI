"""The history in the OpenTelemetry format, so that other monitoring tools can read it.

One question is one trace. The names come from OpenTelemetry's conventions for generative AI, which are still
marked "development" and may change: https://github.com/open-telemetry/semantic-conventions-genai
Questions, answers and reviewers' names stay here. Only times, counts, versions and results go out.
"""

import hashlib
import json
import urllib.request
from datetime import datetime
from typing import Dict, List

CHECKS = {  # the check, the step it runs in, and the finding that means it failed
    "hidden_order": "drafted", "private_data": "drafted", "unsupported": "checked",
}


def _id(size: int, *parts) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:size]


def _nano(at: str, minus: float = 0) -> str:
    return str(int(datetime.fromisoformat(at).timestamp() * 1000 - minus * 1000) * 1_000_000)


def _attributes(values: Dict) -> List[Dict]:
    kinds = {bool: "boolValue", int: "intValue", float: "doubleValue", str: "stringValue"}
    return [{"key": k, "value": {kinds[type(v)]: str(v) if type(v) is int else v}}
            for k, v in values.items() if v is not None]


def otlp(lines: List[Dict], file: str = "") -> Dict[str, Dict]:
    """*traces* and *logs*, each ready for the endpoint of the same name. *file* keeps two histories apart."""
    spans, events, groups = [], [], {}
    for line in lines:
        groups.setdefault(line["ticket"], {}).setdefault(line["step"], line)
    for number, by in groups.items():
        if "ruled" not in by:
            continue
        asked, ruled = by["asked"], by["ruled"]
        trace, root = _id(32, file, number, asked["at"]), _id(16, file, number, asked["at"], "root")
        spans.append({
            "traceId": trace, "spanId": root, "name": "answer question", "kind": 1,
            "startTimeUnixNano": _nano(asked["at"]), "endTimeUnixNano": _nano(ruled["at"]),
            "attributes": _attributes({
                "shop.question": number, "shop.action": ruled["data"]["action"],
                "shop.severity": ruled["data"]["severity"], "shop.policy.version": ruled["data"]["policy_version"],
                "shop.random_check": ruled["data"]["random_check"]}),
        })

        def event(name: str, label: str, line: Dict, span: str = root) -> None:
            events.append({
                "timeUnixNano": _nano(line["at"]), "traceId": trace, "spanId": span, "severityNumber": 9,
                "eventName": "gen_ai.evaluation.result",
                "attributes": _attributes({"gen_ai.evaluation.name": name, "gen_ai.evaluation.score.label": label})})

        drafted = by.get("drafted", {}).get("data", {})
        written = root
        if "model" in drafted:
            written = _id(16, trace, "draft")
            spans.append({
                "traceId": trace, "spanId": written, "parentSpanId": root, "name": f"chat {drafted['model']}",
                "kind": 3, "startTimeUnixNano": _nano(by["drafted"]["at"], drafted["step_seconds"]),
                "endTimeUnixNano": _nano(by["drafted"]["at"]),
                "attributes": _attributes({
                    "gen_ai.operation.name": "chat", "gen_ai.provider.name": "ollama",
                    "gen_ai.request.model": drafted["model"], "gen_ai.usage.input_tokens": drafted["read_tokens"],
                    "gen_ai.usage.output_tokens": drafted["written_tokens"],
                    "gen_ai.prompt.name": "shop-assistant", "gen_ai.prompt.version": str(drafted["prompt_version"]),
                    "shop.model.id": drafted["model_version"], "shop.saved_reply": drafted["saved"]}),
            })
        for check, step in CHECKS.items():
            if step in by:
                kinds = {f["kind"] for f in by[step]["data"]["findings"]}
                if check in kinds or not kinds:  # after another problem, this check may not have run
                    event(check, "fail" if check in kinds else "pass", by[step], written)
        if "reviewed" in by:
            event("human_review", by["reviewed"]["data"]["decision"], by["reviewed"], written)
    who = {"attributes": _attributes({"service.name": "governance-ai-shop"})}
    scope = {"name": "governance-ai"}
    return {"traces": {"resourceSpans": [{"resource": who, "scopeSpans": [{"scope": scope, "spans": spans}]}]},
            "logs": {"resourceLogs": [{"resource": who, "scopeLogs": [{"scope": scope, "logRecords": events}]}]}}


def send(url: str, lines: List[Dict], file: str = "") -> None:
    """Posts the history to a collector, such as http://localhost:4318."""
    for kind, body in otlp(lines, file).items():
        request = urllib.request.Request(f"{url.rstrip('/')}/v1/{kind}", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30):
            pass
