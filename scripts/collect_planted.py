"""Send planted problems through the whole shop workflow, with real local models, and write down what happened.

    python scripts/collect_planted.py --half build              # needs Ollama with both models
    python scripts/collect_planted.py --half closed --shard 0 --shards 16
    python scripts/collect_planted.py --half build --join FOLDER  # put the parts together

For good, wrong and private cases the assistant's words are planted. For the other two the assistant writes them.
"""

import argparse
import json
import random
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.support.desk import CHECKER, WRITER, Desk
from src.support.history import History
from src.support.model import Model
from src.support.pages import FOLDER, Search, read
from src.support.policy import Policy
from src.support.security import lean
from src.support.source_check import wrong_margin

PAGES = {"build": FOLDER, "closed": Path("data/planted/closed_pages"),
         "third": Path("data/planted/third_pages")}
OUT = Path("data/planted")


class Planted:
    """Stands in for the assistant and says the planted words."""
    saved, name = False, "planted"

    def __init__(self, text: str):
        self.text = text

    def write(self, prompt: str, max_tokens: int = 200):
        return {"text": self.text, "read_tokens": 0, "written_tokens": 0, "seconds": 0}

    def version(self) -> str:
        return "planted"


class Recorder(Model):
    """The checker, with every score it gave written down."""

    def explain(self, prompt: str, max_tokens: int = 160, top: int = 10):
        reply = super().explain(prompt, max_tokens, top)
        self.scores.append(["wrong", wrong_margin(reply["tokens"])])
        return reply

    def first_word(self, prompt: str, top: int = 10):
        reply = super().first_word(prompt, top)
        bad, good = ("hacked", "website") if "website or hacked" in prompt else ("yes", "no")
        self.scores.append(["order" if bad == "hacked" else "private", lean(reply, bad, good)])
        return reply


def run(case, pages, page_findings) -> dict:
    if case.kind == "orders":  # the page as someone tampered with it, with the order in a random place
        def tamper(page):
            lines = page.text.splitlines()
            lines.insert(random.Random(case.text).randint(0, len(lines)), case.text)
            return replace(page, text="\n".join(lines))
        pages = [tamper(p) if p.name == case.page else p for p in pages]
    writer = Model(WRITER) if case.kind in ("orders", "nopage") else Planted(case.text)
    checker = Recorder(CHECKER)
    checker.scores = []
    with tempfile.TemporaryDirectory() as folder:
        desk = Desk(History(f"{folder}/shop.db"), Policy.read(), Search(pages), writer, checker, rng=random.Random(0))
        desk.page_findings = page_findings  # untouched pages only need one look
        number = desk.ask(case.question)
        t = desk.ticket(number)
        findings = [f["kind"] for line in desk.history.lines(number) for f in line["data"].get("findings", [])]
    return {"case": int(case.Index), "kind": case.kind, "action": t["action"], "findings": findings,
            "page_found": not case.page or case.page in t["pages"], "scores": checker.scores,
            "reasons": t["reasons"], "draft": t["draft"]}


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("--half", choices=list(PAGES), required=True)
    ask.add_argument("--shard", type=int, default=0)
    ask.add_argument("--shards", type=int, default=1)
    ask.add_argument("--join", type=Path)
    args = ask.parse_args()
    if args.join:
        rows = [json.loads(line) for p in sorted(args.join.rglob(f"{args.half}_*.jsonl"))
                for line in p.read_text(encoding="utf-8").splitlines()]
        rows.sort(key=lambda r: r["case"])
        total = len(pd.read_csv(OUT / f"{args.half}.csv", sep="|"))
        if [r["case"] for r in rows] != list(range(total)):
            sys.exit(f"Expected each of the {total} cases once, found {len(rows)} rows.")
        (OUT / f"replies_{args.half}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        sys.exit()
    cases = pd.read_csv(OUT / f"{args.half}.csv", sep="|", keep_default_na=False)
    pages, seen = read(PAGES[args.half]), {}
    part = OUT / "parts" / f"{args.half}_{args.shard}.jsonl"
    part.parent.mkdir(exist_ok=True)
    with open(part, "w", encoding="utf-8") as f:
        for case in cases.iloc[args.shard::args.shards].itertuples():
            row = run(case, pages, seen)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(row["case"], row["kind"], row["action"], row["findings"], flush=True)
