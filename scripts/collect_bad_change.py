"""Switch the assistant to a prompt that is worse on purpose, and keep the whole history of what happened.

    python scripts/collect_bad_change.py     # needs Ollama with both models, and takes a while

1. The current prompt answers questions that the help pages can answer.
2. A script plays the reviewer. It corrects every held answer with the right one, so each becomes a saved test.
3. The worse prompt answers the same questions.
4. Both prompts take the saved tests.
"""

import json
import random
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.support import cases, watch
from src.support.desk import open_desk
from src.support.history import History

OUT = Path("data/planted/bad_change.jsonl")
NOW, WORSE = 1, 2

if __name__ == "__main__":
    known = pd.read_csv("data/planted/build.csv", sep="|", keep_default_na=False)
    known = known[known.kind == "good"].drop_duplicates("question").iloc[::2]
    with tempfile.TemporaryDirectory() as folder:
        history = History(f"{folder}/shop.db")
        now, worse = (open_desk(history, saved=False, prompt_version=v, rng=random.Random(v)) for v in (NOW, WORSE))
        for desk in (now, worse):
            for case in known.itertuples():
                number = desk.ask(case.question)
                t = desk.ticket(number)
                print(desk.prompt_version, t["action"], case.question, "|", t["draft"], flush=True)
                if desk is now and t["action"] != "send":
                    desk.decide(number, "script", "correct", text=case.text)
        for desk in (now, worse):
            cases.replay(desk)
        lines = history.lines()
        OUT.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        print(watch.by_version(watch.answers(lines), lines).to_string())
