"""Join the raw replies into one file per half: data/real/replies_dev.jsonl.gz

    python scripts/join_replies.py dev [folder with the raw .jsonl files]
"""

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.collect_signals import ASK, RAW, read
from src.triage import data


def save(name: str, rows: list) -> None:
    out = data.ANSWERS.replace("halueval_general.csv.gz", f"{name}.jsonl.gz")
    with open(out, "wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        z.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    print(f"Saved the replies for {len(rows)} answers to {out}")


def main(split: str, folder: str = str(RAW)) -> None:
    found = {s: {} for s in ASK}
    for signal, rows in found.items():
        for path in sorted(Path(folder).rglob(f"{signal}_{split}*.jsonl")):
            rows.update(read(path))
    df = data.load()
    wanted = [int(row) for row in df.row[df.split == split]]

    def every(signal):
        missing = [row for row in wanted if row not in found[signal]]
        if missing:
            raise SystemExit(f"{signal}: {len(missing)} answers have no reply. Finish collecting first.")
        return [found[signal][row] for row in wanted]

    if found["big_judge"]:
        save(f"big_judge_{split}", every("big_judge"))
    if found["judge"]:
        save(f"replies_{split}", [{
            "row": j["row"],
            "judge_model": j["model"], "judge": j["first_word"], "judge_seconds": j["seconds"],
            "repeat_model": r["model"], "samples": r["samples"], "repeat_seconds": r["seconds"],
            "compare_model": c["model"], "compare": c["first_word"], "compare_seconds": c["seconds"],
        } for j, r, c in zip(every("judge"), every("repeat"), every("compare"))])


if __name__ == "__main__":
    main(*sys.argv[1:])
