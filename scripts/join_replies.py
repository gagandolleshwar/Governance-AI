"""Join the raw replies into one file per half: data/real/replies_dev.jsonl.gz

    python scripts/join_replies.py dev [folder with the raw .jsonl files]
"""

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.collect_signals import RAW, read
from src.triage import data


def main(split: str, folder: str = str(RAW)) -> None:
    found = {s: {} for s in ("judge", "repeat", "compare")}
    for signal, rows in found.items():
        for path in sorted(Path(folder).rglob(f"{signal}_{split}*.jsonl")):
            rows.update(read(path))
    df = data.load()
    lines = []
    for row in df.row[df.split == split]:
        judge, repeat, compare = (found[s].get(row) for s in found)
        if not (judge and repeat and compare):
            raise SystemExit(f"Row {row} is missing a reply. Finish collecting first.")
        lines.append({
            "row": int(row),
            "judge_model": judge["model"], "judge": judge["first_word"], "judge_seconds": judge["seconds"],
            "repeat_model": repeat["model"], "samples": repeat["samples"], "repeat_seconds": repeat["seconds"],
            "compare_model": compare["model"], "compare": compare["first_word"], "compare_seconds": compare["seconds"],
        })
    out = data.ANSWERS.replace("halueval_general.csv.gz", f"replies_{split}.jsonl.gz")
    with open(out, "wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        z.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines).encode("utf-8"))
    print(f"Saved the replies for {len(lines)} answers to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
