"""Ask a local model if real answers are supported by their source, and save every raw reply.

run_source.py reads the saved replies, so you only need this to collect them again:

    ollama pull gemma3:4b
    python scripts/collect_source_check.py --split dev

It can be stopped and started again. Finished answers are skipped.
The model sees the source, the question and the answer. It never sees what people marked.
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.support import ragtruth, source_check
from src.triage.local_model import LocalModel

PARTS = Path("data/source/parts")
WAYS = {"whole": source_check.ask_whole, "sentences": source_check.ask_sentences,
        "explained": source_check.ask_explained}
NEEDED = {"dev": list(WAYS), "test": list(WAYS), "fresh": ["explained"]}


def read(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def collect(args) -> None:
    df = ragtruth.load()
    # The marks never reach the model.
    rows = df.loc[df.split == args.split, ["source_id", "question", "source", "answer"]].reset_index()
    # Whole questions go to one machine, because the model can reuse a source it has just read.
    mine = sorted(rows.source_id.unique())[args.shard :: args.shards]
    rows = rows[rows.source_id.isin(mine)].sort_values(["source_id", "row"]).head(args.limit)
    PARTS.mkdir(parents=True, exist_ok=True)
    out = PARTS / f"{args.split}_{'-'.join(args.ways)}_{args.shard}of{args.shards}.jsonl"
    done = {r["row"] for r in read(out)}
    todo = [r for r in rows.itertuples(index=False) if r.row not in done]
    model, start = LocalModel(args.model, args.url), time.time()
    with out.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            line = {"row": int(r.row), "model": args.model}
            for way in args.ways:
                began = time.time()
                line[way] = WAYS[way](model, r.source, r.question, r.answer)
                line[f"{way}_seconds"] = round(time.time() - began, 2)
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i} of {len(todo)}, {(time.time() - start) / i:.1f}s each", flush=True)


def join(split: str, folder: str) -> None:
    """Puts the parts from every machine into data/source/replies_<split>.jsonl.gz, without the sentences' text.

    The answers and their sources are not in this repo, so the text is left out and only the scores are kept.
    """
    found = {}
    for path in sorted(Path(folder).rglob(f"{split}_*.jsonl")):
        for r in read(path):
            found.setdefault(r["row"], {}).update(r)
    df = ragtruth.load()
    wanted = df.index[df.split == split]
    missing = [row for row in wanted if not set(NEEDED[split]) <= set(found.get(row, {}))]
    if missing:
        raise SystemExit(f"{len(missing)} answers miss a reply. Finish collecting first.")
    lines = []
    for row in wanted:
        r = dict(found[row])
        if "sentences" in r:
            r["sentences"] = [s["first_word"] for s in r["sentences"]]
        r["explained"] = [s["wrong"] for s in r["explained"]]
        lines.append(json.dumps(r, ensure_ascii=False) + "\n")
    out = f"data/source/replies_{split}.jsonl.gz"
    with open(out, "wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        z.write("".join(lines).encode("utf-8"))
    print(f"Saved the replies for {len(lines)} answers to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=list(NEEDED), default="dev")
    p.add_argument("--ways", nargs="+", choices=WAYS, default=list(WAYS))
    p.add_argument("--model", default="gemma3:4b")
    p.add_argument("--url", default="http://127.0.0.1:11434", help="where Ollama runs")
    p.add_argument("--shard", type=int, default=0, help="which part to do, counting from 0")
    p.add_argument("--shards", type=int, default=1, help="how many parts to cut the split into")
    p.add_argument("--limit", type=int, help="stop after this many answers, to try things out")
    p.add_argument("--join", metavar="FOLDER", help="join the parts in this folder instead of asking")
    args = p.parse_args()
    join(args.split, args.join) if args.join else collect(args)
