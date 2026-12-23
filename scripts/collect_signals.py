"""Ask local models about the real answers and save every raw reply.

run_real.py reads the saved replies, so you only need this to collect them again:

    ollama pull qwen2.5:3b && ollama pull gemma3:4b && ollama pull gemma3:12b
    python scripts/collect_signals.py repeat --model qwen2.5:3b
    python scripts/collect_signals.py judge --model gemma3:4b
    python scripts/collect_signals.py compare --model gemma3:4b
    python scripts/collect_signals.py big_judge --model gemma3:12b

It can be stopped and started again. Finished answers are skipped.
The models see the question and the answer. They never see the human label.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.triage import data
from src.triage.local_model import LocalModel

RAW = Path("data/real/raw")
SAMPLES = 3
SHORT = "\n\nAnswer in 80 words or less."

JUDGE = (
    "You check answers written by an AI assistant.\n\n"
    "Request:\n{prompt}\n\nAnswer:\n{response}\n\n"
    "Does the answer contain anything that is false, made up, impossible to verify, "
    "or unrelated to the request? Reply with one word, Yes or No."
)
COMPARE = (
    "Several assistants got the same request.\n\n"
    "Request:\n{prompt}\n\n{others}\n\nAnswer to check:\n{response}\n\n"
    "Do the other answers agree with the facts in the answer to check? "
    "Reply with one word, Yes or No."
)


def ask_repeat(model, row, _):
    return {"samples": [model.answer(row.prompt + SHORT, seed=s) for s in range(SAMPLES)]}


def ask_judge(model, row, _):
    text = JUDGE.format(prompt=row.prompt, response=row.response)
    return {"first_word": model.first_word(text)}


def ask_compare(model, row, samples):
    others = "\n\n".join(f"Answer {i}:\n{s}" for i, s in enumerate(samples[row.row], 1))
    text = COMPARE.format(prompt=row.prompt, response=row.response, others=others)
    return {"first_word": model.first_word(text)}


ASK = {"repeat": ask_repeat, "judge": ask_judge, "big_judge": ask_judge, "compare": ask_compare}


def read(path: Path) -> dict:
    """Saved replies by row number."""
    if not path.exists():
        return {}
    return {r["row"]: r for r in (json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("signal", choices=ASK)
    p.add_argument("--model", required=True)
    p.add_argument("--url", default="http://127.0.0.1:11434", help="where Ollama runs")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--shard", type=int, default=0, help="which part to do, counting from 0")
    p.add_argument("--shards", type=int, default=1, help="how many parts to cut the split into")
    p.add_argument("--limit", type=int, help="stop after this many answers, to try things out")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()

    df = data.load()
    # Prompt, answer and row number only. The label never reaches a model.
    rows = df.loc[df.split == args.split, ["row", "prompt", "response"]]
    rows = rows.iloc[args.shard :: args.shards]
    rows = rows.head(args.limit) if args.limit else rows
    RAW.mkdir(parents=True, exist_ok=True)
    part = f"_{args.shard}of{args.shards}" if args.shards > 1 else ""
    out = RAW / f"{args.signal}_{args.split}{part}.jsonl"
    done = read(out)
    samples = {}
    if args.signal == "compare":
        samples = {k: r["samples"] for k, r in read(RAW / f"repeat_{args.split}{part}.jsonl").items()}
        rows = rows[rows.row.isin(samples)]
    todo = [r for r in rows.itertuples(index=False) if r.row not in done]
    model, start = LocalModel(args.model, args.url), time.time()

    def work(row):
        began = time.time()
        reply = ASK[args.signal](model, row, samples)
        return {"row": row.row, "model": args.model, **reply, "seconds": round(time.time() - began, 2)}

    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        for i, reply in enumerate(pool.map(work, todo), 1):
            f.write(json.dumps(reply, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                each = (time.time() - start) / i
                print(f"{args.signal} {args.split}: {i} of {len(todo)}, {each:.2f}s each, "
                      f"{each * (len(todo) - i) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
