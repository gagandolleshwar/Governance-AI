"""Rebuild data/real/halueval_general.csv.gz from its source. You only need this to check the copy.

Source: the "general" part of HaluEval (Li et al., 2023, https://arxiv.org/abs/2305.11747),
real ChatGPT answers to user requests, labeled by three people each.
Needs `pip install pyarrow` and a connection to huggingface.co.
"""

import gzip
import hashlib
import io
import urllib.request

import pandas as pd

URL = (
    "https://huggingface.co/datasets/pminervini/HaluEval/resolve/main/"
    "general/data-00000-of-00001.parquet"
)
SHA256 = "d3ea13db77f51eaab6ad107911d1b1044b9001606bc9e113f91d509745cc5540"
OUT = "data/real/halueval_general.csv.gz"


def main() -> None:
    raw = urllib.request.urlopen(URL, timeout=120).read()
    found = hashlib.sha256(raw).hexdigest()
    if found != SHA256:
        raise SystemExit(f"The source file changed. Expected {SHA256}, got {found}.")
    df = pd.read_parquet(io.BytesIO(raw))
    out = pd.DataFrame({
        "row": range(len(df)),
        "prompt": df.user_query,
        "response": df.chatgpt_response,
        "bad": df.hallucination.str.strip().str.lower().eq("yes").astype(int),
    })
    with open(OUT, "wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        z.write(out.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    print(f"Saved {len(out)} answers, {out.bad.sum()} of them bad, to {OUT}")


if __name__ == "__main__":
    main()
