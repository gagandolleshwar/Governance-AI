"""Answers written from given passages, with the unsupported parts marked by people (RAGTruth, QA part).

The passages come from a set with its own terms of use, so this repo does not hold a copy.
load() downloads the files once and checks that they have not changed.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path("data/source/raw")
URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/"
FILES = {
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
}
BUILD_SOURCES = 100  # questions from the training part used for building, each with six answers
FRESH_SOURCES = 300  # more training questions, kept closed to test the combined check


def fetch(name: str) -> Path:
    path = RAW / name
    if not path.exists():
        raw = urllib.request.urlopen(URL + name, timeout=300).read()
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != FILES[name]:
        raise SystemExit(f"{path} is not the file this was built on. Expected {FILES[name]}, got {found}.")
    return path


def _rows(name: str):
    # Not splitlines(), which also cuts at characters that some answers contain.
    return (json.loads(line) for line in fetch(name).read_text(encoding="utf-8").split("\n") if line)


def load() -> pd.DataFrame:
    """One row per answer. *bad* is 1 when people marked any part of it as unsupported.

    *split* is "dev" for BUILD_SOURCES training questions picked by a hash, "test" for the
    published test part, "fresh" for the next FRESH_SOURCES by the same hash, and "unused" for the rest. No question is in two splits.
    """
    sources = {s["source_id"]: s["source_info"] for s in _rows("source_info.jsonl") if s["task_type"] == "QA"}
    df = pd.DataFrame([{
        "row": int(r["id"]), "source_id": r["source_id"], "writer": r["model"],
        "question": sources[r["source_id"]]["question"], "source": sources[r["source_id"]]["passages"],
        "answer": r["response"], "bad": int(bool(r["labels"])), "part": r["split"],
    } for r in _rows("response.jsonl") if r["source_id"] in sources])
    order = lambda s: hashlib.sha256(s.encode()).hexdigest()
    training = sorted(df.source_id[df.part == "train"].unique(), key=order)
    df["split"] = "unused"
    df.loc[df.part == "test", "split"] = "test"
    df.loc[df.source_id.isin(training[:BUILD_SOURCES]), "split"] = "dev"
    df.loc[df.source_id.isin(training[BUILD_SOURCES:BUILD_SOURCES + FRESH_SOURCES]), "split"] = "fresh"
    return df.sort_values("row").set_index("row")
