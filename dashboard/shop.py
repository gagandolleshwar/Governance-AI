"""What the three shop pages share."""

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.support import desk as desks  # noqa: E402

EXAMPLES = Path("data/shop/example_questions.txt")


@st.cache_resource(ttl=60, show_spinner=False)
def _open(db: str, url: str) -> desks.Desk:
    return desks.open_desk()


def desk() -> desks.Desk:
    """Looks for a running model once a minute, so starting Ollama later is enough."""
    return _open(os.environ.get("SHOP_DB", ""), os.environ.get("OLLAMA_URL", ""))


def examples() -> list:
    return EXAMPLES.read_text(encoding="utf-8").splitlines()


def clock(at: str) -> str:
    return at[:16].replace("T", " ") + " UTC"
