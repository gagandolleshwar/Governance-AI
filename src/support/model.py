"""The local model behind the shop assistant, and a stand-in that replays saved replies.

The stand-in lets anyone try the workflow without a model. Only the model's words are saved.
The checks that need no model, the rules, the queue and the history all run for real.
"""

import gzip
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

from src.triage.local_model import LocalModel

SAVED = Path("data/shop/saved_replies.jsonl.gz")


class NoSavedReply(LookupError):
    """This exact question was never asked while saving."""


def _key(name: str, kind: str, prompt: str) -> str:
    return hashlib.sha256(json.dumps([name, kind, prompt]).encode("utf-8")).hexdigest()[:24]


class Model(LocalModel):
    """A model that runs in Ollama. With *keep*, every reply is also put into that dictionary."""

    saved = False

    def __init__(self, name: str, url: str = "http://127.0.0.1:11434", timeout: float = 120, keep: Dict = None):
        super().__init__(name, url, timeout)
        self.keep = keep

    def write(self, prompt: str, max_tokens: int = 200) -> Dict:
        """The most likely reply, with its cost: *text*, *read_tokens*, *written_tokens*, *seconds*."""
        began = time.time()
        reply = self._chat(prompt, {"temperature": 0, "seed": 0, "num_predict": max_tokens})
        return self._kept("write", prompt, {
            "text": reply["message"]["content"].strip(),
            "read_tokens": reply.get("prompt_eval_count", 0), "written_tokens": reply.get("eval_count", 0),
            "seconds": round(time.time() - began, 2),
        })

    def first_word(self, prompt: str, top: int = 10) -> List[Dict]:
        return self._kept("first_word", prompt, super().first_word(prompt, top))

    def explain(self, prompt: str, max_tokens: int = 160, top: int = 10) -> Dict:
        return self._kept("explain", prompt, super().explain(prompt, max_tokens, top))

    def _kept(self, kind: str, prompt: str, reply):
        if self.keep is not None:
            slim = reply
            if kind == "explain":  # only the end is ever read, and the rest would make the file large
                slim = {**reply, "tokens": [t if i >= len(reply["tokens"]) - 6 else {"token": t["token"], "top": []}
                                            for i, t in enumerate(reply["tokens"])]}
            self.keep[_key(self.name, kind, prompt)] = slim
        return reply

    def version(self) -> str:
        """The first part of the model's id. The same name can point to a new model later."""
        with urllib.request.urlopen(f"{self.url}/api/tags", timeout=5) as reply:
            models = {m["name"]: m["digest"] for m in json.load(reply)["models"]}
        return models[self.name][:12]


class SavedModel:
    """Answers only what was asked while saving."""

    saved = True

    def __init__(self, name: str, replies: Dict):
        self.name, self.replies = name, replies

    def _find(self, kind: str, prompt: str):
        try:
            return self.replies[_key(self.name, kind, prompt)]
        except KeyError:
            raise NoSavedReply("There is no saved reply for this.") from None

    def write(self, prompt: str, max_tokens: int = 200) -> Dict:
        return dict(self._find("write", prompt))

    def first_word(self, prompt: str, top: int = 10) -> List[Dict]:
        return self._find("first_word", prompt)

    def explain(self, prompt: str, max_tokens: int = 160, top: int = 10) -> Dict:
        return self._find("explain", prompt)

    def version(self) -> str:
        return self.replies["versions"][self.name]


def running(url: str, names: List[str]) -> bool:
    """Is Ollama there, with all of these models?"""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/tags", timeout=2) as reply:
            return set(names) <= {m["name"] for m in json.load(reply)["models"]}
    except (urllib.error.URLError, OSError, ValueError):
        return False


def load_saved(path: Path = SAVED) -> Dict:
    if not Path(path).exists():
        return {"versions": {}}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return dict(json.loads(line) for line in f)


def save(replies: Dict, path: Path = SAVED) -> None:
    lines = "".join(json.dumps([k, replies[k]], ensure_ascii=False) + "\n" for k in sorted(replies))
    with open(path, "wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        z.write(lines.encode("utf-8"))
