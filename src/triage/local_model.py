"""Talk to a model on this machine through Ollama."""

import json
import math
import urllib.request
from typing import Dict, List, Optional


class LocalModel:
    """A small client for Ollama's chat endpoint."""

    def __init__(self, name: str, url: str = "http://127.0.0.1:11434", timeout: float = 900):
        self.name, self.url, self.timeout = name, url.rstrip("/"), timeout

    def _chat(self, prompt: str, options: Dict, **extra) -> Dict:
        body = {
            "model": self.name, "stream": False, "options": options,
            "messages": [{"role": "user", "content": prompt}], **extra,
        }
        request = urllib.request.Request(
            f"{self.url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:
            return json.load(reply)

    def answer(self, prompt: str, seed: int, temperature: float = 1.0, max_tokens: int = 120) -> str:
        """One sampled answer."""
        reply = self._chat(prompt, {"temperature": temperature, "seed": seed, "num_predict": max_tokens})
        return reply["message"]["content"].strip()

    def first_word(self, prompt: str, top: int = 10) -> List[Dict]:
        """The likely first words of the reply, each with its log probability."""
        options = {"temperature": 0, "seed": 0, "num_predict": 1}
        reply = self._chat(prompt, options, logprobs=True, top_logprobs=top)
        first = reply["logprobs"][0]["top_logprobs"]
        return [{"token": t["token"], "logprob": round(t["logprob"], 4)} for t in first]


def yes_share(words: List[Dict]) -> Optional[float]:
    """Chance of "yes" against "no" in the first word. None when the model says neither."""
    total = {"yes": 0.0, "no": 0.0}
    for word in words:
        text = word["token"].strip().strip(".,\"'*").lower()
        if text in total:
            total[text] += math.exp(word["logprob"])
    both = total["yes"] + total["no"]
    return total["yes"] / both if both > 0 else None


def yes_margin(words: List[Dict]) -> float:
    """How far the model leans to "yes" over "no", as a log ratio. 0 means it leans neither way.

    The chance itself is often 0.0000 or 1.0000. The log ratio still tells those answers apart.
    """
    best = {"yes": -math.inf, "no": -math.inf}
    for word in words:
        text = word["token"].strip().strip(".,\"'*").lower()
        if text in best:
            best[text] = max(best[text], word["logprob"])
    if best["yes"] == best["no"] == -math.inf:
        return 0.0
    least = min(word["logprob"] for word in words)  # a missing word is at most this likely
    return max(best["yes"], least) - max(best["no"], least)
