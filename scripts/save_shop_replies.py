"""Ask a local model the example questions, and save its words so that the pages work without one.

    ollama pull qwen2.5:3b && ollama pull gemma3:4b
    python scripts/save_shop_replies.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.support import desk, model
from src.support.history import History

if __name__ == "__main__":
    keep = {}
    with tempfile.TemporaryDirectory() as folder:
        shop = desk.open_desk(History(f"{folder}/shop.db"), saved=False)
        shop.writer.keep = shop.checker.keep = keep
        for question in Path("data/shop/example_questions.txt").read_text(encoding="utf-8").splitlines():
            t = shop.ticket(shop.ask(question))
            print(f"{t['action']:6} {question}\n       {t['draft']}\n       {t['reasons']}")
        keep["versions"] = {m.name: m.version() for m in (shop.writer, shop.checker)}
    model.save(keep)
    print(f"Saved {len(keep) - 1} replies to {model.SAVED}")
