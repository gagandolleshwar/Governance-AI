"""Write the shop's history as OpenTelemetry files, or send it to a collector.

    python scripts/export_history.py --to exported
    python scripts/export_history.py --send http://localhost:4318
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.support import export
from src.support.history import History

if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    where = ask.add_mutually_exclusive_group(required=True)
    where.add_argument("--to", type=Path, help="a folder for traces.json and logs.json")
    where.add_argument("--send", help="the address of an OpenTelemetry collector")
    args = ask.parse_args()
    history = History()
    if args.send:
        export.send(args.send, history.lines(), history.path)
        print(f"Sent to {args.send}")
    else:
        args.to.mkdir(parents=True, exist_ok=True)
        for kind, body in export.otlp(history.lines(), history.path).items():
            (args.to / f"{kind}.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
        print(f"Wrote traces.json and logs.json to {args.to}")
