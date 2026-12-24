"""Time a running API with real answers. Nothing is saved.

    python scripts/time_api.py [address]
"""

import json
import os
import platform
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.triage import data


def main(address: str = "http://127.0.0.1:8000", n: int = 500) -> None:
    df = data.load()
    took = []
    for row in df[df.split == "test"].head(n).itertuples():
        body = json.dumps({"prompt": row.prompt, "response": row.response}).encode()
        request = urllib.request.Request(f"{address}/score", body, {"Content-Type": "application/json"})
        start = time.perf_counter()
        urllib.request.urlopen(request, timeout=30).read()
        took.append((time.perf_counter() - start) * 1000)
    result = {
        "requests": len(took), "one_at_a_time": True, "machine": f"{platform.machine()}, {os.cpu_count()} cores",
        "half_within_ms": round(float(np.percentile(took, 50)), 1),
        "95pct_within_ms": round(float(np.percentile(took, 95)), 1),
        "slowest_ms": round(max(took), 1),
    }
    Path("results/api_speed.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main(*sys.argv[1:])
