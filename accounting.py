"""Append-only run accounting. Times are wall clock, including validation."""
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import time

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / ".local" / "compute.jsonl"


@contextmanager
def record(stage, name, gpu, **details):
    started = time.monotonic()
    rec = dict(stage=stage, run=name, gpu=gpu, start=datetime.now(timezone.utc).isoformat(),
               completed=False, **details)
    try:
        yield rec
        rec["completed"] = True
    finally:
        rec["seconds"] = round(time.monotonic() - started, 4)
        rec["gpu_hours"] = rec["seconds"] / 3600 if gpu != "none" else 0.0
        LEDGER.parent.mkdir(exist_ok=True)
        with LEDGER.open("a") as f:
            print(json.dumps(rec), file=f)
