"""Rehearse the submission export using only dev tasks, with labels stripped."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from accounting import ROOT, record
from ctr.score import load_split, view, load_jsonl, score_predictions
from evaluate import usage
from local_server import serve
from predict import export


def main():
    tasks, cards, history = load_split(ROOT / "kit/data", "dev")
    with TemporaryDirectory() as folder, serve(ROOT / "adapter") as endpoint:
        tmp = Path(folder)
        output, log = tmp / "dev.jsonl", tmp / "usage.jsonl"
        os.environ.update(CTR_BASE_URL=endpoint, CTR_USAGE_LOG=str(log), CTR_HISTORY="12")
        with record("eval", "positions-export-dev", "Apple M4 Pro", history=12, precision="bfloat16") as rec:
            export([view(t) for t in tasks], cards, history, output, tmp / "state")
            rec.update(usage(log))
        predictions = {p["task_id"]: p for p in load_jsonl(output)}
        rows, summary = score_predictions(tasks, cards, predictions)
        original = load_jsonl(ROOT / "runs/positions-full/rows.jsonl")
        assert [(r["task_id"], r["first_pass"]) for r in rows] == [
            (r["task_id"], r["first_pass"]) for r in original]
        assert rec["first_calls"] == rec["calls"] and rec["fallbacks"] == 0
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
