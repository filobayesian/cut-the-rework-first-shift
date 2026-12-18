"""Rehearse the submission export using only dev tasks, with labels stripped."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from accounting import ROOT, record
from audit import audit_log
from ctr.score import load_split, view, load_jsonl, score_predictions
from evaluate import usage
from local_server import serve
from predict import export


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="Check unmerged LoRA in float32 on CPU")
    args = parser.parse_args()
    device, precision, gpu = ("cpu", "float32", "none") if args.cpu else ("mps", "bfloat16", "Apple M4 Pro")
    tasks, cards, history = load_split(ROOT / "kit/data", "dev")
    with TemporaryDirectory() as folder, serve(ROOT / "adapter", device, precision, merge=not args.cpu) as endpoint:
        tmp = Path(folder)
        output, log = tmp / "dev.jsonl", tmp / "usage.jsonl"
        os.environ.update(CTR_BASE_URL=endpoint, CTR_USAGE_LOG=str(log), CTR_HISTORY="12")
        with record("eval", "retrieved-export-dev-" + device, gpu, history=12, precision=precision,
                    merge=not args.cpu, split="dev") as rec:
            export([view(t) for t in tasks], cards, history, output, tmp / "state")
            rec.update(usage(log))
            prior = load_jsonl(ROOT / "runs/first-shift-full/first_pass.jsonl")
            calls = load_jsonl(log)
            rec["mismatches"] = sum(x != y for x, y in zip(prior, calls, strict=True))
            if rec["mismatches"]:
                raise AssertionError("First-pass call trace diverged from the published full run")
        saved = load_jsonl(output)
        trace = audit_log([view(t) for t in tasks], cards, history, saved, log)
        assert trace == dict(calls=rec["calls"], tokens=rec["first_tokens"], fallbacks=rec["fallbacks"])
        predictions = {p["task_id"]: p for p in saved}
        rows, summary = score_predictions(tasks, cards, predictions)
        original = load_jsonl(ROOT / "runs/first-shift-full/rows.jsonl")
        assert [(r["task_id"], r["first_pass"]) for r in rows] == [
            (r["task_id"], r["first_pass"]) for r in original]
        assert rec["first_calls"] == rec["calls"] and rec["fallbacks"] == 0
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
