"""Run the official unchanged scorer against the local or organiser endpoint."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from accounting import ROOT, record
from local_server import serve


def usage(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    first = [r for r in rows if not r["retry"]]
    return dict(calls=len(rows), first_calls=len(first), fallbacks=sum(r["fallback"] for r in first),
                first_tokens=sum(r["usage"]["total_tokens"] for r in first),
                all_tokens=sum(r["usage"]["total_tokens"] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default="adapter")
    ap.add_argument("--precision", default="bfloat16")
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--arms", nargs="+", default=["full", "on", "off"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--gpu", default="Apple M4 Pro")
    ap.add_argument("--external", action="store_true")
    args = ap.parse_args()
    endpoint = (nullcontext(os.environ["CTR_BASE_URL"]) if args.external else
                serve(args.adapter, args.device, args.precision))
    with endpoint as base:
        for arm in args.arms:
            name = f"{args.name}-{arm}"
            log = ROOT / ".local" / "logs" / f"{name}.usage"
            log.parent.mkdir(exist_ok=True, parents=True)
            log.write_text("")
            env = dict(os.environ, CTR_BASE_URL=base, CTR_HISTORY=str(args.history),
                       CTR_USAGE_LOG=str(log), PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / "kit"))))
            with record("eval", name, args.gpu, history=args.history, precision=args.precision,
                        retrieval="all" if arm == "off" else "balanced", forced_history=0,
                        forced_format="list for up to three", pack_after="headcount" if arm != "off" else None,
                        pack_max_headcount=2, history_cache="ranks only",
                        selected_cap=args.history if arm == "off" else 6) as rec:
                subprocess.run([sys.executable, "-m", "ctr.run", "--split", "dev", "--drafter",
                                "drafter:draft", "--name", name, "--maya", arm, "--gpu", args.gpu],
                               cwd=ROOT / "kit", env=env, check=True)
                rec.update(usage(log))
            print(rec, flush=True)
            src = ROOT / "kit/runs" / name
            out = ROOT / "runs" / name
            out.mkdir(parents=True, exist_ok=True)
            for file in ("summary.json", "rows.jsonl"):
                shutil.copyfile(src / file, out / file)
            # Offline audit of every first-pass model decision without including the dataset.
            with (out / "first_pass.jsonl").open("w") as audit:
                for line in log.read_text().splitlines():
                    if not json.loads(line)["retry"]:
                        print(line, file=audit)


if __name__ == "__main__":
    main()
