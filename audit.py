"""Audit the saved runs and export. This script never invokes the model."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path

from accounting import ROOT
from baselines.maya_llm import shortlist
from ctr.score import load_jsonl, load_split, summarise, view
from predict import preflight, validate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads((ROOT / path).read_text())


def audit_dev():
    tasks, cards, _ = load_split(ROOT / "kit/data", "dev")
    manifest = read("kit/data/manifest.json")
    for name, digest in manifest["files"].items():
        actual = hashlib.sha256((ROOT / "kit" / name).read_bytes()).hexdigest()
        require(actual.startswith(digest), f"Kit file differs from its manifest: {name}")
    compute = read("compute.json")
    spec = read("run.json")
    config = read(Path(spec["adapter"]) / "adapter_config.json")
    require(config["base_model_name_or_path"] == spec["base_model"] == compute["model"],
            "Inconsistent base models")
    require((ROOT / spec["adapter"] / "adapter_model.safetensors").is_file(), "Missing adapter weights")
    for stage in ("train", "eval"):
        hours = sum(r["gpu_hours"] for r in compute["runs"] if r["stage"] == stage)
        require(abs(compute[stage + "_gpu_hours"] - hours) < 1e-6, f"Check {stage} hours")
    first = {}
    task_ids = [t["task_id"] for t in tasks]
    for name in ("maya", "compact"):
        for arm in ("off", "on", "full"):
            run = f"{name}-{arm}"
            rows = load_jsonl(ROOT / "runs" / run / "rows.jsonl")
            summary = read(f"runs/{run}/summary.json")
            require([r["task_id"] for r in rows] == task_ids, f"ID mismatch for {run}")
            require(all(summary[k] == v for k, v in summarise(rows).items()), f"Summary mismatch for {run}")
            require(summary["maya_arm"] == arm and summary["split"] == "dev", f"Wrong split or arm for {run}")
            first[run] = [r["first_pass"] for r in rows]

    groups = defaultdict(Counter)
    headcounts = Counter()
    for i, t in enumerate(tasks):
        card = cards[t["desk_id"]]
        esc, people, _ = shortlist(view(t), card)
        n = t["request"]["headcount"]
        kind = "escalation" if esc else "one_team" if len(people) == n else "choice"
        if not esc:
            headcounts[n] += 1
        for group in (kind, card["family"], "all"):
            groups[group]["tasks"] += 1
            groups[group]["maya_first_pass"] += first["maya-full"][i]
            groups[group]["entry_first_pass"] += first["compact-full"][i]

    full = next(r for r in compute["runs"] if r["run"] == "compact-full" and r["completed"])
    tokens = sum((11 + 6 * k) * count for k, count in headcounts.items())
    require(sum(headcounts.values()) == full["first_calls"], "Missing full-context calls")
    require(tokens == full["first_tokens"], "Unexpected prompt or response lengths")
    require(round(tokens / groups["all"]["entry_first_pass"], 4) == compute["tokens_per_plan"],
            "Check token count per approved plan")
    return {"full_context": groups, "model_calls_by_vacancies": headcounts, "tokens": tokens}


def audit_export(inputs, output):
    # Read an existing file only. Check its schema, coverage and gates without scoring.
    tasks, cards, history = load_split(inputs, "hidden")
    preflight(tasks, cards, history)
    rows = load_jsonl(output)
    require([r["task_id"] for r in rows] == [t["task_id"] for t in tasks],
            "Expected exactly one prediction per input, in order")
    for task, row in zip(tasks, rows, strict=True):
        validate(task, cards[task["desk_id"]], {k: v for k, v in row.items() if k != "task_id"})
    return {"validated_plans": len(rows), "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, help="Check an existing export using the organiser's inputs")
    parser.add_argument("--output", type=Path, default=ROOT / "predictions_hidden.jsonl")
    args = parser.parse_args()
    report = audit_export(args.inputs, args.output) if args.inputs else audit_dev()
    print(json.dumps(report, indent=2))
