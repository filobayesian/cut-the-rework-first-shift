"""Audit the saved runs and export. This script never invokes the model."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path

from accounting import ROOT
from baselines.maya_llm import shortlist
from ctr.score import load_jsonl, load_split, required_approver, review, summarise, view
from features import encode, observed_ranks
from predict import preflight, validate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads((ROOT / path).read_text())


def audit_replies(run, arm, tasks, cards, history, compute, rows, tokenizer):
    calls = load_jsonl(ROOT / "runs" / run / "first_pass.jsonl")
    count = tokens = fallbacks = 0
    past = {d: observed_ranks([view(h, arm, keep_answer=True) for h in hs], cards[d])
            for d, hs in history.items()}
    for task, result in zip(tasks, rows, strict=True):
        visible = view(task, arm)
        d = task["desk_id"]
        card = cards[d]
        plan, people, maya_pick = shortlist(visible, card)
        if not plan:
            call = calls[count]
            count += 1
            require(call["task_id"] == task["task_id"] and not call["retry"], "Mismatched model call")
            prompt, alias = encode(visible, people, past[d])
            require(hashlib.sha256(prompt.encode()).hexdigest() == call["prompt_sha256"], "Prompt changed")
            measured = call["usage"]
            if tokenizer is not None:
                n = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
                require(n == measured["prompt_tokens"], "Tokenizer disagrees with input count")
            k = visible["request"]["headcount"]
            require(0 < measured["completion_tokens"] <= k, "Invalid response length")
            require(measured["prompt_tokens"] + measured["completion_tokens"] == measured["total_tokens"],
                    "Inconsistent token usage")
            tokens += measured["total_tokens"]
            decoded = call["reply"]
            lookup = {alias[p["person_id"]]: p for p in people}
            valid = len(decoded) == k and len(set(decoded)) == k and set(decoded) <= lookup.keys()
            require(call["fallback"] == (not valid), "Incorrect fallback marker")
            fallbacks += int(not valid)
            chosen = [lookup[x] for x in decoded] if valid else maya_pick
            approver, _ = required_approver(card, visible["request"], chosen, visible)
            plan = dict(approver=approver, assigned=sorted(p["person_id"] for p in chosen), escalate=False)
        ok, _ = review(task, card, plan)
        require(ok == result["first_pass"], "Replayed first-pass decision differs from official run")
    run_rec = next(r for r in compute["runs"] if r["run"] == run and r["completed"])
    require(count == len(calls) == run_rec["first_calls"], "Model call count mismatch")
    require(tokens == run_rec["first_tokens"], "Token count mismatch")
    require(fallbacks == run_rec["fallbacks"], "Fallback count mismatch")
    return dict(calls=count, tokens=tokens, fallbacks=fallbacks)


def audit_dev(tokenizer=None):
    tasks, cards, history = load_split(ROOT / "kit/data", "dev")
    manifest = read("kit/data/manifest.json")
    for name, digest in manifest["files"].items():
        actual = hashlib.sha256((ROOT / "kit" / name).read_bytes()).hexdigest()
        require(actual.startswith(digest), f"Kit file differs from its manifest: {name}")
    compute = read("compute.json")
    spec = read("run.json")
    config = read(Path(spec["adapter"]) / "adapter_config.json")
    require(config["base_model_name_or_path"] == spec["base_model"] == compute["model"],
            "Inconsistent base models")
    weights = ROOT / spec["adapter"] / "adapter_model.safetensors"
    require(hashlib.sha256(weights.read_bytes()).hexdigest() == compute["adapter_sha256"], "Wrong adapter")
    for stage in ("train", "eval"):
        hours = sum(r["gpu_hours"] for r in compute["runs"] if r["stage"] == stage)
        require(abs(compute[stage + "_gpu_hours"] - hours) < 1e-6, f"Check {stage} hours")
    first, traces = {}, {}
    task_ids = [t["task_id"] for t in tasks]
    for name in ("maya", "positions"):
        for arm in ("off", "on", "full"):
            run = f"{name}-{arm}"
            rows = load_jsonl(ROOT / "runs" / run / "rows.jsonl")
            summary = read(f"runs/{run}/summary.json")
            require([r["task_id"] for r in rows] == task_ids, f"ID mismatch for {run}")
            require(all(summary[k] == v for k, v in summarise(rows).items()), f"Summary mismatch for {run}")
            require(summary["maya_arm"] == arm and summary["split"] == "dev", f"Wrong split or arm for {run}")
            if name == "positions":
                traces[arm] = audit_replies(run, arm, tasks, cards, history, compute, rows, tokenizer)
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
            groups[group]["entry_first_pass"] += first["positions-full"][i]

    tokens = traces["full"]["tokens"]
    require(sum(headcounts.values()) == traces["full"]["calls"], "Missing full-context calls")
    require(round(tokens / groups["all"]["entry_first_pass"], 4) == compute["tokens_per_plan"],
            "Check token count per approved plan")
    return {"full_context": groups, "model_calls_by_vacancies": headcounts, "traces": traces}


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
    parser.add_argument("--tokenizer", type=Path, help="Independently count dev prompt tokens with tokenizer.json")
    args = parser.parse_args()
    tok = None
    if args.tokenizer and not args.inputs:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer))
    report = audit_export(args.inputs, args.output) if args.inputs else audit_dev(tok)
    print(json.dumps(report, indent=2))
