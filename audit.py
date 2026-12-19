"""Audit the saved runs and export. This script never invokes the model."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path

from accounting import ROOT
from baselines.maya_llm import shortlist
from ctr.score import load_jsonl, load_split, required_approver, review, summarise, view
from features import draft_prompt, encode, observed_ranks
from retrieval import retrieved_ranks, select
from predict import preflight, validate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads((ROOT / path).read_text())


def audit_replies(run, arm, tasks, cards, history, compute, rows, tokenizer):
    calls = load_jsonl(ROOT / "runs" / run / "first_pass.jsonl")
    count = tokens = fallbacks = 0
    def unguarded(items, card):
        return observed_ranks(select(items, card), card)

    # Two earlier runs are retained as controls for the same trained weights.
    ranks = {"positions": observed_ranks, "retrieved": unguarded,
             "first-shift": retrieved_ranks}[run.rsplit("-", 1)[0]]
    past = {d: ranks([view(h, arm, keep_answer=True) for h in hs], cards[d])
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
            forced = len(people) == visible["request"]["headcount"]
            shown = [] if forced and run.startswith("first-shift-") else past[d]
            build = draft_prompt if run.startswith("first-shift-") else encode
            prompt, alias = build(visible, people, shown)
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
    run_rec = next(r for r in reversed(compute["runs"]) if r["run"] == run and r["completed"])
    require(count == len(calls) == run_rec["first_calls"], "Model call count mismatch")
    require(tokens == run_rec["first_tokens"], "Token count mismatch")
    require(fallbacks == run_rec["fallbacks"], "Fallback count mismatch")
    return dict(calls=count, tokens=tokens, fallbacks=fallbacks)


def audit_base(tasks, cards, first):
    """Hold the input fixed and count decisions the base model actually supplied."""
    original = load_jsonl(ROOT / "runs/base-first-pass.jsonl")
    trained = load_jsonl(ROOT / "runs/first-shift-full/first_pass.jsonl")
    by_id = {t["task_id"]: (i, t) for i, t in enumerate(tasks)}
    effect = defaultdict(Counter)
    for raw, tuned in zip(original, trained, strict=True):
        require(raw["retry"] is False, "Control must contain first-pass replies only")
        for key in ("task_id", "prompt_sha256"):
            require(raw[key] == tuned[key], "Adapter comparison changed input")
        usage = raw["usage"]
        require(usage["prompt_tokens"] == tuned["usage"]["prompt_tokens"], "Input length changed")
        i, item = by_id[raw["task_id"]]
        q = view(item)
        d = item["desk_id"]
        card = cards[d]
        escalation, people, backup = shortlist(q, card)
        k = q["request"]["headcount"]
        require(not escalation and 0 < usage["completion_tokens"] <= k, "Unexpected base call")
        require(
            usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
            "Bad control usage",
        )
        alias = encode(q, people, [])[1]
        lookup = {alias[p["person_id"]]: p for p in people}
        words = raw["reply"]
        valid = len(words) == len(set(words)) == k and set(words) <= lookup.keys()
        require(raw["fallback"] is (not valid), "Unexpected base fallback")
        require(tuned["fallback"] is False and len(tuned["reply"]) == k, "Unexpected trained reply")
        selected = [lookup[name] for name in words] if valid else backup
        approver, _ = required_approver(card, q["request"], selected, q)
        plan = dict(
            assigned=sorted(p["person_id"] for p in selected), approver=approver, escalate=False
        )
        ok, _ = review(item, card, plan)
        maya, adapter = first["maya-full"][i], first["first-shift-full"][i]
        if not valid:
            require(ok == maya, "Fallback disagrees with Maya")
        for group in ("all_calls", "choice" if len(people) > k else "forced"):
            effect[group].update(
                calls=1,
                tokens=usage["total_tokens"],
                usable=int(valid),
                fallbacks=int(not valid),
                approved_from_reply=int(valid and ok),
                approved_from_fallback=int(not valid and ok),
                rescued_vs_maya=int(ok and not maya),
                lost_vs_maya=int(maya and not ok),
                adapter_fixed=int(adapter and not ok),
                adapter_lost=int(ok and not adapter),
            )
    ref = read("runs/retrieved-checks.json")["base"]
    count = effect["all_calls"]
    for field, key in (
        ("first_calls", "calls"),
        ("first_tokens", "tokens"),
        ("fallbacks", "fallbacks"),
    ):
        require(count[key] == ref[field], "Base control total differs")
    base_passed = (
        count["approved_from_reply"] + count["approved_from_fallback"] + len(tasks) - len(original)
    )
    require(base_passed == ref["tasks"] - ref["unresolved"], "Control approvals differ")
    return dict(approved=base_passed, escalations=len(tasks) - len(original), **effect)


def audit_studies():
    """Check the held-desk pilot and paired error counts without model inference."""
    pilot = read("runs/pilot.json")
    digest = hashlib.sha256((ROOT / "studies/pilot/adapter_model.safetensors").read_bytes()).hexdigest()
    require(digest == pilot["adapter_sha256"], "Pilot weights differ from the held-desk pilot")
    tasks, cards, _ = load_split(ROOT / "kit/data", "train")
    held = {t["task_id"]: t for t in tasks if t["desk_id"] in pilot["held_desks"]}
    report = {}
    for name in ("pilot-retrieval", "pilot-rotations"):
        data = read("runs/" + name + ".json")
        require(data["pilot_sha256"] == digest, "Study used the wrong pilot")
        draws = data["draws"]
        relevant = set()
        for tid, t in held.items():
            escalation, people, _ = shortlist(view(t), cards[t["desk_id"]])
            if not escalation and (not draws or len(people) > t["request"]["headcount"]):
                relevant.add(tid)
        size = len(relevant) * (draws or 1)
        seen = set()
        counts = defaultdict(Counter)
        for error in data["errors"]:
            key = error["query"], error["view"]
            require(key[0] in relevant and 0 <= key[1] < (draws or 1) and key not in seen, "Bad paired trial")
            seen.add(key)
            methods = error["methods"]
            require(set(methods) == {"all", "balanced"}, "Unknown history method")
            require(not all(v[0] for v in methods.values()), "Successful trial in failure list")
            for method, (ok, compatible, n) in methods.items():
                require(0 <= n <= (6 if method == "balanced" else 12), "Bad example count")
                require(1 <= compatible <= 5, "Bad ambiguity count")
                counts[method]["new_errors"] += methods["all"][0] and not ok
                counts[method]["rescued"] += ok and not methods["all"][0]
                counts[method]["miss_multiple"] += not ok and compatible > 1
                counts[method]["miss_unique"] += not ok and compatible == 1
        for method in ("all", "balanced"):
            z = data["summary"][method]
            require(z["cases"] == size and z["valid"] <= size and z["multiple"] <= size,
                    "Pilot sample size mismatch")
            require(z["correct"] == size - z["miss_multiple"] - z["miss_unique"], "Pilot error mismatch")
            for field in ("new_errors", "rescued", "miss_multiple", "miss_unique"):
                require(z[field] == counts[method][field], "Pair counts changed")
        report[name] = {m: row["correct"] for m, row in data["summary"].items()}
        report[name]["cases"] = size
    return report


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
    first, traces, comparison = {}, {}, {}
    task_ids = [t["task_id"] for t in tasks]
    for name in ("maya", "positions", "retrieved", "first-shift"):
        for arm in ("off", "on", "full"):
            run = f"{name}-{arm}"
            rows = load_jsonl(ROOT / "runs" / run / "rows.jsonl")
            summary = read(f"runs/{run}/summary.json")
            require([r["task_id"] for r in rows] == task_ids, f"ID mismatch for {run}")
            require(all(summary[k] == v for k, v in summarise(rows).items()), f"Summary mismatch for {run}")
            require(summary["maya_arm"] == arm and summary["split"] == "dev", f"Wrong split or arm for {run}")
            if name != "maya":
                result = audit_replies(run, arm, tasks, cards, history, compute, rows, tokenizer)
                if name == "first-shift":
                    traces[arm] = result
                    approved = sum(row["first_pass"] for row in rows)
                    comparison[arm] = dict(
                        maya=sum(first["maya-" + arm]), approved=approved,
                        mean_corrections=summary["mean_correction_rounds"],
                        first_tokens=result["tokens"],
                        tokens_per_approval=round(result["tokens"] / approved, 2) if approved else None,
                    )
            first[run] = [r["first_pass"] for r in rows]

    people_log = ROOT / "runs/first-shift-on/first_pass.jsonl"
    full_log = ROOT / "runs/first-shift-full/first_pass.jsonl"
    require(people_log.read_bytes() == full_log.read_bytes(),
            "Staff prompts or replies changed with sign-off context")
    for arm in ("off", "on", "full"):
        source = "positions" if arm == "off" else "retrieved"
        original = ROOT / "runs" / f"{source}-{arm}" / "first_pass.jsonl"
        final = ROOT / "runs" / f"first-shift-{arm}" / "first_pass.jsonl"
        controls = load_jsonl(original)
        current = load_jsonl(final)
        lookup = {t["task_id"]: view(t, arm) for t in tasks}
        for before, after in zip(controls, current, strict=True):
            require(before["task_id"] == after["task_id"], "Different request")
            q = lookup[after["task_id"]]
            _, people, _ = shortlist(q, cards[q["desk_id"]])
            if len(people) == q["request"]["headcount"]:
                require(sorted(before["reply"]) == sorted(after["reply"]), "Changed forced team")
                require(not after["fallback"], "Forced team needed fallback")
            elif arm == "off" or len(people) <= q["request"]["headcount"] + 1 or q["request"]["headcount"] >= 3:
                require(before == after, "Uncompressed input or decision changed")
            else:
                require(sorted(before["reply"]) == sorted(after["reply"]), "Changed a team with alternatives")
                require(not after["fallback"], "Compact roster needed a fallback")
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
            groups[group]["entry_first_pass"] += first["first-shift-full"][i]

    tokens = traces["full"]["tokens"]
    require(sum(headcounts.values()) == traces["full"]["calls"], "Missing full-context calls")
    require(round(tokens / groups["all"]["entry_first_pass"], 4) == compute["tokens_per_plan"],
            "Check token count per approved plan")
    require(round(tokens / traces["full"]["calls"], 4) == compute["tokens_per_model_call"],
            "Check token count per model call")
    return {"full_context": groups, "model_calls_by_vacancies": headcounts, "traces": traces,
            "context_comparison": comparison, "pilot": audit_studies(),
            "without_adapter": audit_base(tasks, cards, first)}


def audit_log(tasks, cards, history, rows, log):
    """Reconcile an existing private call log with an export. No inference or grading."""
    calls = iter(load_jsonl(log))
    result = Counter(calls=0, fallbacks=0, tokens=0)
    for task, plan in zip(tasks, rows, strict=True):
        d = task["desk_id"]
        card = cards[d]
        escalate, people, backup = shortlist(task, card)
        if escalate:
            continue
        call = next(calls, None)
        require(call is not None and call["task_id"] == task["task_id"] and not call["retry"],
                "Missing, out-of-order or repeated model call")
        forced = len(people) == task["request"]["headcount"]
        past = [] if forced else retrieved_ranks(history[d][:12], card)
        prompt, aliases = draft_prompt(task, people, past)
        require(call["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest(), "Prompt mismatch")
        reverse = {v: k for k, v in aliases.items()}
        k = task["request"]["headcount"]
        reply = call["reply"]
        valid = len(reply) == len(set(reply)) == k and set(reply) <= reverse.keys()
        require(call["fallback"] == (not valid), "Fallback mismatch")
        assigned = [reverse[x] for x in reply] if valid else [p["person_id"] for p in backup]
        require(sorted(assigned) == plan["assigned"], "Saved picks differ from the recorded model reply")
        usage = call["usage"]
        require(usage["prompt_tokens"] > 0 and 0 < usage["completion_tokens"] <= k
                and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
                "Bad recorded token count")
        result["calls"] += 1
        result["tokens"] += usage["total_tokens"]
        result["fallbacks"] += not valid
    require(next(calls, None) is None, "Extra model call after export")
    return dict(result)


def audit_export(inputs, output, usage_log=None):
    # Read an existing file only. Check its schema, coverage and gates without scoring.
    tasks, cards, history = load_split(inputs, "hidden")
    preflight(tasks, cards, history)
    rows = load_jsonl(output)
    require([r["task_id"] for r in rows] == [t["task_id"] for t in tasks],
            "Expected exactly one prediction per input, in order")
    for task, row in zip(tasks, rows, strict=True):
        validate(task, cards[task["desk_id"]], {k: v for k, v in row.items() if k != "task_id"})
    report = {"validated_plans": len(rows), "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    if usage_log is not None:
        report["trace"] = audit_log(tasks, cards, history, rows, usage_log)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, help="Check an existing export using the organiser's inputs")
    parser.add_argument("--output", type=Path, default=ROOT / "predictions_hidden.jsonl")
    parser.add_argument("--usage-log", type=Path, help="Also verify a private export trace offline")
    parser.add_argument("--tokenizer", type=Path, help="Independently count dev prompt tokens with tokenizer.json")
    args = parser.parse_args()
    tok = None
    if args.tokenizer and not args.inputs:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer))
    report = audit_export(args.inputs, args.output, args.usage_log) if args.inputs else audit_dev(tok)
    print(json.dumps(report, indent=2))
