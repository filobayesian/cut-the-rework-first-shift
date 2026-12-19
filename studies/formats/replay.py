"""Recreate the paired formatting trials from saved pilot replies. No model required."""

from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
from random import Random

from accounting import ROOT
from audit import require
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from features import encode
from retrieval import retrieved_ranks

HERE = Path(__file__).resolve().parent
FORCED = {"first", "first2", "first3", "first4", "list", "two lists", "unique"}
CHOICE = {"flat", "nodiv", "flatnodiv", "dense", "tail1", "tail2", "tail3", "flat3", "end"}


def render(source, method):
    """All variations keep the same alias for every person. Only presentation changes."""
    if method == "original":
        return source
    lines = source.splitlines()
    require(lines.pop() == ">" and len(lines) == 5, "Bad format")
    rows = [line.split(" : ") for line in lines]
    if method in FORCED:
        require(all(not h for h, _ in rows), "Forced shift received history")
        if method in {"list", "two lists"}:
            line = " : " + " ".join(sorted(rows[0][1].split()))
            lines = [line] * (1 if method == "list" else 2)
        elif method == "unique":
            lines = list(dict.fromkeys(lines))
        else:
            lines = lines[:int(method.removeprefix("first") or "1")]
    elif method in {"flatnodiv", "nodiv"}:
        lines = [h + " " + s for h, s in rows]
    elif method in {"dense", "tail1", "tail2", "tail3", "flat3"}:
        keep = 0 if method == "dense" else int(method[-1])
        lines = []
        for hist, roster in rows:
            names = roster.split()
            compact = " ".join(names[:keep] + ["".join(names[keep:])]).rstrip()
            require(compact.replace(" ", "") == roster.replace(" ", ""), "Lost a person")
            lines.append(hist + " : " + compact)
    else:
        require(method in {"flat", "end"}, "Unknown probe")
    sep = " " if method.startswith("flat") else "\n"
    return sep.join(lines) + (">" if method == "end" else "\n>")


def trials(run, held):
    tasks, cards, history = load_split(ROOT / "kit/data", "train")
    rotate, shuffle = Random(run["seed"]), Random(run["seed"] + 1)
    for d in sorted(held):
        card = cards[d]
        queries = [t for t in tasks if t["desk_id"] == d]
        pool = history[d] + queries
        for t in queries:
            q = view(t)
            k = q["request"]["headcount"]
            esc, people, _ = shortlist(q, card)
            forced = len(people) == k
            if esc or (forced and run["rotations"]):
                continue
            others = [x for x in pool if x["task_id"] != q["task_id"]]
            for _ in range(run["rotations"] or run["shuffles"] or 1):
                past = rotate.sample(others, 12) if run["rotations"] else history[d]
                require(all(x["task_id"] != q["task_id"] for x in past), "Question in history")
                ranks = [] if forced else retrieved_ranks(past, card)
                prompt, alias = encode(q, people, ranks, rng=shuffle if run["shuffles"] else None)
                expected = sorted(alias[p] for p in t["answer"]["assigned"])
                yield prompt, k, forced, set(alias.values()), expected


def archive(run):
    file = HERE / (run["run"] + ".jsonl.gz")
    require(sha256(file.read_bytes()).hexdigest() == run["archive_sha256"], "Replies changed")
    with gzip.open(file, "rt") as f:
        rows = list(map(json.loads, f))
    replies = {(h, k): (n, words) for h, k, n, words in rows}
    require(len(rows) == len(replies) == run["calls"], "Count mismatch")
    require(sum(n + k for (_, k), (n, _) in replies.items()) == run["tokens"], "Usage mismatch")
    return replies


def replay(run, held, extra, tokenizer=None):
    replies = archive(run)
    used = set()
    stats = defaultdict(Counter)
    for prompt, k, forced, aliases, expected in trials(run, held):
        formats = FORCED if forced else CHOICE
        prefix = "forced" if forced else "choice"
        methods = ["original", *sorted(formats.intersection(run["formats"]))]
        if not forced:
            methods.append("headcount")
        for name in methods:
            text = render(prompt, "tail" + str(k) if name == "headcount" else name)
            key = sha256(text.encode()).hexdigest(), k
            if key in replies:
                size, reply = replies[key]
            else:
                require(name == "headcount" and k < 3, "Unexpected new prompt")
                size, reply = extra[key]
            if tokenizer is not None and key not in used:
                require(len(tokenizer.encode(text, add_special_tokens=False).ids) == size, "Length")
            used.add(key)
            valid = len(reply) == len(set(reply)) == k and set(reply) <= aliases
            right = sorted(reply) == expected
            if name == "original":
                before = right
            if name == "tail3":
                three = right
            if name == "headcount":
                # The second experiment compares against three separated IDs.
                before = three
            stats[prefix + " " + name].update(
                cases=1, miss=int(not right), invalid=int(not valid), tokens=size + k,
                fixed=int(right and not before), lost=int(before and not right)
            )
    require(replies.keys() <= used, "Unexpected archived replies")
    return dict(stats), used - replies.keys()


def main():
    from argparse import ArgumentParser
    ap = ArgumentParser()
    ap.add_argument("--tokenizer", type=Path)
    args = ap.parse_args()
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer))
    report = json.loads((HERE / "summary.json").read_text())
    timings = json.loads((ROOT / "compute.json").read_text())["runs"]
    pilot = json.loads((ROOT / "runs/pilot.json").read_text())
    digest = sha256((ROOT / "studies/pilot/adapter_model.safetensors").read_bytes()).hexdigest()
    require(digest == pilot["adapter_sha256"], "Pilot adapter changed")

    def timing(name):
        run, = [r for r in timings if r["run"] == name]
        require(run["completed"] and run["adapter_sha256"] == digest, "Unexpected model")
        return run

    extra, paired = {}, {}
    for name in ("by-count-screen", "by-count-confirm"):
        run = timing(name)
        extra[name] = archive(run)
        for group in run["paired_with"]:
            require(group in report and group not in paired, "Check paired study names")
            paired[group] = name
    used = defaultdict(set)
    for name, expected in report.items():
        follow_up = paired.get(name)
        result, new = replay(timing(name), pilot["held_desks"], extra.get(follow_up, {}), tok)
        used[follow_up].update(new)
        require(result == expected, "Study differs")
        print(name, {key: r["miss"] for key, r in result.items()})
    for name, records in extra.items():
        require(used[name] == records.keys(), "Unused headcount trials")


if __name__ == "__main__":
    main()
