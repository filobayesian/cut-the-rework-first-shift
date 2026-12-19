"""Compare two displays of the same one to three distinct past approvals.

Offline by default. Rebuild every prompt and check the recorded greedy replies.
Only this evaluation knows today's approved staff. Never changes model weights.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from string import ascii_lowercase

from accounting import ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from drafter import complete
from features import columns, encode, observed_ranks
from retrieval import contrast, prompt_history, retrieved_ranks

ARCHIVE = ROOT / "studies" / "short"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def trial_data(split):
    require(split in ("pilot", "dev"), "Expected pilot or dev")
    pilot = split == "pilot"
    path = ROOT / ("studies/pilot" if pilot else "adapter")
    metadata = json.loads((ROOT / ("runs/pilot.json" if pilot else "compute.json")).read_text())
    require(
        sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()
        == metadata["adapter_sha256"],
        "Adapter changed",
    )
    tasks, cards, past = load_split(ROOT / "kit/data", "train" if pilot else "dev")
    desks = sorted(metadata["held_desks"] if pilot else cards)
    require(len(desks) == 8, "Study needs eight desks per cohort")
    return path, tasks, cards, past, desks


def examples(data):
    _, tasks, cards, past, desks = data
    for d in desks:
        card = cards[d]
        rows = [h for h in past[d] if contrast(view(h), card)]
        requests = []
        for t in tasks:
            if t["desk_id"] != d:
                continue
            q = view(t)
            _, people, backup = shortlist(q, card)
            if len(people) > q["request"]["headcount"]:
                require(
                    "answer" not in q and all(h["task_id"] != q["task_id"] for h in past[d]),
                    "Current answer in the history",
                )
                requests.append((q, people, backup, t))
        for size in (1, 2, 3):
            for subset in combinations(rows, size):
                short = observed_ranks(prompt_history(subset, card), card)
                repeated = retrieved_ranks(subset, card)
                require(
                    len(short) == size and repeated == short * (4 if size == 1 else 2),
                    "Display mismatch",
                )
                for q, staff, backup, truth in requests:
                    yield q, staff, backup, short, repeated, truth


class Responses:
    def __init__(self, archive, capture=False, tokenizer=None):
        self.path = archive
        self.capture = capture
        self.tokenizer = tokenizer
        self.cache, self.used, self.tokens = {}, set(), 0
        if not self.capture:
            with gzip.open(archive, "rt") as source:
                for line in source:
                    digest, k, n, m, reply = json.loads(line)
                    require((digest, k) not in self.cache, "Repeated key")
                    self.cache[digest, k] = (n, m, reply)

    def query(self, prompt, k):
        key = sha256(prompt.encode()).hexdigest(), k
        if key not in self.cache:
            require(self.capture, "No matching recorded response")
            words, usage = complete(prompt, k)
            self.cache[key] = usage["prompt_tokens"], usage["completion_tokens"], words
        n, m, words = self.cache[key]
        require(0 < m <= k and n > 0, "Invalid usage")
        if key not in self.used:
            if self.tokenizer is not None:
                require(
                    len(self.tokenizer.encode(prompt, add_special_tokens=False).ids) == n,
                    "Prompt token count changed",
                )
            self.used.add(key)
            self.tokens += n + m
        return words, n + m

    def finish(self):
        require(self.used == self.cache.keys(), "Unmatched response in archive")
        if self.capture:
            with self.path.open("xb") as out, gzip.GzipFile(
                filename="", fileobj=out, mode="wb", mtime=0
            ) as gz:
                for key, data in sorted(self.cache.items()):
                    gz.write((json.dumps([*key, *data], separators=(",", ":")) + "\n").encode())


def choose(q, people, backup, ranks, calls):
    prompt, alias = encode(q, people, ranks)
    k = q["request"]["headcount"]
    words, tokens = calls.query(prompt, k)
    mapping = {value: pid for pid, value in alias.items()}
    valid = len(words) == len(set(words)) == k and set(words) <= mapping.keys()
    staff = {mapping[x] for x in words} if valid else {p["person_id"] for p in backup}
    return staff, valid, tokens


def settled(q, people, past, team):
    """Post hoc check only. Do all rankings fitting the past agree on today's team?"""
    compatible = [
        i for i in range(5) if all(row[i] == ascii_lowercase[: len(row[i])] for row in past)
    ]
    orders = columns(q, people)
    require(
        compatible and any(set(orders[i][: len(team)]) == team for i in compatible),
        "Reference not explained by the study assumptions",
    )
    return all(set(orders[i][: len(team)]) == team for i in compatible)


def compare(cohort, folder, capture=False, tokenizer=None):
    data = trial_data(cohort)
    results = defaultdict(Counter)
    path = folder / (cohort + ".jsonl.gz")
    with ExitStack() as stack:
        if capture:
            from local_server import serve

            pilot = cohort == "pilot"
            dtype = "float16" if pilot else "bfloat16"
            info = stack.enter_context(
                record(
                    "eval",
                    "repeat-" + cohort,
                    "Apple M4 Pro",
                    precision=dtype,
                    model_loads_included=True,
                )
            )
            os.environ["CTR_BASE_URL"] = stack.enter_context(
                serve(data[0], precision=dtype, merge=not pilot)
            )
        calls = Responses(path, capture, tokenizer)
        for q, staff, backup, original, shown, item in examples(data):
            old, valid0, cost0 = choose(q, staff, backup, original, calls)
            new, valid1, cost1 = choose(q, staff, backup, shown, calls)
            team = set(item["answer"]["assigned"])
            was, now = old == team, new == team
            reason = "settled" if settled(q, staff, original, team) else "ambiguous"
            size = str(len(original))
            for key in (
                "all",
                size,
                reason,
                reason + "-" + size,
                q["desk_id"],
                q["desk_id"] + "-" + size,
            ):
                results[key].update(
                    trials=1,
                    once_errors=int(not was),
                    repeat_errors=int(not now),
                    fixed=int(now and not was),
                    spoiled=int(was and not now),
                    once_invalid=int(not valid0),
                    repeat_invalid=int(not valid1),
                    once_tokens=cost0,
                    repeat_tokens=cost1,
                )
        calls.finish()
        if capture:
            info.update(calls=len(calls.used), tokens=calls.tokens)
    require(results["all"]["trials"] == (28100 if cohort == "pilot" else 29416), "Changed cases")
    return dict(
        sha256=sha256(path.read_bytes()).hexdigest(),
        distinct_calls=len(calls.used),
        distinct_tokens=calls.tokens,
        summary=dict(results),
    )


def show(task_id, indices, tokenizer=None):
    """Inspect one pair of saved development prompts. Historical indices start at 1."""
    _, tasks, cards, past, _ = trial_data("dev")
    matching = [t for t in tasks if t["task_id"] == task_id]
    require(len(matching) == 1, "Choose one released development request")
    item = matching[0]
    q = view(item)
    d = q["desk_id"]
    card = cards[d]
    require(
        len(indices) in (1, 2, 3)
        and len(set(indices)) == len(indices)
        and all(1 <= i <= len(past[d]) for i in indices),
        "Expected one to three record numbers",
    )
    rows = [past[d][i - 1] for i in sorted(indices)]
    require(
        all(contrast(view(h), card) for h in rows), "Pick past shifts that distinguish rankings"
    )
    _, people, backup = shortlist(q, card)
    k = q["request"]["headcount"]
    require(len(people) > k, "Choose a request with several possible teams")
    path = ARCHIVE / "dev.jsonl.gz"
    stats = json.loads((ARCHIVE / "summary.json").read_text())["dev"]
    require(sha256(path.read_bytes()).hexdigest() == stats["sha256"], "Archive changed")
    calls = Responses(path, tokenizer=tokenizer)
    original = observed_ranks(rows, card)
    revised = retrieved_ranks(rows, card)
    result = {}
    for key, ranks in (("once", original), ("repeat", revised)):
        prompt, alias = encode(q, people, ranks)
        words, tokens = calls.query(prompt, k)
        staff, valid, _ = choose(q, people, backup, ranks, calls)
        result[key] = dict(
            prompt=prompt,
            reply=words,
            tokens=tokens,
            fallback=not valid,
            assigned=sorted(alias[p] for p in staff),
        )
    team = set(item["answer"]["assigned"])
    return dict(
        request=task_id,
        history=[h["task_id"] for h in rows],
        names={alias[p["person_id"]]: p["name"] for p in people},
        approved=sorted(alias[p] for p in team),
        settled=settled(q, people, original, team),
        **result
    )


def main():
    parser = ArgumentParser()
    parser.add_argument("--tokenizer", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture", type=Path, help="Repeat inference in a fresh directory")
    mode.add_argument(
        "--show", nargs="+", help="Dev task ID and one to three historical record numbers"
    )
    args = parser.parse_args()
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(args.tokenizer))
    if args.show:
        print(json.dumps(show(args.show[0], list(map(int, args.show[1:])), tok), indent=2))
        return
    folder = args.capture or ARCHIVE
    if args.capture:
        folder.mkdir(parents=True, exist_ok=False)
    results = {
        cohort: compare(cohort, folder, bool(args.capture), tok) for cohort in ("pilot", "dev")
    }
    report = folder / "summary.json"
    if args.capture:
        report.write_text(json.dumps(results, indent=2) + "\n")
    else:
        require(results == json.loads(report.read_text()), "Short history report changed")
    for cohort, rows in results.items():
        print(cohort, rows["summary"]["all"])


if __name__ == "__main__":
    main()
