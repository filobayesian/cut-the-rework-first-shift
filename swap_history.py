"""Causal check on dev. Keep the live roster fixed and exchange *only* past observations.

The labels for a swapped combination are unknown. We measure sensitivity, not
approval. Neither this script nor its outputs are imported by the drafter.
"""
from argparse import ArgumentParser
from collections import Counter
import json
import os

from accounting import ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from drafter import complete
from features import draft_prompt
from retrieval import retrieved_ranks
from local_server import serve


def compare(extra):
    tasks, cards, history = load_split(ROOT / "kit/data", "dev")
    subjects = [view(t) for t in tasks]
    past = {d: retrieved_ranks(h, cards[d]) for d, h in history.items()}
    if extra:
        train, train_cards, _ = load_split(ROOT / "kit/data", "train")
        subjects.append(view(train[0]))
        cards.update(train_cards)
    cases = []
    with serve(ROOT / "adapter") as url:
        os.environ["CTR_BASE_URL"] = url
        with record("eval", "retrieved-swap-history", "Apple M4 Pro", precision="bfloat16",
                    split="dev plus one train example" if extra else "dev", history=12,
                    calls=0, all_tokens=0, malformed=0) as rec:
            for task in subjects:
                d = task["desk_id"]
                _, people, _ = shortlist(task, cards[d])
                k = task["request"]["headcount"]
                if len(people) <= k:
                    continue
                replies = {}
                for donor, observations in past.items():
                    prompt, alias = draft_prompt(task, people, observations)
                    decoded, usage = complete(prompt, k)
                    valid = len(decoded) == len(set(decoded)) == k and set(decoded) <= set(alias.values())
                    rec["calls"] += 1
                    rec["all_tokens"] += usage["total_tokens"]
                    rec["malformed"] += int(not valid)
                    replies[donor] = sorted(decoded) if valid else None
                cases.append(dict(task_id=task["task_id"], desk=d, choices=replies))
    if extra:
        example = cases.pop()
        (ROOT / ".local/demo").mkdir(exist_ok=True, parents=True)
        (ROOT / ".local/demo/swaps.json").write_text(json.dumps(example, indent=2) + "\n")
    saved = {row["task_id"]: sorted(row["reply"]) for row in map(json.loads,
             (ROOT / "runs/first-shift-full/first_pass.jsonl").read_text().splitlines())}
    counts = Counter()
    by_source = {d: Counter() for d in past}
    for case in cases:
        original = saved[case["task_id"]]
        d = case["desk"]
        if case["choices"][d] != original:
            raise ValueError("Original history does not reproduce the submitted dev reply")
        changed = 0
        for donor, reply in case["choices"].items():
            if donor == d:
                continue
            counts["swaps"] += 1
            if reply is None:
                counts["invalid_swaps"] += 1
            elif reply != original:
                changed += 1
                counts["changed_swaps"] += 1
                by_source[d][donor] += 1
        counts["requests"] += 1
        counts["changed_at_least_once"] += int(changed > 0)
    counts.setdefault("invalid_swaps", 0)
    result = {"metric": "Valid reply differs from the original staff set when only history changes",
              "summary": counts, "changed_by_original_and_donor": by_source, "cases": cases}
    print(json.dumps(counts, indent=2))
    (ROOT / "runs/retrieved-swap.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Record one additional train example locally")
    compare(ap.parse_args().demo)
