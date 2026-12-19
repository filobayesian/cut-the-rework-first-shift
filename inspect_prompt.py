"""Inspect one anonymised model input or measure prompt sizes. No model calls."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from accounting import ROOT
from baselines import llm_drafter, maya_llm
from ctr.score import load_jsonl, load_split, view
from features import draft_prompt, encode, observed_ranks
from retrieval import retrieved_ranks, select


RANK_FORMATS = (
    "positions_12", "selected_12", "before_format", "forced_once",
    "three_apart", "by_headcount", "retrieved",
)


def prompts(task, card, history):
    """The kit's supervised formats (system plus user) versus our raw completion."""
    choices = [("bare_3", llm_drafter, 3), ("maya_6", maya_llm, 6), ("maya_12", maya_llm, 12)]
    for label, module, count in choices:
        old = module.N_HIST
        try:
            module.N_HIST = count
            text = module.SYSTEM + "\n\n" + module.build_prompt(task, card, history, [])
        finally:
            module.N_HIST = old
        yield label, text
    _, people, _ = maya_llm.shortlist(task, card)
    k = task["request"]["headcount"]
    forced = len(people) == k
    past = [] if forced else retrieved_ranks(history, card)
    current = draft_prompt(task, people, past)[0]
    spaced = encode(task, people, past)[0]
    yield "positions_12", encode(task, people, observed_ranks(history, card))[0]
    yield "selected_12", encode(task, people, observed_ranks(select(history, card), card))[0]
    yield "before_format", spaced
    yield "forced_once", current if forced else spaced
    for name, keep in (("three_apart", 3), ("by_headcount", k)):
        yield name, current if forced else encode(task, people, past, keep_first=keep)[0]
    yield "retrieved", current


def measure(tokenizer_path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    tasks, cards, history = load_split(ROOT / "kit/data", "dev")
    calls = iter(load_jsonl(ROOT / "runs/first-shift-full/first_pass.jsonl"))
    generated = 0
    lengths = {}
    for t in tasks:
        d = t["desk_id"]
        visible = view(t)
        if maya_llm.shortlist(visible, cards[d])[0]:
            continue
        call = next(calls)
        k = visible["request"]["headcount"]
        if call["task_id"] != t["task_id"] or call["usage"]["completion_tokens"] != k:
            raise ValueError("Check recorded output length and task order")
        generated += k
        for name, text in prompts(visible, cards[d], history[d]):
            lengths.setdefault(name, []).append(len(tok.encode(text, add_special_tokens=False).ids))
    if next(calls, None) is not None:
        raise ValueError("Unused replies")
    results = {name: dict(calls=len(ns), total=sum(ns), mean=round(mean(ns), 2),
                          median=median(ns), minimum=min(ns), maximum=max(ns))
               for name, ns in lengths.items()}
    # Hold response length fixed for a format-only comparison. The starter prompts
    # have a different response format, so only their input lengths are reported.
    for name in RANK_FORMATS:
        results[name].update(reply_tokens=generated,
                             total_with_replies=results[name]["total"] + generated)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="D001-T013", help="A released train or dev task ID")
    ap.add_argument("--format", choices=["bare_3", "maya_6", "maya_12", *RANK_FORMATS],
                    default="retrieved")
    ap.add_argument("--measure", type=Path, metavar="TOKENIZER_JSON", help="Count input tokens on the same dev tasks")
    args = ap.parse_args()
    if args.measure:
        print(json.dumps(measure(args.measure), indent=2))
        return
    for split in ("train", "dev"):
        tasks, cards, history = load_split(ROOT / "kit/data", split)
        for t in tasks:
            if t["task_id"] != args.task:
                continue
            visible = view(t)
            d = visible["desk_id"]
            if maya_llm.shortlist(visible, cards[d])[0]:
                print("Maya escalates this request. No model prompt.")
                return
            print(dict(prompts(visible, cards[d], history[d]))[args.format])
            return
    ap.error("Unknown released task ID")


if __name__ == "__main__":
    main()
