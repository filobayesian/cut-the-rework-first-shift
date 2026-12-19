"""Replay a sensitivity test on released data only. No model or endpoint needed.

Hold today's dev roster fixed and show actual training histories. These pairings
have no desk verdict. Measure stability across representations, plus agreement
with Maya when the history always favoured Maya's first choice.
"""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from accounting import ROOT
from audit import require
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from features import draft_prompt, encode
from retrieval import retrieved_ranks


def count_fit_choices(rows, card):
    """Check past agreement with Maya, looking only at shifts that offered a choice."""
    choices = matches = 0
    for row in rows:
        q = view(row)
        _, eligible, pick = shortlist(q, card)
        if len(eligible) > q["request"]["headcount"]:
            choices += 1
            matches += {p["person_id"] for p in pick} == set(row["answer"]["assigned"])
    return choices, matches


def histories():
    tasks, cards, history = load_split(ROOT / "kit/data", "train")
    for desk, past in history.items():
        card = cards[desk]
        n, agreed = count_fit_choices(past, card)
        if n == 0:
            continue
        if n == agreed:
            later = [t for t in tasks if t["desk_id"] == desk]
            count, matches = count_fit_choices(later, card)
            require(count == matches > 0, "Check the past history's agreement with Maya")
        yield desk, retrieved_ranks(past, card), n == agreed


def archive():
    path = Path(__file__).resolve().with_name("calls.jsonl.gz")
    data = gzip.decompress(path.read_bytes())
    runs = json.loads((ROOT / "compute.json").read_text())["runs"]
    timing, = [row for row in runs if row["run"] == "compact-transfer"]
    require(timing["completed"] and sha256(data).hexdigest() == timing["trace_sha256"],
            "Unexpected transfer records")
    replies = {}
    for h, k, n, m, words in map(json.loads, data.splitlines()):
        require((h, k) not in replies and 0 < m <= k, "Unexpected saved call")
        replies[h, k] = n, m, words
    require(len(replies) == timing["calls"], "Missing calls")
    require(sum(n + m for n, m, _ in replies.values()) == timing["tokens"], "Cost differs")
    return replies


def replay(tokenizer=None):
    tasks, cards, past = load_split(ROOT / "kit/data", "dev")
    for desk, rows in past.items():
        choices, matches = count_fit_choices(rows, cards[desk])
        require(choices > matches, "Check whether a dev history always agrees with Maya")
    donors = list(histories())
    replies, used = archive(), set()
    counts = Counter()
    differences = []
    tokens, invalid = Counter(), Counter()
    for t in tasks:
        q = view(t)
        k = q["request"]["headcount"]
        _, eligible, maya_pick = shortlist(q, cards[q["desk_id"]])
        if len(eligible) <= k:
            continue
        counts["choices"] += 1
        for desk, ranks, follows_fit in donors:
            current, alias = draft_prompt(q, eligible, ranks)
            compact, earlier = encode(q, eligible, ranks, keep_first=k)
            spaced, a = encode(q, eligible, ranks)
            three, b = encode(q, eligible, ranks, keep_first=3)
            require(a == b == alias == earlier, "Staff IDs changed")
            displays = dict(spaced=spaced, three=three, headcount=compact, released=current)
            require(current == (spaced if k >= 3 else compact), "Unexpected display")
            require(len({x.replace(" ", "") for x in displays.values()}) == 1, "Roster changed")
            answers = {}
            for key, text in displays.items():
                lookup = sha256(text.encode()).hexdigest(), k
                n, m, words = replies[lookup]
                if tokenizer and lookup not in used:
                    require(n == len(tokenizer.encode(text, add_special_tokens=False).ids),
                            "Length differs")
                used.add(lookup)
                tokens[key] += n + m
                valid = len(words) == len(set(words)) == k and set(words) <= set(alias.values())
                invalid[key] += int(not valid)
                answers[key] = sorted(words) if valid else None
            counts["pairs"] += 1
            counts["changed_vs_spaced"] += answers["headcount"] != answers["spaced"]
            counts["changed_vs_three"] += answers["headcount"] != answers["three"]
            counts["released_vs_spaced"] += answers["released"] != answers["spaced"]
            if answers["headcount"] != answers["spaced"]:
                counts["changed_with_" + str(k) + "_vacancies"] += 1
                differences.append(dict(task=t["task_id"], history=desk, headcount=k,
                                        eligible=len(eligible), staff=answers))
            if follows_fit:
                expected = sorted(alias[p["person_id"]] for p in maya_pick)
                counts["fit_pairs"] += 1
                counts["matches_maya"] += answers["released"] == expected
    require(used == replies.keys(), "Unused records")
    return dict(donors=len(donors), fit_histories=[d for d, _, f in donors if f],
                distinct_calls=len(used), counts=counts, tokens=tokens, invalid=invalid,
                differences=differences)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--tokenizer", type=Path)
    options = parser.parse_args()
    tok = None
    if options.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(options.tokenizer))
    print(json.dumps(replay(tok), indent=2))
