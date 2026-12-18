"""Offline test of the staff gates and approval routing. Never calls a model.

Enumerate each valid unordered staff set on released tasks, then inject invalid
replies. The simulated replies here are test doubles. Nothing here is used
during inference or to report a model approval score.
"""
from collections import Counter
from itertools import combinations
import json
import os
from string import ascii_uppercase
from unittest.mock import patch

from accounting import ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import load_split, review, view
import drafter
from predict import validate


def check(split):
    tasks, cards, history = load_split(ROOT / "kit/data", split)
    stats = Counter()
    for item in tasks:
        visible = view(item)
        desk = item["desk_id"]
        card, past = cards[desk], history[desk]
        escalation, people, backup = shortlist(visible, card)
        stats["tasks"] += 1
        if escalation:
            with patch.object(drafter, "complete", side_effect=AssertionError("Unnecessary model call")):
                plan = drafter.draft(visible, card, past, [])
            if not review(item, card, plan)[0]:
                raise AssertionError(f"Escalation mismatch for {item['task_id']}")
            stats["escalations"] += 1
            continue
        people_ids = sorted(p["person_id"] for p in people)
        k = item["request"]["headcount"]
        mapping = dict(zip(people_ids, ascii_uppercase))

        def inject(reply, expected):
            with patch.object(drafter, "complete", lambda *args: (reply, {})):
                output = drafter.draft(visible, card, past, [])
            validate(visible, card, output)
            if output["assigned"] != expected:
                raise AssertionError(f"Unexpected staff for {item['task_id']}")
            ok, notes = review(item, card, output)
            # The official reviewer can still reject a legal team for the desk's unwritten preference.
            if not ok and not (len(notes) == 1 and notes[0].startswith("Valid under the written rules")):
                raise AssertionError((item["task_id"], notes))

        for team in combinations(people_ids, k):
            inject([mapping[p] for p in reversed(team)], list(team))
            stats["eligible_sets"] += 1

        fallback = sorted(p["person_id"] for p in backup)
        invalid = [[], ["?"] * k, list(ascii_uppercase[:k+1])]
        if k > 1:
            invalid.append(["A"] * k)
        for reply in invalid:
            inject(reply, fallback)
            stats["invalid_replies"] += 1
    return dict(stats)


if __name__ == "__main__":
    with patch.dict(os.environ, CTR_HISTORY="12", CTR_USAGE_LOG=""):
        with record("eval", "balanced-policy-check", "none", calls=0, method="Offline mock replies"):
            result = {split: check(split) for split in ("train", "dev")}
    print(json.dumps(result, indent=2))
    (ROOT / "runs/policy.json").write_text(json.dumps(result, indent=2) + "\n")
