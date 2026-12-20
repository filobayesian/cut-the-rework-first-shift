"""Dev-only comparison with a discarded tool. No model, input options or export.

The prototype counted mismatches for five ways to rank staff. To measure that
helper on its own, take the ordering with the fewest mismatches. When several
tie we use the first in the published feature order. Also report the range for
all 120 possible fixed priorities. The submitted drafter never calls this code.
"""

from hashlib import sha256
from itertools import permutations
import json
import os
from unittest.mock import patch

from accounting import ROOT
from baselines.maya_llm import shortlist
from ctr.score import load_jsonl, load_split, required_approver, review, view
import drafter
from features import columns
from retrieval import select


def best(history, card):
    """Recreate the old five counts, including its cap of nine per feature."""
    mistakes = [0] * 5
    for item in history:
        answer = item["answer"]
        ids = set(answer["assigned"])
        if answer["escalate"] or not ids:
            continue
        escalation, roster, _ = shortlist(item, card)
        if escalation or len(roster) <= len(ids):
            continue
        for i, ranking in enumerate(columns(item, roster)):
            mistakes[i] += set(ranking[:len(ids)]) != ids
    displayed = [min(x, 9) for x in mistakes]
    return tuple(i for i, x in enumerate(displayed) if x == min(displayed))


def alternatives(q, card):
    """Make one plan per ordering before consulting the current verdict."""
    if "answer" in q:
        raise ValueError("Expected an unlabelled task")
    escalation, roster, _ = shortlist(q, card)
    if escalation:
        return [escalation] * 5, False
    k = q["request"]["headcount"]
    by_id = {p["person_id"]: p for p in roster}
    plans = []
    for ranking in columns(q, roster):
        ids = sorted(ranking[:k])
        owner, _ = required_approver(card, q["request"], [by_id[x] for x in ids], q)
        plans.append({"assigned": ids, "approver": owner, "escalate": False})
    return plans, len(roster) > k


def recorded_plans(tasks, cards, histories, arm):
    """Replay saved replies for comparison. No call leaves this process."""
    calls = iter(load_jsonl(ROOT / f"runs/first-shift-{arm}/first_pass.jsonl"))
    plans = {}
    past = {d: [view(h, arm, keep_answer=True) for h in hs] for d, hs in histories.items()}
    for task in tasks:
        q = view(task, arm)
        d = q["desk_id"]

        def reply(prompt, limit):
            row = next(calls)
            if (row["task_id"] != q["task_id"] or row["retry"]
                    or row["prompt_sha256"] != sha256(prompt.encode()).hexdigest()
                    or not 0 < row["usage"]["completion_tokens"] <= limit):
                raise ValueError("Submitted prompt or recorded first pass changed")
            return row["reply"], row["usage"]

        with patch.object(drafter, "complete", reply):
            plans[q["task_id"]] = drafter.draft(q, cards[d], past[d], [])
    if next(calls, None) is not None:
        raise ValueError("Unused recorded reply")
    return plans


def evaluate(tasks, cards, histories, arm, depth):
    winners = {}
    for d, history in histories.items():
        past = [view(h, arm, keep_answer=True) for h in history]
        rows = select(past, cards[d]) if depth == "selected" else past[:depth]
        winners[d] = best(rows, cards[d])
    correct = {d: [0] * 5 for d in cards}
    approved = defence = choices = choice_approvals = 0
    reference = {}
    if depth in (12, "selected"):
        with patch.dict(os.environ, CTR_USAGE_LOG="", CTR_HISTORY="12"):
            reference = recorded_plans(tasks, cards, histories, arm)
    identical = entry_approvals = 0
    for t in tasks:
        d = t["desk_id"]
        plans, choice = alternatives(view(t, arm), cards[d])
        pick = winners[d][0]
        if reference:
            submitted = reference[t["task_id"]]
            identical += plans[pick] == submitted
            entry_approvals += review(t, cards[d], submitted)[0]
        outcomes = [review(t, cards[d], plan)[0] for plan in plans]
        for i, passed in enumerate(outcomes):
            correct[d][i] += passed
        approved += outcomes[pick]
        defence += outcomes[pick] and cards[d]["family"] == "defence"
        choices += choice
        choice_approvals += choice and outcomes[pick]

    # The same priority list applies to every desk. The range is descriptive.
    totals = [
        sum(correct[d][next(i for i in order if i in group)] for d, group in winners.items())
        for order in permutations(range(5))
    ]
    if totals[0] != approved:
        raise ValueError("Different totals by task and by desk")
    summary = {
        "approvals": approved,
        "defence_approvals": defence,
        "choices": choices,
        "choice_approvals": choice_approvals,
        "desks_with_one_best_order": sum(len(group) == 1 for group in winners.values()),
        "range_over_fixed_tie_priorities": [min(totals), max(totals)],
    }
    if reference:
        summary.update(entry_approvals=entry_approvals, identical_plans=identical)
    return summary


def compare():
    data = load_split(ROOT / "kit/data", "dev")
    return {
        "tasks": len(data[0]),
        "desks": len(data[1]),
        "all_twelve": {arm: evaluate(*data, arm, 12) for arm in ("off", "on", "full")},
        "selected_full": evaluate(*data, "full", "selected"),
        "shorter_full": {str(n): evaluate(*data, "full", n) for n in (0, 1, 2, 3, 6)},
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
