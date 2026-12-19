"""Show Qwen observed positions and the complete current shortlist on each attribute."""
from datetime import datetime
from string import ascii_lowercase, ascii_uppercase

from baselines.maya_llm import shortlist
from ctr.score import context_for


def columns(task, eligible):
    """Transpose the columns in Maya's table. Retain its fit and ID order on ties."""
    def values(person):
        ctx = context_for(task, person)
        # A common shift starts for the entire roster. Earlier finish means more rest.
        return (ctx["confirmed_hours"], -person["grade"], person["hourly_rate"],
                datetime.fromisoformat(person["last_shift_end"]), -ctx["task_fit"])

    values_by_id = {p["person_id"]: values(p) for p in eligible}
    if len(values_by_id) > len(ascii_uppercase):
        raise ValueError("More than 26 eligible people")
    return [sorted(values_by_id, key=lambda pid: values_by_id[pid][i]) for i in range(5)]


def observed_ranks(history, card):
    """One lowercase letter per person who was approved. a = first, b = second, etc.

    An escalated or forced decision cannot distinguish staff. In the HR-only arm
    some approved people can also be absent from the visible shortlist.
    """
    past = []
    for item in sorted(history, key=lambda h: h["task_id"]):
        if item["answer"]["escalate"]:
            continue
        _, people, _ = shortlist(item, card)
        approved = set(item["answer"]["assigned"])
        if len(people) <= len(approved) or not approved <= {p["person_id"] for p in people}:
            continue
        past.append(tuple("".join(ascii_lowercase[i] for i, pid in enumerate(order)
                                  if pid in approved) for order in columns(item, people)))
    return past


def has_ranking_data(history):
    """Missing people context makes Maya use HR hours and constant fit."""
    for item in history:
        people = (item.get("maya") or {}).get("people") or {}
        for person in item["roster"]:
            fields = people.get(person["person_id"]) or {}
            if fields.get("confirmed_hours") is None or fields.get("task_fit") is None:
                return False
    return True


def draft_prompt(task, people, past):
    """Construct the actual completion prompt, preserving every eligible ID."""
    k = task["request"]["headcount"]
    if len(people) == k and k <= 3:
        # All orderings contain the same compulsory set. One call supplies every ID.
        ids = sorted(p["person_id"] for p in people)
        alias = dict(zip(ids, ascii_uppercase))
        return " : " + " ".join(alias.values()) + "\n>", alias
    # Keep training-time spacing on longer choices and incomplete ranking data.
    # Joining the suffix sometimes changed the third ID in the transfer study.
    pack = k <= 2 and len(people) > k + 1 and has_ranking_data([task])
    return encode(task, people, past, keep_first=k if pack else None)


def encode(task, people, past, *, rng=None, keep_first=None):
    """Show every eligible person. Spacing can mark the requested headcount."""
    ids = sorted(p["person_id"] for p in people)
    past = list(past)
    if rng is not None:
        rng.shuffle(ids)
        rng.shuffle(past)
    alias = dict(zip(ids, ascii_uppercase))
    rows = []
    for i, order in enumerate(columns(task, people)):
        observed = " ".join(item[i] for item in past)
        names = [alias[pid] for pid in order]
        if keep_first is not None and len(names) > keep_first + 1:
            # Each ID is one uppercase letter. Joining the suffix is reversible.
            names[keep_first:] = ["".join(names[keep_first:])]
        rows.append(observed + " : " + " ".join(names))
    if rng is not None:
        rng.shuffle(rows)
    return "\n".join(rows) + "\n>", alias
