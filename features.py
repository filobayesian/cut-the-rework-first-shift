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


def encode(task, people, past, *, rng=None):
    """No headcount is needed to build the prompt. All staff appear on every row."""
    ids = sorted(p["person_id"] for p in people)
    past = list(past)
    if rng is not None:
        rng.shuffle(ids)
        rng.shuffle(past)
    alias = dict(zip(ids, ascii_uppercase))
    rows = []
    for i, order in enumerate(columns(task, people)):
        observed = " ".join(item[i] for item in past)
        rows.append(observed + " : " + " ".join(alias[pid] for pid in order))
    if rng is not None:
        rng.shuffle(rows)
    return "\n".join(rows) + "\n>", alias
