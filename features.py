"""Convert the permitted Maya view into anonymous column summaries."""
from string import ascii_uppercase

from baselines.maya_llm import shortlist
from ctr.score import context_for


def columns(task, eligible):
    # Each column orders *everyone*. Stable sort retains Maya's fit order for ties.
    def values(person):
        ctx = context_for(task, person)
        # Earlier finish means more rest, since all start the same shift.
        return (ctx["confirmed_hours"], -person["grade"], person["hourly_rate"],
                person["last_shift_end"], -ctx["task_fit"])
    features = {p["person_id"]: values(p) for p in eligible}
    return [sorted(features, key=lambda pid: features[pid][i]) for i in range(5)]


def history_counts(history, card):
    """How many decisions contradict each column's ranking? Keep all columns."""
    counts = [0] * 5
    for past in history:
        approved = set(past["answer"]["assigned"])
        if not approved or past["answer"]["escalate"]:
            continue
        escalation, people, _ = shortlist(past, card)
        if escalation or len(people) <= len(approved):
            continue
        # Counts apply equally to all five features, including tied features.
        for i, order in enumerate(columns(past, people)):
            counts[i] += set(order[:len(approved)]) != approved
    return counts


def encode(task, people, counts, *, rng=None):
    """Encode membership in each feature's first k ranks using person aliases.

    No feature is chosen here. The model can emit any k of the eligible people.
    During training both the aliases and row order are randomised.
    """
    ids = sorted(p["person_id"] for p in people)
    if len(ids) > len(ascii_uppercase):
        raise ValueError("More than 26 eligible people")
    if rng is not None:
        rng.shuffle(ids)
    alias = dict(zip(ids, ascii_uppercase))
    k = task["request"]["headcount"]
    rows = []
    for count, order in zip(counts, columns(task, people), strict=True):
        members = sorted(alias[pid] for pid in order[:k])
        rows.append(" ".join([str(min(count, 9)), *members]))
    if rng is not None:
        rng.shuffle(rows)
    return "\n".join(rows) + "\n>", alias
