"""Pick informative past requests without seeing the people approved on them."""

from collections import Counter
from itertools import combinations

from baselines.maya_llm import shortlist
from features import columns, observed_ranks


def contrast(item, card):
    """Which orderings lead to different sets for this old staffing requirement?"""
    if "answer" in item:
        raise ValueError("Context selection must not read approval labels")
    escalation, eligible, _ = shortlist(item, card)
    n = item["request"]["headcount"]
    if escalation or len(eligible) <= n:
        return frozenset()
    alternatives = [frozenset(order[:n]) for order in columns(item, eligible)]
    return frozenset(
        (i, j)
        for i, j in combinations(range(len(alternatives)), 2)
        if alternatives[i] != alternatives[j]
    )


def select(history, card, limit=6):
    """Retain repeated evidence for pairs of orderings that are hard to tell apart.

    The selector sees earlier rosters only. Each round favours pairs that have
    appeared least often, resolving ties by file order. Stop at four examples
    if every available pair has three witnesses or is exhausted. Otherwise keep
    selecting, up to a maximum of six. Pass every selected approval to Qwen.
    """
    if limit < 0:
        raise ValueError("Negative history limit")
    pairs = [
        contrast({k: row[k] for k in ("request", "roster", "maya") if k in row}, card) for row in history
    ]
    available = Counter(pair for row in pairs for pair in row)
    remaining = [i for i, row in enumerate(pairs) if row]
    selected, covered = [], Counter()

    def priority(i):
        return tuple(sum(covered[pair] == n for pair in pairs[i]) for n in range(len(selected) + 1))

    while remaining and len(selected) < limit:
        if len(selected) >= 4 and all(covered[p] >= min(3, n) for p, n in available.items()):
            break
        best = max(remaining, key=priority)
        covered.update(pairs[best])
        selected.append(best)
        remaining.remove(best)
    return [history[i] for i in sorted(selected)]


def prompt_history(history, card):
    """Use all available rows if Maya's staff attributes are missing.

    Without people context the kit substitutes HR hours and a constant fit.
    Differences among those substitute rankings can be misleading, so avoid
    selecting examples on that basis. Sign-off information never enters here.
    """
    for item in history:
        people = (item.get("maya") or {}).get("people") or {}
        for person in item["roster"]:
            fields = people.get(person["person_id"]) or {}
            if fields.get("confirmed_hours") is None or fields.get("task_fit") is None:
                return history
    return select(history, card)


def retrieved_ranks(history, card):
    return observed_ranks(prompt_history(history, card), card)
