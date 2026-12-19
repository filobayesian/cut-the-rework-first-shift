"""Train It entry. All model choices go through the organiser's endpoint."""
import hashlib
import json
import marshal
import os
from pathlib import Path
import urllib.request

from baselines.maya_llm import shortlist
from ctr.score import required_approver

from features import draft_prompt
from retrieval import retrieved_ranks


def complete(prompt, k):
    base = os.environ["CTR_BASE_URL"].rstrip("/")
    # Match training exactly. Qwen's generation_config can otherwise penalise
    # copying aliases from the prompt when served through vLLM.
    body = {"model": os.getenv("CTR_MODEL", "mine"), "prompt": prompt,
            "max_tokens": k, "temperature": 0, "echo": False,
            "repetition_penalty": 1.0, "add_special_tokens": False}
    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer " + os.getenv("CTR_API_KEY", "none")}
    req = urllib.request.Request(base + "/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=90) as response:
        answer = json.load(response)
    return answer["choices"][0]["text"].split(), answer.get("usage", {})


# Only past ranks are memoised. The key covers every supplied historical field
# and the full card. No current request, model output or raw roster is retained.
_RANKS = {}


def past_ranks(history, card):
    """Reuse immutable historical observations when the same inputs recur."""
    # Python serialises the local, JSON-shaped arguments. Nothing is deserialised.
    key = hashlib.sha256(marshal.dumps((history, card), 4)).digest()
    cached = _RANKS.get(key)
    if cached is None:
        cached = tuple(retrieved_ranks(history, card))
        if len(_RANKS) >= 16:
            _RANKS.clear()
        _RANKS[key] = cached
    return cached


def draft(task, desk_card, desk_history, notes):
    escalation, people, maya_pick = shortlist(task, desk_card)
    if escalation:
        return escalation
    depth = max(0, min(12, int(os.getenv("CTR_HISTORY", "12"))))
    k = task["request"]["headcount"]
    # No past decision can distinguish teams when every eligible person is needed.
    # Qwen still sees everyone eligible and must return one ID per vacancy.
    past = [] if len(people) == k else past_ranks(desk_history[:depth], desk_card)
    prompt, alias = draft_prompt(task, people, past)
    decoded, usage = complete(prompt, k)
    by_alias = {alias[p["person_id"]]: p for p in people}
    valid = len(decoded) == k and len(set(decoded)) == k and all(x in by_alias for x in decoded)
    chosen = [by_alias[x] for x in decoded] if valid else maya_pick
    approver, _ = required_approver(desk_card, task["request"], chosen, task)
    if path := os.getenv("CTR_USAGE_LOG"):
        with Path(path).open("a") as f:
            print(json.dumps(dict(task_id=task["task_id"], retry=bool(notes), fallback=not valid,
                                  prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                  reply=decoded, usage=usage)), file=f)
    return {"assigned": sorted(p["person_id"] for p in chosen), "approver": approver, "escalate": False}
