"""Development-only tests on modified rosters. Offline replay is the default.

References follow from the published correct plans, the unchanged order among
remaining staff, or a forced policy outcome. No task label goes to the drafter.
These probes never enter training or hidden inference.
"""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from unittest.mock import patch

from accounting import ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import context_for, load_jsonl, load_split, required_approver, view
from drafter import draft
from predict import validate


def team_plan(q, desk, team):
    signer, _ = required_approver(desk, q["request"], team, q)
    return dict(assigned=sorted(p["person_id"] for p in team), approver=signer, escalate=False)


def policy_variants(t, desk, waiver_notes, hour_values):
    original = t["answer"]
    if original["escalate"]:
        return
    q = view(t)
    req = q["request"]
    n = req["headcount"]
    esc, eligible, _ = shortlist(q, desk)
    if esc:
        raise ValueError("Original request should be fillable")
    people = {p["person_id"]: p for p in eligible}
    note = waiver_notes[int(t["task_id"].split("-T")[-1]) % len(waiver_notes)]
    changed = dict(q, request=dict(req, waiver_requested=True, note=note))
    plan, _, _ = shortlist(changed, desk)
    yield "waiver", changed, plan

    # Only consultation changes. It can affect sign-off, never the roster or ordering.
    if original["approver"] == "team_lead":
        modified = deepcopy(q)
        pid = original["assigned"][0]
        modified["maya"]["people"][pid]["consult"] = True
        team = [people[pid] for pid in original["assigned"]]
        updated = team_plan(modified, desk, team)
        if updated != original:
            yield "consult", modified, updated

    if len(eligible) not in (n, n + 1):
        return
    rules = desk["rules"]
    role = next(r for r in desk["roles"] if r["name"] == req["role"])
    start = datetime.fromisoformat(req["shift_start"])
    hours = next((h for h in hour_values if h + req["shift_hours"] > rules["max_hours_per_week"]), None)
    for pid in original["assigned"]:
        if pid not in people:
            raise ValueError("Approved person absent from eligible set")
        kinds = ["leave", "andon", "rest"]
        if hours is not None:
            kinds.append("hours")
        if role["certs"]:
            kinds.append("certificate")
        if role["min_clearance"] > 0:
            kinds.append("clearance")
        if "deployable" in people[pid]:
            kinds.append("deployable")
        for kind in kinds:
            modified = deepcopy(q)
            person = next(p for p in modified["roster"] if p["person_id"] == pid)
            ctx = modified["maya"]["people"][pid]
            if kind == "leave":
                person["on_leave"] = True
            elif kind == "andon":
                ctx["andon_open"] = True
            elif kind == "hours":
                ctx["confirmed_hours"] = hours
            elif kind == "rest":
                rest = rules["min_rest_hours_between_shifts"] - 1
                person["last_shift_end"] = (start - timedelta(hours=rest)).isoformat(timespec="minutes")
            elif kind == "certificate":
                person["certificates"][role["certs"][0]] = (start.date() - timedelta(days=1)).isoformat()
            elif kind == "clearance":
                person["clearance"] = role["min_clearance"] - 1
            elif kind == "deployable":
                person["deployable"] = False
            else:
                raise ValueError("Unknown policy variation")
            required, remaining, _ = shortlist(modified, desk)
            if len(eligible) == n:
                if not required:
                    raise ValueError("A necessary person became ineligible")
                yield "unfillable_" + kind, modified, required
            else:
                if required or {p["person_id"] for p in remaining} != set(people) - {pid}:
                    raise ValueError("Unexpected roster after a single eligibility change")
                yield "forced_" + kind, modified, team_plan(modified, desk, remaining)


def changes(t, card):
    q = view(t)
    esc, pool, _ = shortlist(q, card)
    answer = t["answer"]
    if esc or len(pool) == q["request"]["headcount"]:
        return
    group = set(answer["assigned"])
    other = [p["person_id"] for p in pool if p["person_id"] not in group]
    # Removing a non-selected rival preserves every order among remaining people.
    if len(other) > 1:
        for pid in other:
            m = deepcopy(q)
            m["maya"]["people"][pid]["andon_open"] = True
            _, remaining, _ = shortlist(m, card)
            roster = {p["person_id"]: p for p in remaining}
            assert set(roster) == (group | set(other)) - {pid}
            yield "fewer_rivals", m, answer
    # Swap two entire profiles only on requests with distinct fit, so ID ties
    # cannot affect the outcome. The team's choice follows the profile.
    if len(set(context_for(q, p)["task_fit"] for p in pool)) != len(pool):
        return
    for x, y in product(sorted(group), other):
        m = deepcopy(q)
        team = m["maya"]["people"]
        team[x], team[y] = team[y], team[x]
        old = {p["person_id"]: p for p in m["roster"]}
        u, v = old[x], old[y]
        u["person_id"], v["person_id"] = y, x
        u["name"], v["name"] = v["name"], u["name"]
        _, remaining, _ = shortlist(m, card)
        roster = {p["person_id"]: p for p in remaining}
        assert [r["person_id"] for r in remaining] == [
            {x: y, y: x}.get(r["person_id"], r["person_id"]) for r in pool
        ]
        correct = team_plan(m, card, [roster[i] for i in group - {x} | {y}])
        assert correct["approver"] == answer["approver"]
        yield "exchange_profiles", m, correct


def probes(tasks, cards):
    notes = sorted({t["request"]["note"] for t in tasks if t["request"].get("waiver_requested")})
    hours = sorted({m["confirmed_hours"] for t in tasks for m in t["maya"]["people"].values()})
    seq = 0
    for style in ("policy", "choice"):
        for task in tasks:
            d = task["desk_id"]
            variants = (
                policy_variants(task, cards[d], notes, hours)
                if style == "policy"
                else changes(task, cards[d])
            )
            for kind, q, target in variants:
                assert "answer" not in q
                validate(q, cards[d], target)
                group = kind.split("_")[0] if style == "policy" else kind
                yield group, dict(q, task_id=f"{d}-S{seq}"), target
                seq += 1


def run(trace, live):
    tasks, cards, history = load_split(ROOT / "kit/data", "dev")
    if live:
        trace.parent.mkdir(exist_ok=True, parents=True)
        trace.touch(exist_ok=False)
    else:
        calls = iter(load_jsonl(trace))
    total, correct = Counter(), Counter()
    for kind, q, expected in probes(tasks, cards):
        d = q["desk_id"]
        if live:
            actual = draft(q, cards[d], history[d], [])
        else:

            def playback(prompt, k):
                row = next(calls, None)
                if row is None or row["task_id"] != q["task_id"] or row["retry"]:
                    raise ValueError("Incorrect trace order or missing first pass")
                if row["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest():
                    raise ValueError("Changed prompt")
                if not 0 < row["usage"]["completion_tokens"] <= k:
                    raise ValueError("Invalid generation length")
                return row["reply"], row["usage"]

            with patch("drafter.complete", side_effect=playback):
                actual = draft(q, cards[d], history[d], [])
        validate(q, cards[d], actual)
        total[kind] += 1
        correct[kind] += int(actual == expected)
    if not live and next(calls, None) is not None:
        raise ValueError("Unexpected extra call")
    saved = load_jsonl(trace)
    return dict(
        split="modified dev",
        cases=sum(total.values()),
        matched=sum(correct.values()),
        groups={kind: dict(cases=n, matched=correct[kind]) for kind, n in total.items()},
        calls=len(saved),
        fallbacks=sum(row["fallback"] for row in saved),
        tokens=sum(row["usage"]["total_tokens"] for row in saved),
        trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", type=Path, help="New trace path for a fresh run against CTR_BASE_URL")
    p.add_argument("--gpu", help="Model server hardware name, required with --live")
    args = p.parse_args()
    os.environ["CTR_HISTORY"] = "12"
    os.environ.pop("CTR_USAGE_LOG", None)
    if args.live:
        if not args.gpu or not os.getenv("CTR_BASE_URL"):
            p.error("Set --gpu and CTR_BASE_URL for a live test")
        os.environ["CTR_USAGE_LOG"] = str(args.live)
        with record("eval", "roster-changes", args.gpu, history=12) as rec:
            report = run(args.live, True)
            rec.update(report)
    else:
        folder = ROOT / "runs/roster-changes"
        report = run(folder / "first_pass.jsonl", False)
        if report != json.loads((folder / "summary.json").read_text()):
            raise ValueError("Replay differs from recorded tests")
    print(json.dumps(report, indent=2))
