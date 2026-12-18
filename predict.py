"""Preflight and one-pass prediction. No reviewer calls, scoring or training."""
import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import math
import os
from pathlib import Path

from accounting import ROOT, record
from baselines.maya_llm import shortlist
from ctr.score import load_split, required_approver, view
from drafter import draft
from evaluate import usage
from local_server import serve


def check_fields(t, card):
    """Validate the input contract without predicting or checking eligibility."""
    ids = {p["person_id"] for p in t["roster"]}
    if len(ids) != len(t["roster"]):
        raise ValueError("Duplicate person ID")
    req = t["request"]
    if type(req["headcount"]) is not int or not 1 <= req["headcount"] <= 26:
        raise ValueError("Headcount outside supported range")
    roles = {r["name"]: r for r in card["roles"]}
    if req["role"] not in roles:
        raise ValueError("Request names an unknown role")
    if not {"certs", "min_clearance"} <= roles[req["role"]].keys():
        raise ValueError("Incomplete role")
    rules = card["rules"]
    if not {"max_hours_per_week", "min_rest_hours_between_shifts"} <= rules.keys():
        raise ValueError("Missing shift limits")
    for level in ("team_lead", "desk_manager"):
        if not math.isfinite(float(card["sign_off"][level].split()[-1])):
            raise ValueError("Invalid approval threshold")
    if not card.get("escalation_owner") or not math.isfinite(req["shift_hours"]):
        raise ValueError("Incomplete shift or desk")
    start = datetime.fromisoformat(req["shift_start"])
    needed = {"on_leave", "grade", "certificates", "clearance", "last_shift_end", "hourly_rate"}
    for person in t["roster"]:
        if not needed <= person.keys():
            raise ValueError("Incomplete roster record")
        end = datetime.fromisoformat(person["last_shift_end"])
        if (start.utcoffset() is None) != (end.utcoffset() is None):
            raise ValueError("Mixed time zone formats")
    maya = t.get("maya") or {}
    if not {"people", "approver"} <= maya.keys() or not ids <= maya["people"].keys():
        raise ValueError("Incomplete Maya context")
    if not {"team_lead_out_of_hours", "team_lead_max_headcount"} <= maya["approver"].keys():
        raise ValueError("Incomplete sign-off context")
    for pid in ids:
        if not {"confirmed_hours", "andon_open", "task_fit", "consult"} <= maya["people"][pid].keys():
            raise ValueError("Incomplete person context")


def preflight(tasks, cards, history):
    ids = {t["task_id"] for t in tasks}
    if len(ids) != len(tasks) or not tasks:
        raise ValueError("Empty input or duplicate task IDs")
    if {t["desk_id"] for t in tasks} != set(cards) or set(cards) != set(history):
        raise ValueError("Inconsistent sets of desks")
    for d, rows in history.items():
        if not rows:
            raise ValueError(f"Empty history for {d}")
        for h in rows:
            if h["desk_id"] != d or not h.get("answer") or h["task_id"] in ids:
                raise ValueError(f"Missing or overlapping history for {d}")
            ids.add(h["task_id"])
            check_fields(h, cards[d])
            if not {"escalate", "assigned"} <= h["answer"].keys():
                raise ValueError(f"Incomplete approval for {d}")
    for t in tasks:
        if t.get("answer") is not None:
            raise ValueError("Expected unlabelled tasks")
        check_fields(t, cards[t["desk_id"]])


def validate(t, card, plan):
    """Validate the schema, gates and approver. Never score or change the picks."""
    if set(plan) != {"assigned", "approver", "escalate"} or type(plan["escalate"]) is not bool:
        raise ValueError("Invalid plan schema")
    escalation, eligible, _ = shortlist(t, card)
    if escalation:
        if plan != escalation:
            raise ValueError("Invalid escalation")
        return
    people = {p["person_id"]: p for p in eligible}
    ids = plan["assigned"]
    if (plan["escalate"] or not isinstance(ids, list) or ids != sorted(set(ids))
            or len(ids) != t["request"]["headcount"] or not set(ids) <= people.keys()):
        raise ValueError("Invalid assignment")
    owner, _ = required_approver(card, t["request"], [people[i] for i in ids], t)
    if plan["approver"] != owner:
        raise ValueError("Invalid approver")


def export(tasks, cards, history, output, state, *, drafter=draft):
    """Reserve one pass before the first request, journalling each finished row."""
    preflight(tasks, cards, history)
    if not output.parent.is_dir():
        raise FileNotFoundError(output.parent)
    if output.exists():
        raise FileExistsError(f"Output already exists at {output}")
    state.mkdir(parents=True, exist_ok=False)
    journal = state / "predictions.part"
    with journal.open("x") as f:
        for task in tasks:
            d = task["desk_id"]
            plan = drafter(view(task), cards[d], history[d], [])
            validate(task, cards[d], plan)
            print(json.dumps(dict(task_id=task["task_id"], **plan)), file=f, flush=True)
            os.fsync(f.fileno())
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    if [row["task_id"] for row in rows] != [t["task_id"] for t in tasks]:
        raise ValueError("Export mismatch")
    with output.open("xb") as f:
        f.write(journal.read_bytes())
    print(f"Exported {len(rows)} first-pass plans to {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, default=ROOT / "hidden")
    parser.add_argument("--output", type=Path, default=ROOT / "predictions_hidden.jsonl")
    parser.add_argument("--run-once", action="store_true", help="Actually run inference after preflight")
    parser.add_argument("--local", action="store_true", help="Use local Apple GPU instead of CTR_BASE_URL")
    parser.add_argument("--gpu", default="NVIDIA L4")
    args = parser.parse_args()
    tasks, cards, history = load_split(args.inputs, "hidden")
    preflight(tasks, cards, history)
    print(f"{len(tasks)} tasks, {len(cards)} desks, {sum(map(len, history.values()))} past requests")
    if not args.run_once:
        print("Preflight only. No inference.")
        return
    state = ROOT / ".local/hidden-pass"
    if args.output.exists() or state.exists():
        raise SystemExit("An export or run reservation already exists. Refusing another pass.")
    log = ROOT / ".local/hidden.usage"
    log.parent.mkdir(exist_ok=True)
    if log.exists() and log.stat().st_size:
        raise SystemExit("A non-empty call log exists. Refusing to append another pass.")
    endpoint = serve(ROOT / "adapter") if args.local else nullcontext(os.environ["CTR_BASE_URL"])
    with endpoint as base:
        os.environ.update(CTR_BASE_URL=base, CTR_USAGE_LOG=str(log), CTR_HISTORY="12")
        with record("eval", "hidden", "Apple M4 Pro" if args.local else args.gpu,
                    history=12, selected_cap=6, retrieval="balanced", forced_history=0, tasks=len(tasks)) as rec:
            export(tasks, cards, history, args.output, state)
            # An all-escalation split legitimately requires zero model calls.
            log.touch(exist_ok=True)
            rec.update(usage(log))


if __name__ == "__main__":
    main()
