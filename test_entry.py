"""Offline checks with kit fixtures. Does not access hidden inputs or load model weights."""
from copy import deepcopy
from datetime import datetime, timedelta
from itertools import combinations
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from accounting import ROOT
from audit import audit_export
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from drafter import complete, draft
from features import columns, encode, observed_ranks
from predict import export, preflight, validate


class TestEntry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tasks, cls.cards, cls.history = load_split(ROOT / "kit/data", "train")
        cls.tasks = [view(t) for t in tasks]
        cls.multi = next(t for t in cls.tasks if t["request"]["headcount"] == 2
                         and len(shortlist(t, cls.cards[t["desk_id"]])[1]) >= 5)

    def test_server_contract(self):
        with patch.dict(os.environ, CTR_BASE_URL="http://localhost:8010/v1/", CTR_MODEL="entry"), \
                patch("urllib.request.urlopen") as send:
            reply = {"choices": [{"text": " A B"}], "usage": {"total_tokens": 23}}
            send.return_value.__enter__.return_value.read.return_value = json.dumps(reply).encode()
            self.assertEqual(complete("0 A B\n>", 2), (["A", "B"], reply["usage"]))
            request = send.call_args.args[0]
            self.assertEqual(request.full_url, "http://localhost:8010/v1/completions")
            self.assertEqual(json.loads(request.data), {
                "model": "entry", "prompt": "0 A B\n>", "max_tokens": 2,
                "temperature": 0, "echo": False, "add_special_tokens": False,
                "repetition_penalty": 1.0,
            })

    def test_model_controls_the_people(self):
        t = self.multi
        card = self.cards[t["desk_id"]]
        hist = self.history[t["desk_id"]]
        _, people, _ = shortlist(t, card)
        prompt, alias = encode(t, people, observed_ranks(hist, card))
        rows = [set(row.split(" : ")[1].split()[:2]) for row in prompt.splitlines()[:-1]]
        # The model can pick any pair, even one outside the top two on every row.
        pair = next(pair for pair in combinations(alias, 2) if {alias[p] for p in pair} not in rows)
        with patch("drafter.complete", return_value=([alias[p] for p in pair], {})) as model:
            result = draft(t, card, hist, [])
            actual, limit = model.call_args.args
            self.assertEqual(limit, 2)
            # At least one member of this pair must be in the joined suffix on
            # every row. The reply is still accepted even when no row favours it.
            for line in actual.splitlines()[:-1]:
                tail = line.split(" : ")[1].split()[2]
                self.assertTrue(set(tail) & {alias[p] for p in pair})
            self.assertEqual(result["assigned"], sorted(pair))
            validate(t, card, result)

    def test_training_table_is_independent_of_headcount(self):
        for task in self.tasks:
            d = task["desk_id"]
            _, people, _ = shortlist(task, self.cards[d])
            if not people:
                continue
            past = observed_ranks(self.history[d], self.cards[d])
            prompt, alias = encode(task, people, past)
            for n in {1, len(people)}:
                changed = dict(task, request=dict(task["request"], headcount=n))
                self.assertEqual(encode(changed, people, past), (prompt, alias))
            for row in prompt.splitlines()[:-1]:
                self.assertCountEqual(row.split(" : ")[1].split(), alias.values())

    def test_historical_ranks_are_observations(self):
        for d, hist in self.history.items():
            card = self.cards[d]
            for item in hist:
                past = observed_ranks([item], card)
                _, people, _ = shortlist(item, card)
                chosen = set(item["answer"]["assigned"])
                if not chosen or len(people) <= len(chosen):
                    self.assertEqual(past, [])
                    continue
                self.assertEqual(len(past), 1)
                # Reconstruct the actual past choices independently from every field.
                for s, order in zip(past[0], columns(item, people), strict=True):
                    decoded = {order[ord(c) - ord("a")] for c in s}
                    self.assertEqual(decoded, chosen)
            self.assertEqual(observed_ranks(hist, card), observed_ranks(reversed(hist), card))

    def test_no_desk_label_or_free_text_in_prompt(self):
        t = self.multi
        d = t["desk_id"]
        people = shortlist(t, self.cards[d])[1]
        past = observed_ranks(self.history[d], self.cards[d])
        prompt, aliases = encode(t, people, past)
        changed = dict(t, desk_id="OTHER", task_id="OTHER", request={})
        self.assertEqual(encode(changed, people, past), (prompt, aliases))
        self.assertNotIn(d, prompt)
        self.assertNotIn(t["task_id"], prompt)
        self.assertNotIn(t["request"]["role"], prompt)

        # The production display uses the requested number of people to choose
        # spacing. Desk identifiers, names and free text must still be irrelevant.
        renamed = deepcopy(t)
        renamed.update(task_id="UNRELATED", desk_id="ANOTHER")
        renamed["request"]["note"] = "New note about this shift"
        for person in renamed["roster"]:
            person["name"] = "Changed name"
        with patch("drafter.complete", return_value=(["A", "B"], {})) as model:
            draft(t, self.cards[d], self.history[d], [])
            draft(renamed, self.cards[d], self.history[d], [])
            self.assertEqual(model.call_count, 2)
            self.assertEqual(model.call_args_list[0], model.call_args_list[1])

    def test_invalid_output_falls_back(self):
        t = self.multi
        card = self.cards[t["desk_id"]]
        _, _, pick = shortlist(t, card)
        for bad in ([], ["A", "A"], ["XX", "A"], ["A"], ["A", "B", "C"]):
            with patch("drafter.complete", return_value=(bad, {})):
                result = draft(t, card, self.history[t["desk_id"]], [])
                self.assertEqual(result["assigned"], sorted(p["person_id"] for p in pick))

    def test_model_never_overrides_escalation(self):
        with patch("drafter.complete", side_effect=AssertionError("must not call model")):
            for waiver in (True, False):
                t = self.multi.copy()
                t["request"] = dict(t["request"], waiver_requested=waiver)
                if not waiver:
                    t["roster"] = [dict(p, on_leave=True) for p in t["roster"]]
                card = self.cards[t["desk_id"]]
                self.assertEqual(draft(t, card, [], []), dict(assigned=[], escalate=True,
                                 approver=card["escalation_owner"]))

    def test_single_vacancy_boundaries(self):
        # Narrow a train roster to one person. A gate failure must escalate.
        original = self.multi
        card = self.cards[original["desk_id"]]
        one = deepcopy(original)
        person = shortlist(one, card)[1][0]
        one["roster"] = [person]
        req = one["request"]
        req["headcount"] = 1
        role = next(r for r in card["roles"] if r["name"] == req["role"])
        subject = person["person_id"]
        info = one["maya"]["people"][subject]
        info["confirmed_hours"] = card["rules"]["max_hours_per_week"] - req["shift_hours"]
        when = datetime.fromisoformat(req["shift_start"])
        end = when - timedelta(hours=card["rules"]["min_rest_hours_between_shifts"])
        person["last_shift_end"] = end.isoformat()
        cert = role["certs"][0]
        person["certificates"][cert] = when.date().isoformat()
        with patch("drafter.complete", return_value=(["A"], {})) as model:
            self.assertEqual(draft(one, card, [], [])["assigned"], [subject])
            for field, value in [
                ("on_leave", True), ("deployable", False),
                ("last_shift_end", (end + timedelta(minutes=1)).isoformat()),
                ("certificates", dict(person["certificates"], **{
                    cert: (when.date() - timedelta(days=1)).isoformat()})),
            ]:
                modified = dict(one, roster=[dict(person, **{field: value})])
                self.assertTrue(draft(modified, card, [], [])["escalate"], field)
            for field, value in [("andon_open", True), ("confirmed_hours", info["confirmed_hours"]+1)]:
                modified = deepcopy(one)
                modified["maya"]["people"][subject][field] = value
                self.assertTrue(draft(modified, card, [], [])["escalate"], field)
            self.assertEqual(model.call_count, 1)

    def test_sign_off_follows_actual_model_choice(self):
        t = deepcopy(self.multi)
        card = self.cards[t["desk_id"]]
        people = shortlist(t, card)[1]
        _, alias = encode(t, people, [])
        cheapest = sorted(people, key=lambda p: p["hourly_rate"])[:2]
        reply = [alias[p["person_id"]] for p in cheapest]
        for p in cheapest:
            t["maya"]["people"][p["person_id"]]["consult"] = False
        with patch("drafter.complete", return_value=(reply, {})):
            self.assertEqual(draft(t, card, [], [])["approver"], "team_lead")
            t["maya"]["people"][cheapest[0]["person_id"]]["consult"] = True
            self.assertEqual(draft(t, card, [], [])["approver"], "desk_manager")
            t["maya"]["people"][cheapest[0]["person_id"]]["consult"] = False
            t["maya"]["approver"]["team_lead_max_headcount"] = 1
            self.assertEqual(draft(t, card, [], [])["approver"], "desk_manager")

    def test_policy_invariants_for_all_train_tasks(self):
        # Try malformed and varying model outputs against every roster.
        with patch("drafter.complete", side_effect=lambda _, k: (list("CBA"[:k]), {})):
            for t in self.tasks:
                card = self.cards[t["desk_id"]]
                validate(t, card, draft(t, card, [], []))

    def test_hidden_format_and_single_pass_on_fixtures(self):
        # Use stripped train fixtures in a temporary directory.
        tasks = [self.multi]
        d = tasks[0]["desk_id"]
        cards, hist = {d: self.cards[d]}, {d: self.history[d]}
        with self.assertRaises(ValueError):
            preflight(tasks * 2, cards, hist)
        with self.assertRaises(ValueError):
            preflight([dict(tasks[0], answer={})], cards, hist)
        with self.assertRaises(ValueError):
            preflight([view(tasks[0], "on")], cards, hist)
        with self.assertRaises(ValueError):
            preflight(tasks, cards, {d: hist[d] + hist[d]})
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "state"
            out = Path(folder) / "plans.jsonl"
            with patch("drafter.complete", return_value=(["B", "A"], {})) as model:
                export(tasks, cards, hist, out, state)
                self.assertEqual(set(json.loads(out.read_text())), {"task_id","assigned","approver","escalate"})
                with patch("audit.load_split", return_value=(tasks, cards, hist)):
                    self.assertEqual(audit_export(Path(folder), out)["validated_plans"], 1)
                    bad = Path(folder) / "duplicate.jsonl"
                    bad.write_text(out.read_text() * 2)
                    with self.assertRaises(ValueError):
                        audit_export(Path(folder), bad)
                with self.assertRaises(FileExistsError):
                    export(tasks, cards, hist, out, state)
                with self.assertRaises(FileExistsError):
                    export(tasks, cards, hist, out.with_suffix(".other"), state)
                self.assertEqual(model.call_count, 1)

    def test_export_matches_private_call_log(self):
        t = self.multi
        d = t["desk_id"]
        waiver = dict(t, task_id=t["task_id"] + "-waiver", request=dict(t["request"], waiver_requested=True))
        dataset = ([t, waiver], {d: self.cards[d]}, {d: self.history[d]})
        usage = dict(prompt_tokens=15, completion_tokens=2, total_tokens=17)
        for words, expected in [(["B", "A"], 0), (["B", "B"], 1)]:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                log, output = root / "calls.jsonl", root / "plans.jsonl"
                with patch.dict(os.environ, CTR_HISTORY="12", CTR_USAGE_LOG=str(log)), \
                        patch("drafter.complete", return_value=(words, usage)) as model, \
                        patch("audit.load_split", return_value=dataset):
                    export(*dataset, output, root / "state")
                    result = audit_export(root, output, log)
                    self.assertEqual(result["trace"], dict(calls=1, tokens=17, fallbacks=expected))
                    original = log.read_text()
                    for text in ("", original * 2):
                        log.write_text(text)
                        with self.assertRaises(ValueError):
                            audit_export(root, output, log)
                    for diff in (dict(retry=True), dict(reply=["C", "D"]), dict(prompt_sha256="bad"),
                                 dict(fallback=not expected), dict(usage=dict(usage, total_tokens=3))):
                        log.write_text(json.dumps(dict(json.loads(original), **diff)) + "\n")
                        with self.assertRaises(ValueError):
                            audit_export(root, output, log)
                    model.assert_called_once()

    def test_failed_export_reserves_the_pass(self):
        d = self.multi["desk_id"]
        dataset = ([self.multi], {d: self.cards[d]}, {d: self.history[d]})
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "state"
            out = Path(folder) / "plans.jsonl"
            with patch("drafter.complete", side_effect=TimeoutError) as model:
                with self.assertRaises(TimeoutError):
                    export(*dataset, out, state)
                self.assertFalse(out.exists())
                with self.assertRaises(FileExistsError):
                    export(*dataset, out, state)
                self.assertEqual(model.call_count, 1)

    def test_preflight_finds_late_input_errors_without_spending_a_pass(self):
        first = self.multi
        d = first["desk_id"]
        cards, hist = {d: self.cards[d]}, {d: self.history[d]}
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "state"
            out = Path(folder) / "plans.jsonl"
            for field in ("date", "rate", "approver", "count"):
                last = deepcopy(first)
                last["task_id"] += "-last"
                if field == "date":
                    last["roster"][0]["last_shift_end"] = "unknown"
                elif field == "rate":
                    del last["roster"][0]["hourly_rate"]
                elif field == "approver":
                    del last["maya"]["approver"]["team_lead_out_of_hours"]
                else:
                    last["request"]["headcount"] = 2.5
                with patch("drafter.complete", side_effect=AssertionError("early call")) as model:
                    with self.assertRaises(ValueError):
                        export([first, last], cards, hist, out, state)
                self.assertFalse(state.exists())
                self.assertFalse(out.exists())
                model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
