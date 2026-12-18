"""Offline checks with kit fixtures. Does not access hidden inputs or load model weights."""
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from accounting import ROOT
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from drafter import draft
from features import encode, history_counts
from predict import export, preflight, validate


class TestEntry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tasks, cls.cards, cls.history = load_split(ROOT / "kit/data", "train")
        cls.tasks = [view(t) for t in tasks]
        cls.multi = next(t for t in cls.tasks if t["request"]["headcount"] == 2
                         and len(shortlist(t, cls.cards[t["desk_id"]])[1]) >= 5)

    def test_model_controls_the_people(self):
        t = self.multi
        card = self.cards[t["desk_id"]]
        hist = self.history[t["desk_id"]]
        _, people, _ = shortlist(t, card)
        prompt, alias = encode(t, people, history_counts(hist, card))
        rows = [set(row.split()[1:]) for row in prompt.splitlines()[:-1]]
        # Even a pair appearing together in NONE of the five rows must go through.
        pair = next(pair for pair in combinations(alias, 2) if {alias[p] for p in pair} not in rows)
        with patch("drafter.complete", return_value=([alias[p] for p in pair], {})):
            result = draft(t, card, hist, [])
            self.assertEqual(result["assigned"], sorted(pair))
            validate(t, card, result)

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
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "state"
            out = Path(folder) / "plans.jsonl"
            with patch("drafter.complete", return_value=(["B", "A"], {})) as model:
                export(tasks, cards, hist, out, state)
                self.assertEqual(set(json.loads(out.read_text())), {"task_id","assigned","approver","escalate"})
                with self.assertRaises(FileExistsError):
                    export(tasks, cards, hist, out, state)
                with self.assertRaises(FileExistsError):
                    export(tasks, cards, hist, out.with_suffix(".other"), state)
                self.assertEqual(model.call_count, 1)


if __name__ == "__main__":
    unittest.main()
