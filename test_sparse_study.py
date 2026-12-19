"""Verify the published examples for all three history sizes without a model endpoint."""

from collections import Counter
import json
import unittest
from unittest.mock import patch

from accounting import ROOT
from baselines.maya_llm import shortlist
from ctr.score import view
from features import observed_ranks
from retrieval import prompt_history, retrieved_ranks
from sparse_study import ARCHIVE, Responses, choose, show, trial_data


class SparseStudyTest(unittest.TestCase):
    def test_history_curve_changes(self):
        """Explain every difference in the two first-N comparisons using saved replies."""
        before = json.loads((ARCHIVE / "prefix-before.json").read_text())
        after = json.loads((ROOT / "runs/retrieved-checks.json").read_text())
        _, tasks, cards, past, desks = trial_data("dev")
        replies = Responses(ARCHIVE / "dev.jsonl.gz")
        self.assertEqual(before.keys(), after.keys())
        for name, previous in before.items():
            current = after[name]
            if not name.startswith("history-"):
                self.assertEqual(previous, current)
                continue
            shifts = Counter()
            for d in desks:
                card, rows = cards[d], past[d][: previous["history"]]
                original = observed_ranks(prompt_history(rows, card), card)
                new = retrieved_ranks(rows, card)
                if new == original:
                    continue
                for task in tasks:
                    if task["desk_id"] != d:
                        continue
                    q = view(task)
                    _, people, backup = shortlist(q, card)
                    if len(people) <= q["request"]["headcount"]:
                        continue
                    a, valid_a, tokens_a = choose(q, people, backup, original, replies)
                    b, valid_b, tokens_b = choose(q, people, backup, new, replies)
                    team = set(task["answer"]["assigned"])
                    shifts[card["family"]] += (b == team) - (a == team)
                    shifts["tokens"] += tokens_b - tokens_a
                    shifts["fallbacks"] += valid_a - valid_b
            for family, approved in previous["approved"].items():
                self.assertEqual(approved + shifts[family], current["approved"][family])
            self.assertEqual(previous["first_tokens"] + shifts["tokens"], current["first_tokens"])
            self.assertEqual(previous["fallbacks"] + shifts["fallbacks"], current["fallbacks"])
            passed = sum(current["approved"].values())
            self.assertEqual(passed, current["tasks"] - current["unresolved"])
            self.assertEqual(round(passed / current["tasks"], 4), current["right_first_time"])

    def test_controls(self):
        with patch("sparse_study.complete", side_effect=AssertionError("Unexpected inference")):
            fix = show("D043-T015", [8, 4])
            regression = show("D040-T014", [5])
            hollin = show("D042-T039", [1, 2, 3])
        self.assertEqual(fix["history"], ["D043-T004", "D043-T008"])
        self.assertEqual(fix["once"]["reply"], ["D"])
        self.assertEqual(fix["repeat"]["reply"], ["C"])
        self.assertEqual(fix["repeat"]["assigned"], fix["approved"])
        self.assertEqual(regression["once"]["assigned"], regression["approved"])
        self.assertNotEqual(regression["repeat"]["assigned"], regression["approved"])
        self.assertEqual(hollin["once"]["assigned"], hollin["approved"])
        self.assertEqual(hollin["repeat"]["assigned"], ["A", "B", "D"])
        self.assertNotEqual(hollin["repeat"]["assigned"], hollin["approved"])
        for case, delta, copies in ((fix, 10, 2), (regression, 15, 4), (hollin, 15, 2)):
            self.assertTrue(case["settled"])
            a, b = case["once"], case["repeat"]
            self.assertFalse(a["fallback"] or b["fallback"])
            self.assertEqual(b["tokens"] - a["tokens"], delta)
            for old, new in zip(a["prompt"].splitlines()[:5], b["prompt"].splitlines()[:5]):
                history, roster = old.split(" : ")
                self.assertEqual(new, " ".join([history] * copies) + " : " + roster)

    def test_reject_unknown_examples(self):
        with self.assertRaises(ValueError):
            trial_data("hidden")
        for indices in ([], [0], [13], [1, 1], [1, 2, 3, 4]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                show("D043-T015", indices)


if __name__ == "__main__":
    unittest.main()
