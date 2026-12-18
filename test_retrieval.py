"""The retrieval tool cannot see a current roster or previous labels when ranking examples."""

import os
import unittest
from unittest.mock import patch

from accounting import ROOT
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from drafter import draft
from features import encode, observed_ranks
from retrieval import contrast, prompt_history, retrieved_ranks, select


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks, cls.cards, cls.history = load_split(ROOT / "kit/data", "train")

    def test_masked_approval_invariance(self):
        for desk, history in self.history.items():
            card = self.cards[desk]

            def get_ids(items):
                return [h["task_id"] for h in select(items, card)]

            self.assertEqual(get_ids(history), get_ids([view(x) for x in history]))
            self.assertEqual(get_ids(history), get_ids([dict(x, answer=None) for x in history]))
            with self.assertRaises(ValueError):
                contrast(history[0], card)

    def test_limit_and_order(self):
        for desk, history in self.history.items():
            for limit in (0, 1, 3, 6, 12):
                selected = select(history, self.cards[desk], limit)
                self.assertLessEqual(len(selected), limit)
                indices = [history.index(y) for y in selected]
                self.assertEqual(indices, sorted(set(indices)))
                for x in selected:
                    self.assertTrue(contrast(view(x), self.cards[desk]))

    def test_stopping_rule(self):
        # Each letter stands for a pair of orderings that choose different staff.
        def picked(tags):
            history = [{"request": t, "roster": []} for t in tags]
            with patch("retrieval.contrast", side_effect=lambda x, _: set(x["request"])):
                return [x["request"] for x in select(history, {})]

        self.assertEqual(picked(["a", "", ""]), ["a"])
        self.assertEqual(picked(["a", "ab", "ab", "ab", "ab", "b"]), ["ab"] * 4)
        self.assertEqual(picked(["abc", "ab", "ab", "c", "c", "c"]), ["abc", "ab", "ab", "c", "c"])
        self.assertEqual(len(picked(list("abcdefg"))), 6)

    def test_people_and_full_produce_identical_staff_prompts(self):
        for split in ("train", "dev"):
            tasks, cards, histories = load_split(ROOT / "kit/data", split)
            for ranker in (observed_ranks, retrieved_ranks):
                pairs = {}
                for arm in ("full", "on"):
                    past = {
                        d: ranker([view(h, arm, keep_answer=True) for h in history], cards[d])
                        for d, history in histories.items()
                    }
                    pairs[arm] = []
                    for task in tasks:
                        q = view(task, arm)
                        d = q["desk_id"]
                        escalation, people, _ = shortlist(q, cards[d])
                        if not escalation:
                            pairs[arm].append((q["task_id"], encode(q, people, past[d])))
                self.assertEqual(pairs["full"], pairs["on"])
                self.assertEqual(len(pairs["on"]), 1169 if split == "train" else 194)

    def test_missing_rank_attributes_preserve_available_history(self):
        for d, history in self.history.items():
            card = self.cards[d]
            off = [view(h, "off", keep_answer=True) for h in history]
            self.assertEqual(retrieved_ranks(off, card), observed_ranks(off, card))
            self.assertEqual(prompt_history(history, card), select(history, card))
            h = history[0]
            pid = h["roster"][0]["person_id"]
            for key in ("confirmed_hours", "task_fit"):
                people = dict(h["maya"]["people"])
                people[pid] = {k: v for k, v in people[pid].items() if k != key}
                partial = [dict(h, maya={"people": people}), *history[1:]]
                self.assertEqual(prompt_history(partial, card), partial)

    def test_prompt_only_uses_visible_history(self):
        t = next(t for t in self.tasks if not t["answer"]["escalate"])
        q, d = view(t), t["desk_id"]
        c, hist = self.cards[d], self.history[d]
        _, people, _ = shortlist(q, c)
        for n in (0, 1, 3, 6, 12):
            with patch.dict(os.environ, CTR_HISTORY=str(n)), patch(
                "drafter.complete", return_value=([], {})
            ) as offer:
                draft(q, c, hist, [])
                expected, _ = encode(q, people, retrieved_ranks(hist[:n], c))
                self.assertEqual(offer.call_args.args[0], expected)
                self.assertLessEqual(len(retrieved_ranks(hist[:n], c)), min(n, 6))


if __name__ == "__main__":
    unittest.main()
