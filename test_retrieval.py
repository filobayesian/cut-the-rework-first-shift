"""The retrieval tool cannot see a current roster or previous labels when ranking examples."""

import os
import unittest
from unittest.mock import patch

from accounting import ROOT
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
from drafter import draft
from features import draft_prompt, encode, observed_ranks
from retrieval import contrast, display, prompt_history, retrieved_ranks, select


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

    def test_history_without_a_choice(self):
        # Count disagreements without using any current approval.
        desk = "D032"
        card = self.cards[desk]
        past = [view(t) for t in self.history[desk]]
        future = [view(t) for t in self.tasks if t["desk_id"] == desk]
        self.assertEqual((len(past), len(future)), (12, 40))
        self.assertEqual(sum(bool(shortlist(q, card)[0]) for q in past), 9)
        self.assertEqual(sum(len(shortlist(q, card)[1]) == q["request"]["headcount"] for q in past), 3)
        self.assertFalse(any(contrast(q, card) for q in past))
        self.assertEqual(sum(bool(contrast(q, card)) for q in future), 14)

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
            for ranker, omit_forced in (
                (observed_ranks, False), (retrieved_ranks, False), (retrieved_ranks, True)
            ):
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
                            omit = omit_forced and len(people) == q["request"]["headcount"]
                            build = draft_prompt if omit_forced else encode
                            pairs[arm].append((q["task_id"], build(q, people, [] if omit else past[d])))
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

    def test_forced_teams_still_reach_the_model(self):
        for split, off, full in (("train", 104, 131), ("dev", 38, 30)):
            tasks, cards, _ = load_split(ROOT / "kit/data", split)
            for arm in ("off", "on", "full"):
                num = 0
                for t in tasks:
                    q = view(t, arm)
                    c = cards[t["desk_id"]]
                    esc, people, _ = shortlist(q, c)
                    k = q["request"]["headcount"]
                    if esc or len(people) != k:
                        continue
                    text, mapping = draft_prompt(q, people, [])
                    self.assertEqual(text, " : " + " ".join(mapping.values()) + "\n>")
                    self.assertEqual(len(mapping), k)
                    reply = list(reversed(mapping.values()))
                    with patch.dict(os.environ, CTR_USAGE_LOG=""), patch(
                        "drafter.complete", return_value=(reply, {})
                    ) as offer:
                        # None fails if the drafter tries to read any past approval.
                        plan = draft(q, c, None, [])
                        offer.assert_called_once_with(text, k)
                        self.assertEqual(plan["assigned"], sorted(mapping))
                    num += 1
                self.assertEqual(num, off if arm == "off" else full)

    def test_prompt_only_uses_visible_history(self):
        t = next(
            t
            for t in self.tasks
            if len(shortlist(view(t), self.cards[t["desk_id"]])[1]) > t["request"]["headcount"]
        )
        q, d = view(t), t["desk_id"]
        c, hist = self.cards[d], self.history[d]
        _, people, _ = shortlist(q, c)
        for n in (0, 1, 3, 6, 12):
            with patch.dict(os.environ, CTR_HISTORY=str(n)), patch(
                "drafter.complete", return_value=([], {})
            ) as offer:
                draft(q, c, hist, [])
                expected, _ = draft_prompt(q, people, retrieved_ranks(hist[:n], c))
                self.assertEqual(offer.call_args.args[0], expected)
                kept = prompt_history(hist[:n], c)
                self.assertLessEqual(len(kept), min(n, 6))
                self.assertEqual(retrieved_ranks(hist[:n], c), display(observed_ranks(kept, c)))

    def test_repeat_text_only(self):
        a, b, c = ("a", "b"), ("c", "d"), ("e", "f")
        self.assertEqual(display([]), [])
        self.assertEqual(display([a]), [a, a, a, a])
        self.assertEqual(display([a, b]), [a, b, a, b])
        self.assertEqual(display([a, b, c]), [a, b, c] * 2)
        self.assertEqual(display([a, b, c, a]), [a, b, c, a])
        for d, history in self.history.items():
            for n in (0, 1, 2, 3, 6, 12):
                hr = [view(x, "off", keep_answer=True) for x in history[:n]]
                self.assertEqual(
                    retrieved_ranks(hr, self.cards[d]), observed_ranks(hr, self.cards[d])
                )

    def test_twelve_record_histories_need_no_repetition(self):
        for split in ("train", "dev"):
            _, cards, histories = load_split(ROOT / "kit/data", split)
            for d, history in histories.items():
                card = cards[d]
                for mode in ("off", "on", "full"):
                    old = [view(x, mode, keep_answer=True) for x in history]
                    previous = observed_ranks(prompt_history(old, card), card)
                    self.assertEqual(retrieved_ranks(old, card), previous)


if __name__ == "__main__":
    unittest.main()
