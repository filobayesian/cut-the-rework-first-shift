"""Historical ranks can be shared only across identical inputs. Never reuse a reply."""

from copy import deepcopy
import os
import unittest
from unittest.mock import patch

from accounting import ROOT
from baselines.maya_llm import shortlist
from ctr.score import load_split, view
import drafter
from features import draft_prompt, encode, has_ranking_data
from retrieval import retrieved_ranks


class Preparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tasks, cls.cards, cls.histories = load_split(ROOT / "kit/data", "train")
        cls.q = next(view(t) for t in tasks if len(shortlist(view(t), cls.cards[t["desk_id"]])[1]) >= 5)
        cls.desk = cls.q["desk_id"]

    def setUp(self):
        drafter._RANKS.clear()
        self.addCleanup(drafter._RANKS.clear)

    def test_mutating_inputs_recomputes_only_the_historical_evidence(self):
        past = deepcopy(self.histories[self.desk])
        card = deepcopy(self.cards[self.desk])
        with patch("drafter.retrieved_ranks", wraps=retrieved_ranks) as read:
            stored = drafter.past_ranks(past, card)
            self.assertIsInstance(stored, tuple)
            self.assertTrue(all(isinstance(x, tuple) for x in stored))
            self.assertEqual(stored, drafter.past_ranks(deepcopy(past), deepcopy(card)))
            self.assertEqual(read.call_count, 1)
            card["rules"]["max_hours_per_week"] = 0
            self.assertEqual(drafter.past_ranks(past, card), tuple(retrieved_ranks(past, card)))
            self.assertEqual(read.call_count, 2)
            card = self.cards[self.desk]
            past.reverse()
            self.assertEqual(drafter.past_ranks(past, card), tuple(retrieved_ranks(past, card)))
            self.assertEqual(read.call_count, 3)
            for old in past:
                old["answer"] = dict(escalate=True, assigned=[])
            self.assertEqual(drafter.past_ranks(past, card), ())
            self.assertEqual(read.call_count, 4)
            self.assertTrue(stored)

    def test_cache_is_bounded(self):
        for d, card in self.cards.items():
            past = self.histories[d]
            self.assertEqual(drafter.past_ranks(past, card), tuple(retrieved_ranks(past, card)))
            self.assertLessEqual(len(drafter._RANKS), 16)
        self.assertTrue(all(isinstance(key, bytes) and len(key) == 32 for key in drafter._RANKS))

    def test_same_request_still_calls_the_model(self):
        card = self.cards[self.desk]
        past = self.histories[self.desk]
        k = self.q["request"]["headcount"]
        with patch.dict(os.environ, CTR_HISTORY="12", CTR_USAGE_LOG=""), patch(
            "drafter.complete", side_effect=[(list("ABC"[:k]), {}), (list("CDE"[:k]), {})]
        ) as complete:
            a = drafter.draft(self.q, card, past, [])
            b = drafter.draft(self.q, card, past, [])
        self.assertEqual(complete.call_count, 2)
        self.assertNotEqual(a["assigned"], b["assigned"])

    def test_every_roster_and_rank_survives_packing(self):
        for split in ("train", "dev"):
            tasks, cards, histories = load_split(ROOT / "kit/data", split)
            past = {d: retrieved_ranks(h, cards[d]) for d, h in histories.items()}
            for t in tasks:
                q, d = view(t), t["desk_id"]
                esc, people, _ = shortlist(q, cards[d])
                if esc or len(people) == q["request"]["headcount"]:
                    continue
                old, old_alias = encode(q, people, past[d])
                new, alias = draft_prompt(q, people, past[d])
                self.assertEqual(alias, old_alias)
                self.assertEqual(new.splitlines()[-1], ">")
                for row, current in zip(old.splitlines()[:5], new.splitlines()[:5], strict=True):
                    history, roster = row.split(" : ")
                    seen, packed = current.split(" : ")
                    self.assertEqual(history, seen)
                    self.assertEqual(roster.split(), list(packed.replace(" ", "")))
                    k = q["request"]["headcount"]
                    self.assertEqual(packed.split()[:k], roster.split()[:k])
                    if k >= 3:
                        self.assertEqual(packed, roster)
                    else:
                        self.assertEqual(len(packed.split()), k + 1)
                    self.assertEqual(set(roster.split()), set(alias.values()))

    def test_missing_rank_data_keeps_every_space(self):
        q = deepcopy(self.q)
        _, people, _ = shortlist(q, self.cards[self.desk])
        for field in ("confirmed_hours", "task_fit"):
            present = deepcopy(q)
            del present["maya"]["people"][people[0]["person_id"]][field]
            self.assertFalse(has_ranking_data([present]))
        # Maya supplies HR context if a person's entire record is absent.
        partial = deepcopy(q)
        del partial["maya"]["people"][people[0]["person_id"]]
        self.assertEqual(draft_prompt(partial, people, []), encode(partial, people, []))
        blind = view(q, "off")
        self.assertEqual(draft_prompt(blind, people, []), encode(blind, people, []))

    def test_larger_headcounts_preserve_the_original_table(self):
        q = deepcopy(self.q)
        _, people, _ = shortlist(q, self.cards[self.desk])
        for group in (people[:4], people):
            q["request"]["headcount"] = 4
            self.assertEqual(draft_prompt(q, group, []), encode(q, group, []))


if __name__ == "__main__":
    unittest.main()
