"""Optional CPU checks for the set loss and train batches. Requires training dependencies."""
import math
import random
import unittest

import torch
from transformers import AutoTokenizer

from accounting import ROOT
from train import batches, examples, loss_remaining


class TrainingChecks(unittest.TestCase):
    def test_single_person_matches_cross_entropy(self):
        logits = torch.tensor([[[1., 2., 3.]], [[-1., 0., 1.]]])
        targets = torch.tensor([[2], [0]])
        expected = torch.nn.functional.cross_entropy(logits[:, 0], targets[:, 0])
        torch.testing.assert_close(loss_remaining(logits, targets), expected)

    def test_probability_mass_on_remaining_staff(self):
        logits = torch.tensor([[[0.5, 0.9, 0.1], [-0.2, 0.4, 1.5]]], requires_grad=True)
        y = torch.tensor([[0, 1]])
        loss = loss_remaining(logits, y)
        p = logits.softmax(-1).detach()[0]
        manual = -(math.log(float(p[0, 0] + p[0, 1])) + math.log(float(p[1, 1]))) / 2
        self.assertAlmostEqual(loss.item(), manual, places=6)
        loss.backward()
        # Initially both approved tokens receive credit. Repeating one is penalised.
        self.assertLess(logits.grad[0, 0, 0].item(), 0)
        self.assertLess(logits.grad[0, 0, 1].item(), 0)
        self.assertGreater(logits.grad[0, 1, 0].item(), 0)
        self.assertLess(logits.grad[0, 1, 1].item(), 0)

    def test_each_target_is_one_distinct_alias(self):
        tok = AutoTokenizer.from_pretrained(ROOT / ".local/qwen", local_files_only=True)
        rows = examples(["full", "off"])
        self.assertEqual(len(rows), 2323)
        rng = random.Random(181226)
        for _ in range(2):
            count = 0
            for k, chunk, _ in batches(rows, tok, 24, rng, 0.25):
                count += len(chunk)
                for ids in chunk:
                    prompt = tok.decode(ids[:-k], skip_special_tokens=True)
                    names = tok.decode(ids[-k:]).split()
                    self.assertEqual(len(set(names)), k)
                    for row in prompt.splitlines()[:-1]:
                        self.assertTrue(set(names) <= set(row.split(" : ")[1].split()))
            self.assertEqual(count, len(rows))


if __name__ == "__main__":
    unittest.main()
