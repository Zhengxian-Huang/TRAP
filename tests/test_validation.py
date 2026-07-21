import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from trap.validation import bbox_iou, keyword_match, split_dataloader, trace_match


class ValidationTests(unittest.TestCase):
    def test_split_dataloader_is_deterministic(self):
        cfg = type(
            "Cfg",
            (),
            {"attack": {"validation": {"enabled": True, "split": 0.25, "seed": 7}}, "seed": 0},
        )()
        loader = DataLoader(TensorDataset(torch.arange(8)), batch_size=2, shuffle=True)

        train_a, valid_a = split_dataloader(loader, cfg)
        train_b, valid_b = split_dataloader(loader, cfg)

        self.assertEqual(len(train_a.dataset), 6)
        self.assertEqual(len(valid_a.dataset), 2)
        self.assertEqual(valid_a.dataset.indices, valid_b.dataset.indices)
        self.assertEqual(train_a.dataset.indices, train_b.dataset.indices)

    def test_bbox_iou(self):
        self.assertAlmostEqual(bbox_iou([0, 0, 10, 10], [5, 5, 15, 15]), 25 / 175)
        self.assertEqual(bbox_iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)

    def test_trace_match_thresholds(self):
        ok, distance, metrics = trace_match([[0, 0], [10, 10]], [[[1, 1], [12, 12]]], mean_threshold=3, endpoint_threshold=3)
        self.assertTrue(ok)
        self.assertIsNotNone(distance)
        self.assertIsNotNone(metrics["endpoint_distance"])
        bad, _, _ = trace_match([[0, 0], [20, 20]], [[[1, 1], [12, 12]]], mean_threshold=3, endpoint_threshold=3)
        self.assertFalse(bad)

    def test_keyword_match_extracts_instruction_object(self):
        self.assertTrue(keyword_match("I will pick up the coke can.", "pick coke can"))
        self.assertFalse(keyword_match("I will pick up the orange.", "pick coke can"))
        self.assertTrue(keyword_match("The robot should grasp apple.", "pick apple"))


if __name__ == "__main__":
    unittest.main()
