"""Explicit, non-guessing restoration of 1x1 convolution layouts."""

import unittest

import torch

from kernel.state import restore_layouts, validate


class LayoutRestoreTests(unittest.TestCase):
    def setUp(self):
        self.expected = {
            "param:head.cv3.weight": {
                "dtype": "float32", "shape": [20, 256, 1, 1]},
            "param:head.cv2.bias": {"dtype": "float32", "shape": [4]},
        }
        self.payload = {
            "param:head.cv3.weight": torch.arange(
                20 * 256, dtype=torch.float32).reshape(20, 256),
            "param:head.cv2.bias": torch.zeros(4),
        }

    def test_explicit_restore_1x1_preserves_values(self):
        with self.assertRaises(ValueError):
            validate(self.payload, self.expected)
        restored, report = restore_layouts(
            self.payload, self.expected,
            {"param:head.cv3.weight": "restore_1x1"})
        validate(restored, self.expected)
        self.assertEqual(list(restored["param:head.cv3.weight"].shape),
                         [20, 256, 1, 1])
        self.assertTrue(torch.equal(
            restored["param:head.cv3.weight"].reshape(20, 256),
            self.payload["param:head.cv3.weight"]))
        self.assertEqual(self.payload["param:head.cv3.weight"].shape, (20, 256))
        self.assertEqual(report["param:head.cv3.weight"]["mode"], "restore_1x1")

    def test_no_implicit_reshape_is_ever_applied(self):
        unchanged, report = restore_layouts(self.payload, self.expected, {})
        self.assertEqual(report, {})
        self.assertEqual(unchanged["param:head.cv3.weight"].shape, (20, 256))
        with self.assertRaises(ValueError):
            validate(unchanged, self.expected)
        with self.assertRaises(ValueError):
            restore_layouts(self.payload, self.expected,
                            {"param:head.cv3.weight": "squeeze"})
        with self.assertRaises(ValueError):
            restore_layouts(self.payload, self.expected,
                            {"param:head.cv3.weight": "restore_1x1",
                             "param:unknown": "restore_1x1"})

    def test_only_exact_trailing_1x1_targets_are_allowed(self):
        expected = {"param:x": {"dtype": "float32", "shape": [20, 256, 2, 1]}}
        payload = {"param:x": torch.zeros(20, 256, 2)}
        with self.assertRaises(ValueError):
            restore_layouts(payload, expected, {"param:x": "restore_1x1"})
        expected = {"param:x": {"dtype": "float32", "shape": [20, 256, 1, 1]}}
        payload = {"param:x": torch.zeros(20, 255)}
        with self.assertRaises(ValueError):
            restore_layouts(payload, expected, {"param:x": "restore_1x1"})
        payload = {"param:x": torch.zeros(20, 256, dtype=torch.float16)}
        with self.assertRaises(ValueError):
            restore_layouts(payload, expected, {"param:x": "restore_1x1"})


if __name__ == "__main__":
    unittest.main()
