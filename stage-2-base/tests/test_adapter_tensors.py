"""Fast exact-tensor tests; the real-model acceptance lives in verify_model_pipeline.py."""

import unittest

import numpy as np
import torch
from torch import nn

from adapters.tensors import (
    BUFFER, PARAM, apply_tensors, model_tensors, numeric_intervention, summary,
    tensor_bits_equal,
)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 2)
        self.register_buffer("running", torch.arange(4, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(7, dtype=torch.int64))


class TensorTests(unittest.TestCase):
    def test_exact_roundtrip_and_roles(self):
        source = Tiny()
        tensors = model_tensors(source)
        self.assertEqual(set(tensors), {
            PARAM + "linear.weight", PARAM + "linear.bias",
            BUFFER + "running", BUFFER + "count",
        })
        target = Tiny()
        with torch.no_grad():
            target.linear.weight.zero_()
            target.linear.bias.zero_()
            target.running.zero_()
            target.count.zero_()
        apply_tensors(target, tensors)
        for name in ("linear.weight", "linear.bias"):
            self.assertTrue(tensor_bits_equal(
                dict(source.named_parameters())[name], dict(target.named_parameters())[name]))
        self.assertTrue(torch.equal(target.running, source.running))
        self.assertTrue(torch.equal(target.count, source.count))

    def test_keyset_and_shape_are_strict(self):
        source = Tiny()
        tensors = model_tensors(source)
        with self.assertRaises(ValueError):
            apply_tensors(Tiny(), {key: value for key, value in list(tensors.items())[:-1]})
        broken = dict(tensors)
        broken[PARAM + "linear.weight"] = torch.zeros(2, 4)
        with self.assertRaises(ValueError):
            apply_tensors(Tiny(), broken)

    def test_summary_and_interventions(self):
        record = summary(torch.tensor([[1.0, -1.0], [3.0, float("nan")]]))
        self.assertEqual(record["shape"], [2, 2])
        self.assertEqual(record["nonfinite"], 1)
        self.assertAlmostEqual(record["abs_mean"], 5.0 / 3.0, places=6)
        value = torch.tensor([1.0, 2.0])
        self.assertTrue(torch.equal(numeric_intervention({"op": "scale", "factor": 2})(value),
                                    torch.tensor([2.0, 4.0])))
        self.assertTrue(torch.equal(numeric_intervention({"op": "add", "value": 1})(value),
                                    torch.tensor([2.0, 3.0])))
        self.assertTrue(torch.equal(numeric_intervention({"op": "zero"})(value),
                                    torch.zeros(2)))
        self.assertTrue(torch.equal(
            numeric_intervention({"op": "clamp", "min": 1.5, "max": 1.8})(value),
            torch.tensor([1.5, 1.8])))
        for bad in ({"op": "unknown"}, {"op": "scale", "factor": True},
                    {"op": "clamp", "min": 2, "max": 1}, {"op": "replace", "path": "/no.npy"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                numeric_intervention(bad)

    def test_negative_zero_is_not_silently_equal(self):
        self.assertFalse(tensor_bits_equal(torch.tensor([0.0]), torch.tensor([-0.0])))

    def test_nonfinite_state_is_rejected_by_archive_validation(self):
        source = Tiny()
        with torch.no_grad():
            source.running[0] = float("inf")
        tensors = model_tensors(source)
        from kernel import state
        with self.assertRaises(ValueError):
            state.state_hash(tensors)


if __name__ == "__main__":
    unittest.main()
