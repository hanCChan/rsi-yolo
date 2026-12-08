"""GPU regression tests for the local adapter, not a substitute for real AP."""
from pathlib import Path
import sys
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_wsp as r
import torch
import numpy as np
from odwsp import ExpandedPCAProcrustesLinear, build_whitening_projector_from_covariance
from odwsp.solver import solve_lifted_ir_odwsp_readout, apply_cross_object_collision_gate
from odwsp.models import YOLOGated1xModule


class LocalTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.fail("GPU required")
        torch.manual_seed(20261207)

    def test_same_class_winner_remasking(self):
        boxes = torch.tensor([[0, 0, 10, 10], [2, 0, 12, 10]], device="cuda")
        cls = torch.zeros(2, device="cuda", dtype=torch.long)
        logits = torch.full((2, 1), 2.0, device="cuda")
        q0, m0, pairs = r.assign_winner_exclusive_targets(logits, boxes, boxes, cls)
        q1, m1, fixed_pairs = r.global_targets(logits, boxes, boxes, cls)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(float(m0[0, 0]), 0.0)  # Reproduce the shipped defect.
        self.assertEqual(float(m1.sum()), 2.0)
        self.assertTrue(torch.equal(q0, q1))
        self.assertEqual(pairs, fixed_pairs)

    def test_stats_match_upstream_for_identical_targets(self):
        device = torch.device("cuda")
        h = torch.randn(32, 12, device=device)
        z = torch.randn(32, 3, device=device)
        b = torch.rand(32, 4, device=device) * 100
        b[:, 2:] = b[:, :2] + b[:, 2:] + 5
        gt, cls = b[:2].clone(), torch.arange(2, device=device)
        q, mask, _ = r.assign_winner_exclusive_targets(z, b, gt, cls)
        a, c = [r.SufficientStatsAccumulator(12, 3, device) for _ in range(2)]
        a.update(h, z, b, gt, cls)
        r.accumulate_assigned(c, h, z, q, mask)
        for key in ("h_mat", "g_vec", "cov_h"):
            torch.testing.assert_close(getattr(a, key), getattr(c, key), rtol=1e-12, atol=1e-12)

    def test_streaming_merge(self):
        device = torch.device("cuda")
        h = torch.randn(32, 12, device=device)
        z = torch.randn(32, 3, device=device)
        q = torch.zeros_like(z)
        mask = torch.ones_like(z)
        whole, first, second = [r.SufficientStatsAccumulator(12, 3, device) for _ in range(3)]
        r.accumulate_assigned(whole, h, z, q, mask)
        r.accumulate_assigned(first, h[:13], z[:13], q[:13], mask[:13])
        r.accumulate_assigned(second, h[13:], z[13:], q[13:], mask[13:])
        for key in ("h_mat", "g_vec", "cov_h"):
            torch.testing.assert_close(getattr(whole, key), getattr(first, key) + getattr(second, key),
                                       rtol=1e-12, atol=1e-12)

    def test_lift_solve_collapse_on_gpu(self):
        device = torch.device("cuda")
        h = torch.randn(64, 12, device=device)
        w, b = torch.randn(3, 12, device=device), torch.randn(3, device=device)
        z = torch.nn.functional.linear(h, w, b)
        acc = r.SufficientStatsAccumulator(12, 3, device)
        r.accumulate_assigned(acc, h, z, torch.zeros_like(z), torch.ones_like(z))
        p = build_whitening_projector_from_covariance(acc.cov_h / acc.n_tokens, rank_r=8)
        lift = ExpandedPCAProcrustesLinear(w, b, p)
        torch.testing.assert_close(lift(h), z, rtol=0, atol=0)
        w1, b1 = solve_lifted_ir_odwsp_readout(lift, acc.h_mat, acc.g_vec)
        torch.testing.assert_close(lift(h), torch.nn.functional.linear(h, w1, b1), rtol=2e-6, atol=2e-6)
        self.assertGreater(float((w1 - w).norm()), 0)
        self.assertFalse(torch.is_grad_enabled())
        with self.assertRaises(RuntimeError):
            h.backward()

    def test_preprocess_matches_stage1_predictor(self):
        yolo = r.checked_model(device="cpu")
        name = sorted((r.ROOT / "datasets/images/dev_128").iterdir())[0].name
        image, _, boxes = r.image_and_labels(name, "dev_128")
        yolo.predict(source=[image], **r.prediction_kwargs())
        x, gt = r.calibration_tensor(image, boxes, int(yolo.model.stride.max()), "cuda:0")
        actual = yolo.predictor.preprocess([image])
        torch.testing.assert_close(x, actual, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(gt).all())

    def test_shipped_gate_formula_parity(self):
        yolo = r.checked_model()
        name = sorted((r.ROOT / "datasets/images/dev_128").iterdir())[0].name
        image, _, boxes = r.image_and_labels(name, "dev_128")
        x, _ = r.calibration_tensor(image, boxes, int(yolo.model.stride.max()), "cuda:0")
        _, raw = yolo.model(x)
        expected = r.gate_shipped(yolo.model.model[-1], raw["one2one"], raw["one2many"], x.shape[-2:])
        wrapper = YOLOGated1xModule(yolo.model, dict(beta_box=.30, gamma_dn=.08, gamma_up=.20,
                                                  tau_iou=.55, tau_dom=.35, tau_t=1.)).cuda()
        actual = wrapper(x)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-4)

    def test_paper_gate_matches_dense_equation(self):
        class Head:
            def _get_decode_boxes(self, raw):
                return raw["decoded"]
            def postprocess(self, prediction):
                return prediction
        po = {"decoded": torch.tensor([[[0., 1., 20., 0.], [0., 0., 0., 0.],
                                       [10., 11., 30., 10.], [10., 10., 10., 10.]]], device="cuda"),
              "scores": torch.tensor([[[2., 1., 3., -1.], [0., 0., -1., 1.]]], device="cuda"),
              "feats": [torch.zeros(1, 1, 2, 2, device="cuda")]}
        pm = {"scores": po["scores"] + torch.tensor([[[1., -1., 2., 1.], [-1., 1., 1., -1.]]], device="cuda")}
        actual = r.gate_paper(Head(), po, pm)
        score = po["scores"].sigmoid().amax(1).reshape(1, 1, 2, 2)
        peak = (score == torch.nn.functional.max_pool2d(score, 3, 1, 1)).flatten()
        gated = apply_cross_object_collision_gate(po["scores"][0].T, pm["scores"][0].T,
                                                   po["decoded"][0].T, peak_mask=peak)
        expected = torch.cat((po["decoded"].permute(0, 2, 1), gated.sigmoid()[None]), -1)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
