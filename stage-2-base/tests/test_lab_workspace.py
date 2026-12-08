"""Offline research-workspace tests with a tiny fake adapter."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
import numpy as np

from astra_api.errors import APIError
from experience.prediction_records import PredictionStore
from kernel.budget import Budget, BudgetExceeded
from kernel.registry import Registry
from lab.workspace import ResearchWorkspace
from fakes import FakeAdapter


class FakeAdapter:
    name = "fake"
    torch.manual_seed(0)

    def __init__(self, root):
        self.root = Path(root)
        self.registry_root = self.root / "registry"
        self._registry = Registry(self.registry_root)
        self._state = {
            "param:layer.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "param:layer.bias": torch.zeros(4),
            "buffer:running": torch.ones(2),
        }
        self.images = [self.root / "images" / "one.jpg"]
        self.images[0].parent.mkdir(parents=True, exist_ok=True)
        self.images[0].write_bytes(b"not-a-real-image")

    def ensure_baseline(self):
        try:
            return self._registry.record("W000")["id"]
        except Exception:
            return self._registry.initialize(
                self._state, parameter_keys=["param:layer.weight", "param:layer.bias"],
                buffer_keys=["buffer:running"], metadata={"adapter": "fake"},
            )

    def registry(self):
        return self._registry

    def inspect(self):
        entries = []
        for name, tensor in sorted(self._state.items()):
            entries.append({"name": name, "shape": list(tensor.shape),
                            "dtype": str(tensor.dtype).replace("torch.", ""),
                            "elements": tensor.numel(), "bytes": tensor.numel() * 4,
                            "inference_relevant": True, "reason": "test"})
        return {"adapter": "fake", "source": {"sha256": "0" * 64}, "end2end": True,
                "fused": False, "counts": {"parameters": 16, "buffers": 2,
                                           "parameter_tensors": 2, "buffer_tensors": 1},
                "head": {}, "input": {}, "architecture_sha256": "1" * 64,
                "state_sha256": "2" * 64, "modules": [], "state": entries}

    def read(self, version):
        return self._registry.resolve(version)

    def forward(self, state, images, *, capture=(), capture_inputs=(), interventions=None, fused=True):
        value = state["param:layer.weight"]
        factor = 1.0
        if interventions and "layer.weight" in str(interventions):
            factor = float(interventions["layer.weight"]["factor"])
        captures = {name: {"shape": [1], "mean": 0.0}
                    for name in list(capture) + list(capture_inputs)}
        return {"images": [{"path": str(images[0]), "input_shape": [1, 3, 32, 32],
                            "predictions": [[0, 0, 1, 1, 0.9 * factor, 0]],
                            "captures": captures}],
                "captures": captures}

    def export(self, state, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic-checkpoint")
        return {"path": str(path)}

    def input_tensor(self, image_path):
        return torch.zeros(1, 3, 16, 16)

    def evaluate(self, path, *, limit=2, manifest=None, **kwargs):
        self.last_evaluate = {"limit": limit, "manifest": manifest, **kwargs}
        return {"weights_sha256": "3" * 64, "image_count": limit, "ground_truth": 2,
                "detections_sha256": "4" * 64,
                "metrics": {"fixed_confidence": {"precision_micro": 0.5, "recall_micro": 0.5,
                                                  "f1_micro": 0.5, "tp": 1, "fp": 1, "fn": 1},
                            "map50": 0.25}}


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.adapter = FakeAdapter(self.root)
        self.workspace = ResearchWorkspace(self.adapter, root=self.root / "lab",
                                           images=self.adapter.images)

    def tearDown(self):
        self.directory.cleanup()

    def test_observe_candidate_compare_and_activate(self):
        tools = self.workspace.tools()
        info = tools["inspect_model"]["handler"]({})
        self.assertEqual(info["state_count"], 3)
        page = tools["list_state"]["handler"]({"offset": 0, "limit": 2, "role": "param"})
        self.assertEqual(page["total"], 2)
        values = tools["read_tensor"]["handler"](
            {"version": "W000", "name": "param:layer.weight", "start": 0, "count": 3})
        self.assertEqual(values["values"], [0.0, 1.0, 2.0])
        stats = tools["tensor_info"]["handler"](
            {"version": "W000", "name": "param:layer.weight"})
        self.assertEqual(stats["shape"], [3, 4])

        candidate = tools["propose_scaled_tensor"]["handler"](
            {"parent": "W000", "name": "param:layer.weight", "factor": 2.0})
        self.assertEqual(candidate["version"], "W001")
        diff = tools["compare_versions"]["handler"]({"left": "W000", "right": "W001"})
        self.assertEqual(diff["changed_tensors"], 1)
        self.assertAlmostEqual(diff["top_changes"][0]["max_abs_delta"], 11.0)
        activated = tools["activate_version"]["handler"]({"version": "W001"})
        self.assertEqual(activated["active"], "W001")
        history = tools["history"]["handler"]({"limit": 10})
        self.assertEqual(history["active"], "W001")
        self.assertEqual([item["id"] for item in history["versions"]], ["W000", "W001"])

    def test_evaluation_returns_real_metric_shape(self):
        result = self.workspace.tools()["evaluate_candidate"]["handler"](
            {"version": "W000", "limit": 2})
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["images"], 2)
        self.assertEqual(result["tp"], 1)
        self.assertFalse(result["evaluation_set"]["fixed"])

    def test_fixed_eval_manifest_is_forwarded_and_delta_is_relative(self):
        manifest = self.root / "eval.json"
        manifest.write_text(json.dumps(["one.jpg"]), encoding="utf-8")
        workspace = ResearchWorkspace(
            self.adapter, root=self.root / "fixed-lab", images=self.adapter.images,
            eval_manifest=manifest,
            eval_baseline={"version": "W000", "precision": 0.4, "recall": 0.5},
        )
        result = workspace.tools()["evaluate_candidate"]["handler"](
            {"version": "W000", "limit": 1})
        self.assertEqual(self.adapter.last_evaluate["manifest"], manifest.resolve())
        self.assertEqual(self.adapter.last_evaluate["limit"], 1)
        self.assertTrue(result["evaluation_set"]["fixed"])
        self.assertEqual(result["evaluation_set"]["manifest_sha256"],
                         hashlib.sha256(manifest.read_bytes()).hexdigest())
        self.assertAlmostEqual(result["baseline"]["precision"], 0.4)
        self.assertAlmostEqual(result["delta"]["precision"], 0.1)
        self.assertAlmostEqual(result["delta"]["recall"], 0.0)

    def test_trace_case_and_case_intervention(self):
        workspace = ResearchWorkspace(
            self.adapter, root=self.root / "trace-lab", images=self.adapter.images)
        evidence = self.root / "trace-lab" / "evidence"
        evidence.mkdir(parents=True)
        case = {"case_id": "one.jpg:tp:0", "image": "one.jpg",
                "error_type": "tp", "gt_class": 0, "pred_class": 0,
                "gt_box": [0, 0, 1, 1], "pred_box": [0, 0, 1, 1],
                "iou": 0.9, "confidence": 0.9}
        (evidence / "cases.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
        result = workspace.tools()["trace_case"]["handler"]({
            "version": "W000", "case_id": "one.jpg:tp:0", "modules": ["layer"]})
        self.assertEqual(result["best_prediction"]["pred_class"], 0)
        probe = workspace.tools()["case_intervention"]["handler"]({
            "version": "W000", "case_id": "one.jpg:tp:0", "module": "layer",
            "intervention": {"op": "scale", "factor": 2.0}})
        self.assertIsNotNone(probe["before"])
        self.assertIsNotNone(probe["after"])

    def test_local_parent_delta_and_disabled_global_activation(self):
        workspace = ResearchWorkspace(
            self.adapter, root=self.root / "local-lab", images=self.adapter.images,
            metric_lookup=lambda version: (
                {"precision": 0.4, "recall": 0.5, "f1": 0.45, "map50": 0.2}
                if version == "W000" else None),
            allow_activate=False,
        )
        candidate = workspace.tools()["propose_scaled_tensor"]["handler"](
            {"parent": "W000", "name": "param:layer.weight", "factor": 2.0})
        result = workspace.tools()["evaluate_candidate"]["handler"](
            {"version": candidate["version"]})
        self.assertEqual(result["parent"], "W000")
        self.assertAlmostEqual(result["local_delta"]["precision"], 0.1)
        with self.assertRaises(APIError):
            workspace.tools()["activate_version"]["handler"](
                {"version": candidate["version"]})

    def test_intervention_tracks_anchor_when_topk_rows_reorder(self):
        workspace = ResearchWorkspace(
            self.adapter, root=self.root / "reordered", images=self.adapter.images)
        evidence = workspace.root / "evidence"
        evidence.mkdir()
        case = {"case_id": "one.jpg:tp:0", "image": "one.jpg", "error_type": "tp",
                "gt_class": 0, "pred_class": 0, "gt_box": [0, 0, 1, 1],
                "pred_box": [0, 0, 1, 1], "confidence": .9}
        (evidence / "cases.jsonl").write_text(json.dumps(case) + "\n")
        def forward(state, images, **kwargs):
            rows = [[0, 0, 1, 1, .9, 0], [2, 2, 3, 3, .8, 1]]
            ids = [{"anchor_index": 100}, {"anchor_index": 200}]
            if kwargs.get("interventions"):
                rows = [rows[1], [0, 0, 1, 1, .95, 0]]
                ids.reverse()
            return {"images": [{"predictions": rows, "candidate_identities": ids,
                                "captures": {}, "input_shape": [1, 3, 32, 32]}]}
        self.adapter.forward = forward
        result = workspace.case_intervention({
            "version": "W000", "case_id": case["case_id"], "module": "layer",
            "intervention": {"op": "scale", "factor": 2}})
        self.assertEqual(result["after"]["pred_index"], 1)
        self.assertEqual(result["tracking"]["mode"], "same_anchor_class")
        self.assertFalse(result["tracking"]["identity_ambiguous"])

    def test_fixed_manifest_uses_fixed_map50_95_baseline(self):
        class MapAdapter(FakeAdapter):
            def evaluate(self, path, *, limit=2, manifest=None, **kwargs):
                result = super().evaluate(path, limit=limit, manifest=manifest, **kwargs)
                result["metrics"]["map50_95"] = 0.5121142776897517
                return result

        adapter = MapAdapter(self.root / "map-adapter")
        manifest = self.root / "eval-fixed.json"
        manifest.write_text(json.dumps([f"img-{index}.jpg" for index in range(128)]),
                            encoding="utf-8")
        workspace = ResearchWorkspace(
            adapter, root=self.root / "map-lab", images=adapter.images,
            eval_manifest=manifest,
            metric_lookup=lambda version: (
                {"precision": 0.4, "recall": 0.5, "f1": 0.45, "map50": 0.2,
                 "map50_95": 0.5413281208977685,
                 "map50_95_128": 0.5120699658072562,
                 "map50_95_128_source": "fixed_128"}
                if version == "W000" else None),
            allow_activate=False,
        )
        candidate = workspace.tools()["propose_scaled_tensor"]["handler"](
            {"parent": "W000", "name": "param:layer.weight", "factor": 2.0})
        result = workspace.tools()["evaluate_candidate"]["handler"](
            {"version": candidate["version"]})
        self.assertEqual(result["local_baseline"]["map50_95"],
                         0.5120699658072562)
        self.assertEqual(result["local_baseline"]["map50_95_source"], "fixed_128")
        self.assertAlmostEqual(result["local_delta"]["map50_95"],
                               0.0000443118824955, places=10)

    def test_prediction_gate_blocks_evaluation_and_activation(self):
        store = PredictionStore(self.root / "predictions.sqlite3")
        workspace = ResearchWorkspace(
            self.adapter, root=self.root / "gate-lab", images=self.adapter.images,
            eval_baseline={"version": "W000", "precision": 0.4, "recall": 0.5,
                           "f1": 0.45, "map50": 0.2},
            prediction_store=store, require_prediction=True,
        )
        with self.assertRaises(APIError):
            workspace.tools()["evaluate_candidate"]["handler"]({"version": "W000"})
        workspace.tools()["freeze_prediction"]["handler"]({
            "version": "W000",
            "prediction": {"precision": {"direction": "up"},
                           "recall": {"direction": "flat"}},
        })
        result = workspace.tools()["evaluate_candidate"]["handler"]({"version": "W000"})
        self.assertTrue(result["prediction_comparison"]["fields"]["precision"]["direction_hit"])
        candidate = workspace.tools()["propose_scaled_tensor"]["handler"](
            {"parent": "W000", "name": "param:layer.weight", "factor": 2.0})
        with self.assertRaises(APIError):
            workspace.tools()["activate_version"]["handler"](
                {"version": candidate["version"]})
        workspace.tools()["freeze_prediction"]["handler"]({
            "version": candidate["version"],
            "prediction": {"precision": {"direction": "up"}},
        })
        workspace.tools()["evaluate_candidate"]["handler"]({"version": candidate["version"]})
        activated = workspace.tools()["activate_version"]["handler"](
            {"version": candidate["version"]})
        self.assertEqual(activated["active"], candidate["version"])

    def test_plain_npz_replacement_payload_is_accepted(self):
        path = self.root / "plain.npz"
        np.savez(path, **{"param:layer.weight": np.arange(12, dtype=np.float32).reshape(3, 4)})
        payload = self.workspace._replacement_payload(path)
        self.assertEqual(list(payload), ["param:layer.weight"])
        self.assertEqual(list(payload["param:layer.weight"].shape), [3, 4])
        self.assertEqual(payload["param:layer.weight"].dtype, torch.float32)

        bad = self.root / "bad.npz"
        np.savez(bad, **{"not_a_tensor_name": np.zeros(2, dtype=np.float32)})
        with self.assertRaises(APIError):
            self.workspace._replacement_payload(bad)

    def test_compare_candidate_errors_detects_class_and_localization_changes(self):
        def case(image, gt_index, error_type, gt_class, pred_class, iou, case_id):
            return {"image": image, "gt_index": gt_index, "error_type": error_type,
                    "gt_class": gt_class, "pred_class": pred_class, "iou": iou,
                    "pred_box": [0.0, 0.0, 10.0, 10.0], "case_id": case_id}

        parent = self.root / "parent.jsonl"
        candidate = self.root / "candidate.jsonl"
        parent_cases = [
            case("a.jpg", 0, "class_confusion_fn", 3, 1, 0.8, "p0"),
            case("a.jpg", 1, "tp", 2, 2, 0.6, "p1"),
            case("a.jpg", 2, "tp", 5, 5, 0.7, "p2"),
        ]
        candidate_cases = [
            case("a.jpg", 0, "tp", 3, 3, 0.9, "c0"),
            case("a.jpg", 1, "class_confusion_fn", 2, 4, 0.8, "c1"),
            case("a.jpg", 2, "tp", 5, 5, 0.9, "c2"),
        ]
        for path, rows in ((parent, parent_cases), (candidate, candidate_cases)):
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                            encoding="utf-8")

        def fake_build(limit, version=None, force=False):
            return {"images": 1, "by_type": {}, "cases_file":
                    str(parent if version == "W000" else candidate)}

        self.workspace.build_evidence = fake_build
        result = self.workspace.tools()["compare_candidate_errors"]["handler"](
            {"version": "W001", "parent": "W000"})
        self.assertEqual(result["recovered_fn"], 1)
        self.assertEqual(result["broken_tp"], 1)
        self.assertEqual(result["class_fixed"], 1)
        self.assertEqual(result["class_broken"], 1)
        self.assertEqual(result["localization_improved"], 1)

    def test_candidate_budget_blocks_before_writing(self):
        self.workspace.budget = type(self.workspace.budget)(
            self.root / "tiny-budget", {"forwards": 1, "evaluations": 1, "candidates": 1})
        self.workspace.tools()["propose_scaled_tensor"]["handler"](
            {"parent": "W000", "name": "param:layer.weight", "factor": 2.0})
        with self.assertRaises(BudgetExceeded):
            self.workspace.tools()["propose_scaled_tensor"]["handler"](
                {"parent": "W000", "name": "param:layer.weight", "factor": 3.0})
        self.assertFalse((self.adapter.registry_root / "versions" / "W002").exists())

    def _mock_program_sandbox(self):
        from lab.sandbox import LabSandbox
        sandbox = mock.Mock(spec=LabSandbox)
        sandbox.root = self.root / "mock-sandbox"
        sandbox.cpu_seconds = 150
        sandbox.memory_bytes = 1024 * 1024
        sandbox.file_bytes = 1024 * 1024
        sandbox.run.return_value = SimpleNamespace(
            exit_code=0, timed_out=False, seconds=0.0, stdout="2\n",
            program_sha256=hashlib.sha256(b"print(1 + 1)").hexdigest(), files=[])
        return sandbox

    def test_cpu_program_preserves_exhausted_forward_budget_on_resume(self):
        limits = {"forwards": 160, "programs": 200, "candidates": 48, "evaluations": 48}
        budget = Budget(self.root / "round-budget", limits)
        prior_used = {"forwards": 160, "programs": 3, "candidates": 5, "evaluations": 7}
        budget.precharge(prior_used, reason="existing round charges, including legacy programs")
        ledger = budget.root / "budget.jsonl"
        prior_ledger = ledger.read_bytes()
        sandbox = self._mock_program_sandbox()
        workspace = ResearchWorkspace(
            self.adapter, root=self.root / "resumed-lab", images=self.adapter.images,
            budget=Budget(budget.root, limits), sandbox=sandbox)
        with mock.patch.object(self.adapter, "forward", side_effect=AssertionError(
                "Real forward forbidden")), mock.patch.object(
                self.adapter, "evaluate", side_effect=AssertionError("Evaluation forbidden")):
            result = workspace.run_research_program({
                "version": "W000", "code": "print(1 + 1)"})
        self.assertTrue(result["program_succeeded"])
        sandbox.run.assert_called_once()
        used = {**prior_used, "programs": 4}
        self.assertEqual(workspace.budget.snapshot()["used"], used)
        self.assertEqual(Budget(budget.root, limits).snapshot()["used"], used)
        self.assertTrue(ledger.read_bytes().startswith(prior_ledger))
        self.assertEqual(workspace.journal.verify()[-1]["event"]["kind"], "program")

    def test_cpu_program_failures_keep_only_program_precharge(self):
        from lab.sandbox import SandboxError
        for failure in ("staging", "stage", "run", "exit", "timeout"):
            with self.subTest(failure=failure):
                sandbox = self._mock_program_sandbox()
                limits = {"forwards": 0, "programs": 2, "candidates": 48, "evaluations": 48}
                workspace = ResearchWorkspace(
                    self.adapter, root=self.root / ("failed-" + failure),
                    images=self.adapter.images, sandbox=sandbox, limits=limits)
                stage_error = OSError("synthetic staging failure") if failure == "staging" else None
                if failure in {"stage", "run"}:
                    getattr(sandbox, failure).side_effect = SandboxError("synthetic failure")
                if failure in {"exit", "timeout"}:
                    sandbox.run.return_value.exit_code = 1 if failure == "exit" else -9
                    sandbox.run.return_value.timed_out = failure == "timeout"
                with mock.patch.object(
                        workspace, "_staging_paths", wraps=workspace._staging_paths,
                        side_effect=stage_error), mock.patch.object(
                        self.adapter, "forward", side_effect=AssertionError("Forward forbidden")):
                    if failure in {"staging", "stage", "run"}:
                        expected = OSError if failure == "staging" else APIError
                        with self.assertRaises(expected):
                            workspace.run_research_program({
                                "version": "W000", "code": "print(1 + 1)"})
                    else:
                        result = workspace.run_research_program({
                            "version": "W000", "code": "print(1 + 1)"})
                        self.assertFalse(result["program_succeeded"])
                        self.assertEqual(result["timed_out"], failure == "timeout")
                self.assertEqual(Budget(workspace.budget.root, limits).snapshot()["used"],
                                 {"forwards": 0, "programs": 1,
                                  "candidates": 0, "evaluations": 0})

    def test_exhausted_program_budget_blocks_before_staging(self):
        sandbox = self._mock_program_sandbox()
        workspace = ResearchWorkspace(
            self.adapter, root=self.root / "no-programs", images=self.adapter.images,
            sandbox=sandbox,
            limits={"forwards": 160, "programs": 0, "candidates": 48, "evaluations": 48})
        before = workspace.budget.snapshot()
        with mock.patch.object(workspace, "_staging_paths") as stage:
            with self.assertRaises(BudgetExceeded):
                workspace.run_research_program({"version": "W000", "code": "print(1 + 1)"})
        stage.assert_not_called()
        sandbox.stage.assert_not_called()
        sandbox.run.assert_not_called()
        self.assertEqual(workspace.budget.snapshot(), before)

    def test_multimage_multimodule_forward_is_one_group(self):
        images = [self.root / ("image-" + str(index) + ".jpg") for index in range(4)]
        modules = ["model.1", "model.2", "model.3", "model.4"]
        workspace = ResearchWorkspace(
            self.adapter, root=self.root / "grouped-forward", images=images,
            allowed_captures=modules,
            limits={"forwards": 1, "programs": 200, "candidates": 48, "evaluations": 48})
        captures = {name: {"shape": [1], "mean": 0.0} for name in modules}
        fake_result = {
            "images": [{"input_shape": [1, 3, 32, 32], "predictions": [], "captures": captures}
                       for image in images], "captures": captures}
        arguments = {"version": "W000", "images": [image.name for image in images],
                     "capture": modules, "capture_inputs": modules, "mode": "raw"}
        with mock.patch.object(self.adapter, "forward", return_value=fake_result) as forward:
            result = workspace.forward_capture(arguments)
            forward.assert_called_once()
            self.assertEqual(forward.call_args.args[1], [image.resolve() for image in images])
            self.assertEqual(forward.call_args.kwargs["capture"], modules)
            self.assertEqual(forward.call_args.kwargs["capture_inputs"], modules)
            self.assertFalse(forward.call_args.kwargs["fused"])
            self.assertEqual(len(result["images"]), 4)
            self.assertEqual(workspace.budget.snapshot()["used"]["forwards"], 1)
            with self.assertRaises(BudgetExceeded):
                workspace.forward_capture(arguments)
            forward.assert_called_once()

    def test_failed_forward_keeps_precharge_on_resume(self):
        workspace = ResearchWorkspace(
            self.adapter, root=self.root / "failed-forward", images=self.adapter.images)
        with mock.patch.object(self.adapter, "forward", side_effect=RuntimeError("mock failure")):
            with self.assertRaisesRegex(RuntimeError, "mock failure"):
                workspace.forward_capture({"version": "W000", "image": "one.jpg"})
        used = Budget(workspace.budget.root, workspace.budget.limits).snapshot()["used"]
        self.assertEqual(used, {"forwards": 1, "evaluations": 0, "candidates": 0, "programs": 0})

    def test_forward_rejects_unapproved_image_and_capture(self):
        tools = self.workspace.tools()
        with self.assertRaises(ValueError):
            tools["forward_capture"]["handler"]({"version": "W000", "image": "other.jpg"})
        self.workspace.allowed_captures = {"model.1"}
        with self.assertRaises(ValueError):
            tools["forward_capture"]["handler"](
                {"version": "W000", "image": "one.jpg", "capture": ["model.7"]})
        result = tools["forward_capture"]["handler"](
            {"version": "W000", "image": "one.jpg", "capture": ["model.1"]})
        self.assertEqual(result["prediction_count"], 1)

    def test_scaling_rejects_nonfinite_and_noop(self):
        tools = self.workspace.tools()
        with self.assertRaises(ValueError):
            tools["propose_scaled_tensor"]["handler"](
                {"parent": "W000", "name": "param:layer.weight", "factor": 1.0})
        with self.assertRaises(ValueError):
            tools["propose_scaled_tensor"]["handler"](
                {"parent": "W000", "name": "param:layer.weight", "factor": float("inf")})

    @unittest.skipUnless(os.geteuid() == 0, "sandbox requires root")
    def test_program_runs_in_sandbox_and_submits_exact_replacements(self):
        from lab.sandbox import LabSandbox
        adapter = FakeAdapter(self.root / "sandbox-adapter")
        workspace = ResearchWorkspace(adapter, root=self.root / "sandbox-lab",
                                      images=adapter.images,
                                      sandbox=LabSandbox(self.root / "named", timeout=30))
        program = """
import sys
sys.path.insert(0, "/research")
from lab_api import load_state, save_replacements
print("uid", __import__("os").getuid())
state = load_state()
print("loaded", sorted(state))
save_replacements({"param:layer.weight": state["param:layer.weight"] * 3})
print("WROTE")
"""
        result = workspace.tools()["run_research_program"]["handler"](
            {"version": "W000", "code": program, "timeout": 30})
        self.assertEqual(result["exit_code"], 0, result["stdout"])
        self.assertIn("WROTE", result["stdout"])
        self.assertEqual(result["analysis_version"], "W000")
        submitted = workspace.tools()["submit_replacements"]["handler"](
            {"parent": "W000", "job_id": result["job_id"]})
        self.assertEqual(submitted["version"], "W001")
        self.assertEqual(submitted["changes"]["parameters"], ["param:layer.weight"])
        self.assertFalse(submitted["noop"])

    @unittest.skipUnless(os.geteuid() == 0, "sandbox requires root")
    def test_replacement_cannot_be_submitted_to_a_different_parent(self):
        from lab.sandbox import LabSandbox
        adapter = FakeAdapter(self.root / "binding-adapter")
        workspace = ResearchWorkspace(adapter, root=self.root / "binding-lab",
                                      images=adapter.images,
                                      sandbox=LabSandbox(self.root / "binding-ns", timeout=30))
        program = """
import sys
sys.path.insert(0, "/research")
from lab_api import load_state, save_replacements
state = load_state()
save_replacements({"param:layer.weight": state["param:layer.weight"] * 2})
"""
        result = workspace.tools()["run_research_program"]["handler"](
            {"version": "W000", "code": program, "timeout": 30})
        self.assertEqual(result["exit_code"], 0, result["stdout"])
        candidate = workspace.tools()["propose_scaled_tensor"]["handler"](
            {"parent": "W000", "name": "param:layer.bias", "factor": 2.0})
        with self.assertRaises(APIError):
            workspace.tools()["submit_replacements"]["handler"](
                {"parent": candidate["version"], "job_id": result["job_id"]})



    @unittest.skipUnless(os.geteuid() == 0, "sandbox requires root")
    def test_1x1_layout_restore_is_explicit_and_dry_run_first(self):
        from lab.sandbox import LabSandbox

        class ConvAdapter(FakeAdapter):
            def __init__(self, root):
                super().__init__(root)
                self._state = {
                    "param:layer.weight": torch.arange(
                        20 * 256, dtype=torch.float32).reshape(20, 256, 1, 1),
                    "param:layer.bias": torch.zeros(4),
                    "buffer:running": torch.ones(2),
                }

        adapter = ConvAdapter(self.root / "conv-adapter")
        workspace = ResearchWorkspace(
            adapter, root=self.root / "conv-lab", images=adapter.images,
            sandbox=LabSandbox(self.root / "conv-ns", timeout=30))
        program = """
import sys
sys.path.insert(0, "/research")
from lab_api import load_state, save_replacements
state = load_state()
save_replacements({"param:layer.weight":
                   state["param:layer.weight"].reshape(20, 256) * 2})
"""
        result = workspace.tools()["run_research_program"]["handler"](
            {"version": "W000", "code": program, "timeout": 30})
        self.assertEqual(result["exit_code"], 0, result["stdout"])
        dry = workspace.tools()["validate_replacement_archive"]["handler"](
            {"parent": "W000", "job_id": result["job_id"]})
        self.assertFalse(dry["valid"])
        self.assertEqual(dry["error"]["code"], "replacement_shape")
        self.assertIn("[20, 256]", dry["error"]["message"])
        self.assertIn("[20, 256, 1, 1]", dry["error"]["message"])
        submitted = workspace.tools()["submit_replacements"]["handler"](
            {"parent": "W000", "job_id": result["job_id"],
             "layout_conversions": {"param:layer.weight": "restore_1x1"}})
        self.assertEqual(submitted["version"], "W001")
        self.assertEqual(
            submitted["layout_conversions"]["param:layer.weight"]["to"],
            [20, 256, 1, 1])
        self.assertEqual(submitted["changes"]["parameters"], ["param:layer.weight"])


if __name__ == "__main__":
    unittest.main()
