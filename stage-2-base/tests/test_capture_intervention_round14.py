"""Offline interface regressions; synthetic tensors are not research evidence."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from adapters.tensors import activation_replacement, inference_precision, numeric_intervention
from adapters.yolo26 import Yolo26Adapter
from astra_api.errors import APIError
from astra_api.schema import check_schema, validate
from kernel import state as state_kernel
from kernel.common import sha256_file, read_json
from kernel.common import atomic_json
from lab.captures import CaptureStore
from lab.sandbox import _LAB_API
from lab.workspace import ResearchWorkspace
from fakes import FakeAdapter
from ultralytics.nn.modules.head import Detect


class Owner(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.act = act

    def forward(self, value):
        return self.act(value.clone())


class SharedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        act = nn.SiLU(inplace=True)
        self.a, self.b = Owner(act), Owner(act)

    def forward(self, value):
        return self.a(value) + self.b(value + 1) + self.a(value + 2)


class ToyHead(nn.Module):
    get_topk_index = Detect.get_topk_index
    postprocess = Detect.postprocess
    nc, max_det, export, agnostic_nms = 2, 2, False, False

    def __init__(self):
        super().__init__()
        self.register_buffer("stride", torch.tensor([8.]))

    def forward(self, value):
        scores = torch.stack((value[:, 0].flatten(1), -value[:, 0].flatten(1)), 1)
        boxes = torch.arange(scores.shape[-1]).float().repeat(1, 4, 1)
        rows = self.postprocess(torch.cat((boxes, scores.sigmoid()), 1).permute(0, 2, 1))
        return rows, {"one2one": {"scores": scores, "boxes": boxes, "feats": [value]}}


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList([SharedBlock(), ToyHead()])

    def forward(self, value):
        return self.model[1](self.model[0](value))


@pytest.fixture
def toy(tmp_path):
    image = tmp_path / "toy.jpg"
    assert cv2.imwrite(str(image), np.zeros((4, 4, 3), dtype=np.uint8))
    adapter = Yolo26Adapter.__new__(Yolo26Adapter)
    adapter.device, adapter.use_gpu = "cpu", False
    adapter._model = ToyModel()
    used = []

    def model_copy(*args, **kwargs):
        model = deepcopy(adapter._model)
        used.append(model)
        return model
    adapter._inference_model = model_copy
    adapter._preprocess = lambda image: torch.linspace(-1, 1, 48).reshape(1, 3, 4, 4)
    return adapter, image, used


def assert_no_hooks(model):
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_shared_aliases_and_repeated_calls_do_not_overwrite(toy, tmp_path):
    adapter, image, used = toy
    result = adapter.forward({}, [image], capture=["model.0.a.act", "model.0.b.act"],
                             capture_inputs=["model.0.a.act"], save_dir=tmp_path / "captures")
    captures = result["captures"]
    assert set(captures) == {"model.0.a.act", "model.0.a.act[call=1]", "model.0.b.act",
                             "model.0.a.act[input]", "model.0.a.act[call=1][input]"}
    before = np.load(captures["model.0.a.act[input]"]["artifact"])
    after = np.load(captures["model.0.a.act"]["artifact"])
    np.testing.assert_array_equal(before, adapter._preprocess(None).numpy())
    np.testing.assert_allclose(after, torch.nn.functional.silu(torch.from_numpy(before)).numpy())
    assert captures["model.0.b.act"]["module"] == "model.0.b.act"
    assert captures["model.0.a.act[call=1]"]["invocation"] == 1
    assert_no_hooks(used[-1])
    assert_no_hooks(adapter._model)


def test_intervention_targets_only_requested_branch_and_call(toy):
    adapter, image, used = toy
    calls = []
    result = adapter.forward({}, [image], interventions={
        "model.0.a.act[call=1]": lambda value: calls.append(value.clone()) or value * 0},
        capture=["model.0.a.act", "model.0.b.act"])
    assert len(calls) == 1
    assert result["captures"]["model.0.a.act"]["l2"] > 0
    assert result["captures"]["model.0.a.act[call=1]"]["l2"] == 0
    assert result["captures"]["model.0.b.act"]["l2"] > 0
    assert_no_hooks(used[-1])


@pytest.mark.parametrize("target", ["model.0.a.act", "model.0.a.act[call=9]"])
def test_ambiguous_or_missing_invocation_fails_and_rolls_back(toy, target):
    adapter, image, used = toy
    with pytest.raises(APIError) as error:
        adapter.forward({}, [image], interventions={target: {"op": "zero"}})
    assert error.value.code == "capture_execution_failed"
    assert_no_hooks(used[-1])
    assert_no_hooks(adapter._model)


def test_capture_budget_error_rolls_back_hooks(toy):
    adapter, image, used = toy
    with pytest.raises(APIError):
        adapter.forward({}, [image], capture=["model.0.a.act"], max_capture_bytes=1)
    assert_no_hooks(used[-1])


def test_unqualified_and_qualified_capture_collision_rejected(toy):
    adapter, image, _ = toy
    with pytest.raises(ValueError):
        adapter.forward({}, [image], capture=["model.0.a.act", "model.0.a.act[call=1]"])


def test_candidate_identity_uses_real_probability_topk(toy):
    adapter, _, _ = toy
    head = adapter._model.model[-1]
    # Saturated sigmoid ties are absent in the raw logits.
    scores = torch.tensor([[[30., 50., 40., 60.], [-30., -50., -40., -60.]]])
    preds = {"one2one": {"scores": scores, "feats": [torch.zeros(1, 3, 1, 4)]}}
    _, _, indices = head.get_topk_index(scores.sigmoid().permute(0, 2, 1), 2)
    ids = adapter._candidate_identities(adapter._model, preds)
    assert [item["anchor_index"] for item in ids] == indices.flatten().tolist()
    supplied = torch.tensor([[[3], [0]]])
    ids = adapter._candidate_identities(adapter._model, preds, supplied)
    assert [item["anchor_index"] for item in ids] == [3, 0]


def test_decoder_uses_actual_complete_head_and_restores_caches():
    namespace = {}
    exec(_LAB_API, namespace)
    head = Detect(nc=2, reg_max=1, end2end=True, ch=(8, 8))
    head.stride = torch.tensor([8., 16.])
    head.max_det, head.agnostic_nms = 3, False
    features = [torch.zeros(1, 8, 2, 2), torch.zeros(1, 8, 1, 1)]
    boxes, logits = torch.ones(1, 4, 5), torch.arange(10).float().reshape(1, 2, 5)
    expected = head._inference({"boxes": boxes, "scores": logits, "feats": features})
    expected = head.postprocess(expected.permute(0, 2, 1))
    old = head.shape, head.anchors, head.strides
    decoded = namespace["decode_captured_head"](head, boxes, logits, features)
    assert torch.equal(decoded["returned"], expected)
    assert decoded["coordinate_space"] == "letterboxed_input_xyxy"
    assert (head.shape, head.anchors, head.strides) == old
    with pytest.raises(ValueError):
        namespace["decode_captured_head"](head, boxes, logits, features[:1])


def test_p94_archived_dense_decode_retains_original_tolerances():
    root = Path(__file__).resolve().parents[1]
    research = root / (
        "traffic-research/traffic-sol-14/workspace/sandbox/jobs/"
        "p-2b7fb5e893271a6c/research")
    if not (research / "model.pt").is_file():
        pytest.skip("Optional historical P94 artifacts are not installed")
    records = {item["id"]: item for item in json.loads(
        (research / "captures/index.json").read_text())}
    cls = records["c-c7093c4e3c7103eecb1bc039650b7f54"]
    reg = records["c-e6a379998bf533837c9e9252bd816aa1"]
    image = "20260814600229ra00000234.jpg"
    assert cls["version"] == reg["version"] == "W088"
    assert cls["state_sha256"] == reg["state_sha256"]

    def load(record, slot):
        item, = [item for item in record["files"]
                 if item["image"] == image and item["module_slot"] == slot]
        path = research / "captures" / record["id"] / item["name"]
        assert sha256_file(path) == item["sha256"]
        return torch.from_numpy(np.load(path, allow_pickle=False))

    features = [load(reg, f"model.23[input][{level}]") for level in range(3)]
    boxes = torch.cat([load(reg, f"model.23.one2one_cv2.{level}").flatten(2)
                       for level in range(3)], 2)
    logits = torch.cat([load(cls, f"model.23.one2one_cv3.{level}.2").flatten(2)
                        for level in range(3)], 2)
    model = torch.load(research / "model.pt", map_location="cpu", weights_only=False)["model"]
    head = model.float().eval().model[-1]
    head.max_det, head.agnostic_nms = 300, False
    namespace = {}
    exec(_LAB_API, namespace)
    returned = namespace["decode_captured_head"](head, boxes, logits, features)["returned"]
    expected = load(reg, "model.23")
    # CPU/GPU sigmoid is not bitwise-identical. These are the original saved
    # 1e-4 input-pixel and 1e-6 probability tolerances, not relaxed assertions.
    assert (returned[..., :4] - expected[..., :4]).abs().max() <= 1e-4
    assert (returned[..., 4] - expected[..., 4]).abs().max() <= 1e-6
    assert torch.equal(returned[..., 5], expected[..., 5])


def test_real_inference_fails_closed_without_cuda(toy):
    adapter, image, _ = toy
    with pytest.raises(ValueError, match="CUDA"):
        Yolo26Adapter._inference_model(adapter, {})
    with pytest.raises(ValueError, match="CUDA"):
        adapter.evaluate(image)


def test_exact_replacement_and_scoped_restoration_suppression():
    value = torch.ones(1, 3, 4, 4)
    donor = torch.full_like(value, 7)
    spec = {"channels": [1], "region": [1, 1, 3, 3]}
    restored = activation_replacement(donor, spec)(value)
    assert torch.equal(value, torch.ones_like(value))
    assert torch.all(restored[:, 1, 1:3, 1:3] == 7)
    assert torch.all(restored[:, [0, 2]] == 1)
    suppressed = numeric_intervention({"op": "suppress", **spec})(value)
    assert torch.all(suppressed[:, 1, 1:3, 1:3] == 0)
    for bad in (donor.double(), donor[:, :1], donor * float("nan")):
        with pytest.raises(ValueError):
            activation_replacement(bad, {})(value)
    for bad in ({"region": [0, 0, 9, 9]}, {"channels": [1, 1]}):
        with pytest.raises(ValueError):
            numeric_intervention({"op": "zero", **bad})(value)


def test_fp32_is_opt_in_and_flags_restore_after_error():
    old = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    with pytest.raises(RuntimeError):
        with inference_precision("fp32") as metadata:
            assert metadata["cudnn_allow_tf32"] is False
            assert metadata["matmul_allow_tf32"] is False
            raise RuntimeError("synthetic hook failure")
    assert old == (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    with inference_precision() as metadata:
        assert metadata["cudnn_allow_tf32"] == old[0]


@pytest.fixture
def workspace(tmp_path):
    adapter = FakeAdapter(tmp_path / "adapter")
    adapter.device = "cuda:test"  # Offline fake; never performs real inference.
    adapter.input_tensor = lambda image: torch.zeros(1, 3, 32, 32)
    store = CaptureStore(tmp_path / "captures", adapter.images)
    workspace = ResearchWorkspace(adapter, root=tmp_path / "workspace",
                                  images=adapter.images, capture_store=store)
    case = {"case_id": "one.jpg:tp:g0:p0", "image": "one.jpg", "error_type": "tp",
            "gt_class": 0, "pred_class": 0, "gt_box": [0, 0, 1, 1],
            "pred_box": [0, 0, 1, 1]}
    workspace._cases = Mock(return_value=[case])
    calls = []

    def forward(state, images, **kwargs):
        calls.append(kwargs)
        value = torch.ones(1, 2, 4, 4)
        if kwargs.get("interventions"):
            value = next(iter(kwargs["interventions"].values()))(value)
        return {"images": [{"path": str(images[0]), "input_shape": [1, 3, 32, 32],
                            "predictions": [[0, 0, 1, 1, float(value.mean()), 0]],
                            "captures": {}}], "precision": {"math_mode": kwargs.get("math_mode", "runtime")}}
    adapter.forward = forward
    incoming = store.root / "incoming"
    incoming.mkdir()
    path = incoming / "activation.npy"
    np.save(path, np.full((1, 2, 4, 4), 2, dtype=np.float32))
    result = {"images": [{"path": str(adapter.images[0]), "height": 4, "width": 4,
                         "input_shape": [1, 3, 32, 32], "captures": {
                             "layer": {"artifact": str(path), "shape": [1, 2, 4, 4],
                                       "dtype": "float32", "module": "layer", "invocation": 0}}}]}
    record = store.register(result, "W000", state_kernel.state_hash(adapter._state), "raw")
    return workspace, case, record, calls


def test_schema_forwarding_and_same_version_case_resolution(workspace):
    ws, case, record, calls = workspace
    schema = ws.tools()["case_intervention"]["schema"]["properties"]
    assert {"invocation", "math_mode"} <= set(schema)
    intervention_schema = schema["intervention"]
    assert intervention_schema["additionalProperties"] is False
    assert "path" not in intervention_schema["properties"]
    for tool in ws.tools().values():
        check_schema(tool["schema"])
    with pytest.raises(APIError):
        validate({"op": "replace", "path": "/tmp/arbitrary.npy"}, intervention_schema)
    result = ws.case_intervention({
        "version": "W000", "case_id": case["case_id"], "module": "layer", "invocation": 0,
        "mode": "raw", "math_mode": "runtime",
        "intervention": {"op": "restore", "capture_id": record["id"], "module_slot": "layer"}})
    ws._cases.assert_called_once_with("W000")
    assert list(calls[1]["interventions"]) == ["layer[call=0]"]
    assert calls[0]["math_mode"] == calls[1]["math_mode"] == "runtime"
    assert result["downstream_predictions"]["after"][0][4] == 2
    assert result["replacement_bindings"]["layer[call=0]"]["source_version"] == "W000"


@pytest.mark.parametrize("change", [
    {"path": "/tmp/untrusted.npy"}, {"source_version": "W001"},
    {"module_slot": "layer[input]"}, {"module_slot": "other"},
])
def test_replacement_donor_mismatch_rejected_before_forward(workspace, change):
    ws, case, record, calls = workspace
    with pytest.raises((ValueError, APIError)):
        ws.case_intervention({
            "version": "W000", "case_id": case["case_id"], "module": "layer", "mode": "raw",
            "intervention": {"op": "replace", "capture_id": record["id"],
                             "module_slot": "layer", **change}})
    assert not calls


def test_paired_case_cannot_silently_change_version(workspace):
    ws, _, _, _ = workspace
    with pytest.raises(APIError) as error:
        ws._case_by_id("paired:W001:case", "W000")
    assert error.value.code == "case_version_mismatch"


def test_explicit_historical_donor_stays_bound_to_source_version(workspace):
    ws, case, record, calls = workspace
    # A different analysis version, with a separately resolved historical donor.
    ws._state = Mock(return_value=ws.adapter._state)
    result = ws.case_intervention({
        "version": "W001", "case_id": case["case_id"], "module": "layer", "mode": "raw",
        "intervention": {"op": "restore", "source_version": "W000",
                         "capture_id": record["id"], "module_slot": "layer"}})
    ws._cases.assert_called_once_with("W001")
    assert result["version"] == "W001"
    assert result["replacement_bindings"]["layer"]["source_version"] == "W000"
    assert calls[1]["interventions"]["layer"](torch.ones(1, 2, 4, 4)).mean() == 2


def test_donor_precision_is_not_silently_substituted(workspace):
    ws, case, record, calls = workspace
    with pytest.raises(ValueError, match="math_mode"):
        ws.case_intervention({
            "version": "W000", "case_id": case["case_id"], "module": "layer", "mode": "raw",
            "math_mode": "fp32", "intervention": {
                "op": "restore", "capture_id": record["id"], "module_slot": "layer"}})
    assert not calls


@pytest.mark.parametrize("op,params,expected", [
    ("scale", {"factor": 0}, 0),
    ("add", {"value": 3}, 4),
    ("clamp", {"min": 4, "max": 5}, 4),
])
def test_numeric_operations_respect_channel_and_region_scope(op, params, expected):
    value = torch.ones(1, 3, 4, 4)
    spec = {"op": op, **params, "channels": [1], "region": [1, 1, 3, 3]}
    result = numeric_intervention(spec)(value)
    assert torch.all(result[:, 1, 1:3, 1:3] == expected)
    assert torch.all(result[:, [0, 2]] == 1)
    assert torch.all(result[:, 1, 0, :] == 1)
    assert torch.all(value == 1)
    with pytest.raises(ValueError):
        numeric_intervention({**spec, "channels": [99]})(value)


def test_forward_capture_checks_donor_input_shape_before_inference(workspace):
    ws, _, record, calls = workspace
    ws.adapter.input_tensor = lambda image: torch.zeros(1, 3, 64, 64)
    with pytest.raises(ValueError, match="preprocessing shape"):
        ws.forward_capture({
            "version": "W000", "image": ws.images[0].name, "mode": "raw",
            "interventions": {"layer": {"op": "restore", "capture_id": record["id"],
                                        "module_slot": "layer"}}})
    assert not calls


def test_cross_version_replace_requires_restore_operation(workspace):
    ws, case, record, calls = workspace
    ws._state = Mock(return_value=ws.adapter._state)
    with pytest.raises(ValueError, match="use restore"):
        ws.case_intervention({
            "version": "W001", "case_id": case["case_id"], "module": "layer", "mode": "raw",
            "intervention": {"op": "replace", "source_version": "W000",
                             "capture_id": record["id"], "module_slot": "layer"}})
    assert not calls


def test_capture_store_checks_exact_invocation_and_state(workspace):
    ws, _, record, _ = workspace
    kwargs = {"image": ws.images[0], "version": "W000",
              "state_sha256": state_kernel.state_hash(ws.adapter._state),
              "mode": "raw", "module": "layer"}
    for change in ({"invocation": 1}, {"state_sha256": "0" * 64},
                   {"mode": "fused"}, {"math_mode": "fp32"}):
        with pytest.raises(ValueError):
            ws.capture_store.replacement(record["id"], record["files"][0]["name"],
                                         **{**kwargs, **change})


@pytest.mark.skipif(os.environ.get("RSI_ROUND14_GPU_REGRESSION") != "1",
                    reason="explicit opt-in, one historical authorized image only")
def test_historical_gpu_capture_restore_and_suppress(tmp_path):
    """Engineering regression only; no evaluations, registry writes or research proof."""
    capacity = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"
    ], text=True)
    assert any(line.split(",")[0].strip() == "3" and int(line.split(",")[1]) > 8192
               for line in capacity.splitlines())
    root = Path(__file__).resolve().parents[1]
    historical = root / "traffic-research/traffic-sol-14/workspace"
    source = historical / "staging/model-5d332956418d59a3.pt"
    archive = historical / "staging/state-8a7c1cbb2d3814e2.npz"
    image = root.parent / "datasets/images/val_coco_part_4/20260814601156ra00000017.jpg"
    assert sha256_file(image) == "22996460eb18758c69cf749a18a266f95e3d7acdacea586bdbd83f620ccb309a"
    original_files = {path: sha256_file(path) for path in (source, archive, image)}
    adapter = Yolo26Adapter(source, registry_root=tmp_path / "unused-registry")
    adapter.device, adapter.use_gpu = "cuda:3", True
    parent = adapter.state()
    edited = state_kernel.load_archive(archive)
    assert state_kernel.state_hash(parent) == "5d332956418d59a3533002e1480135b3cc50b46b989c01a87d43684feafb5b68"
    assert state_kernel.state_hash(edited) == "8a7c1cbb2d3814e28502c65d7c7fbdef4296f7e0634d577c780b246b17b56341"
    used = []
    original_builder = adapter._inference_model

    def builder(*args, **kwargs):
        model = original_builder(*args, **kwargs)
        used.append(model)
        return model
    adapter._inference_model = builder
    act = "model.23.one2one_cv3.1.0.0.act"
    baseline = adapter.forward(parent, [image], fused=False, capture=["model.19"],
                               save_dir=tmp_path / "baseline")
    candidate = adapter.forward(edited, [image], fused=False,
                                capture=["model.19", act, "model.23.one2one_cv3.1.0.1.act"],
                                capture_inputs=[act], save_dir=tmp_path / "candidate")
    # The two shared SiLU aliases are captured at their own active owners.
    assert act in candidate["captures"]
    assert "model.23.one2one_cv3.1.0.1.act" in candidate["captures"]
    donor = torch.from_numpy(np.load(candidate["captures"]["model.19"]["artifact"]))
    old = torch.from_numpy(np.load(baseline["captures"]["model.19"]["artifact"]))
    identity = adapter.forward(edited, [image], fused=False,
                               interventions={"model.19[call=0]": activation_replacement(donor, {})})
    assert identity["images"][0]["predictions"] == candidate["images"][0]["predictions"]
    restored = adapter.forward(edited, [image], fused=False,
                               interventions={"model.19[call=0]": activation_replacement(old, {})})
    assert restored["images"][0]["predictions"] != candidate["images"][0]["predictions"]
    suppressed = adapter.forward(edited, [image], fused=False,
                                 interventions={"model.19[call=0]": {"op": "suppress"}})
    assert suppressed["images"][0]["predictions"] != candidate["images"][0]["predictions"]
    with pytest.raises(APIError) as failure:
        adapter.forward(edited, [image], fused=False,
                        interventions={"model.19[call=99]": {"op": "zero"}})
    assert failure.value.code == "capture_execution_failed"
    for model in used:
        assert_no_hooks(model)
    assert_no_hooks(adapter._model)
    assert not adapter.registry_root.exists()
    assert original_files == {path: sha256_file(path) for path in original_files}
    report = {"gpu": "cuda:3", "image": image.name, "real_forward_calls": 6,
           "identity_replacement_bitwise_predictions": True,
           "restoration_changed_predictions": True, "suppression_changed_predictions": True,
           "hooks_removed_after_success_and_failure": True, "historical_files_unchanged": True,
           "parent_state_sha256": state_kernel.state_hash(parent),
           "edited_state_sha256": state_kernel.state_hash(edited),
           "api_calls": 0, "candidate_evaluations": 0,
           "note": "Single-image interface regression; not a scientific improvement result."}
    atomic_json(tmp_path / "gpu-intervention-acceptance.json", report, create=True)
    print(report)


@pytest.mark.skipif(os.environ.get("RSI_ROUND14_GPU_REGRESSION") != "1",
                    reason="explicit opt-in, saved tensor arithmetic only")
def test_saved_affine_residual_is_tf32_not_a_relaxed_tolerance(tmp_path):
    root = Path(__file__).resolve().parents[1]
    job = root / "traffic-research/traffic-sol-14/workspace/sandbox/jobs/p-56d102805d2603a6"
    audit = read_json(job / "out/affine-audit.json")
    weights = torch.from_numpy(np.load(job / "out/weight.npy", allow_pickle=False))
    bias = torch.from_numpy(np.load(job / "out/bias.npy", allow_pickle=False))
    integration = read_json(root / "splits/traffic-research-1024-v1/manifest.json")["integration"]
    names = read_json(integration["research_manifest"])
    images = [root.parent / "datasets/images/val_coco_part_4" / name for name in names]
    store = CaptureStore(root / "traffic-research/traffic-w000-01/captures", images)
    capture_id = audit["capture_ids"]["W000"]
    record = store.select([capture_id])[0]
    assert record["version"] == "W000"
    assert record["state_sha256"] == "5d332956418d59a3533002e1480135b3cc50b46b989c01a87d43684feafb5b68"
    def tensor(slot):
        item = next(row for row in record["files"]
                    if row["module_slot"] == slot and row["image"] == audit["image"])
        return torch.from_numpy(np.load(Path(record["root"]) / item["name"], allow_pickle=False))
    inputs = tensor("model.23.one2one_cv3.0.2[input]")
    saved = tensor("model.23.one2one_cv3.0.2")
    original_flags = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    protected = {path: sha256_file(path) for path in (
        job / "job.json", job / "out/affine-audit.json", job / "out/weight.npy",
        job / "out/bias.npy", job / "out/_source.py")}
    with torch.inference_mode():
        cpu = torch.nn.functional.conv2d(inputs, weights, bias)
        gpu_args = [value.to("cuda:3") for value in (inputs, weights, bias)]
        try:
            torch.backends.cudnn.allow_tf32 = True
            tf32 = torch.nn.functional.conv2d(*gpu_args).cpu()
            with inference_precision("fp32"):
                fp32 = torch.nn.functional.conv2d(*gpu_args).cpu()
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = original_flags
    residuals = {
        "cpu_vs_saved": float((cpu - saved).abs().max()),
        "tf32_vs_saved": float((tf32 - saved).abs().max()),
        "fp32_vs_cpu": float((fp32 - cpu).abs().max()),
    }
    assert residuals["tf32_vs_saved"] == 0.0
    assert residuals["cpu_vs_saved"] > 1e-4
    assert residuals["fp32_vs_cpu"] <= 1e-4
    assert all(sha256_file(path) == digest for path, digest in protected.items())
    report = {"passed": True, "gpu": "cuda:3", "saved_job": job.name,
              "threshold_unchanged": 1e-4, "residuals": residuals, "api_calls": 0,
              "detector_forwards": 0, "historical_files_unchanged": True,
              "scope": "One archived affine computation; not all-network parity."}
    atomic_json(tmp_path / "affine-parity-acceptance.json", report, create=True)
    print(report)


@pytest.mark.skipif(os.environ.get("RSI_ROUND14_GPU_REGRESSION") != "1",
                    reason="explicit opt-in, public GPU tool on one authorized image")
def test_real_case_intervention_returns_frozen_object_feedback(tmp_path):
    root = Path(__file__).resolve().parents[1]
    asset = root / "traffic-research/traffic-w000-01"
    ledger = root / ".runtime/api-rsi-v1/ducc_cli/requests.sqlite3"
    source = root.parent / "checkpoint/last.pt"
    integration = read_json(root / "splits/traffic-research-1024-v1/manifest.json")["integration"]
    image_name = "20260814601156ra00000017.jpg"
    assert image_name in read_json(integration["research_manifest"])
    image = root.parent / "datasets/images/val_coco_part_4" / image_name
    protected = {path: sha256_file(path) for path in (
        ledger, source, asset / "registry/versions/W000/record.json",
        asset / "experience/data_programs.sqlite3", asset / "experience/knowledge.sqlite3")}
    adapter = Yolo26Adapter(source, registry_root=asset / "registry")
    adapter.device, adapter.use_gpu = "cuda:3", True
    store = CaptureStore(tmp_path / "captures", [image])
    ws = ResearchWorkspace(adapter, root=tmp_path / "workspace", images=[image],
                           capture_store=store, business_profile=read_json(integration["profile"]),
                           allow_activate=False)
    from lab.evidence import cases
    from astra_api.schema import validate
    saved_cases = [row for row in cases(Path(integration["evidence_dir"]) / "cases.jsonl")
                   if row["image"] == image_name]
    assert saved_cases
    ws._cases_cache["W000"] = saved_cases
    capture = ws.forward_capture({"version": "W000", "image": image_name,
                                  "capture": ["model.19"], "mode": "raw"})
    donor = capture["capture_artifacts"]
    base = {"version": "W000", "case_id": saved_cases[0]["case_id"],
            "module": "model.19", "invocation": 0, "mode": "raw"}
    restore = {**base, "intervention": {"op": "restore", "capture_id": donor["capture_id"],
                                       "module_slot": "model.19"}}
    validate(restore, ws.tools()["case_intervention"]["schema"])
    restored = ws.case_intervention(restore)
    assert restored["downstream_predictions"]["before"] == restored["downstream_predictions"]["after"]
    feedback = restored["object_feedback"]
    assert [feedback[key] for key in ("repaired_fn", "broken_tp", "new_fp", "removed_fp")] == [0, 0, 0, 0]
    assert feedback["business_before"] == feedback["business_after"]
    suppressed = ws.case_intervention({**base, "intervention": {"op": "suppress"}})
    assert suppressed["object_feedback"]["sha256"]
    assert suppressed["downstream_predictions"]["before"] != suppressed["downstream_predictions"]["after"]
    assert all(sha256_file(path) == digest for path, digest in protected.items())
    report = {"passed": True, "gpu": "cuda:3", "image": image_name, "detector_forwards": 5,
              "same_capture_restoration_bitwise_predictions": True,
              "restoration_object_changes": [0, 0, 0, 0],
              "suppression_object_changes": [suppressed["object_feedback"][key]
                                           for key in ("repaired_fn", "broken_tp", "new_fp", "removed_fp")],
              "candidate_identity_tracking": restored["tracking"],
              "api_calls": 0, "candidate_evaluations": 0, "protected_files_unchanged": True,
              "note": "Public GPU tool and frozen per-object feedback verified; no new scientific candidate."}
    atomic_json(tmp_path / "case-intervention-acceptance.json", report, create=True)
    print(report)
