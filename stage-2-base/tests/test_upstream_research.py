"""Offline instrumentation checks; these are not Astra learning results."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from astra_api.errors import APIError
from kernel import state as state_kernel
from kernel.common import atomic_json, sha256_file
from lab.upstream import UpstreamPolicy, bits_equal, region
from lab.workspace import ResearchWorkspace
from test_lab_workspace import FakeAdapter


def reference():
    return {
        "param:model.0.conv.weight": torch.ones(2, 2),
        "param:model.15.conv.weight": torch.ones(2, 2),
        "param:model.23.one2one_cv3.0.2.weight": torch.ones(2, 2),
        "buffer:model.23.bn.running_mean": torch.zeros(2),
        "buffer:model.23.bn.num_batches_tracked": torch.tensor(0),
    }


def fixed_set():
    return {"fixed": True, "images": 3, "manifest_sha256": "1" * 64}


def test_fresh_open_exploration_allows_head_and_upstream(tmp_path):
    original = reference()
    policy = UpstreamPolicy(tmp_path, original, open_exploration=True)
    candidate = {key: value.clone() for key, value in original.items()}
    candidate["param:model.23.one2one_cv3.0.2.weight"] += 0.1
    candidate["param:model.0.conv.weight"] += 0.1
    proof = policy.validate(candidate, original)
    assert proof["changed_regions"] == ["backbone", "head"]
    assert not proof["head_unchanged"]
    policy.check_interventions({"model.23": {}})


def test_focused_round_has_no_repeated_breadth_gate():
    from lab.research_coverage import requirements_for
    assert requirements_for(SimpleNamespace(
        focused_round=True, research_set_setup="frozen.json")) == {}


def test_region_is_detect_not_yaml_head():
    assert region("param:model.10.cv.weight") == "backbone"
    assert region("buffer:model.11.bn.running_mean") == "neck"
    assert region("param:model.22.cv.weight") == "neck"
    assert region("buffer:model.23.bn.running_mean") == "head"
    assert region("param:model.230.weight") == "other"


def test_buffers_and_signed_zero_are_frozen_against_w000(tmp_path):
    original = reference()
    policy = UpstreamPolicy(tmp_path, original)
    for key, altered in [
        ("param:model.23.one2one_cv3.0.2.weight", torch.zeros(2, 2)),
        ("buffer:model.23.bn.running_mean", -torch.zeros(2)),
        ("buffer:model.23.bn.num_batches_tracked", torch.tensor(1)),
    ]:
        candidate = {**original, key: altered}
        with pytest.raises(APIError) as error:
            # Passing the same edited parent must not bypass the reference.
            policy.validate(candidate, candidate)
        assert error.value.code == "head_frozen"
    assert torch.equal(torch.zeros(2), -torch.zeros(2))
    assert not bits_equal(torch.zeros(2), -torch.zeros(2))


def test_joint_requires_real_evaluated_changes_in_both_regions(tmp_path):
    original = reference()
    policy = UpstreamPolicy(tmp_path, original)
    proof = policy.validate(original, original)
    policy.record_evaluation("W000", proof, evaluation_set=fixed_set(), device="cuda:3")
    with pytest.raises(APIError):
        policy.open_joint()
    for part, key, version in [
        ("backbone", "param:model.0.conv.weight", "W001"),
        ("neck", "param:model.15.conv.weight", "W002"),
    ]:
        candidate = {**original, key: torch.full((2, 2), 1.01)}
        proof = policy.validate(candidate, original)
        with pytest.raises(APIError):
            policy.record_evaluation(version, proof, evaluation_set=fixed_set(), device="cpu")
        assert not policy.snapshot()["evaluated"][part]
        policy.record_evaluation(version, proof, evaluation_set=fixed_set(), device="cuda:3")
        if part == "backbone":
            with pytest.raises(APIError):
                policy.open_joint()
    assert policy.open_joint()["joint_open"]
    candidate = {**original, "buffer:model.23.bn.running_mean": torch.ones(2)}
    assert policy.validate(candidate, original)["phase"] == "joint"
    assert UpstreamPolicy(tmp_path, original).snapshot()["joint_open"]


def test_temporary_head_intervention_is_also_blocked(tmp_path):
    policy = UpstreamPolicy(tmp_path, reference())
    policy.check_interventions({"model.10": {"op": "scale", "factor": 1.01}})
    policy.check_interventions({"model.22.cv": {"op": "scale", "factor": 1.01}})
    for name in ("model.23", "model.23.one2one_cv3.0.2", "model", "<root>"):
        with pytest.raises(APIError):
            policy.check_interventions({name: {"op": "scale", "factor": 1.01}})


def test_resume_cannot_change_reference(tmp_path):
    original = reference()
    UpstreamPolicy(tmp_path, original)
    with pytest.raises(ValueError):
        UpstreamPolicy(tmp_path, {
            **original, "param:model.0.conv.weight": torch.zeros(2, 2),
        })


class UpstreamAdapter(FakeAdapter):
    device = "cuda:3"

    def __init__(self, root):
        super().__init__(root)
        self._state = reference()

    def ensure_baseline(self):
        if (self.registry_root / "versions" / "W000").exists():
            return "W000"
        return self._registry.initialize(
            self._state,
            parameter_keys=[key for key in self._state if key.startswith("param:")],
            buffer_keys=[key for key in self._state if key.startswith("buffer:")],
        )


def workspace_fixture(tmp_path):
    adapter = UpstreamAdapter(tmp_path / "adapter")
    manifest = tmp_path / "eval.json"
    manifest.write_text(json.dumps(["one.jpg"]))
    policy = UpstreamPolicy(tmp_path / "policy", adapter._state)
    workspace = ResearchWorkspace(
        adapter, root=tmp_path / "lab", images=adapter.images,
        eval_manifest=manifest, upstream_policy=policy,
        sandbox=SimpleNamespace(root=tmp_path / "sandbox"),
    )
    return adapter, policy, workspace


def job_fixture(workspace, *, trials):
    job_id = "p-" + "a" * 16
    directory = workspace.sandbox.root / "jobs" / job_id
    (directory / "out").mkdir(parents=True)
    (directory / "work").mkdir()
    program = directory / "work" / "program.py"
    program.write_text("# synthetic archive fixture, not an Astra experiment\n")
    atomic_json(directory / "job.json", {
        "analysis_version": "W000",
        "state_sha256": workspace.adapter.registry().record("W000")["state_sha256"],
        "program_sha256": sha256_file(program), "exit_code": 0, "timed_out": False,
    })
    atomic_json(directory / "out" / "experiments.json", {"trials": trials})
    return job_id, directory


def test_workspace_scale_and_archive_paths_apply_same_head_boundary(tmp_path):
    adapter, policy, workspace = workspace_fixture(tmp_path)
    key = "param:model.23.one2one_cv3.0.2.weight"
    with pytest.raises(APIError) as error:
        workspace.propose_scaled_tensor({"parent": "W000", "name": key, "factor": 1.01})
    assert error.value.code == "head_frozen"
    job_id, directory = job_fixture(workspace, trials=[{"file": "head.npz"}])
    state_kernel.save_archive(directory / "out" / "head.npz", {key: torch.zeros(2, 2)})
    validation = workspace.validate_replacement_archive({
        "parent": "W000", "job_id": job_id, "file": "head.npz",
    })
    assert not validation["valid"]
    assert validation["error"]["code"] == "head_frozen"
    assert not (adapter.registry_root / "versions" / "W001").exists()


def test_batch_retains_failure_and_evaluates_multiple_archives_without_decisions(tmp_path):
    adapter, policy, workspace = workspace_fixture(tmp_path)
    job_id, directory = job_fixture(workspace, trials=[
        {"file": "bb.npz", "label": "backbone"},
        {"file": "missing.npz", "label": "retained failure"},
        {"file": "neck.npz", "label": "neck"},
        {"file": "head.npz", "label": "blocked head"},
    ])
    for filename, key in [
        ("bb.npz", "param:model.0.conv.weight"),
        ("neck.npz", "param:model.15.conv.weight"),
        ("head.npz", "param:model.23.one2one_cv3.0.2.weight"),
    ]:
        state_kernel.save_archive(directory / "out" / filename,
                                  {key: torch.full((2, 2), 1.01)})
    result = workspace.evaluate_experiment_batch({"job_id": job_id})
    assert [trial["ok"] for trial in result["trials"]] == [True, False, True, False]
    assert result["trials"][3]["error"]["code"] == "head_frozen"
    assert workspace.budget.snapshot()["used"]["evaluations"] == 2
    assert policy.snapshot()["evaluated"]["backbone"]
    assert policy.snapshot()["evaluated"]["neck"]
    assert not policy.snapshot()["joint_open"]
    before = workspace.budget.snapshot()
    assert workspace.evaluate_experiment_batch({"job_id": job_id}) == result
    assert workspace.budget.snapshot() == before
    assert workspace.open_joint_edits({})["joint_open"]


def test_batch_partial_state_fails_closed(tmp_path):
    adapter, policy, workspace = workspace_fixture(tmp_path)
    job_id, directory = job_fixture(workspace, trials=[{"file": "bb.npz"}])
    digest = sha256_file(directory / "out" / "experiments.json")
    atomic_json(directory / ("experiments-" + digest[:16] + ".json"),
                {"status": "running", "trials": []})
    with pytest.raises(APIError) as error:
        workspace.evaluate_experiment_batch({"job_id": job_id})
    assert error.value.code == "experiments_uncertain"
    assert workspace.budget.snapshot()["used"]["evaluations"] == 0


def test_strict_round_independent_conv_cannot_use_old_bn_or_chained_parent(tmp_path):
    original = reference()
    policy = UpstreamPolicy(tmp_path, original, independent_conv=True,
                            evaluation_manifest_sha256=fixed_set()["manifest_sha256"])
    backbone = {**original, "param:model.0.conv.weight": torch.full((2, 2), 1.01)}
    proof = policy.validate(backbone, original)
    policy.record_evaluation("W001", proof, evaluation_set=fixed_set(), device="cuda:3")
    neck = {**backbone, "param:model.15.conv.weight": torch.full((2, 2), 1.01)}
    with pytest.raises(APIError) as error:
        policy.validate(neck, backbone)
    assert error.value.code == "independent_required"
    with pytest.raises(APIError):
        policy.validate(neck, original)
    other_set = {**fixed_set(), "manifest_sha256": "2" * 64}
    neck_only = {**original, "param:model.15.conv.weight": torch.full((2, 2), 1.01)}
    neck_proof = policy.validate(neck_only, original)
    policy.record_evaluation("W002", neck_proof, evaluation_set=other_set, device="cuda:3")
    with pytest.raises(APIError):
        policy.open_joint()
    policy.record_evaluation("W002", neck_proof, evaluation_set=fixed_set(), device="cuda:3")
    assert policy.open_joint()["joint_open"]
    assert policy.validate(neck, backbone)["phase"] == "joint"


def test_public_program_path_runs_automatic_batch_after_success(tmp_path):
    adapter, policy, workspace = workspace_fixture(tmp_path)
    job_id, directory = job_fixture(workspace, trials=[{"file": "bb.npz"}])
    state_kernel.save_archive(
        directory / "out/bb.npz", {"param:model.0.conv.weight": torch.full((2, 2), 1.01)})
    workspace._run_research_program = lambda arguments, call_id=None: {
        "job_id": job_id, "exit_code": 0}
    value = workspace.run_research_program({
        "version": "W000", "code": "synthetic", "experiments_file": "experiments.json"})
    assert value["experiments"]["status"] == "complete"
    assert value["experiments"]["trials"][0]["ok"]
    assert workspace.budget.snapshot()["used"]["evaluations"] == 1
