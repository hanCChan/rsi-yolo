"""An experiment boundary, not an editing algorithm.

Independent upstream experiments bind all Detect parameters *and buffers* to
the original W000 bytes. Joint editing opens only after real evaluated edits
have covered both Backbone and Neck. No metric improvement is required.
"""

import re
from pathlib import Path

from astra_api.errors import APIError
from kernel import state as state_kernel
from kernel.common import atomic_json, read_json


def region(name):
    match = re.fullmatch(r"(?:param|buffer):model\.(\d+)\..+", name)
    if match is None:
        return "other"
    index = int(match[1])
    return ("backbone" if index <= 10 else "neck" if index <= 22
            else "head" if index == 23 else "other")


def bits_equal(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and state_kernel.tensor_bytes(left) == state_kernel.tensor_bytes(right))


class UpstreamPolicy:
    def __init__(self, root, reference, *, reference_version="W000", freeze_head=False,
                 independent_conv=False, evaluation_manifest_sha256=None, open_exploration=False):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.root / "upstream.json"
        self.reference = state_kernel.snapshot(reference)
        self.freeze_head = freeze_head
        self.independent_conv = independent_conv
        self.head = {key: value for key, value in self.reference.items()
                     if region(key) == "head"}
        if not self.head:
            raise ValueError("Expected the actual YOLO26 Detect module model.23")
        self.contract = {
            "reference_version": reference_version,
            "reference_state_sha256": state_kernel.state_hash(self.reference),
            "frozen_head_sha256": state_kernel.state_hash(self.head),
            "backbone_modules": [0, 10], "neck_modules": [11, 22],
            "detect_module": 23,
        }
        if open_exploration:
            if freeze_head or independent_conv:
                raise ValueError("Open layer exploration cannot freeze Detect or require independent regions")
            self.contract["open_exploration"] = True
        if independent_conv:
            self.contract.update(independent_conv=True,
                                 evaluation_manifest_sha256=evaluation_manifest_sha256)
        if not self.path.exists():
            atomic_json(self.path, {
                "contract": self.contract, "joint_open": bool(open_exploration),
                "evaluated": {"backbone": [], "neck": []},
            }, create=True)
        self.snapshot()

    def snapshot(self):
        value = read_json(self.path)
        if value.get("contract") != self.contract:
            raise ValueError("Upstream experiment reference changed on resume")
        if (type(value.get("joint_open")) is not bool
                or set(value.get("evaluated", {})) != {"backbone", "neck"}):
            raise ValueError("Invalid upstream experiment state")
        return value

    def validate(self, full, parent):
        value = self.snapshot()
        if set(full) != set(self.reference) or set(parent) != set(self.reference):
            raise APIError("edit_boundary", "Candidate changed the model tensor keyset")
        head = {key: full[key] for key in self.head}
        unchanged = all(bits_equal(full[key], self.head[key]) for key in self.head)
        if (not value["joint_open"] or self.freeze_head) and not unchanged:
            altered = [key for key in self.head if not bits_equal(full[key], self.head[key])]
            raise APIError(
                "head_frozen",
                "Independent upstream experiments freeze every Detect parameter and buffer "
                "against W000, not just the parent: " + ", ".join(altered[:4]),
            )
        changes = sorted(key for key in full if not bits_equal(full[key], parent[key]))
        changed_regions = sorted({region(key) for key in changes})
        if not value["joint_open"] and "other" in changed_regions:
            raise APIError("edit_boundary", "Upstream edits must belong to model.0 through model.22")
        if (self.independent_conv and not value["joint_open"]
                and state_kernel.state_hash(parent) != self.contract["reference_state_sha256"]):
            raise APIError("independent_required", "Independent experiments must use W000 as their parent")
        if (self.independent_conv and not value["joint_open"]
                and {"backbone", "neck"} <= set(changed_regions)):
            raise APIError(
                "independent_required",
                "First evaluate one W000-parent Backbone-only Conv edit and one Neck-only "
                "Conv edit on this round's fixed GPU set; then open joint editing.")
        return {
            **self.contract, "phase": "joint" if value["joint_open"] else "upstream",
            "head_unchanged": unchanged,
            "actual_head_sha256": state_kernel.state_hash(head),
            "changed_regions": changed_regions, "changed_keys": changes,
            "noop": not changes,
            **({"parent_is_reference": state_kernel.state_hash(parent) ==
                self.contract["reference_state_sha256"]} if self.independent_conv else {}),
        }

    def check_interventions(self, interventions):
        if self.snapshot()["joint_open"] and not self.freeze_head:
            return
        for name in interventions:
            match = re.match(r"model\.(\d+)(?:\.|$)", name)
            if match is None or int(match[1]) > 22:
                raise APIError(
                    "head_frozen",
                    "Temporary interventions must also stay upstream of Detect until "
                    "the Backbone and Neck experiments have been evaluated.",
                )

    def record_evaluation(self, version, proof, *, evaluation_set, device):
        """Called only after the host's real evaluator has returned successfully."""
        value = self.snapshot()
        if (proof.get("phase") != "upstream" or not proof.get("head_unchanged")
                or proof.get("noop")):
            return value
        if (not str(device).startswith("cuda")
                or not evaluation_set.get("fixed")
                or not evaluation_set.get("manifest_sha256")
                or int(evaluation_set.get("images", 0)) < 1):
            raise APIError("upstream_evaluation", "Coverage requires a real fixed-set GPU evaluation")
        if self.independent_conv:
            parts = proof.get("changed_regions", [])
            if (parts not in (["backbone"], ["neck"])
                    or not proof.get("parent_is_reference")
                    or not any(key.startswith("param:") and key.endswith(".conv.weight")
                               for key in proof.get("changed_keys", []))
                    or evaluation_set["manifest_sha256"] != self.contract["evaluation_manifest_sha256"]):
                return value
        for part in ("backbone", "neck"):
            if part in proof["changed_regions"] and not any(
                    row["version"] == version for row in value["evaluated"][part]):
                value["evaluated"][part].append({
                    "version": version, "evaluation_set": evaluation_set,
                    "head_sha256": proof["actual_head_sha256"], "device": str(device),
                })
        atomic_json(self.path, value)
        return value

    def open_joint(self):
        value = self.snapshot()
        missing = [part for part, trials in value["evaluated"].items() if not trials]
        if missing:
            raise APIError(
                "upstream_incomplete",
                "Joint editing is not open. Complete actual changed-weight GPU evaluations "
                "with frozen Head for: " + ", ".join(missing),
            )
        value["joint_open"] = True
        atomic_json(self.path, value)
        return value
