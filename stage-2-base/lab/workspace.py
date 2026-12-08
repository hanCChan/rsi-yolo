"""Host-side research tools exposed to Astra through the action protocol.

Every heavy operation is precharged against a host budget. Tensors returned to
the model are deliberately bounded; full arrays stay in host files. Candidate
edits are exact replacements validated against W000 before they enter the DAG.
"""

import secrets
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from kernel import state as state_kernel
from kernel.budget import Budget
from kernel.common import Journal, atomic_json, canonical_json, read_json, sha256_file
from astra_api.errors import APIError
from . import evidence as evidence_lib
from .sandbox import LabSandbox, SandboxError

MAX_SLICE_VALUES = 512
MAX_LIST_ENTRIES = 200
MAX_CAPTURE_MODULES = 4
MAX_PROGRAM_STDOUT = 8192
ACTIVATION_INTERVENTION_SCHEMA = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["scale", "add", "zero", "suppress", "clamp",
                                        "replace", "restore"]},
        "factor": {"type": "number"}, "value": {"type": "number"},
        "min": {"type": "number"}, "max": {"type": "number"},
        "capture_id": {"type": "string"},
        "module_slot": {"type": "string"},
        "source_version": {"type": "string"},
        "channels": {"type": "array", "items": {"type": "integer", "minimum": 0},
                     "minItems": 1},
        "region": {"type": "array", "items": {"type": "integer", "minimum": 0},
                   "minItems": 4, "maxItems": 4},
    },
    "required": ["op"], "additionalProperties": False,
    "description": "replace/restore requires capture_id and module_slot. "
                   "channels must be distinct. Conditional requirements are checked by the host.",
}


class ResearchWorkspace:
    def __init__(self, adapter, *, root=None, limits=None, images=None,
                 allowed_captures=None, eval_limit=2, sandbox=None,
                 eval_manifest=None, eval_baseline=None, budget=None, journal=None,
                 broker=None, prediction_store=None, require_prediction=False,
                 working_version=None, evidence_version=None, metric_lookup=None,
                 allow_activate=True, data_view=None, data_programs=None,
                 provenance=None, prediction_author="astra",
                 upstream_policy=None, capture_store=None, business_profile=None,
                 program_image_limit=None, research_requirements=None,
                 prior_fit_groups=None):
        self.adapter = adapter
        self.root = Path(root or (adapter.registry_root.parent / "lab")).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.budget = budget or Budget(self.root / "budget", limits or {
            "forwards": 80, "evaluations": 24, "candidates": 40, "programs": 20,
        })
        self.journal = journal or Journal(self.root / "journal.jsonl")
        self.images = [Path(path).resolve() for path in (images or [])]
        self.allowed_captures = set(allowed_captures or [])
        self.eval_limit = int(eval_limit)
        self.sandbox = sandbox
        self.eval_manifest = Path(eval_manifest).resolve() if eval_manifest else None
        if self.eval_manifest is not None:
            if not self.eval_manifest.is_file():
                raise ValueError("Evaluation manifest does not exist")
            import json as _json
            names = _json.loads(self.eval_manifest.read_text(encoding="utf-8"))
            if (not isinstance(names, list) or not names
                    or not all(isinstance(name, str) for name in names)):
                raise ValueError("Evaluation manifest must be a non-empty JSON list of names")
            if len(names) != len(set(names)):
                raise ValueError("Evaluation manifest contains duplicate names")
            self.eval_manifest_sha256 = sha256_file(self.eval_manifest)
            self.eval_manifest_images = len(names)
            # A fixed evaluation set is only comparable when every candidate sees
            # exactly the same images. Ignore smaller ad-hoc limits.
            self.eval_limit = len(names)
        else:
            self.eval_manifest_sha256 = None
            self.eval_manifest_images = None
        self.eval_baseline = dict(eval_baseline) if eval_baseline else None
        self.broker = broker
        self.prediction_store = prediction_store
        self.require_prediction = bool(require_prediction)
        self.metric_lookup = metric_lookup
        self.allow_activate = bool(allow_activate)
        self.data_view = dict(data_view) if data_view else None
        self.data_programs = data_programs
        self.provenance = dict(provenance or {})
        self.prediction_author = str(prediction_author or "astra")
        self.upstream_policy = upstream_policy
        self.capture_store = capture_store
        self.business_profile = business_profile
        self.program_image_limit = program_image_limit
        self.research_requirements = dict(research_requirements or {})
        self.prior_fit_groups = set(prior_fit_groups or [])
        self.baseline = adapter.ensure_baseline()
        if adapter.registry().active is None:
            adapter.registry().activate(self.baseline)
        self.working_version = working_version or self.baseline
        self.evidence_version = evidence_version or self.working_version
        self._resolved = {}
        self._staging = {}
        self._cases_cache = {}

    # ---------- tools ----------

    def tools(self):
        return {
            "list_research_images": {
                "description": "List approved research images and their GT/prediction case counts.",
                "schema": {"type": "object", "properties": {
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                }, "additionalProperties": False},
                "handler": self.list_research_images,
            },
            "list_cases": {
                "description": "Page through real per-object errors; select version. With change, page saved paired feedback using prediction_status change_groups; read_case returns the full before/after pair.",
                "schema": {"type": "object", "properties": {
                    "error_type": {"type": "string"},
                    "version": {"type": "string"},
                    "change": {"type": "string"},
                    "image": {"type": "string"},
                    "gt_class": {"type": "integer", "minimum": 0},
                    "pred_class": {"type": "integer", "minimum": 0},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                }, "additionalProperties": False},
                "handler": self.list_cases,
            },
            "read_case": {
                "description": "Read one full evidence record, or a paired case_id from prediction_status/list_cases with the selected version, including before/after GT and prediction boxes.",
                "schema": {"type": "object", "properties": {"case_id": {"type": "string"},
                           "version": {"type": "string"}, "change": {"type": "string"}},
                           "required": ["case_id"], "additionalProperties": False},
                "handler": self.read_case,
            },
            "view_case_image": {
                "description": ("Send the real authorized photograph and a GT/prediction "
                                "target crop as native JPEG images on the next Astra "
                                "request. With capture_ids and feature_modules, instead send "
                                "a GT-overlay and same-image shared-scale channel-energy "
                                "comparison from existing verified captures, with raw map files "
                                "and source/state hashes; no new inference."),
                "schema": {"type": "object", "properties": {
                    "case_id": {"type": "string"},
                    "capture_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
                    "feature_modules": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
                    "feature_channels": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1, "maxItems": 16},
                    "version": {"type": "string"},
                }, "required": ["case_id"], "additionalProperties": False},
                "handler": self.view_case_image,
            },
            "compare_candidate_errors": {
                "description": "Compare per-object behavior of a candidate against a parent: recovered FN, broken TP, FP changes, class and localization changes.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "parent": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 128},
                }, "required": ["version"], "additionalProperties": False},
                "handler": self.compare_candidate_errors,
            },
            "inspect_model": {
                "description": "Return architecture, head, tensor counts and the real inference path.",
                "schema": {"type": "object", "properties": {}, "additionalProperties": False},
                "handler": self.inspect_model,
            },
            "list_state": {
                "description": "Page through parameters/buffers with shape, dtype and inference relevance.",
                "schema": {"type": "object", "properties": {
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIST_ENTRIES},
                    "role": {"type": "string", "enum": ["all", "param", "buffer"]},
                }, "additionalProperties": False},
                "handler": self.list_state,
            },
            "tensor_info": {
                "description": "Shape, dtype and current statistics of one exact tensor.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"}, "name": {"type": "string"},
                }, "required": ["version", "name"], "additionalProperties": False},
                "handler": self.tensor_info,
            },
            "read_tensor": {
                "description": "Read a bounded slice of one tensor, flattened in row-major order.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"}, "name": {"type": "string"},
                    "start": {"type": "integer", "minimum": 0},
                    "count": {"type": "integer", "minimum": 1, "maximum": MAX_SLICE_VALUES},
                }, "required": ["version", "name"], "additionalProperties": False},
                "handler": self.read_tensor,
            },
            "forward_capture": {
                "description": "Run real inference on approved images, capture module inputs/outputs and apply temporary numeric interventions.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "image": {"type": "string"},
                    "images": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "capture": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "capture_inputs": {"type": "array", "items": {"type": "string"},
                                       "maxItems": 4},
                    "interventions": {"type": "object"},
                    "mode": {"type": "string", "enum": ["fused", "raw"]},
                    "math_mode": {"type": "string", "enum": ["runtime", "fp32"]},
                }, "required": ["version"], "additionalProperties": False},
                "handler": self.forward_capture,
            },
            "trace_case": {
                "description": "Link one real GT/FP/FN case to internal module captures in a single forward pass. Returns the case, module summaries and the best matching prediction.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "case_id": {"type": "string"},
                    "modules": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "mode": {"type": "string", "enum": ["fused", "raw"]},
                    "math_mode": {"type": "string", "enum": ["runtime", "fp32"]},
                }, "required": ["version", "case_id", "modules"], "additionalProperties": False},
                "handler": self.trace_case,
            },
            "case_intervention": {
                "description": "GPU counterfactual on one module output and zero-based invocation. replace/restore requires capture_id and module_slot from a registered same-image capture; source_version must match that capture (may be a historical restoration donor). No raw path. region=[y1,x1,y2,x2] and channels optionally select feature cells. Returns downstream predictions; no permanent edit.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "case_id": {"type": "string"},
                    "module": {"type": "string"},
                    "intervention": ACTIVATION_INTERVENTION_SCHEMA,
                    "mode": {"type": "string", "enum": ["fused", "raw"]},
                    "invocation": {"type": "integer", "minimum": 0},
                    "math_mode": {"type": "string", "enum": ["runtime", "fp32"]},
                }, "required": ["version", "case_id", "module", "intervention"],
                "additionalProperties": False},
                "handler": self.case_intervention,
            },
            "propose_scaled_tensor": {
                "description": "Create an exact candidate by multiplying one tensor by a finite factor. This is a primitive, not a prescribed method.",
                "schema": {"type": "object", "properties": {
                    "parent": {"type": "string"}, "name": {"type": "string"},
                    "factor": {"type": "number"},
                }, "required": ["parent", "name", "factor"], "additionalProperties": False},
                "handler": self.propose_scaled_tensor,
            },
            "run_research_program": {
                "description": "Execute an isolated Python research program against one exact model version. Selected data programs are mounted read-only under /research/data_programs.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "code": {"type": "string", "maxLength": 65536},
                    "timeout": {"type": "integer", "minimum": 1, "maximum": 180},
                    "data_program_ids": {"type": "array",
                                         "items": {"type": "integer", "minimum": 1},
                                         "maxItems": 8},
                    "capture_ids": {"type": "array", "items": {"type": "string"},
                                    "maxItems": 8},
                    "experiments_file": {"type": "string"},
                    "images": {"type": "array", "items": {"type": "string"},
                               "maxItems": 128},
                }, "required": ["version", "code"], "additionalProperties": False},
                "handler": self.run_research_program,
            },
            "submit_replacements": {
                "description": "Validate an exact replacement archive produced by a research program and commit it as a candidate version.",
                "schema": {"type": "object", "properties": {
                    "parent": {"type": "string"}, "job_id": {"type": "string"},
                    "file": {"type": "string"},
                    "layout_conversions": {
                        "type": "array",
                        "items": {"type": "object", "properties": {
                            "tensor": {"type": "string"},
                            "mode": {"type": "string", "enum": ["restore_1x1"]},
                        }, "required": ["tensor", "mode"],
                            "additionalProperties": False},
                    },
                }, "required": ["parent", "job_id"], "additionalProperties": False},
                "handler": self.submit_replacements,
            },
            "validate_replacement_archive": {
                "description": ("Dry-run a replacement archive: report exact tensor key, "
                                "shape, dtype and binding mismatches without committing "
                                "or precharging a candidate. Use layout_conversions only "
                                "for an explicit 1x1-convolution [out,in] -> [out,in,1,1] "
                                "restoration."),
                "schema": {"type": "object", "properties": {
                    "parent": {"type": "string"}, "job_id": {"type": "string"},
                    "file": {"type": "string"},
                    "layout_conversions": {
                        "type": "array",
                        "items": {"type": "object", "properties": {
                            "tensor": {"type": "string"},
                            "mode": {"type": "string", "enum": ["restore_1x1"]},
                        }, "required": ["tensor", "mode"],
                            "additionalProperties": False},
                    },
                }, "required": ["parent", "job_id"], "additionalProperties": False},
                "handler": self.validate_replacement_archive,
            },
            "evaluate_candidate": {
                "description": "Export one version and run the frozen P/R evaluator on the fixed development evaluation set. Metric deltas are relative to W000 on exactly the same images.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 512},
                }, "required": ["version"], "additionalProperties": False},
                "handler": self.evaluate_candidate,
            },
            "compare_versions": {
                "description": "Compare exact tensors between two versions without changing either.",
                "schema": {"type": "object", "properties": {
                    "left": {"type": "string"}, "right": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                }, "required": ["left", "right"], "additionalProperties": False},
                "handler": self.compare_versions,
            },
            "activate_version": {
                "description": "Point the active marker at a verified version; this is also rollback.",
                "schema": {"type": "object", "properties": {"version": {"type": "string"}},
                           "required": ["version"], "additionalProperties": False},
                "handler": self.activate_version,
            },
            "freeze_prediction": {
                "description": "Freeze a testable prediction for a candidate before observing its metrics. Required before evaluation in RSI mode.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "prediction": {"type": "object"},
                }, "required": ["version", "prediction"], "additionalProperties": False},
                "handler": self.freeze_prediction,
            },
            "prediction_status": {
                "description": "Read frozen predictions and existing evaluation business/object_feedback plus change-group case refs. Use list_cases(version, change, offset, limit) and read_case(version, case_id) for full saved pairs; no inference. Scope selects pre-registration authors.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "scope": {"type": "string", "enum": ["main", "independent", "all"]},
                    "author": {"type": "string"},
                }, "required": ["version"], "additionalProperties": False},
                "handler": self.prediction_status,
            },
            "freeze_independent_prediction": {
                "description": "Pre-register this researcher's own prediction for a candidate without overwriting the creator's prediction. Must be called before the creator's evaluation to count as independent.",
                "schema": {"type": "object", "properties": {
                    "version": {"type": "string"},
                    "prediction": {"type": "object"},
                }, "required": ["version", "prediction"], "additionalProperties": False},
                "handler": self.freeze_independent_prediction,
            },
            "read_program_log": {
                "description": "Read a bounded page of the full stdout/stderr log of a previous research program job.",
                "schema": {"type": "object", "properties": {
                    "job_id": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                }, "required": ["job_id"], "additionalProperties": False},
                "handler": self.read_program_log,
            },
            "history": {
                "description": "List verified version records and recent journal events.",
                "schema": {"type": "object", "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                }, "additionalProperties": False},
                "handler": self.history,
            },
            "evaluate_experiment_batch": {
                "description": ("Run an Astra-authored experiment manifest from a completed "
                                "program: submit and GPU-evaluate up to 16 archives against "
                                "that program's parent; retain failures as well as successes. "
                                "No per-trial model decision is needed."),
                "schema": {"type": "object", "properties": {
                    "job_id": {"type": "string"}, "file": {"type": "string"},
                }, "required": ["job_id"], "additionalProperties": False},
                "handler": self.evaluate_experiment_batch,
            },
            "list_captures": {
                "description": "List registered numerical captures; pass capture_ids to a CPU research program to load their full arrays.",
                "schema": {"type": "object", "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                }, "additionalProperties": False},
                "handler": self.list_captures,
            },
            "open_joint_edits": {
                "description": ("Open joint multi-layer edits after actual fixed-set GPU "
                                "weight experiments have covered both Backbone and Neck "
                                "with every Head parameter/buffer bit-identical to W000."),
                "schema": {"type": "object", "properties": {},
                           "additionalProperties": False},
                "handler": self.open_joint_edits,
            },
        }

    # ---------- state observation ----------

    def _evidence_dir(self, version=None):
        version = version or self.evidence_version
        return (self.root / "evidence" if version == self.baseline
                else self.root / "evidence" / version)

    def build_evidence(self, limit=None, *, version=None, force=False):
        version = version or self.evidence_version
        images = self.images[:limit] if limit else self.images
        output = self._evidence_dir(version)
        summary = evidence_lib.build(self.adapter, images, output,
                                     version=version, force=force)
        self._cases_cache.pop(version, None)
        return summary

    def _evidence_manifest(self, version=None):
        path = self._evidence_dir(version) / "manifest.json"
        return read_json(path) if path.is_file() else None

    def _cases(self, version=None):
        version = version or self.evidence_version
        self.adapter.registry().metadata(version)
        if version not in self._cases_cache:
            path = self._evidence_dir(version) / "cases.jsonl"
            if not path.is_file() and version != self.evidence_version:
                raise ValueError("No saved case evidence for requested version")
            self._cases_cache[version] = (evidence_lib.cases(path)
                                          if path.is_file() else [])
        cases = self._cases_cache[version]
        if self.data_view:
            kinds = set(self.data_view.get("error_types") or [])
            classes = set(self.data_view.get("classes") or [])
            if kinds:
                cases = [case for case in cases if case["error_type"] in kinds]
            if classes:
                cases = [case for case in cases
                         if case.get("gt_class") in classes
                         or case.get("pred_class") in classes]
        return cases

    def list_research_images(self, arguments, *, call_id=None):
        path = self._evidence_dir() / "images.json"
        rows = read_json(path) if path.is_file() else [
            {"image": image.name} for image in self.images]
        offset = int(arguments.get("offset", 0))
        limit = min(int(arguments.get("limit", 64)), 200)
        self._record("sample_query", {"images": [row["image"] for row in rows[offset:offset + limit]]})
        return {"images": rows[offset:offset + limit], "total": len(rows),
                "offset": offset, "evidence": self._evidence_manifest(),
                "working_version": self.working_version,
                "data_view": self.data_view,
                "note": "Research set only; no holdout is exposed."}

    def list_cases(self, arguments, *, call_id=None):
        if "version" in arguments:
            self._feedback_version(arguments["version"])
        if arguments.get("change"):
            rows = self._feedback_rows(arguments.get("version") or self.evidence_version)
            rows = [row for row in rows if row["change"] == arguments["change"]]
            if arguments.get("image"):
                rows = [row for row in rows if row["image"] == arguments["image"]]
            for field in ("gt_class", "pred_class"):
                if arguments.get(field) is not None:
                    rows = [row for row in rows if any(
                        (row.get(side) or {}).get(field) == arguments[field]
                        for side in ("before", "after"))]
            offset = max(0, int(arguments.get("offset", 0)))
            limit = max(1, min(int(arguments.get("limit", 20)), 100))
            page = rows[offset:offset + limit]
            return {"version": arguments.get("version") or self.evidence_version,
                    "total": len(rows), "offset": offset, "returned": len(page),
                    "cases": [self._feedback_ref(row) for row in page],
                    "next_offset": offset + len(page) if offset + len(page) < len(rows) else None}
        cases = self._cases(arguments.get("version"))
        error_type = arguments.get("error_type")
        image = arguments.get("image")
        if error_type:
            cases = [case for case in cases if case["error_type"] == error_type]
        if image:
            cases = [case for case in cases if case["image"] == image]
        for field in ("gt_class", "pred_class"):
            if arguments.get(field) is not None:
                cases = [case for case in cases if case.get(field) == arguments[field]]
        offset = int(arguments.get("offset", 0))
        limit = min(int(arguments.get("limit", 20)), 100)
        page = cases[offset:offset + limit]
        self._record("sample_query", {"images": sorted({case["image"] for case in page})})
        summaries = [{
            "case_id": case["case_id"], "image": case["image"],
            "error_type": case["error_type"], "gt_class": case["gt_class"],
            "pred_class": case["pred_class"], "confidence": case["confidence"],
            "iou": case["iou"],
        } for case in page]
        return {"total": len(cases), "offset": offset, "returned": len(summaries),
                "cases": summaries}

    def read_case(self, arguments, *, call_id=None):
        if "version" in arguments:
            self._feedback_version(arguments["version"])
        case_id = arguments.get("case_id")
        if arguments.get("change") or str(case_id).startswith("paired:"):
            parts = str(case_id).split(":")
            paired_version = parts[1] if len(parts) == 3 else None
            if paired_version and arguments.get("version") not in (None, paired_version):
                raise APIError("case_version_mismatch", "Paired case ID does not match requested version; correct arguments.")
            for row in self._feedback_rows(
                    arguments.get("version") or paired_version or self.evidence_version):
                if row["case_id"] == case_id and (
                        not arguments.get("change") or row["change"] == arguments["change"]):
                    return row
            raise ValueError("Unknown paired case_id for selected version/change")
        for case in self._cases(arguments.get("version")):
            if case["case_id"] == case_id:
                self._record("sample_query", {"images": [case["image"]]})
                return case
        raise ValueError("Unknown case_id")

    def view_case_image(self, arguments, *, call_id=None):
        import base64
        import cv2
        if str(arguments["case_id"]).startswith("paired:"):
            paired = self.read_case({"case_id": arguments["case_id"],
                                     "version": arguments.get("version", self.evidence_version)})
            case = dict(paired.get("after") or paired.get("before"))
            case["case_id"] = arguments["case_id"]
        else:
            case = self._case_by_id(arguments["case_id"], arguments.get("version"))
        path = self._approved_image(case["image"])
        image = cv2.imread(str(path))
        if image is None:
            raise APIError("unreadable_image", "Authorized image could not be decoded")
        height, width = image.shape[:2]
        source_sha = sha256_file(path)
        box = case.get("gt_box") or case.get("pred_box")
        crop_box = None
        sources = [("Full real photograph (unannotated)", image)]
        if box is not None:
            x1, y1, x2, y2 = [float(value) for value in box]
            pad = max(8, 0.2 * max(x2 - x1, y2 - y1))
            crop_box = [max(0, int(x1 - pad)), max(0, int(y1 - pad)),
                        min(width, int(np.ceil(x2 + pad))),
                        min(height, int(np.ceil(y2 + pad)))]
            left, top, right, bottom = crop_box
            if right > left and bottom > top:
                sources.append(("Unannotated target crop; original pixel xyxy="
                                + str(crop_box), image[top:bottom, left:right]))
        attachments = []
        feature_report = None
        if arguments.get("capture_ids"):
            from .feature_views import paired_feature_view
            if self.capture_store is None:
                raise APIError("capture_unavailable", "No capture store for this research workspace")
            sheet, feature_report = paired_feature_view(
                self.capture_store, arguments["capture_ids"], path, case,
                arguments.get("feature_modules", []),
                self.root / "feature-views" / ("v-" + secrets.token_hex(8)),
                arguments.get("feature_channels"))
            annotated = image.copy()
            if box is not None:
                x1, y1, x2, y2 = [int(round(value)) for value in box]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
            sources = [("Real image with target GT/prediction box", annotated),
                       ("Same-module shared-scale channel energy; not semantic or causal evidence", sheet)]
        for label, pixels in sources:
            ratio = min(1.0, 512 / max(pixels.shape[:2]))
            if ratio < 1:
                pixels = cv2.resize(pixels, (max(1, round(pixels.shape[1] * ratio)),
                                            max(1, round(pixels.shape[0] * ratio))))
            success, jpeg = cv2.imencode(".jpg", pixels,
                                       [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            if not success:
                raise APIError("image_encoding", "Could not encode the authorized image")
            if jpeg.nbytes > 120000:
                raise APIError("image_too_large", "Encoded image exceeds the native attachment budget")
            attachments.append({
                "caption": f"{case['case_id']} / {case['image']}: {label}",
                "media_type": "image/jpeg",
                "data": base64.b64encode(jpeg.tobytes()).decode("ascii"),
                "display_shape": list(pixels.shape),
            })
        self._record("image_view", {"case_id": case["case_id"], "image": case["image"],
                                    "source_sha256": source_sha, "crop_xyxy": crop_box})
        return {"case_id": case["case_id"], "image": case["image"],
                "source_sha256": source_sha, "original_shape": [height, width],
                "crop_xyxy": crop_box, "native_images": attachments,
                "feature_view": feature_report,
                "note": "Real image pixels are attached natively, not a generated diagram."}

    def compare_candidate_errors(self, arguments, *, call_id=None):
        version = arguments["version"]
        self._require_prediction(version)
        parent = arguments.get("parent", self.working_version)
        limit = min(int(arguments.get("limit", len(self.images))), 128)
        self.budget.precharge({"evaluations": 2}, reason=f"delta {parent}->{version}")
        parent_summary = self.build_evidence(limit, version=parent)
        candidate_summary = self.build_evidence(limit, version=version)
        parent_cases = evidence_lib.cases(parent_summary["cases_file"])
        candidate_cases = evidence_lib.cases(candidate_summary["cases_file"])

        def index(cases):
            by_gt, fps = {}, set()
            for case in cases:
                if case["gt_index"] is not None:
                    by_gt[(case["image"], case["gt_index"])] = case
                else:
                    key = (case["image"], case["pred_class"],
                           tuple(round(value, 1) for value in case["pred_box"]))
                    fps.add(key)
            return by_gt, fps

        old_gt, old_fp = index(parent_cases)
        new_gt, new_fp = index(candidate_cases)

        def object_state(case):
            """Correct TP, a wrong-class box over the same GT, or no detection."""
            if case["error_type"] == "tp":
                return "tp"
            if (float(case.get("iou") or 0.0) >= 0.5
                    and case.get("pred_class") is not None
                    and int(case["pred_class"]) != int(case["gt_class"])):
                return "wrong_class"
            return "miss"

        recovered, broken, class_fixed, class_broken = [], [], [], []
        localization_improved, localization_degraded = [], []
        for key in sorted(set(old_gt) & set(new_gt)):
            old, new = old_gt[key], new_gt[key]
            old_state, new_state = object_state(old), object_state(new)
            if old_state != "tp" and new_state == "tp":
                recovered.append(old["case_id"])
            if old_state == "tp" and new_state != "tp":
                broken.append(old["case_id"])
            if old_state == "wrong_class" and new_state == "tp":
                class_fixed.append(old["case_id"])
            if old_state == "tp" and new_state == "wrong_class":
                class_broken.append(old["case_id"])
            if old_state == "tp" and new_state == "tp":
                if new["iou"] > old["iou"] + 0.05:
                    localization_improved.append(old["case_id"])
                elif new["iou"] < old["iou"] - 0.05:
                    localization_degraded.append(old["case_id"])
        removed_fp = sorted(old_fp - new_fp)
        new_fp_keys = sorted(new_fp - old_fp)
        result = {
            "parent": parent, "version": version,
            "images": parent_summary["images"],
            "parent_counts": parent_summary["by_type"],
            "candidate_counts": candidate_summary["by_type"],
            "recovered_fn": len(recovered), "broken_tp": len(broken),
            "class_fixed": len(class_fixed), "class_broken": len(class_broken),
            "localization_improved": len(localization_improved),
            "localization_degraded": len(localization_degraded),
            "removed_fp": len(removed_fp), "new_fp": len(new_fp_keys),
            "examples": {
                "recovered_fn": recovered[:10], "broken_tp": broken[:10],
                "class_fixed": class_fixed[:10], "class_broken": class_broken[:10],
                "localization_improved": localization_improved[:10],
                "localization_degraded": localization_degraded[:10],
                "removed_fp": removed_fp[:10], "new_fp": new_fp_keys[:10],
            },
            "note": ("Matched by image and GT index. recovered_fn/broken_tp are state "
                     "changes; class_fixed/class_broken use the nearest prediction class "
                     "at IoU >= 0.5 and are subsets where applicable. FP changes use "
                     "rounded boxes. This is research-set behavior, not the official metric."),
        }
        self._record("candidate_delta", {key: result[key] for key in
                                         ("parent", "version", "recovered_fn", "broken_tp",
                                          "removed_fp", "new_fp")})
        return result

    def inspect_model(self, arguments, *, call_id=None):
        info = self.adapter.inspect()
        # The full named_modules tree is large (hundreds of entries). Keep only
        # top-level blocks in the context; exact tensor names remain available
        # through list_state/tensor_info, and source through research programs.
        top_modules = [module for module in info["modules"]
                       if module["name"].count(".") <= 1]
        return {
            "adapter": info["adapter"], "source_sha256": info["source"]["sha256"],
            "end2end": info["end2end"], "fused": info["fused"], "counts": info["counts"],
            "head": info["head"], "input": info["input"],
            "architecture_sha256": info["architecture_sha256"],
            "state_sha256": info["state_sha256"], "module_count": len(info["modules"]),
            "modules": top_modules,
            "modules_omitted": max(0, len(info["modules"]) - len(top_modules)),
            "state_count": len(info["state"]),
            "note": "Top-level modules only; use list_state/tensor_info for exact names.",
        }

    def _entries(self):
        return self.adapter.inspect()["state"]

    def _state(self, version):
        """Cache a few exact resolved states; callers never mutate them."""
        if version not in self._resolved:
            if len(self._resolved) >= 3:
                self._resolved.pop(next(iter(self._resolved)))
            self._resolved[version] = self.adapter.read(version)
        return self._resolved[version]

    def _check_tensor(self, version, name):
        if not isinstance(name, str) or not (name.startswith("param:")
                                             or name.startswith("buffer:")):
            raise ValueError("Tensor name must start with 'param:' or 'buffer:'")
        tensors = self._state(version)
        if name not in tensors:
            raise ValueError("Unknown tensor for this version")
        return tensors[name]

    def list_state(self, arguments, *, call_id=None):
        offset = int(arguments.get("offset", 0))
        limit = min(int(arguments.get("limit", 50)), MAX_LIST_ENTRIES)
        role = arguments.get("role", "all")
        entries = self._entries()
        if role == "param":
            entries = [entry for entry in entries if entry["name"].startswith("param:")]
        elif role == "buffer":
            entries = [entry for entry in entries if entry["name"].startswith("buffer:")]
        page = entries[offset:offset + limit]
        # Keep the index compact: full per-tensor statistics come from
        # tensor_info/read_tensor, not from paging over hundreds of entries.
        compact = []
        for entry in page:
            row = {key: entry[key] for key in
                   ("name", "shape", "dtype", "elements", "inference_relevant")}
            if not entry.get("inference_relevant", True):
                row["reason"] = entry.get("reason")
            compact.append(row)
        return {"total": len(entries), "offset": offset, "returned": len(compact),
                "entries": compact}

    def tensor_info(self, arguments, *, call_id=None):
        tensor = self._check_tensor(arguments["version"], arguments["name"])
        flat = tensor.detach().float().reshape(-1)
        finite = torch.isfinite(flat)
        clean = flat[finite]
        return {
            "name": arguments["name"], "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "elements": int(tensor.numel()), "nonfinite": int((~finite).sum()),
            "mean": float(clean.mean()) if clean.numel() else None,
            "std": float(clean.std(unbiased=False)) if clean.numel() else None,
            "min": float(clean.min()) if clean.numel() else None,
            "max": float(clean.max()) if clean.numel() else None,
            "abs_mean": float(clean.abs().mean()) if clean.numel() else None,
        }

    def read_tensor(self, arguments, *, call_id=None):
        tensor = self._check_tensor(arguments["version"], arguments["name"])
        flat = tensor.detach().float().reshape(-1)
        start = int(arguments.get("start", 0))
        count = min(int(arguments.get("count", 64)), MAX_SLICE_VALUES)
        if not 0 <= start < max(1, flat.numel()):
            raise ValueError("start is outside the tensor")
        values = flat[start:start + count].tolist()
        return {"name": arguments["name"], "shape": list(tensor.shape),
                "start": start, "returned": len(values), "values": values}

    # ---------- real forward ----------

    @staticmethod
    def _math_kwargs(arguments):
        mode = arguments.get("math_mode", "runtime")
        if mode not in {"runtime", "fp32"}:
            raise ValueError("math_mode must be runtime or fp32")
        # Keep older non-YOLO adapters compatible with the default.
        return {"math_mode": mode} if "math_mode" in arguments else {}

    def _activation_interventions(self, interventions, *, images, version, state, mode):
        """Resolve opaque registered donors; never trust a researcher host path."""
        from adapters.tensors import activation_replacement, module_target
        resolved, bindings = {}, {}
        for target, spec in interventions.items():
            base, invocation = module_target(target)
            if not isinstance(spec, dict):
                raise ValueError("intervention must be an object")
            if spec.get("op") not in {"replace", "restore"}:
                resolved[target] = spec
                continue
            if "path" in spec or self.capture_store is None:
                raise ValueError("replace/restore requires a registered capture, not a path")
            if len(images) != 1:
                raise ValueError("replace/restore is bound to exactly one image")
            capture_id, slot = spec.get("capture_id"), spec.get("module_slot")
            record = self.capture_store.select([capture_id])[0]
            if record.get("interventions"):
                raise ValueError("Replacement donor must be an unintervened capture")
            donor_version = spec.get("source_version", version)
            if spec["op"] == "replace" and donor_version != version:
                raise ValueError("replace requires the same version; use restore for historical donors")
            donor_state = state if donor_version == version else self._state(donor_version)
            if (record["version"] != donor_version
                    or record["state_sha256"] != state_kernel.state_hash(donor_state)
                    or record["mode"] != mode):
                raise ValueError("Replacement capture version/state/mode mismatch")
            files = [item for item in record["files"] if item["module_slot"] == slot
                     and item["source_image"] == str(Path(images[0]).resolve())]
            if len(files) != 1:
                raise ValueError("Replacement capture must contain the same image and exact slot")
            item = files[0]
            if not hasattr(self.adapter, "input_tensor"):
                raise ValueError("Replacement requires a verifiable preprocessing shape")
            input_shape = list(self.adapter.input_tensor(images[0]).shape)
            if item["input_shape"] != input_shape:
                raise ValueError("Replacement capture preprocessing shape mismatch")
            summary = item.get("summary", {})
            donor_base = summary.get("module", slot.split("[", 1)[0])
            donor_invocation = summary.get("invocation", 0)
            if (donor_base != base or donor_invocation != (invocation or 0)
                    or "[input]" in slot or "[output]" in slot):
                raise ValueError("Replacement capture module/output invocation mismatch")
            donor_math = item.get("precision", {}).get("math_mode", "runtime")
            value, _ = self.capture_store.replacement(
                capture_id, item["name"], image=images[0], version=donor_version,
                state_sha256=state_kernel.state_hash(donor_state), mode=mode,
                module=base, invocation=invocation or 0, math_mode=donor_math)
            resolved[target] = activation_replacement(value, spec)
            bindings[target] = {
                "capture_id": capture_id, "module_slot": slot,
                "source_version": donor_version, "state_sha256": record["state_sha256"],
                "sha256": item["sha256"], "source_image_sha256": item["source_image_sha256"],
                "input_shape": item["input_shape"], "math_mode": donor_math,
            }
        return resolved, bindings

    def _capture_directory(self):
        directory = self.capture_store.root / "incoming" / ("f-" + secrets.token_hex(8))
        directory.mkdir(parents=True, mode=0o700)
        return directory

    def forward_capture(self, arguments, *, call_id=None):
        with (self.broker.gpu() if self.broker else nullcontext()):
            return self._forward_capture(arguments, call_id=call_id)

    def _forward_capture(self, arguments, *, call_id=None):
        version = arguments["version"]
        requested = arguments.get("images")
        if requested is None:
            requested = [arguments["image"]] if arguments.get("image") else []
        if not isinstance(requested, list) or not 1 <= len(requested) <= 4:
            raise ValueError("Provide image or 1-4 images")
        approved = {path.name: path for path in self.images}
        if any(name not in approved for name in requested):
            raise ValueError("Image is not in the approved research set")
        capture = list(arguments.get("capture", []))
        capture_inputs = list(arguments.get("capture_inputs", []))
        if len(capture) > MAX_CAPTURE_MODULES or len(capture_inputs) > MAX_CAPTURE_MODULES:
            raise ValueError("Too many capture modules")
        if self.allowed_captures and not (set(capture) | set(capture_inputs)) <= self.allowed_captures:
            raise ValueError("Capture module is not in the approved research set")
        interventions = arguments.get("interventions", {})
        if not isinstance(interventions, dict) or len(interventions) > 4:
            raise ValueError("interventions must be an object with at most four modules")
        if self.upstream_policy is not None:
            self.upstream_policy.check_interventions(interventions)
        mode = arguments.get("mode", "fused")
        if mode not in {"fused", "raw"}:
            raise ValueError("mode must be fused or raw")
        math_kwargs = self._math_kwargs(arguments)
        state = self._state(version)
        resolved, bindings = self._activation_interventions(
            interventions, images=[approved[name] for name in requested],
            version=version, state=state, mode=mode)
        if any(item["math_mode"] != arguments.get("math_mode", "runtime")
               for item in bindings.values()):
            raise ValueError("Replacement capture math_mode mismatch")
        self.budget.precharge({"forwards": 1}, reason=f"forward {version}")
        capture_kwargs = {}
        if self.capture_store is not None and (capture or capture_inputs):
            capture_kwargs["save_dir"] = self._capture_directory()
        result = self.adapter.forward(
            state, [approved[name] for name in requested], capture=capture,
            capture_inputs=capture_inputs, interventions=resolved,
            fused=(mode == "fused"),
            **capture_kwargs, **math_kwargs,
        )
        registered = None
        if capture_kwargs:
            registered = self.capture_store.register(
                result, version=version, state_sha256=state_kernel.state_hash(state),
                mode=mode, interventions=interventions)
        observations = []
        for name, image_result in zip(requested, result["images"]):
            rows = image_result["predictions"] if image_result["predictions"] else []
            top = sorted(rows, key=lambda row: row[4], reverse=True)[:5] if rows else []
            observations.append({
                "image": name, "input_shape": image_result["input_shape"],
                "prediction_count": len(rows), "top_predictions": top,
                "candidate_identities": (image_result.get("candidate_identities") or [])[:12],
                "captures": image_result["captures"],
            })
        observation = {
            "version": version, "mode": mode, "images": observations,
            "device": str(getattr(self.adapter, "device", "cpu")),
            "captures": result["captures"],
            "precision": result.get("precision"),
            "replacement_bindings": bindings,
        }
        if registered is not None:
            observation["capture_artifacts"] = registered
        if len(observations) == 1:
            observation.update({key: observations[0][key] for key in
                                ("image", "input_shape", "prediction_count", "top_predictions")})
        if self.business_profile is not None and not interventions:
            observation["object_feedback"] = self._capture_business_feedback(
                version, result, registered)
        self._record("forward_capture", observation)
        return observation

    def _capture_business_feedback(self, version, result, registered):
        """Reuse the actual GPU forward; report task changes, not only Top-5."""
        from .business import analyze_records
        from .paired_feedback import compare_cases
        records = []
        for row in result["images"]:
            detections = []
            for x1, y1, x2, y2, score, cls in row["predictions"]:
                detections.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, score, cls])
            records.append({"image": Path(row["path"]).name, "width": row["width"],
                            "height": row["height"], "detections": detections})
        names = [row["image"] for row in records]
        candidate = analyze_records(
            records, self.adapter.labels_dir(), self.business_profile,
            names=names, device=str(self.adapter.device))
        baseline_cases = [row for row in self._cases(self.baseline) if row["image"] in set(names)]
        paired = compare_cases(baseline_cases, candidate["cases"],
                               parent=self.baseline, version=version, device=str(self.adapter.device))
        directory = self.root / "forward-feedback"
        directory.mkdir(exist_ok=True)
        artifact_id = registered["capture_id"] if registered else "f-" + secrets.token_hex(8)
        path = directory / (artifact_id + ".json")
        value = {**paired, "business": candidate["business"],
                 "state_sha256": self.adapter.registry().metadata(version)["state_sha256"],
                 "images": names, "inference_calls": 0,
                 "note": "Frozen business matching of the same actual GPU forward, paired against W000 cases."}
        atomic_json(path, value, create=True)
        return {key: value[key] for key in ("repaired_fn", "broken_tp", "new_fp", "removed_fp")} | {
            "business": {key: candidate["business"][key] for key in
                         ("precision", "recall", "f1", "tp", "fp", "fn")},
            "images": names, "file": str(path), "sha256": sha256_file(path),
            "state_sha256": value["state_sha256"],
            "objects": [{
                "image": row["image"], "change": row["change"], "gt_index": row.get("gt_index"),
                "before": {key: (row.get("before") or {}).get(key) for key in
                           ("error_type", "gt_class", "pred_class", "confidence", "iou",
                            "gt_box", "pred_box", "nearest_correct_class_raw_candidate")},
                "after": {key: (row.get("after") or {}).get(key) for key in
                          ("error_type", "gt_class", "pred_class", "confidence", "iou",
                           "gt_box", "pred_box", "nearest_correct_class_raw_candidate")},
            } for row in value["rows"][:32]],
            "objects_total": len(value["rows"]),
        }

    def _case_by_id(self, case_id, version=None):
        if str(case_id).startswith("paired:") and str(case_id).count(":") == 2:
            paired_version = str(case_id).split(":")[1]
            if version is not None and version != paired_version:
                raise APIError("case_version_mismatch", "Paired case belongs to another version")
            paired = self.read_case({"case_id": case_id, "version": paired_version})
            case = dict(paired.get("after") or paired.get("before"))
            case["case_id"] = case_id
            return case
        for case in self._cases(version):
            if case["case_id"] == case_id:
                return case
        raise APIError("unknown_case", "Case is not in the current working evidence")

    @staticmethod
    def _detections(rows):
        if not rows:
            return np.empty((0, 6), dtype=np.float32)
        return np.asarray(rows, dtype=np.float32).reshape(-1, 6)

    @staticmethod
    def _box_iou(left, right):
        from ultralytics.utils.metrics import box_iou
        import torch
        left = np.asarray(left, dtype=np.float32).reshape(1, 4)
        right = np.asarray(right, dtype=np.float32).reshape(1, 4)
        return float(box_iou(torch.from_numpy(left), torch.from_numpy(right))[0, 0])

    @classmethod
    def _row_prediction(cls, case, det, index):
        return {
            "pred_index": int(index),
            "pred_box": det[index, :4].tolist(),
            "pred_class": int(det[index, 5]),
            "confidence": float(det[index, 4]),
            "iou_with_target": (
                cls._box_iou(np.asarray(case["gt_box"], dtype=np.float32), det[index, :4])
                if case.get("gt_box") is not None else None),
            "class_correct": (case.get("gt_class") is not None
                              and int(det[index, 5]) == int(case["gt_class"])),
        }

    @classmethod
    def _best_prediction(cls, case, rows, index=None):
        det = cls._detections(rows)
        if not len(det):
            return None
        if index is not None:
            if not 0 <= int(index) < len(det):
                return None
            return cls._row_prediction(case, det, int(index))
        target = case.get("gt_box") if case.get("gt_box") is not None else case.get("pred_box")
        if target is None:
            return None
        from ultralytics.utils.metrics import box_iou
        import torch
        target = np.asarray(target, dtype=np.float32).reshape(1, 4)
        overlap = box_iou(torch.from_numpy(target), torch.from_numpy(det[:, :4])).numpy()[0]
        chosen = int(np.argmax(overlap))
        result = cls._row_prediction(case, det, chosen)
        result["iou_with_target"] = float(overlap[chosen])
        return result

    @classmethod
    def _case_prediction(cls, case, rows):
        """Match the stored prediction identity first, then fall back to GT geometry."""
        det = cls._detections(rows)
        if not len(det):
            return None
        stored = case.get("pred_box")
        pred_class = case.get("pred_class")
        if stored is not None:
            from ultralytics.utils.metrics import box_iou
            import torch
            candidates = np.arange(len(det))
            if pred_class is not None:
                same = np.where(det[:, 5].astype(np.int64) == int(pred_class))[0]
                if len(same):
                    candidates = same
            overlap = box_iou(
                torch.from_numpy(np.asarray([stored], dtype=np.float32)),
                torch.from_numpy(det[candidates, :4])).numpy()[0]
            chosen = int(candidates[int(np.argmax(overlap))])
            if float(overlap.max()) >= 0.5:
                result = cls._row_prediction(case, det, chosen)
                result["identity_iou"] = float(overlap.max())
                result["identity_match"] = True
                result["match_source"] = "stored_prediction_identity"
                return result
        result = cls._best_prediction(case, rows)
        if result is not None:
            result["identity_match"] = False
            result["match_source"] = "target_geometry"
            result["identity_iou"] = None
        return result

    @classmethod
    def _nearest_same_class(cls, rows, reference, case=None):
        det = cls._detections(rows)
        if not len(det):
            return None
        candidates = np.where(det[:, 5].astype(np.int64) == int(reference["pred_class"]))[0]
        if not len(candidates):
            return None
        from ultralytics.utils.metrics import box_iou
        import torch
        reference_box = np.asarray([reference["pred_box"]], dtype=np.float32)
        overlap = box_iou(torch.from_numpy(reference_box),
                          torch.from_numpy(det[candidates, :4])).numpy()[0]
        chosen = int(candidates[int(np.argmax(overlap))])
        result = cls._row_prediction(
            case or {"gt_class": reference.get("pred_class")}, det, chosen)
        result["match_iou_with_reference"] = float(overlap.max())
        return result

    @classmethod
    def _evidence_consistency(cls, case, prediction):
        stored = case.get("pred_box")
        if stored is None or prediction is None:
            return {"available": False,
                    "reason": "case has no stored prediction box"}
        value = cls._box_iou(np.asarray(stored, dtype=np.float32),
                             np.asarray(prediction["pred_box"], dtype=np.float32))
        class_match = (case.get("pred_class") is not None
                       and int(case["pred_class"]) == int(prediction["pred_class"]))
        return {"available": True, "iou_with_stored_prediction": value,
                "class_match": class_match,
                "consistent": bool(value >= 0.5 and class_match)}


    def _approved_image(self, name):
        for image in self.images:
            if image.name == name:
                return image
        raise APIError("unknown_image", "Case image is not in the approved research set")

    def trace_case(self, arguments, *, call_id=None):
        version, case_id = arguments["version"], arguments["case_id"]
        modules = list(arguments.get("modules") or [])
        if not 1 <= len(modules) <= 4:
            raise APIError("invalid_modules", "Provide 1-4 module names")
        case = self._case_by_id(case_id, version)
        mode = arguments.get("mode", "fused")
        if mode not in {"fused", "raw"}:
            raise APIError("invalid_mode", "mode must be fused or raw")
        math_kwargs = self._math_kwargs(arguments)
        self.budget.precharge({"forwards": 1}, reason=f"trace case {case_id}")
        observation = None
        with (self.broker.gpu() if self.broker else nullcontext()):
            state = self._state(version)
            capture_kwargs = ({"save_dir": self._capture_directory()}
                              if self.capture_store is not None else {})
            result = self.adapter.forward(
                state, [self._approved_image(case["image"])],
                capture=modules, fused=(mode == "fused"),
                **capture_kwargs, **math_kwargs,
            )
            registered = (self.capture_store.register(
                result, version=version, state_sha256=state_kernel.state_hash(state),
                mode=mode,
            ) if capture_kwargs else None)
            image_result = result["images"][0]
            rows = image_result["predictions"] if image_result["predictions"] else []
            best = self._case_prediction(case, rows)
            target = self._best_prediction(case, rows)
            identities = image_result.get("candidate_identities") or []
            if best is not None and 0 <= best["pred_index"] < len(identities):
                best["pre_decode_identity"] = identities[best["pred_index"]]
            if target is not None and 0 <= target["pred_index"] < len(identities):
                target["pre_decode_identity"] = identities[target["pred_index"]]
            observation = {
                "version": version, "case": case, "mode": mode,
                "evidence_version": self.evidence_version,
                "cross_version": version != self.evidence_version,
                "prediction_format": image_result.get("prediction_format"),
                "coordinate_space": "original_image_xyxy",
                "modules": modules,
                "captures": image_result["captures"],
                "prediction_count": len(rows),
                "best_prediction": best,
                "target_geometry_prediction": target,
                "candidate_identities": identities[:12],
                "precision": result.get("precision"),
                "evidence_consistency": self._evidence_consistency(case, best),
            }
            if registered is not None:
                observation["capture_artifacts"] = registered
        self._record("trace_case", {"version": version, "case_id": case_id,
                                    "modules": modules,
                                    "cross_version": version != self.evidence_version,
                                    "consistent": observation["evidence_consistency"].get(
                                        "consistent")})
        return observation

    def case_intervention(self, arguments, *, call_id=None):
        version, case_id = arguments["version"], arguments["case_id"]
        module = arguments["module"]
        from adapters.tensors import module_target
        base, occurrence = module_target(module)
        if "invocation" in arguments:
            invocation = arguments["invocation"]
            if type(invocation) is not int or invocation < 0 or occurrence is not None:
                raise ValueError("Provide one nonnegative invocation selector")
            module = f"{base}[call={invocation}]"
        intervention = arguments["intervention"]
        if not isinstance(intervention, dict):
            raise APIError("invalid_intervention", "intervention must be an object")
        if self.upstream_policy is not None:
            self.upstream_policy.check_interventions({base: intervention})
        case = self._case_by_id(case_id, version)
        mode = arguments.get("mode", "fused")
        if mode not in {"fused", "raw"}:
            raise APIError("invalid_mode", "mode must be fused or raw")
        image = self._approved_image(case["image"])
        if not str(getattr(self.adapter, "device", "cuda:test")).startswith("cuda"):
            raise ValueError("case_intervention requires GPU inference")
        math_kwargs = self._math_kwargs(arguments)
        with (self.broker.gpu() if self.broker else nullcontext()):
            state = self._state(version)
            resolved, bindings = self._activation_interventions(
                {module: intervention}, images=[image], version=version, state=state, mode=mode)
            if any(item["math_mode"] != arguments.get("math_mode", "runtime")
                   for item in bindings.values()):
                raise ValueError("Replacement capture math_mode mismatch")
            self.budget.precharge({"forwards": 2}, reason=f"case intervention {case_id}")
            before = self.adapter.forward(state, [image], fused=(mode == "fused"), **math_kwargs)
            if any(item["input_shape"] != before["images"][0]["input_shape"]
                   for item in bindings.values()):
                raise ValueError("Replacement capture preprocessing shape mismatch")
            after = self.adapter.forward(
                state, [image], interventions=resolved,
                fused=(mode == "fused"), **math_kwargs,
            )
        before_rows = before["images"][0]["predictions"] if before["images"][0]["predictions"] else []
        after_rows = after["images"][0]["predictions"] if after["images"][0]["predictions"] else []
        before_ids = before["images"][0].get("candidate_identities") or []
        after_ids = after["images"][0].get("candidate_identities") or []

        def attach(prediction, identities):
            if (prediction is not None and 0 <= prediction["pred_index"] < len(identities)):
                prediction["pre_decode_identity"] = identities[prediction["pred_index"]]
            return prediction

        before_best = attach(self._case_prediction(case, before_rows), before_ids)
        after_best = attach(self._case_prediction(case, after_rows), after_ids)
        target_after = attach(self._best_prediction(case, after_rows), after_ids)
        before_anchor = ((before_best or {}).get("pre_decode_identity") or {}).get("anchor_index")
        tracked, tracking = None, {"mode": "none", "identity_ambiguous": True,
                                   "identity_source": "unavailable"}
        if before_best is not None:
            # TopK rows can reorder. Track the actual anchor + class pair, never
            # infer candidate identity from equal returned-array positions.
            matches = [index for index, identity in enumerate(after_ids)
                       if before_anchor is not None
                       and identity.get("anchor_index") == before_anchor
                       and index < len(after_rows)
                       and int(after_rows[index][5]) == before_best["pred_class"]]
            if len(matches) == 1:
                tracked = attach(self._best_prediction(case, after_rows, index=matches[0]), after_ids)
                tracking = {"mode": "same_anchor_class", "index": matches[0],
                            "identity_source": "pre_decode_anchor", "identity_ambiguous": False}
            else:
                matched = attach(self._nearest_same_class(after_rows, before_best, case),
                                 after_ids)
                matched_anchor = ((matched or {}).get("pre_decode_identity") or {}).get(
                    "anchor_index")
                if matched is not None:
                    tracked = matched
                    tracking = {"mode": "same_class_nearest_box",
                                "index": matched["pred_index"],
                                "match_iou": matched.get("match_iou_with_reference"),
                                "identity_source": (
                                    "pre_decode_anchor"
                                    if before_anchor is not None
                                    and matched_anchor == before_anchor
                                    and len(matches) == 1
                                    else "post_nms_geometry"),
                                "identity_ambiguous": not (
                                    before_anchor is not None
                                    and matched_anchor == before_anchor
                                    and len(matches) == 1)}
                else:
                    tracking = {"mode": "untracked", "index": None,
                                "identity_ambiguous": True,
                                "identity_source": "unavailable"}
        delta = None
        if before_best and tracked:
            delta = {
                "iou": (tracked["iou_with_target"] or 0.0)
                       - (before_best["iou_with_target"] or 0.0),
                "confidence": tracked["confidence"] - before_best["confidence"],
                "class_changed": tracked["pred_class"] != before_best["pred_class"],
                "class_correct": tracked["class_correct"],
            }
        best_delta = None
        if before_best and after_best:
            best_delta = {
                "iou": (after_best["iou_with_target"] or 0.0)
                       - (before_best["iou_with_target"] or 0.0),
                "confidence": after_best["confidence"] - before_best["confidence"],
                "class_changed": after_best["pred_class"] != before_best["pred_class"],
            }
        if (tracked is not None and after_best is not None
                and tracked["pred_index"] != after_best["pred_index"]
                and abs((tracked["iou_with_target"] or 0.0)
                        - (after_best["iou_with_target"] or 0.0)) > 0.05):
            tracking["identity_ambiguous"] = True
        object_feedback = None
        if self.business_profile is not None:
            from .business import analyze_records
            from .paired_feedback import compare_cases
            analyzed = []
            for result in (before, after):
                row = result["images"][0]
                detections = [[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, score, cls]
                              for x1, y1, x2, y2, score, cls in row["predictions"]]
                analyzed.append(analyze_records(
                    [{"image": image.name, "width": row["width"], "height": row["height"],
                      "detections": detections}],
                    self.adapter.labels_dir(), self.business_profile,
                    names=[image.name], device=str(self.adapter.device)))
            paired = compare_cases(
                analyzed[0]["cases"], analyzed[1]["cases"],
                parent=version, version=version, device=str(self.adapter.device))
            directory = self.root / "intervention-feedback"
            directory.mkdir(exist_ok=True)
            path = directory / ("i-" + secrets.token_hex(8) + ".json")
            full = {**paired, "business_before": analyzed[0]["business"],
                    "business_after": analyzed[1]["business"],
                    "version": version, "module": module, "intervention": intervention,
                    "replacement_bindings": bindings,
                    "note": "Frozen per-object before/after matching from the same two GPU forwards; no extra inference."}
            atomic_json(path, full, create=True)
            object_feedback = {
                **{key: paired[key] for key in ("repaired_fn", "broken_tp", "new_fp", "removed_fp")},
                "file": str(path), "sha256": sha256_file(path),
                "business_before": {key: analyzed[0]["business"][key]
                                    for key in ("precision", "recall", "f1", "tp", "fp", "fn")},
                "business_after": {key: analyzed[1]["business"][key]
                                   for key in ("precision", "recall", "f1", "tp", "fp", "fn")},
                "objects": paired.get("rows", []), "inference_calls": 0,
            }
        self._record("case_intervention", {"version": version, "case_id": case_id,
                                           "module": module,
                                           "device": str(getattr(self.adapter, "device", "unknown")),
                                           "gpu_forward_calls": 2,
                                           "object_feedback": object_feedback,
                                           "tracking": tracking["mode"],
                                           "identity_ambiguous":
                                               tracking["identity_ambiguous"]})
        return {"version": version, "case": case, "module": module,
                "intervention": intervention,
                "replacement_bindings": bindings,
                "object_feedback": object_feedback,
                "precision": {"before": before.get("precision"), "after": after.get("precision")},
                "downstream_predictions": {"before": before_rows, "after": after_rows},
                "evidence_version": self.evidence_version,
                "cross_version": version != self.evidence_version,
                "prediction_format": before["images"][0].get("prediction_format"),
                "coordinate_space": "original_image_xyxy",
                "before": before_best, "after": tracked,
                "independent_best_after": after_best,
                "target_geometry_after": target_after,
                "before_candidate_identities": before_ids[:12],
                "after_candidate_identities": after_ids[:12],
                "delta": delta, "independent_best_delta": best_delta,
                "tracking": tracking,
                "evidence_consistency": {
                    "before": self._evidence_consistency(case, before_best),
                    "after": self._evidence_consistency(case, tracked),
                },
                "prediction_count": {"before": len(before_rows), "after": len(after_rows)}}

    # ---------- candidate creation ----------

    def propose_scaled_tensor(self, arguments, *, call_id=None):
        parent, name, factor = arguments["parent"], arguments["name"], arguments["factor"]
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not np.isfinite(factor):
            raise ValueError("factor must be finite")
        if factor == 1.0:
            raise ValueError("factor 1.0 is a no-op; use evaluate_candidate on the parent")
        self.budget.precharge({"candidates": 1}, reason=f"scale {name}")
        state = self._state(parent)
        if name not in state:
            raise ValueError("Unknown tensor for this version")
        tensors = dict(state)
        original = tensors[name]
        if not (original.is_floating_point() or original.is_complex()):
            raise ValueError("Only floating/complex tensors can be scaled")
        scaled = (original * float(factor)).to(original.dtype)
        if not bool(torch.isfinite(scaled).all()):
            raise ValueError("Scaling produced non-finite values")
        tensors[name] = scaled
        proof = (self.upstream_policy.validate(tensors, state)
                 if self.upstream_policy is not None else None)
        self._check_exploration(proof)
        version = self.adapter.registry().commit(
            parent, tensors,
            metadata={"adapter": self.adapter.name, "operation": "scale_tensor",
                      "tensor": name, "factor": float(factor),
                      **({"upstream_proof": proof} if proof else {}), **self.provenance},
            source={"tool": "propose_scaled_tensor", "parent": parent},
        )
        observation = {
            "version": version, "parent": parent, "tensor": name, "factor": float(factor),
            "changed_elements": int(original.numel()),
            "before_abs_mean": float(original.detach().float().abs().mean()),
            "after_abs_mean": float(scaled.detach().float().abs().mean()),
        }
        if proof is not None:
            observation["upstream_proof"] = proof
        self._record("candidate", observation)
        return observation

    # ---------- open math lab ----------

    def _staging_paths(self, version, images=None):
        images = self.images if images is None else images
        cache_key = (version, tuple(image.name for image in images))
        if cache_key in self._staging:
            return self._staging[cache_key]
        state = self._state(version)
        digest = state_kernel.state_hash(state)[:16]
        base = self.root / "staging"
        (base / "inputs").mkdir(parents=True, exist_ok=True, mode=0o700)
        state_path = base / f"state-{digest}.npz"
        if not state_path.exists():
            state_kernel.save_archive(state_path, state)
        checkpoint = base / f"model-{digest}.pt"
        if not checkpoint.exists():
            self.adapter.export(state, checkpoint)
        inputs = {}
        for image in images:
            path = base / "inputs" / (image.name + ".npy")
            if not path.exists():
                array = self.adapter.input_tensor(image).numpy()
                temporary = path.with_suffix(path.suffix + ".tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, array, allow_pickle=False)
                temporary.replace(path)
            inputs[image.name] = path
        self._staging[cache_key] = (state_path, checkpoint, inputs)
        return self._staging[cache_key]

    def run_research_program(self, arguments, *, call_id=None):
        with (self.broker.program() if self.broker else nullcontext()):
            observation = self._run_research_program(arguments, call_id=call_id)
        if arguments.get("experiments_file") and observation["exit_code"] == 0:
            observation["experiments"] = self.evaluate_experiment_batch({
                "job_id": observation["job_id"], "file": arguments["experiments_file"],
            }, call_id=call_id)
        return observation

    def _run_research_program(self, arguments, *, call_id=None):
        version = arguments.get("version")
        if not isinstance(version, str) or not version:
            raise ValueError("version is required")
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be nonempty text")
        timeout = min(int(arguments.get("timeout", 120)), 180)
        if self.sandbox is None:
            try:
                self.sandbox = LabSandbox(self.root / "sandbox")
            except SandboxError as error:
                raise APIError("sandbox_unavailable", str(error)) from None
        requested_images = arguments.get("images")
        if requested_images is not None:
            if (not isinstance(requested_images, list) or not requested_images
                    or len(requested_images) > 128
                    or len(set(requested_images)) != len(requested_images)):
                raise APIError("invalid_images", "Provide 1-128 distinct authorized image names")
            program_images = [self._approved_image(name) for name in requested_images]
        else:
            program_images = (self.images[:self.program_image_limit]
                              if self.program_image_limit else self.images)
        # The sandbox has no network/GPU or host inference API. CPU research
        # cannot spend real forward groups; failed programs still keep this charge.
        self.budget.precharge({"programs": 1}, reason=f"research program {version}")
        state_path, checkpoint, inputs = self._staging_paths(version, program_images)
        state_sha256 = state_kernel.state_hash(self._state(version))
        base_evidence = self.root / "evidence"
        candidate_evidence = base_evidence / version
        working_evidence = self._evidence_dir()
        evidence_dir = (candidate_evidence
                        if (candidate_evidence / "cases.jsonl").is_file()
                        else working_evidence
                        if (working_evidence / "cases.jsonl").is_file() else None)
        evidence_version = None
        if evidence_dir is not None:
            evidence_manifest = read_json(evidence_dir / "manifest.json")
            evidence_version = evidence_manifest.get("version")
        job_id = "p-" + secrets.token_hex(8)
        job_dir = self.sandbox.root / "jobs" / job_id
        programs = []
        requested = arguments.get("data_program_ids") or []
        if requested:
            if self.data_programs is None:
                raise APIError("data_program_unavailable", "No data program store configured")
            for program_id in requested:
                program = self.data_programs.get(program_id)
                if program is None:
                    raise APIError("unknown_data_program", f"Unknown data program: {program_id}")
                programs.append(program)
        captures = []
        if arguments.get("capture_ids"):
            if self.capture_store is None:
                raise APIError("capture_unavailable", "No numerical capture store configured")
            captures = self.capture_store.select(arguments["capture_ids"])
        stage_options = {"captures": captures} if captures else {}
        try:
            self.sandbox.stage(job_id, state_file=state_path, inputs=inputs,
                               checkpoint=checkpoint,
                               evidence_dir=evidence_dir, evidence_version=evidence_version,
                               baseline={"version": version, "state_sha256": state_sha256},
                               data_programs=programs, **stage_options)
            job_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            # Record the version binding before execution so a replacement cannot
            # be detached from the model state it was computed against.
            (job_dir / "job.json").write_text(
                canonical_json({"analysis_version": version, "state_sha256": state_sha256,
                                "evidence_version": evidence_version,
                                "capture_ids": arguments.get("capture_ids") or [],
                                "data_programs": [program["id"] for program in programs],
                                "inputs": sorted(inputs)}).decode("utf-8"),
                encoding="utf-8")
            result = self.sandbox.run(job_id, code, timeout=timeout)
            (job_dir / "job.json").write_text(canonical_json({
                "analysis_version": version, "state_sha256": state_sha256,
                "program_sha256": result.program_sha256,
                "evidence_version": evidence_version,
                "capture_ids": arguments.get("capture_ids") or [],
                "data_programs": [program["id"] for program in programs],
                "inputs": sorted(inputs), "exit_code": result.exit_code,
                "timed_out": result.timed_out,
            }).decode("utf-8"), encoding="utf-8")
        except SandboxError as error:
            raise APIError("sandbox_error", str(error)) from None
        stdout = result.stdout or ""
        observation = {
            "job_id": job_id, "analysis_version": version, "state_sha256": state_sha256,
            "evidence_version": evidence_version,
            "exit_code": result.exit_code,
            "timed_out": result.timed_out, "seconds": result.seconds,
            "stdout": stdout[:MAX_PROGRAM_STDOUT],
            "stdout_bytes": len(stdout.encode("utf-8")),
            "stdout_truncated": len(stdout) > MAX_PROGRAM_STDOUT,
            "log_file": str((job_dir / "run.log")),
            "files": result.files,
            "data_programs": [{"id": program["id"], "name": program["name"],
                               "status": program.get("status")}
                              for program in programs],
            "program_sha256": result.program_sha256,
            "inputs": sorted(inputs),
            "limits": {"timeout": timeout, "cpu_seconds": self.sandbox.cpu_seconds,
                       "memory_bytes": self.sandbox.memory_bytes,
                       "file_bytes": self.sandbox.file_bytes},
        }
        if result.exit_code != 0:
            observation["program_succeeded"] = False
            observation["repair_hint"] = (
                "Actual SDK: import sys; sys.path.insert(0,'/research'); import lab_api as api. "
                "api.load_state() has NO arguments, bound to this job's version. "
                "Read /research/API.md and /research/api_example.py; inputs/captures are CPU tensors, "
                "do not invent version-loading functions. No candidate was auto-submitted.")
        else:
            observation["program_succeeded"] = True
        from .research_coverage import collect_usage
        usage = collect_usage(
            job_dir, binding={"inputs": sorted(inputs)}, files=result.files,
            cases=self._cases(evidence_version),
            modules=(self.adapter.module_names() if hasattr(self.adapter, "module_names")
                     else {row["name"] for row in self.adapter.inspect()["modules"]}),
            captures=captures, programs=programs)
        for row in usage["samples"]:
            row["historical_fit_overlap"] = row["group"] in self.prior_fit_groups
        observation["research_usage"] = usage
        self._record("program", {key: observation[key] for key in
                                 ("job_id", "analysis_version", "state_sha256", "inputs",
                                  "exit_code", "timed_out", "program_sha256", "research_usage")})
        return observation

    def _replacement_payload(self, path):
        """Load the lab archive format, or a plain NPZ of exact tensor names."""
        try:
            return state_kernel.load_archive(path)
        except Exception:
            pass
        try:
            with np.load(path, allow_pickle=False) as data:
                if not data.files or len(data.files) > 4096:
                    raise ValueError
                payload = {}
                for key in data.files:
                    if (not isinstance(key, str)
                            or not key.startswith(("param:", "buffer:"))):
                        raise ValueError
                    array = data[key]
                    if array.dtype == object:
                        raise ValueError
                    payload[key] = torch.from_numpy(np.array(array, copy=True))
                return payload
        except Exception:
            raise APIError(
                "invalid_replacement_archive",
                "Archive is neither the lab state archive nor a plain NPZ of exact "
                "param:/buffer: tensor keys. Write it with "
                "kernel.state.save_archive({key: tensor}) or "
                "lab_api.save_replacements({key: tensor}).",
            ) from None

    def _replacement_plan(self, arguments):
        """Validate binding, archive, layout and exact shapes without committing."""
        parent, job_id = arguments["parent"], arguments["job_id"]
        name = arguments.get("file", "replacements.npz")
        if (not isinstance(name, str) or name != Path(name).name
                or not name.endswith(".npz")):
            raise APIError("invalid_replacement", "file must be a plain .npz name")
        if self.sandbox is None:
            raise APIError("sandbox_unavailable", "没有可用的研究沙箱")
        jobs_root = (self.sandbox.root / "jobs").resolve()
        job_dir = (jobs_root / job_id).resolve()
        if job_dir.parent != jobs_root:
            raise APIError("unknown_job", "Unknown research job")
        path = job_dir / "out" / name
        if path.is_symlink() or not path.is_file():
            raise APIError("missing_replacement", "Replacement archive is missing or a symlink")
        if path.stat().st_size > 512 * 1024 * 1024:
            raise APIError("replacement_too_large", "Replacement archive is too large")
        binding = read_json(job_dir / "job.json")
        if (not isinstance(binding, dict)
                or binding.get("analysis_version") != parent
                or not isinstance(binding.get("state_sha256"), str)):
            raise APIError("replacement_binding",
                           "Replacement job is not bound to the requested parent version")
        try:
            parent_record = self.adapter.registry().record(parent)
        except Exception:
            raise APIError("unknown_version", f"Unknown parent version: {parent}") from None
        if binding["state_sha256"] != parent_record["state_sha256"]:
            raise APIError("replacement_binding",
                           "Replacement job was computed against a different parent state")
        program_path = job_dir / "work" / "program.py"
        if not program_path.is_file():
            raise APIError("replacement_program", "Replacement job has no persisted program")
        if binding.get("program_sha256") not in {None, sha256_file(program_path)}:
            raise APIError("replacement_program",
                           "Replacement program hash does not match the persisted source")
        payload = self._replacement_payload(path)
        if not payload:
            raise APIError("empty_replacement", "Replacement archive is empty")
        architecture = {entry["name"]: {"shape": entry["shape"], "dtype": entry["dtype"]}
                        for entry in self.adapter.inspect()["state"]}
        unknown = set(payload) - set(architecture)
        if unknown:
            raise APIError("unknown_tensor",
                           "Replacement contains unknown tensors: "
                           + ", ".join(sorted(unknown)[:5]))
        conversions_arg = arguments.get("layout_conversions") or []
        if isinstance(conversions_arg, dict):
            # Direct handler callers may pass the compact mapping form.
            conversions = conversions_arg
        elif isinstance(conversions_arg, list):
            conversions = {}
            for item in conversions_arg:
                if (not isinstance(item, dict) or set(item) != {"tensor", "mode"}
                        or not isinstance(item["tensor"], str)):
                    raise APIError("replacement_shape",
                                   "layout_conversions entries must be {tensor, mode}")
                if item["tensor"] in conversions:
                    raise APIError("replacement_shape",
                                   f"duplicate layout conversion: {item['tensor']}")
                conversions[item["tensor"]] = item["mode"]
        else:
            raise APIError("replacement_shape",
                           "layout_conversions must be an array of {tensor, mode}")
        if not isinstance(conversions, dict):
            raise APIError("replacement_shape", "layout_conversions must be an object")
        expected = {key: architecture[key] for key in payload}
        try:
            payload, layout_report = state_kernel.restore_layouts(
                payload, expected, conversions)
            state_kernel.validate(payload, expected)
        except Exception as error:
            details = []
            for key in sorted(payload):
                current, target = payload[key], architecture[key]
                if (list(current.shape) != target["shape"]
                        or str(current.dtype).replace("torch.", "") != target["dtype"]):
                    details.append(
                        f"{key}: got shape={list(current.shape)} "
                        f"dtype={str(current.dtype).replace('torch.', '')}; "
                        f"expected shape={target['shape']} dtype={target['dtype']}")
            suffix = ("; " + "; ".join(details[:8])) if details else ""
            raise APIError("replacement_shape", str(error) + suffix) from None
        full = dict(self._state(parent))
        full.update(payload)
        proof = (self.upstream_policy.validate(full, self._state(parent))
                 if self.upstream_policy is not None else None)
        return {
            "parent": parent, "job_id": job_id, "path": path,
            "payload": payload, "program_sha": sha256_file(program_path),
            "layout_report": layout_report, "architecture": architecture,
            "upstream_proof": proof,
        }

    def validate_replacement_archive(self, arguments, *, call_id=None):
        """Dry-run report; never commits and never charges a candidate."""
        try:
            plan = self._replacement_plan(arguments)
        except APIError as error:
            return {"valid": False, "error": error.public()}
        parent_state = self._state(plan["parent"])
        changed = sorted(key for key, value in plan["payload"].items()
                         if not torch.equal(value, parent_state[key]))
        return {
            "valid": True, "parent": plan["parent"], "job_id": plan["job_id"],
            "replacement_keys": sorted(plan["payload"]),
            "changed_keys": changed, "noop": not changed,
            "layout_conversions": plan["layout_report"],
            "upstream_proof": plan["upstream_proof"],
        }

    def submit_replacements(self, arguments, *, call_id=None):
        plan = self._replacement_plan(arguments)
        self._check_exploration(plan["upstream_proof"])
        parent, job_id = plan["parent"], plan["job_id"]
        payload, program_sha = plan["payload"], plan["program_sha"]
        try:
            self.budget.precharge({"candidates": 1}, reason=f"lab replacement {job_id}")
        except Exception as error:
            raise APIError("budget_exceeded", str(error)) from None
        full = dict(self._state(parent))
        full.update(payload)
        try:
            version = self.adapter.registry().commit(
                parent, full,
                metadata={"adapter": self.adapter.name, "operation": "research_program",
                          "job_id": job_id, "program_sha256": program_sha,
                          "replacement_keys": sorted(payload),
                          "layout_conversions": plan["layout_report"],
                          **({"upstream_proof": plan["upstream_proof"]}
                             if plan["upstream_proof"] else {}),
                          **self.provenance},
                source={"tool": "submit_replacements", "parent": parent, "job_id": job_id},
            )
        except Exception as error:
            raise APIError("candidate_rejected", str(error)) from None
        record = self.adapter.registry().record(version)
        observation = {
            "version": version, "parent": parent, "job_id": job_id,
            "replacement_file": plan["path"].name, "replacement_sha256": sha256_file(plan["path"]),
            "state_sha256": record["state_sha256"],
            "replacement_keys": sorted(payload), "program_sha256": program_sha,
            "layout_conversions": plan["layout_report"],
            "changes": record["changes"], "noop": record["noop"],
            "upstream_proof": plan["upstream_proof"],
        }
        self._record("candidate", {key: observation[key] for key in
                                   ("version", "parent", "job_id", "program_sha256", "noop",
                                    "replacement_file", "replacement_sha256", "state_sha256")})
        return observation

    def evaluate_experiment_batch(self, arguments, *, call_id=None):
        """Execute only the manifest authored by Astra in a bound sandbox job."""
        if self.sandbox is None:
            raise APIError("sandbox_unavailable", "No research sandbox configured")
        job_id = arguments["job_id"]
        if (not isinstance(job_id, str) or not job_id.startswith("p-")
                or len(job_id) != 18
                or any(char not in "0123456789abcdef" for char in job_id[2:])):
            raise APIError("unknown_job", "Invalid bound research job")
        name = arguments.get("file", "experiments.json")
        if (not isinstance(name, str) or name != Path(name).name
                or not name.endswith(".json")):
            raise APIError("invalid_experiments", "Manifest must be a plain .json filename")
        directory = self.sandbox.root / "jobs" / job_id
        path = directory / "out" / name
        if path.is_symlink() or not path.is_file():
            raise APIError("invalid_experiments", "Experiment manifest is missing or a symlink")
        binding = read_json(directory / "job.json")
        if binding.get("exit_code") != 0 or binding.get("timed_out"):
            raise APIError("invalid_experiments", "Only successfully completed programs can run trials")
        manifest = read_json(path, max_bytes=65536)
        trials = manifest.get("trials") if isinstance(manifest, dict) else None
        if (not isinstance(trials, list) or not 1 <= len(trials) <= 16
                or any(not isinstance(trial, dict) or not isinstance(trial.get("file"), str)
                       or set(trial) - {"file", "label", "prediction", "layout_conversions"}
                       for trial in trials)):
            raise APIError(
                "invalid_experiments",
                'Expected {"trials":[{"file":"<archive.npz>",'
                '"label":"<optional>","prediction":{...}}]} (1-16 trials).',
            )
        # A repeated tool call returns its immutable real results rather than
        # submitting duplicate weights or charging the same evaluations again.
        digest = sha256_file(path)
        results_path = directory / ("experiments-" + digest[:16] + ".json")
        if results_path.exists():
            cached = read_json(results_path)
            if cached.get("status") != "complete":
                raise APIError("experiments_uncertain", "Interrupted batch: inspect persisted results; do not auto-replay")
            return cached
        result = {"job_id": job_id, "parent": binding["analysis_version"],
                  "manifest_sha256": digest, "status": "running", "trials": []}
        atomic_json(results_path, result, create=True)
        for index, trial in enumerate(trials):
            row = {"index": index, "file": trial["file"],
                   "label": str(trial.get("label", trial["file"]))[:200]}
            try:
                candidate = self.submit_replacements({
                    "parent": result["parent"], "job_id": job_id, "file": trial["file"],
                    "layout_conversions": trial.get("layout_conversions"),
                })
                row.update({"version": candidate["version"],
                            "upstream_proof": candidate.get("upstream_proof"),
                            "noop": candidate["noop"]})
                if trial.get("prediction") is not None:
                    self.freeze_prediction({
                        "version": candidate["version"], "prediction": trial["prediction"],
                    })
                evaluation = self.evaluate_candidate({"version": candidate["version"]})
                row["evaluation"] = evaluation
                row["ok"] = True
            except APIError as error:
                row.update(ok=False, error=error.public())
            except Exception as error:
                row.update(ok=False, error={"code": "experiment_failed",
                                           "message": str(error)[-1000:]})
            result["trials"].append(row)
            atomic_json(results_path, result)
        result["status"] = "complete"
        atomic_json(results_path, result)
        self._record("experiment_batch", result)
        return result

    def list_captures(self, arguments, *, call_id=None):
        if self.capture_store is None:
            return {"captures": [], "note": "Numerical capture store is not configured"}
        return {"captures": self.capture_store.list(limit=int(arguments.get("limit", 20)))}

    def open_joint_edits(self, arguments, *, call_id=None):
        if self.upstream_policy is None:
            raise APIError("upstream_unavailable", "No upstream experiment policy configured")
        value = self.upstream_policy.open_joint()
        self._record("joint_edits_open", value)
        return value

    # ---------- evaluation ----------

    def _require_prediction(self, version):
        if self.prediction_store is None or not self.require_prediction:
            return
        if not self.prediction_store.has(version):
            raise APIError(
                "prediction_required",
                "Freeze a testable prediction with freeze_prediction before observing "
                "this candidate's metrics.",
            )

    def freeze_prediction(self, arguments, *, call_id=None):
        if self.prediction_store is None:
            raise APIError("prediction_unavailable", "No prediction store configured")
        version = arguments["version"]
        record = self.adapter.registry().metadata(version)
        parent = record["parents"][0]["id"] if record["parents"] else None
        result = self.prediction_store.freeze(
            version=version, parent=parent, state_sha256=record["state_sha256"],
            eval_manifest_sha256=self.eval_manifest_sha256,
            prediction=arguments["prediction"], author=self.prediction_author,
        )
        self._record("prediction_frozen", {"version": version,
                                           "author": self.prediction_author,
                                           "prediction_sha256": result["prediction_sha256"]})
        return result

    def freeze_independent_prediction(self, arguments, *, call_id=None):
        if self.prediction_store is None:
            raise APIError("prediction_unavailable", "No prediction store configured")
        version = arguments["version"]
        record = self.adapter.registry().metadata(version)
        parent = record["parents"][0]["id"] if record["parents"] else None
        result = self.prediction_store.freeze_independent(
            version=version, author=self.prediction_author, parent=parent,
            state_sha256=record["state_sha256"],
            eval_manifest_sha256=self.eval_manifest_sha256,
            prediction=arguments["prediction"],
        )
        self._record("independent_prediction_frozen",
                     {"version": version, "author": self.prediction_author,
                      "prediction_sha256": result["prediction_sha256"],
                      "before_actual": result["before_actual"]})
        return result

    def prediction_status(self, arguments, *, call_id=None):
        if self.prediction_store is None:
            raise APIError("prediction_unavailable", "No prediction store configured")
        version = arguments["version"]
        scope = arguments.get("scope", "all")
        author = arguments.get("author")
        main = self.prediction_store.get(version)
        independent = self.prediction_store.list_independent(version=version)
        if author:
            independent = [item for item in independent if item["author"] == author]
        result = {"version": version, "frozen": main is not None,
                  "independent_count": len(independent),
                  "independent_before_actual": [
                      item for item in independent if item["before_actual"]]}
        if scope in {"main", "all"}:
            if main is not None:
                result.update(main)
            else:
                result["main"] = {"frozen": False}
        if scope in {"independent", "all"}:
            result["independent"] = independent
        evaluation = self._stored_evaluation(version)
        for key in ("business", "business_delta", "object_feedback", "evaluation_set"):
            if key in evaluation:
                result[key] = evaluation[key]
        if evaluation.get("object_feedback", {}).get("file"):
            groups = {}
            for row in self._feedback_rows(version):
                group = groups.setdefault(row["change"], {"total": 0, "case_refs": []})
                group["total"] += 1
                if len(group["case_refs"]) < 10:
                    group["case_refs"].append(self._feedback_ref(row))
            result["change_groups"] = groups
            result["feedback_tools"] = {
                "list_cases": {"version": version, "change": "<change_groups key>",
                               "offset": 0, "limit": 20},
                "read_case": {"version": version, "case_id": "<case_refs.case_id>"},
            }
        return result

    def _feedback_version(self, version):
        """Reject absent or corrupt explicit versions without choosing a fallback."""
        try:
            return self.adapter.registry().metadata(version)
        except (ValueError, OSError) as error:
            raise APIError("version_not_found", f"Requested version unavailable: {version}") from error

    def _stored_evaluation(self, version):
        """Read host-recorded evaluation only; never run an inference fallback."""
        self._feedback_version(version)
        for entry in reversed(self.journal.verify()):
            event = entry["event"]
            observation = event.get("observation", {})
            if event.get("kind") == "evaluation" and observation.get("version") == version:
                return observation
        inherited = self.root / "evidence/inherited-evaluations.json"
        if inherited.is_file():
            saved = read_json(inherited, max_bytes=32 * 1024**2).get(version)
            if saved is not None:
                proof = saved.get("inherited_provenance")
                if not isinstance(proof, dict) or not isinstance(proof.get("files"), dict):
                    raise APIError("provenance_mismatch", "Inherited evaluation lacks verified provenance; not reused.")
                if (saved["version"] != version or saved["state_sha256"] !=
                        self.adapter.registry().metadata(version)["state_sha256"]):
                    raise ValueError("Inherited evaluation state/version mismatch")
                for path, digest in proof["files"].items():
                    if sha256_file(path) != digest:
                        raise ValueError("Inherited evaluation provenance changed")
                return saved
        if self.prediction_store is not None:
            main = self.prediction_store.get(version) or {}
            actual = (main.get("actual") or {}).get("metrics", {})
            return actual
        return {}

    @staticmethod
    def _feedback_ref(row):
        return {"case_id": row["case_id"], "version": row["version"],
                "change": row["change"], "image": row["image"],
                "before": ({"version": row["before"]["version"],
                            "case_id": row["before"]["case_id"]} if row.get("before") else None),
                "after": ({"version": row["after"]["version"],
                           "case_id": row["after"]["case_id"]} if row.get("after") else None)}

    def _feedback_rows(self, version):
        feedback = self._stored_evaluation(version).get("object_feedback") or {}
        if not feedback.get("file"):
            raise APIError("feedback_unavailable", "No saved paired feedback for requested version")
        path = Path(feedback["file"]).resolve()
        if not path.is_relative_to(self.root / "evaluations"):
            raise ValueError("Paired feedback must be a host evaluation artifact")
        if sha256_file(path) != feedback.get("sha256"):
            raise ValueError("Paired feedback artifact changed")
        saved = read_json(path, max_bytes=32 * 1024**2)
        if saved.get("version") != version:
            raise ValueError("Paired feedback version mismatch")
        evaluation = self._stored_evaluation(version)
        from .business import json_sha256
        if (saved.get("images") != evaluation.get("evaluation_set", {}).get("images")
                or (saved.get("manifest_sha256") is not None and
                    saved["manifest_sha256"] != evaluation["evaluation_set"]["manifest_sha256"])
                or (self.business_profile and saved.get("profile_sha256") !=
                    json_sha256(self.business_profile))):
            raise ValueError("Paired feedback evaluation/profile provenance mismatch")
        if any(row.get("version") != version or row.get("parent") != saved.get("parent")
               for row in saved["rows"]):
            raise ValueError("Paired feedback row version/parent mismatch")
        return [{**row, "case_id": f"paired:{version}:{index}"}
                for index, row in enumerate(saved["rows"])]

    def evaluate_candidate(self, arguments, *, call_id=None):
        # Evaluation and forward capture share one GPU slot so a shared,
        # partially occupied GPU never runs two model passes concurrently.
        with (self.broker.evaluation() if self.broker else nullcontext()), \
                (self.broker.gpu() if self.broker else nullcontext()):
            return self._evaluate_candidate(arguments, call_id=call_id)

    def _evaluate_candidate(self, arguments, *, call_id=None):
        version = arguments["version"]
        self._require_prediction(version)
        if self.eval_manifest is not None:
            # Ignore partial limits: a fixed evaluation set must stay identical
            # across every candidate, otherwise P/R deltas are not comparable.
            limit = self.eval_limit
        else:
            limit = min(int(arguments.get("limit", self.eval_limit)), 512)
        self.budget.precharge({"evaluations": 1}, reason=f"evaluate {version}")
        record = self.adapter.registry().metadata(version)
        state = self._state(version)
        upstream_proof = None
        if self.upstream_policy is not None:
            parent = record["parents"][0]["id"] if record["parents"] else self.baseline
            upstream_proof = self.upstream_policy.validate(state, self._state(parent))
        path = self.root / "exports" / f"{version}-{record['state_sha256'][:16]}.pt"
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not path.exists():
            self.adapter.export(state, path)
        evaluation_dir = self.root / "evaluations"
        evaluation_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        size = self.eval_manifest_images or limit
        predictions_path = evaluation_dir / f"{version}-{size}.jsonl"
        raw_predictions_path = evaluation_dir / f"{version}-{size}-raw.jsonl"
        result = self.adapter.evaluate(
            path, limit=limit, manifest=self.eval_manifest,
            save_predictions=predictions_path,
            save_raw_predictions=raw_predictions_path,
        )
        fixed = result["metrics"]["fixed_confidence"]
        parent = record["parents"][0]["id"] if record["parents"] else None
        observation = {
            "version": version, "parent": parent,
            "weights_sha256": result["weights_sha256"],
            "images": result["image_count"], "ground_truth": result["ground_truth"],
            "precision": fixed["precision_micro"], "recall": fixed["recall_micro"],
            "f1": fixed["f1_micro"], "tp": fixed["tp"], "fp": fixed["fp"], "fn": fixed["fn"],
            "map50": result["metrics"]["map50"],
            "map50_95": result["metrics"].get("map50_95"),
            "detections_sha256": result["detections_sha256"],
            "predictions_file": str(predictions_path),
            "raw_predictions_file": str(raw_predictions_path),
            "job_id": record["metadata"].get("job_id"),
            "evaluation_images": result.get("images", []),
            "device": str(getattr(self.adapter, "device", "cpu")),
            "state_sha256": record["state_sha256"],
            "evaluation_set": {
                "fixed": self.eval_manifest is not None,
                "images": result["image_count"],
                "manifest_sha256": self.eval_manifest_sha256,
            },
        }
        if self.business_profile is not None:
            from .business import analyze_cache
            business = analyze_cache(
                raw_predictions_path, self.adapter.labels_dir(), self.business_profile,
                names=result["images"], device=str(self.adapter.device),
            )
            # Full per-object records stay in the artifact, not in every prompt.
            business_metrics = business.get("business", business)
            observation["business"] = {
                key: value for key, value in business_metrics.items()
                if key not in {"cases", "image_rows", "scientific", "scientific_cases",
                               "scientific_conf0.2@IoU.5",
                               "scientific_conf0.2_business_classes@IoU.5",
                               "user_thresholds@IoU.5",
                               "user_thresholds@IoU.5_confidence_first"}
            }
            atomic_json(evaluation_dir / f"{version}-{size}-business.json",
                        observation["business"])
            from .paired_feedback import from_caches
            baseline_raw = self._evidence_dir(self.baseline) / "predictions_raw.jsonl"
            if baseline_raw.is_file():
                from .business import selected_records, write_jsonl_new
                baseline_subset = evaluation_dir / (
                    f"{self.baseline}-{size}-paired-input-{secrets.token_hex(8)}.jsonl")
                write_jsonl_new(baseline_subset, selected_records(baseline_raw, result["images"]))
                paired = from_caches(
                    baseline_subset, raw_predictions_path, names=result["images"],
                    labels_dir=self.adapter.labels_dir(), profile=self.business_profile,
                    parent=self.baseline, version=version, device=str(self.adapter.device),
                )
                paired["baseline_source_raw_sha256"] = sha256_file(baseline_raw)
                paired_path = evaluation_dir / (
                    f"{version}-{size}-paired-{secrets.token_hex(8)}.json")
                atomic_json(paired_path, paired, create=True)
                observation["object_feedback"] = {
                    key: value for key, value in paired.items() if key != "rows"
                } | {"file": str(paired_path), "sha256": sha256_file(paired_path),
                     "objects_total": len(paired["rows"])}
            else:
                observation["object_feedback"] = {
                    "available": False, "parent": self.baseline,
                    "reason": "Baseline raw cache missing; no inference fallback",
                }
            baseline_business = (self.eval_baseline or {}).get("business")
            if baseline_business:
                observation["business_delta"] = {
                    key: float(observation["business"][key]) - float(baseline_business[key])
                    for key in ("precision", "recall", "f1")
                    if observation["business"].get(key) is not None
                    and baseline_business.get(key) is not None
                }
        local_baseline = None
        if parent and self.metric_lookup is not None:
            raw = (self.metric_lookup(parent)
                   if callable(self.metric_lookup)
                   else self.metric_lookup.get(parent))
            if raw:
                local_baseline = {
                    "version": parent,
                    "precision": raw.get("precision"),
                    "recall": raw.get("recall"),
                    "f1": raw.get("f1"),
                    "map50": raw.get("map50"),
                }
                # A fixed-manifest candidate must never be subtracted from a
                # full-split mAP50-95 baseline. Prefer the same-manifest value;
                # otherwise omit the field instead of emitting a false delta.
                if self.eval_manifest is not None:
                    if (self.eval_manifest_images == 128
                            and raw.get("map50_95_128") is not None
                            and raw.get("map50_95_128_source") == "fixed_128"):
                        local_baseline["map50_95"] = raw["map50_95_128"]
                        local_baseline["map50_95_source"] = "fixed_128"
                    elif (self.eval_manifest_images == 13356
                          and raw.get("map50_95") is not None):
                        local_baseline["map50_95"] = raw["map50_95"]
                        local_baseline["map50_95_source"] = raw.get(
                            "map50_95_source", "full_13356")
                elif raw.get("map50_95") is not None:
                    local_baseline["map50_95"] = raw["map50_95"]
                    local_baseline["map50_95_source"] = raw.get("map50_95_source")
        if local_baseline:
            observation["local_baseline"] = dict(local_baseline)
            observation["local_delta"] = {
                key: (float(value) - float(local_baseline[key]))
                for key, value in (
                    ("precision", fixed["precision_micro"]),
                    ("recall", fixed["recall_micro"]),
                    ("f1", fixed["f1_micro"]),
                    ("map50", result["metrics"]["map50"]),
                    ("map50_95", result["metrics"].get("map50_95")),
                )
                if local_baseline.get(key) is not None and value is not None
            }
        if self.eval_baseline:
            baseline_precision = self.eval_baseline.get("precision")
            baseline_recall = self.eval_baseline.get("recall")
            observation["baseline"] = {
                "version": self.eval_baseline.get("version", "W000"),
                "precision": baseline_precision, "recall": baseline_recall,
            }
            if baseline_precision is not None and baseline_recall is not None:
                observation["delta"] = {
                    "precision": fixed["precision_micro"] - float(baseline_precision),
                    "recall": fixed["recall_micro"] - float(baseline_recall),
                }
            if self.prediction_store is not None and self.prediction_store.has(version):
                metrics = {
                    "precision": fixed["precision_micro"],
                    "recall": fixed["recall_micro"],
                    "f1": fixed["f1_micro"],
                    "map50": result["metrics"]["map50"],
                    "map50_95": result["metrics"].get("map50_95"),
                }
                baseline = {"version": self.eval_baseline.get("version", "W000")}
                baseline.update({key: self.eval_baseline.get(key)
                                 for key in ("precision", "recall", "f1", "map50")})
                if all(value is not None for value in baseline.values()):
                    recorded = self.prediction_store.record_actual(
                        version, metrics=metrics, baseline=baseline,
                        local_baseline=local_baseline)
                    observation["prediction_comparison"] = recorded["comparison"]
        if self.prediction_store is not None:
            metrics = {
                "precision": fixed["precision_micro"],
                "recall": fixed["recall_micro"],
                "f1": fixed["f1_micro"],
                "map50": result["metrics"]["map50"],
                "map50_95": result["metrics"].get("map50_95"),
            }
            independent_baseline = {
                "version": (self.eval_baseline or {}).get("version", "W000")}
            independent_baseline.update({
                key: (self.eval_baseline or {}).get(key)
                for key in ("precision", "recall", "f1", "map50")})
            if all(value is not None for value in independent_baseline.values()):
                independent = self.prediction_store.record_independent_actual(
                    version, metrics=metrics, baseline=independent_baseline,
                    local_baseline=local_baseline)
                if independent:
                    observation["independent_predictions"] = independent
        observation["prediction_author"] = self.prediction_author
        if self.provenance:
            observation["provenance"] = self.provenance
        if upstream_proof is not None:
            observation["upstream_proof"] = upstream_proof
            self.upstream_policy.record_evaluation(
                version, upstream_proof, evaluation_set=observation["evaluation_set"],
                device=str(self.adapter.device),
            )
        self._record("evaluation", observation)
        return observation

    # ---------- history and rollback ----------

    def compare_versions(self, arguments, *, call_id=None):
        left, right = self._state(arguments["left"]), self._state(arguments["right"])
        limit = min(int(arguments.get("limit", 20)), 50)
        if set(left) != set(right):
            raise ValueError("Versions have different tensor keysets")
        changed = []
        for name in sorted(left):
            # reshape(-1) also makes 0-dim int64 buffers viewable as raw bytes.
            left_raw = left[name].detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            right_raw = right[name].detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            if not torch.equal(left_raw, right_raw):
                delta = (right[name].float() - left[name].float()).abs()
                changed.append({"name": name, "max_abs_delta": float(delta.max()),
                                "changed_elements": int((delta > 0).sum())})
        changed.sort(key=lambda item: item["max_abs_delta"], reverse=True)
        return {"left": arguments["left"], "right": arguments["right"],
                "changed_tensors": len(changed), "top_changes": changed[:limit],
                "state_hashes": {"left": state_kernel.state_hash(left),
                                 "right": state_kernel.state_hash(right)}}

    def activate_version(self, arguments, *, call_id=None):
        if not self.allow_activate:
            raise APIError(
                "permission",
                "Global activation is disabled in this RSI workspace. Reference an "
                "explicit version in each tool call; other researchers must not be "
                "affected by a shared active pointer.",
            )
        version = arguments["version"]
        if (self.require_prediction and self.prediction_store is not None
                and version != self.baseline):
            record = self.prediction_store.get(version)
            if record is None or record.get("actual") is None:
                raise APIError(
                    "prediction_required",
                    "A non-baseline version needs a frozen prediction and a recorded "
                    "actual evaluation before activation.",
                )
        self.adapter.registry().activate(version)
        self._record("activate", {"version": version})
        return {"active": self.adapter.registry().active, "version": version}

    def read_program_log(self, arguments, *, call_id=None):
        job_id = arguments["job_id"]
        if (not isinstance(job_id, str) or not job_id.startswith("p-")
                or not all(char in "0123456789abcdef" for char in job_id[2:])):
            raise APIError("invalid_job", "job_id 格式无效")
        if self.sandbox is None:
            raise APIError("sandbox_unavailable", "没有可用的研究沙箱")
        path = (self.sandbox.root / "jobs" / job_id / "run.log").resolve()
        if path.parent.parent != (self.sandbox.root / "jobs").resolve():
            raise APIError("unknown_job", "Unknown research job")
        if not path.is_file():
            raise APIError("missing_log", "该 job 没有可读日志")
        offset = int(arguments.get("offset", 0))
        limit = min(int(arguments.get("limit", 80)), 200)
        lines, total = [], 0
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for index, line in enumerate(stream):
                total = index + 1
                if index < offset:
                    continue
                if len(lines) < limit:
                    lines.append(line.rstrip("\n")[:4000])
        return {"job_id": job_id, "offset": offset, "returned": len(lines),
                "total_lines": total, "lines": lines,
                "note": "Full sandbox log; bounded page only."}

    def history(self, arguments, *, call_id=None):
        limit = min(int(arguments.get("limit", 20)), 100)
        versions = []
        for path in sorted(self.adapter.registry_root.glob("versions/W*")):
            if (path / "record.json").is_file():
                try:
                    record = self.adapter.registry().record(path.name)
                except Exception:
                    continue
                versions.append({"id": record["id"], "kind": record["kind"],
                                 "parents": [parent["id"] for parent in record["parents"]],
                                 "changed": {key: len(value)
                                             for key, value in record["changes"].items()},
                                 "noop": record["noop"], "metadata": record["metadata"]})
        events = self.journal.verify()[-limit:]
        return {"active": self.adapter.registry().active, "versions": versions[-limit:],
                "recent_events": [event["event"] for event in events]}

    def context_state(self):
        """Compact host state for the model context; never includes full tensors."""
        registry = self.adapter.registry()
        versions = []
        paths = sorted(self.adapter.registry_root.glob("versions/W*"))[-8:]
        for path in paths:
            if not (path / "record.json").is_file():
                continue
            try:
                # Metadata only: avoid reloading the 105 MB state archive on every
                # model decision just to render the compact context.
                record = registry._read_record(path.name)
            except Exception:
                continue
            versions.append({
                "id": record["id"], "parents": [item["id"] for item in record["parents"]],
                "operation": record["metadata"].get("operation"),
                "tensor": record["metadata"].get("tensor"),
                "factor": record["metadata"].get("factor"),
                "changed": {key: len(value) for key, value in record["changes"].items()},
                "noop": record["noop"],
            })
        value = {
            "active": registry.active,
            "working_version": self.working_version,
            "evidence_version": self.evidence_version,
            "data_view": self.data_view,
            "prediction_author": self.prediction_author,
            "provenance": self.provenance,
            "versions": versions,
            "budget": self.budget.snapshot(),
            "research_images": [path.name for path in self.images[:64]],
            "research_image_count": len(self.images),
            "program_default_image_count": min(self.program_image_limit or len(self.images),
                                                len(self.images)),
            "evidence_available": (self._evidence_dir() / "cases.jsonl").is_file(),
            "evaluation_set": {
                "fixed": self.eval_manifest is not None,
                "images": self.eval_manifest_images,
                "manifest_sha256": self.eval_manifest_sha256,
                "baseline": self.eval_baseline,
            },
            "upstream_experiments": (self.upstream_policy.snapshot()
                                     if self.upstream_policy is not None else None),
        }
        value["research_coverage"] = self.research_progress()
        return value

    def research_progress(self):
        from .research_coverage import coverage
        return coverage([row["event"] for row in self.journal.verify()],
                        self.research_requirements)

    def _check_exploration(self, proof):
        """Break a repeated-layer rut, without selecting the next layer/solver."""
        if not self.research_requirements or not proof:
            return
        from .research_coverage import layer
        progress = self.research_progress()
        if not {"backbone_layers", "neck_layers"} & set(progress["missing"]):
            return
        prior = [row["event"]["observation"].get("upstream_proof", {})
                 for row in self.journal.verify() if row["event"].get("kind") == "evaluation"]
        if len(prior) < 4:
            return
        previous = {layer(key) for item in prior[-4:] for key in item.get("changed_keys", [])}
        current = {layer(key) for key in proof.get("changed_keys", [])}
        current.discard(None)
        if current and current <= previous:
            raise APIError(
                "exploration_required",
                "Four evaluated probes already covered these layers. Before repeating them, "
                "analyze additional real Backbone/Neck layers with per-sample numerical "
                "evidence, or submit a probe of a different layer. Choose your own algorithm.")

    def _record(self, kind, observation):
        self.journal.append({"kind": kind, "time": time.time(), "observation": observation})
