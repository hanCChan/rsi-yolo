#!/usr/bin/env python
"""DM-RSI V2: capability-decoupled research with an Astra-owned generation plan.

The host guarantees execution, budgets, isolation, evidence binding and admission
checks.  Astra decides which historical models to continue from, what questions
to study, how the four research slots are grouped and what to do next.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from adapters.yolo26 import Yolo26Adapter  # noqa: E402
from agent.session import ResearchSession  # noqa: E402
from astra_api import APIError  # noqa: E402
from astra_api.schema import validate  # noqa: E402
from evolution import promotion  # noqa: E402
from evolution.population import (load_plan, population, save_plan,  # noqa: E402
                                  validate_dm_plan)
from experience.data_programs import DataProgramStore  # noqa: E402
from experience.episode_store import EpisodeStore  # noqa: E402
from experience.mechanism_observations import ObservationStore  # noqa: E402
from experience.prediction_records import PredictionStore  # noqa: E402
from kernel.budget import Budget  # noqa: E402
from kernel.common import Journal, canonical_json, sha256, sha256_file  # noqa: E402
from learning.mechanism_bank import MechanismBank  # noqa: E402
from scheduler.parallel_research import ParallelResearch, WorkerSpec  # noqa: E402
from scheduler.research_claims import ResearchClaims  # noqa: E402
from scheduler.resource_broker import ResourceBroker  # noqa: E402
import prompts  # noqa: E402
import rsi_cap  # noqa: E402
import rsi_v1  # noqa: E402

DM = ROOT / "dm-rsi"
DM_STATE = DM / "state"
DM_RUNTIME = ROOT / ".runtime" / "model" / "dm-rsi"
CONFIG = ROOT / "configs" / "dm_rsi.yaml"
DEV_IMAGES = ROOT.parent / "datasets" / "images" / "dev_8381"
DEV_LABELS = ROOT.parent / "datasets" / "labels" / "dev_8381"
FULL_IMAGES = ROOT.parent / "datasets" / "images" / "val_coco_part_4"
FULL_LABELS = ROOT.parent / "datasets" / "labels" / "val_coco_part_4"
STAGE1_METRICS = ROOT / "pilot-01" / "validation" / "metrics"

EXPERTS = ("D", "U", "E", "V")
EXPERT_NAMES = {
    "D": "Astra-D / data and computation-relation scientist",
    "U": "Astra-U / mechanism understanding scientist",
    "E": "Astra-E / weight and computation editor",
    "V": "Astra-V / scientific critic and verifier",
}

# Direct tools stay compact so the action protocol stays below the 32-tool limit.
# Everything else is reachable through `research_action` with the same schemas.
DIRECT_TOOLS = {
    "list_cases", "read_case", "compare_candidate_errors", "inspect_model",
    "list_state", "tensor_info", "read_tensor", "forward_capture", "trace_case",
    "case_intervention", "run_research_program", "submit_replacements",
    "evaluate_candidate", "freeze_prediction", "prediction_status",
    "freeze_independent_prediction", "search_knowledge", "submit_knowledge",
    "revise_knowledge", "read_episode", "list_evaluations", "list_data_programs",
    "read_data_artifact", "register_data_program", "record_observation",
    "list_research_actions", "research_action",
}

# CLI-reported modelUsage for gpt-6.2-astra: contextWindow=200000,
# maxOutputTokens=32000.  G3's 16 failures began when input reached ~190K.
CONTEXT_MAX_TOKENS = 200000
CONTEXT_RESERVED_OUTPUT_TOKENS = 24000
CONTEXT_SAFETY_MARGIN_TOKENS = 8000


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True),
                         encoding="utf-8")
    os.replace(temporary, path)


def load_dm_config():
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Invalid dm_rsi.yaml")
    schema = value.get("schema_version")
    if schema == 1:
        parents = value.get("parents") or {}
        value = {
            "schema_version": 3,
            "generation": value.get("generation", 1),
            "experts": list(EXPERTS),
            "steps_per_expert": max((value.get("steps") or {}).values() or [3]),
            "waves": 1,
            "recent_messages": 8,
            "research_size": value.get("research_size", 24),
            "eval_manifest": value.get("eval_manifest", "pilot-01/eval_128.json"),
            "baseline": value.get("baseline", "pilot-01/w000_eval_128.json"),
            "registry_root": ".runtime/model/pilot-01/registry",
            "require_independent_prediction": False,
            "full_evaluate_best": False,
            "bootstrap_target": parents.get("E") or parents.get("D") or "W000",
            "bootstrap_focus": "Legacy DM-RSI generation migrated to schema 3.",
            "budget": value.get("budget", {}),
            "resources": value.get("resources", {}),
        }
    required = {"schema_version", "generation", "experts", "steps_per_expert", "waves",
                "recent_messages", "research_size", "eval_manifest", "baseline",
                "registry_root", "require_independent_prediction",
                "full_evaluate_best", "budget", "resources"}
    if value.get("schema_version") != 3 or not required <= set(value):
        raise ValueError("Invalid dm_rsi.yaml schema")
    if set(value["experts"]) != set(EXPERTS):
        raise ValueError("DM-RSI needs exactly D/U/E/V")
    values = dict(value)
    values["bootstrap_target"] = values.get("bootstrap_target") or values.get("target") or "W000"
    values["bootstrap_focus"] = values.get("bootstrap_focus") or values.get("focus") or ""
    if not isinstance(values["bootstrap_focus"], str) or not values["bootstrap_focus"].strip():
        raise ValueError("bootstrap_focus is required for generation 1")
    for key in ("decisions", "forwards", "evaluations", "candidates", "programs"):
        if key not in values["budget"]:
            raise ValueError(f"budget.{key} is required")
    # loop_reserve: decisions set aside for evaluation/feedback after exploration.
    # Defaults to 0 for backward compatibility; set to e.g. 12 in dm_rsi.yaml.
    values["budget"].setdefault("loop_reserve", 0)
    for key in ("evaluation_slots", "program_slots", "gpu_slots"):
        if key not in values["resources"]:
            raise ValueError(f"resources.{key} is required")
    values.setdefault("auto_promote", False)
    values.setdefault("full_eval_gpus", "0,1,2,3")
    return values


def plan_fingerprint(plan):
    return sha256(canonical_json({
        "generation": plan.get("generation"),
        "mode": plan.get("mode"),
        "tracks": plan.get("tracks"),
        "assignments": plan.get("assignments"),
        "rationale": plan.get("rationale"),
    }))


def bootstrap_plan(config):
    target = config["bootstrap_target"]
    return {
        "schema_version": 1,
        "generation": config["generation"],
        "workers": len(EXPERTS),
        "mode": "shared_target",
        "tracks": [{
            "id": "T0", "target": target, "focus": config["bootstrap_focus"],
            "mode": "A", "control": target == "W000", "data_view": None,
            "rationale": "Generation 1 bootstrap plan from configs/dm_rsi.yaml.",
        }],
        "assignments": {role: "T0" for role in EXPERTS},
        "rationale": "Initial shared-target generation; later generations must use an "
                     "Astra-authored plan under dm-rsi/plans/.",
    }


def build_metric_lookup():
    records = rsi_v1.build_metric_lookup()
    for generation_dir in sorted(DM_STATE.glob("generation-*")):
        journal = generation_dir / "journal.jsonl"
        if not journal.is_file():
            continue
        for line in journal.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)["event"]
            if event.get("kind") != "evaluation":
                continue
            observation = event.get("observation", {})
            version = observation.get("version")
            if not version:
                continue
            records.setdefault(version, {}).update({
                "precision": observation.get("precision"),
                "recall": observation.get("recall"),
                "f1": observation.get("f1"),
                "map50": observation.get("map50"),
                "map50_95_128": observation.get("map50_95"),
                "map50_95_128_source": "fixed_128",
            })
    for path in sorted(DM.glob("full-eval-W*.json")):
        try:
            payload = read_json(path)
        except Exception:
            continue
        version, metrics = payload.get("version"), payload.get("metrics") or {}
        fixed = metrics.get("fixed_confidence") or {}
        if not version:
            continue
        update = {
            "full_precision": fixed.get("precision_micro"),
            "full_recall": fixed.get("recall_micro"),
            "full_f1": fixed.get("f1_micro"),
            "full_map50": metrics.get("map50"),
            "full_map50_95": metrics.get("map50_95"),
            "full_images": payload.get("images"),
        }
        per_class = metrics.get("per_class") or []
        if per_class:
            update["per_class_ap50"] = {
                str(item["class_id"]): item["ap50"]
                for item in per_class if item.get("ap50") is not None
            }
            update["per_class_ap50_95"] = {
                str(item["class_id"]): item["ap50_95"]
                for item in per_class if item.get("ap50_95") is not None
            }
            update["per_class_names"] = {
                str(item["class_id"]): item.get("class_name", str(item["class_id"]))
                for item in per_class
            }
        records.setdefault(version, {}).update(update)
    for path in sorted(DM.glob("dev-eval-W*.json")):
        try:
            payload = read_json(path)
        except Exception:
            continue
        version, metrics = payload.get("version"), payload.get("metrics") or {}
        fixed = metrics.get("fixed_confidence") or {}
        if not version:
            continue
        records.setdefault(version, {}).update({
            "dev_precision": fixed.get("precision_micro"),
            "dev_recall": fixed.get("recall_micro"),
            "dev_f1": fixed.get("f1_micro"),
            "dev_map50": metrics.get("map50"),
            "dev_map50_95": metrics.get("map50_95"),
            "dev_images": metrics.get("images"),
        })
    for version, metrics in records.items():
        if (metrics.get("map50_95") is not None
                and metrics.get("map50_95_source") != "full_13356"):
            metrics["map50_95_128"] = metrics.pop("map50_95")
            metrics["map50_95_128_source"] = "fixed_128"
        if metrics.get("full_map50_95") is not None:
            metrics["map50_95"] = metrics["full_map50_95"]
            metrics["map50_95_source"] = "full_13356"
    return records


def global_best(metric_lookup, universe=None):
    scored = []
    allowed = set(universe) if universe is not None else None
    for version, metrics in metric_lookup.items():
        if allowed is not None and version not in allowed:
            continue
        precision, recall = metrics.get("precision"), metrics.get("recall")
        if precision is None or recall is None:
            continue
        scored.append((version, float(precision), float(recall)))
    if not scored:
        return "W000", {}
    scored.sort(key=lambda item: (-(item[1] + item[2]), -item[1], -item[2], item[0]))
    version = scored[0][0]
    return version, metric_lookup.get(version, {})


class DMContext:
    def __init__(self, config, pilot):
        DM_STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
        DM_RUNTIME.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.config = config
        self.pilot = pilot
        self.generation = int(config["generation"])
        generation_state = DM_STATE / f"generation-{self.generation}"
        generation_state.mkdir(parents=True, exist_ok=True, mode=0o700)
        budget_limits = config["budget"]
        budget_journal = generation_state / "budget" / "budget.jsonl"
        if budget_journal.is_file():
            try:
                first = json.loads(budget_journal.read_text(encoding="utf-8").splitlines()[0])
                budget_limits = first["event"]["limits"]
            except Exception:
                pass
        self.budget = Budget(generation_state / "budget", budget_limits)
        self.journal = Journal(generation_state / "journal.jsonl")
        self.claims = ResearchClaims(DM_STATE / "claims.sqlite3")
        self.knowledge = MechanismBank(DM_STATE / "knowledge.sqlite3")
        self.episodes = EpisodeStore(DM_STATE / "episodes.sqlite3")
        self.predictions = PredictionStore(DM_STATE / "predictions.sqlite3")
        self.data_views = rsi_v1.DataViewStore(DM_STATE / "data_views.sqlite3")
        self.data_programs = DataProgramStore(DM_STATE / "data_programs.sqlite3")
        self.observations = ObservationStore(DM_STATE / "observations.sqlite3")
        self.metric_lookup = build_metric_lookup()
        self.broker = ResourceBroker(**config["resources"])
        self.registry_root = (ROOT / config["registry_root"]).resolve()
        self.trajectory_path = DM / f"trajectory-g{self.generation}.jsonl"
        self.plan = load_plan(DM / "plans" / f"generation-{self.generation}.json")
        self.champion = read_json(DM / "champions.json", {
            "schema_version": 1,
            "champion": global_best(self.metric_lookup)[0],
            "metrics": global_best(self.metric_lookup)[1],
            "history": [],
        })
        self.selection = read_json(DM / f"selection-g{self.generation}.json")
        self.before = set()
        self.run_start = time.time()
        self.artifact_since = self.run_start
        self._duplicate_cache = {}
        self._tracks = {}
        self._assignments = {}
        self.handoff = None
        self._adapter = None

    def adapter(self):
        if self._adapter is None:
            self._adapter = Yolo26Adapter(rsi_v1.SOURCE, expected_sha256=rsi_v1.SOURCE_SHA,
                                          registry_root=self.registry_root)
        return self._adapter

    def refresh_metrics(self):
        """Rebuild the shared metric index after a real evaluation completed."""
        self.metric_lookup = build_metric_lookup()
        return self.metric_lookup

    def set_plan(self, plan):
        self.plan = plan
        self._tracks = {track["id"]: dict(track) for track in plan["tracks"]}
        self._assignments = dict(plan["assignments"])
        for track in self._tracks.values():
            view_id = track.get("data_view")
            track["_view_spec"] = (self.data_views.get(view_id)["spec"]
                                   if view_id is not None else None)

    def track_for(self, role):
        track_id = self._assignments[role]
        return self._tracks[track_id]

    def target_for(self, role):
        return self.track_for(role)["target"]

    def targets(self):
        return sorted({track["target"] for track in self._tracks.values()})

    def validate_targets(self):
        adapter = self.adapter()
        for target in self.targets():
            adapter.registry().record(target)
        return adapter

    def validate_plan(self, plan):
        if plan.get("generation") != self.generation:
            raise ValueError("plan generation does not match the run generation")
        members = population(self.adapter().registry(), self.metric_lookup)
        views = self.data_views.list(500)
        if set(plan.get("assignments") or {}) != set(EXPERTS):
            raise ValueError("plan must assign exactly D/U/E/V")
        validate_dm_plan(plan, members, workers=len(EXPERTS),
                         data_view_ids={view["id"] for view in views})
        return plan


def data_tools(context, sandbox, *, allow_register=True, author="Astra"):
    def listing(arguments, *, call_id=None):
        return {"programs": context.data_programs.list(
            limit=min(int(arguments.get("limit", 50)), 200))}

    def register(arguments, *, call_id=None):
        if not allow_register:
            raise APIError("permission", "Data-program registration is disabled here")
        job_id = arguments["job_id"]
        if (not isinstance(job_id, str) or not job_id.startswith("p-")
                or not all(char in "0123456789abcdef" for char in job_id[2:])):
            raise APIError("invalid_job", "job_id 格式无效")
        job_dir = (sandbox.root / "jobs" / job_id).resolve()
        if job_dir.parent != (sandbox.root / "jobs").resolve():
            raise APIError("unknown_job", "Unknown research job")
        try:
            return context.data_programs.register(
                job_dir=job_dir, name=arguments["name"],
                description=arguments.get("description"), author=author,
                parent_id=arguments.get("parent_id"),
                version_label=arguments.get("version"),
            )
        except Exception as error:
            raise APIError("invalid_data_program", str(error)) from None

    def read(arguments, *, call_id=None):
        value = context.data_programs.get(arguments["program_id"])
        if value is None:
            raise APIError("unknown_data_program", "Unknown data program")
        return value

    def artifact(arguments, *, call_id=None):
        try:
            path = context.data_programs.artifact_path(
                arguments["program_id"], arguments["file"], sandbox.root)
        except Exception as error:
            raise APIError("invalid_artifact", str(error)) from None
        offset = int(arguments.get("offset", 0))
        limit = min(int(arguments.get("limit", 120)), 400)
        if path.stat().st_size > 16 * 1024 * 1024:
            raise APIError("artifact_too_large", "Artifact is too large to page as text")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return {"program_id": arguments["program_id"], "file": arguments["file"],
                "offset": offset, "total_lines": len(lines),
                "returned": len(lines[offset:offset + limit]),
                "lines": lines[offset:offset + limit]}

    tools = {
        "list_data_programs": {
            "description": "List versioned data programs with lineage, validation status and artifacts.",
            "schema": {"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            }, "additionalProperties": False},
            "handler": listing,
        },
        "read_data_program": {
            "description": "Read one data program's metadata, lineage and validation record.",
            "schema": {"type": "object", "properties": {
                "program_id": {"type": "integer", "minimum": 1},
            }, "required": ["program_id"], "additionalProperties": False},
            "handler": read,
        },
        "read_data_artifact": {
            "description": "Read a bounded text page of one real data-program artifact.",
            "schema": {"type": "object", "properties": {
                "program_id": {"type": "integer", "minimum": 1},
                "file": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 400},
            }, "required": ["program_id", "file"], "additionalProperties": False},
            "handler": artifact,
        },
        "register_data_program": {
            "description": "Register a real run_research_program job as a versioned data program. parent_id records evolution lineage.",
            "schema": {"type": "object", "properties": {
                "name": {"type": "string"}, "job_id": {"type": "string"},
                "description": {"type": "string"},
                "parent_id": {"type": "integer", "minimum": 1},
                "version": {"type": "string"},
            }, "required": ["name", "job_id"], "additionalProperties": False},
            "handler": register,
        },
    }
    return tools


def _working_state_path(context, role):
    return DM_RUNTIME / "working_state" / f"g{context.generation}-{role}.json"


def read_working_state(context, role):
    path = _working_state_path(context, role)
    return read_json(path, {})


def write_working_state(context, role, state):
    path = _working_state_path(context, role)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(path, dict(state, _updated=time.time()))


def observation_tools(context, role):
    def record(arguments, *, call_id=None):
        return context.observations.record(
            version=arguments["version"], author=f"Astra-{role}",
            label=arguments["label"], observation=arguments["observation"],
            evidence=arguments.get("evidence"))

    def listing(arguments, *, call_id=None):
        return {"observations": context.observations.list(
            version=arguments.get("version"), author=arguments.get("author"),
            limit=min(int(arguments.get("limit", 50)), 200))}

    return {
        "record_observation": {
            "description": "Attach an Astra-selected intermediate computation observation to a model version. Use for activation changes, counterfactuals and failure analyses.",
            "schema": {"type": "object", "properties": {
                "version": {"type": "string"}, "label": {"type": "string"},
                "observation": {"type": ["object", "array"]},
                "evidence": {"type": "array", "items": {"type": "string"}},
            }, "required": ["version", "label", "observation"],
                "additionalProperties": False},
            "handler": record,
        },
        "list_observations": {
            "description": "List recorded mechanism observations, optionally filtered by version or author.",
            "schema": {"type": "object", "properties": {
                "version": {"type": "string"}, "author": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            }, "additionalProperties": False},
            "handler": listing,
        },
    }


def dm_tools(context, role):
    def list_candidates(arguments, *, call_id=None):
        return {"candidates": candidate_rows(
            context, limit=min(int(arguments.get("limit", 30)), 100),
            scan_duplicates=bool(arguments.get("scan_duplicates", False)))}

    def list_promotions(arguments, *, call_id=None):
        rows = []
        for path in sorted((DM / "promotions").glob("generation-*.json")):
            rows.append(read_json(path))
        return {"promotions": rows[-min(int(arguments.get("limit", 20)), 100):],
                "champion": context.champion}

    def evaluate_on_dev(arguments, *, call_id=None):
        """Run the 8,381-image development evaluator on a candidate version.

        Use when fixed-128 metrics are flat or when you have mechanism evidence
        suggesting improvement is in a low-frequency or low-confidence tail that
        128 images cannot cover.  Results land in build_metric_lookup immediately
        (the next collaboration-board refresh will show dev_precision/dev_recall).
        Cost: ~60-90 GPU-seconds; uses all gpus in full_eval_gpus."""
        version = arguments["version"]
        payload = development_evaluate(context, version)
        context.refresh_metrics()
        fixed = (payload.get("metrics") or {}).get("fixed_confidence") or {}
        return {
            "version": version,
            "split": "dev_8381",
            "images": (payload.get("metrics") or {}).get("images"),
            "precision": fixed.get("precision_micro"),
            "recall": fixed.get("recall_micro"),
            "f1": fixed.get("f1_micro"),
            "map50": (payload.get("metrics") or {}).get("map50"),
            "map50_95": (payload.get("metrics") or {}).get("map50_95"),
            "note": ("dev_8381 metrics are now in the shared metric lookup. "
                     "If 128-image metrics do not regress and dev_8381 shows Pareto "
                     "improvement, this candidate is eligible for promotion via the "
                     "dev path; formal activation will be confirmed by promotion_gate "
                     "on the same dev_8381 manifest."),
        }

    return {
        "list_candidates": {
            "description": "List candidate versions created this generation with parent/global deltas, duplicate flags and independent-prediction validity.",
            "schema": {"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "scan_duplicates": {"type": "boolean"},
            }, "additionalProperties": False},
            "handler": list_candidates,
        },
        "list_promotions": {
            "description": "List promotion decisions, champion history and the current champion.",
            "schema": {"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            }, "additionalProperties": False},
            "handler": list_promotions,
        },
        "evaluate_on_dev": {
            "description": ("Run the frozen 8,381-image development evaluator on a candidate. "
                            "Use when fixed-128 metrics are flat but you have mechanism evidence "
                            "(e.g. the change is in a low-confidence or low-frequency tail 128 images "
                            "cannot cover). Results enter the shared metric lookup immediately; "
                            "if 128-image metrics do not regress and dev_8381 shows Pareto improvement, "
                            "this candidate is eligible for promotion via the dev path."),
            "schema": {"type": "object", "properties": {
                "version": {"type": "string"},
            }, "required": ["version"], "additionalProperties": False},
            "handler": evaluate_on_dev,
        },
        "update_working_state": {
            "description": (
                "Persist your current research working state so it survives message-window "
                "truncation.  Call this after any important hypothesis, observation, "
                "counterexample, or when you change research direction.  The state is "
                "injected into every subsequent domain_context, so key evidence stays "
                "reachable even after 8+ rounds of messages are dropped.  "
                "Fields: current_question (str), hypotheses (list), "
                "verified_observations (list), counterexamples (list), "
                "artifact_refs (list of job/program/version ids), "
                "pending_experiments (list), next_step (str).  "
                "Omit fields you don't need; existing fields not supplied are preserved."
            ),
            "schema": {"type": "object", "properties": {
                "current_question": {"type": "string"},
                "hypotheses": {"type": "array", "items": {"type": "string"}},
                "verified_observations": {"type": "array", "items": {"type": "string"}},
                "counterexamples": {"type": "array", "items": {"type": "string"}},
                "artifact_refs": {"type": "array", "items": {"type": "string"}},
                "pending_experiments": {"type": "array", "items": {"type": "string"}},
                "next_step": {"type": "string"},
            }, "additionalProperties": False},
            "handler": lambda arguments, call_id=None: (
                write_working_state(context, role,
                                    {**read_working_state(context, role),
                                     **{k: v for k, v in arguments.items()}})
                or {"saved": True, "role": role,
                    "state": read_working_state(context, role)}
            ),
        },
    }


def candidate_rows(context, limit=50, *, scan_duplicates=False):
    registry = context.adapter().registry()
    baseline_metrics = context.metric_lookup.get("W000", {})
    versions = []
    for path in sorted(registry.versions.glob("W*")):
        if not (path / "record.json").is_file():
            continue
        if context.before and path.name in context.before:
            continue
        try:
            record = registry.metadata(path.name)
        except Exception:
            continue
        metadata = record.get("metadata") or {}
        if context.before and metadata.get("dm_generation") not in (None, context.generation):
            continue
        metrics = context.metric_lookup.get(path.name, {})
        parent = record["parents"][0]["id"] if record["parents"] else None
        parent_metrics = context.metric_lookup.get(parent, {}) if parent else {}
        duplicates = None
        if scan_duplicates and metrics.get("precision") is not None:
            if path.name not in context._duplicate_cache:
                prior = [item.name for item in sorted(registry.versions.glob("W*"))
                         if (item / "record.json").is_file() and item.name != path.name]
                context._duplicate_cache[path.name] = promotion.near_duplicate(
                    registry, path.name, prior)
            duplicates = context._duplicate_cache[path.name]
        independent = context.predictions.independent_before_actual(path.name)
        creator = f"Astra-{metadata.get('expert')}" if metadata.get("expert") else "astra"
        independent = [item for item in independent if item["author"] != creator]
        versions.append({
            "version": path.name, "parent": parent, "noop": record["noop"],
            "metadata": metadata, "metrics": metrics,
            "parent_metrics": parent_metrics,
            "w000_metrics": baseline_metrics,
            "vs_w000": (promotion.deltas(metrics, baseline_metrics)
                        if metrics and baseline_metrics else {}),
            "duplicate_of": (duplicates or {}).get("duplicate_of"),
            "duplicate_distance": (duplicates or {}).get("max_abs_delta"),
            "independent_before_actual": independent,
            "independent_verified": bool(independent),
            "status": ("duplicate" if duplicates else
                       "evaluated" if metrics.get("precision") is not None else "unevaluated"),
        })
    versions.sort(key=lambda item: int(item["version"][1:]), reverse=True)
    return versions[:min(int(limit), 200)]


def active_data_programs(context, limit=50):
    rows = []
    for program in context.data_programs.list(limit):
        rows.append({
            "id": program["id"], "name": program["name"],
            "description": program.get("description"), "author": program.get("author"),
            "status": program.get("status"), "parent_id": program.get("parent_id"),
            "version": program.get("version"),
            "files": [item["name"] for item in program.get("files", [])],
            "validation": (program.get("validation") or {}).get("status"),
        })
    return rows


def data_program_previews(context, program, limit=2, chars=1800):
    previews = {}
    for item in program.get("files", [])[:limit]:
        try:
            path = context.data_programs.artifact_path(program["id"], item["name"])
            previews[item["name"]] = path.read_text(
                encoding="utf-8", errors="replace")[:chars]
        except Exception:
            continue
    return previews


def _clip_text(value, limit):
    if value is None:
        return None
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return value if len(value) <= limit else value[:limit] + f"...[+{len(value) - limit} chars]"


def _metric_summary(metrics):
    if not isinstance(metrics, dict):
        return {}
    keys = ("precision", "recall", "f1", "map50", "map50_95",
            "full_map50", "full_map50_95", "dev_precision", "dev_recall")
    result = {key: metrics.get(key) for key in keys if metrics.get(key) is not None}
    return result


def compact_knowledge(context, limit=12):
    rows = []
    for item in context.knowledge.top(limit):
        rows.append({
            "id": item.get("id"), "kind": item.get("kind"),
            "statement": _clip_text(item.get("statement"), 300),
            "confidence": item.get("confidence"),
        })
    return rows


def compact_playbook(path=None, limit=6000):
    """Load the learned playbook into compact expert context, if present."""
    path = Path(path) if path is not None else DM / "learned-playbook.json"
    payload = read_json(path)
    if not payload:
        return None
    try:
        playbook = rsi_cap.validate_playbook(payload)
    except Exception as error:
        return {"error": str(error)[:300], "path": str(path)}
    return {"hash": playbook["hash"], "entries": len(playbook["entries"]),
            "path": str(path),
            "text": rsi_cap.render_playbook(playbook, limit=limit)}


def playbook_status(path=None):
    value = compact_playbook(path)
    if value is None:
        return None
    return {key: item for key, item in value.items() if key != "text"}


def compact_data_programs(context, limit=16):
    rows = []
    for program in context.data_programs.list(limit):
        rows.append({
            "id": program.get("id"), "name": program.get("name"),
            "author": program.get("author"), "status": program.get("status"),
            "parent_id": program.get("parent_id"), "version": program.get("version"),
            "description": _clip_text(program.get("description"), 260),
            "files": [item["name"] for item in program.get("files", [])],
        })
    return rows


def compact_candidates(context, limit=8):
    rows = []
    for item in candidate_rows(context, limit=limit):
        rows.append({
            "version": item.get("version"), "parent": item.get("parent"),
            "status": item.get("status"), "noop": item.get("noop"),
            "metrics": _metric_summary(item.get("metrics")),
            "parent_metrics": _metric_summary(item.get("parent_metrics")),
            "independent_verified": item.get("independent_verified"),
        })
    return rows


def _compact_ap_summary(context):
    result = {}
    for version, metrics in context.metric_lookup.items():
        if not isinstance(metrics, dict):
            continue
        summary = _metric_summary(metrics)
        if summary:
            result[version] = summary
    return result


def compact_collaboration_board(context):
    """The prompt-visible board. Full entries stay retrievable through tools.

    G3's first prompt embedded 144 KB of knowledge/program previews and started
    at 149 K input tokens. This view keeps identities, counts and short evidence
    statements; search_knowledge/list_data_programs/read_data_artifact and
    read_episode remain the on-demand access paths.
    """
    context.refresh_metrics()
    best_version, best_metrics = global_best(
        context.metric_lookup, context.before if context.before else None)
    tracks = []
    for track in context.plan["tracks"]:
        tracks.append({
            "id": track["id"], "target": track["target"],
            "focus": _clip_text(track.get("focus"), 700),
            "mode": track.get("mode", "A"),
            "control": bool(track.get("control")),
            "experts": [role for role in EXPERTS
                        if context._assignments.get(role) == track["id"]],
        })
    claims = []
    for item in context.claims.summary(limit=12):
        claims.append({
            "topic": item.get("topic"), "owner": item.get("owner"),
            "status": item.get("status"),
            "summary": _clip_text(item.get("summary"), 240),
        })
    budget = context.budget.snapshot() if hasattr(context, "budget") else {}
    return {
        "generation": context.generation,
        "plan": {
            "generation": context.plan.get("generation"),
            "mode": context.plan.get("mode"),
            "tracks": tracks,
            "assignments": context.plan.get("assignments"),
            "rationale": _clip_text(context.plan.get("rationale"), 1600),
        },
        "champion": {
            "champion": (context.champion or {}).get("champion"),
            "metrics": _metric_summary((context.champion or {}).get("metrics")),
        },
        "global_best": {"version": best_version,
                        "metrics": _metric_summary(best_metrics)},
        "knowledge": compact_knowledge(context, limit=12),
        "data_programs": compact_data_programs(context, limit=16),
        "candidates": compact_candidates(context, limit=8),
        "observations": context.observations.summary(limit=10),
        "claims": claims,
        "episodes": [{"id": item.get("id"), "version": item.get("version"),
                      "worker": item.get("worker"), "parent": item.get("parent")}
                     for item in context.episodes.list(limit=12)],
        "ap_summary": _compact_ap_summary(context),
        "budget_remaining": budget.get("remaining") if budget else None,
        "budget_note": ("budget_remaining is measured after the current decision "
                        "has been reserved; remaining=0 still permits the decision "
                        "already in progress."),
        "details_note": (
            "This board is a compact index. Full knowledge statements, program "
            "descriptions/artifacts, candidate metadata and episodes are available "
            "through search_knowledge, list_data_programs, read_data_artifact, "
            "list_candidates, read_episode and list_research_actions."
        ),
    }


def collaboration_board(context):
    context.refresh_metrics()
    best_version, best_metrics = global_best(
        context.metric_lookup, context.before if context.before else None)
    tracks = []
    for track in context.plan["tracks"]:
        tracks.append({
            "id": track["id"], "target": track["target"], "focus": track["focus"],
            "mode": track.get("mode", "A"),
            "control": bool(track.get("control")),
            "experts": [role for role in EXPERTS
                        if context._assignments.get(role) == track["id"]],
        })
    programs = []
    for program in context.data_programs.list(20):
        programs.append({
            "id": program["id"], "name": program["name"],
            "description": program.get("description"), "author": program.get("author"),
            "status": program.get("status"), "parent_id": program.get("parent_id"),
            "files": [item["name"] for item in program.get("files", [])],
            "previews": data_program_previews(context, program),
        })
    # Collect per-class AP summary for versions that have full-eval data
    ap_table = {}
    for version, metrics in context.metric_lookup.items():
        pc_ap50 = metrics.get("per_class_ap50")
        pc_ap50_95 = metrics.get("per_class_ap50_95")
        pc_names = metrics.get("per_class_names")
        if pc_ap50 or pc_ap50_95:
            ap_table[version] = {
                "map50": metrics.get("full_map50"),
                "map50_95": metrics.get("full_map50_95"),
                "per_class_ap50": pc_ap50,
                "per_class_ap50_95": pc_ap50_95,
                "class_names": pc_names,
            }

    budget_snap = context.budget.snapshot() if hasattr(context, "budget") else {}

    return {
        "generation": context.generation,
        "plan": {key: context.plan[key] for key in
                 ("schema_version", "generation", "mode", "tracks",
                  "assignments", "rationale")},
        "tracks": tracks,
        "champion": context.champion,
        "global_best": {"version": best_version, "metrics": best_metrics},
        "previous_promotion": read_json(
            DM / "promotions" / f"generation-{context.generation - 1}.json"),
        "knowledge": context.knowledge.summary(40),
        "data_programs": programs,
        "candidates": candidate_rows(context, limit=30),
        "observations": context.observations.summary(limit=30),
        "claims": context.claims.summary(limit=25),
        "episodes": [{"id": item.get("id"), "version": item.get("version"),
                      "worker": item.get("worker"), "parent": item.get("parent")}
                     for item in context.episodes.list(limit=15)],
        "tool_model": {
            "direct_tools": sorted(DIRECT_TOOLS),
            "note": "Actions not directly declared are callable through research_action.",
        },
        "ap_table": ap_table,
        "budget_remaining": budget_snap.get("remaining") if budget_snap else None,
    }


def _compact_working(value):
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if isinstance(item, list):
            result[key] = [_clip_text(entry, 400) for entry in item[:12]]
        elif isinstance(item, str):
            result[key] = _clip_text(item, 800)
        else:
            result[key] = item
    return result


def domain_context(context, role, workspace):
    context.refresh_metrics()
    state = workspace.context_state()
    track = context.track_for(role)
    ap_summary = _compact_ap_summary(context)
    working = _compact_working(read_working_state(context, role))
    state["dm"] = {
        "generation": context.generation, "role": role,
        "track": {"id": track["id"], "target": track["target"],
                  "focus": _clip_text(track["focus"], 700),
                  "control": bool(track.get("control"))},
        "collaborators": [other for other in EXPERTS
                          if other != role
                          and context._assignments[other] == track["id"]],
        "knowledge": compact_knowledge(context, limit=12),
        "learned_playbook": compact_playbook(),
        "data_programs": compact_data_programs(context, limit=12),
        "candidates": compact_candidates(context, limit=8),
        "observations": context.observations.summary(limit=10),
        "champion": {
            "champion": (context.champion or {}).get("champion"),
            "metrics": _metric_summary((context.champion or {}).get("metrics")),
        },
        "claims": [{"topic": item.get("topic"), "owner": item.get("owner"),
                    "status": item.get("status"),
                    "summary": _clip_text(item.get("summary"), 240)}
                   for item in context.claims.summary(limit=12)],
        "other_tracks": [{"id": item["id"], "target": item["target"],
                          "experts": [name for name in EXPERTS
                                      if context._assignments[name] == item["id"]]}
                         for item in context.plan["tracks"] if item["id"] != track["id"]],
        "ap_summary": ap_summary,
        "working_state": working if working else None,
        "budget_note": ("budget_remaining in host_state is measured after the "
                        "current decision has been reserved; remaining=0 still "
                        "permits the decision already in progress."),
        "details_note": (
            "Compact host state. Full knowledge/program/candidate/episode records "
            "are available through the declared research tools."
        ),
    }
    return state


def expert_tools(role, workspace, context):
    all_tools = {}
    all_tools.update(workspace.tools())
    all_tools.update(context.claims.tools(role))
    all_tools.update(rsi_v1.knowledge_tools(context.knowledge, context.episodes,
                                            workspace.adapter.registry()))
    all_tools.update(rsi_v1.episode_tools(context.episodes))
    all_tools.update(rsi_v1.evaluation_tools(rsi_v1.pilot_evaluations()))
    all_tools.update(data_tools(context, workspace.sandbox, author=f"Astra-{role}"))
    all_tools.update(observation_tools(context, role))
    all_tools.update(dm_tools(context, role))
    tools = {name: tool for name, tool in all_tools.items() if name in DIRECT_TOOLS}
    actions = {name: tool for name, tool in all_tools.items()
               if name not in DIRECT_TOOLS and name != "read_transcript"}

    def action_catalog(arguments, *, call_id=None):
        rows = []
        for name in sorted(actions):
            tool = actions[name]
            rows.append({"action": name, "description": tool["description"],
                         "arguments": tool["schema"]})
        return {"actions": rows, "direct_tools": sorted(tools)}

    def dispatch(arguments, *, call_id=None):
        name = arguments["action"]
        if name not in actions:
            raise APIError("unknown_action", f"Unknown research action: {name}")
        values = arguments.get("arguments") or {}
        validate(values, actions[name]["schema"])
        return actions[name]["handler"](values, call_id=call_id)

    tools["list_research_actions"] = {
        "description": "List all extra host research actions and their argument schemas.",
        "schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "handler": action_catalog,
    }
    tools["research_action"] = {
        "description": "Invoke any extra host research action. Use list_research_actions to see the catalog.",
        "schema": {"type": "object", "properties": {
            "action": {"type": "string", "enum": sorted(actions)},
            "arguments": {"type": "object"},
        }, "required": ["action"], "additionalProperties": False},
        "handler": dispatch,
    }
    return tools


def expert_prompt(role, context, workspace):
    prompt_dir = DM_RUNTIME / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = prompt_dir / f"dm-g{context.generation}-{role}.md"
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if len(existing.encode("utf-8")) <= 60000:
            return existing
        # Preserve the oversized legacy board for audit, then regenerate a
        # compact prompt. The old 147 KB G3 prompt is what exhausted the window.
        backup = path.with_name(path.stem + ".full.md")
        if not backup.exists():
            backup.write_text(existing, encoding="utf-8")
    track = context.track_for(role)
    board = compact_collaboration_board(context)
    board["your_role"] = role
    board["your_track"] = {"id": track["id"], "target": track["target"],
                           "focus": track["focus"], "mode": track.get("mode", "A"),
                           "control": bool(track.get("control"))}
    board["collaborators"] = [other for other in EXPERTS
                              if other != role
                              and context._assignments[other] == track["id"]]
    board["other_tracks"] = [{"id": item["id"], "target": item["target"],
                              "experts": [name for name in EXPERTS
                                          if context._assignments[name] == item["id"]]}
                             for item in context.plan["tracks"] if item["id"] != track["id"]]
    template = prompts.load(
        f"dm_{ {'D': 'data', 'U': 'mechanism', 'E': 'editor', 'V': 'critic'}[role] }")["text"]
    tool_note = (
        "\n## Tool access\n\n"
        "You have every authorized research capability. The direct tools are compact; "
        "call `list_research_actions` and `research_action` for the remaining host actions "
        "(claims, episodes, version comparison, program logs, observations, promotions, etc.). "
        "No role is a permission boundary.\n"
    )
    text = (template + "\n## Host collaboration board\n\n```json\n"
            + json.dumps(board, ensure_ascii=False, indent=1) + "\n```\n" + tool_note)
    path.write_text(text, encoding="utf-8")
    return text


def build_expert(role, context, client):
    target = context.target_for(role)
    track = context.track_for(role)
    adapter = context.adapter()
    workspace = rsi_v1.workspace_for(
        role, adapter, context, target, data_view=track.get("_view_spec"),
        runtime_root=DM_RUNTIME, data_programs=context.data_programs,
        provenance={"dm_generation": context.generation, "expert": role,
                    "track": track["id"], "target": target},
        prediction_author=f"Astra-{role}")
    evidence_dir = workspace._evidence_dir(target)
    if not (evidence_dir / "manifest.json").is_file():
        workspace.build_evidence(limit=len(context.pilot["research_images"]),
                                 version=target)
    prompt = expert_prompt(role, context, workspace)
    system = prompts.load("rsi_research_system")["text"]
    tools = expert_tools(role, workspace, context)
    metadata = {
        "dm_rsi": "v2", "generation": context.generation, "expert": role,
        "track": track["id"], "target": target,
        "plan_sha256": plan_fingerprint(context.plan),
        "system_prompt_sha256": sha256(system.encode("utf-8")),
        "expert_prompt_sha256": sha256(prompt.encode("utf-8")),
        "action_count": len(tools),
    }
    base = DM_RUNTIME / "sessions" / f"dm-v2-g{context.generation}-{role}.json"
    session = None
    for attempt in range(3):
        path = base if attempt == 0 else base.with_name(
            f"dm-v2-g{context.generation}-{role}-r{attempt}.json")
        try:
            session = ResearchSession(
                path, client, session_id=path.stem,
                max_decisions=context.config["budget"]["decisions"],
                context_mode="compact", recent_messages=context.config["recent_messages"],
                max_context_tokens=CONTEXT_MAX_TOKENS,
                reserved_output_tokens=CONTEXT_RESERVED_OUTPUT_TOKENS,
                safety_margin_tokens=CONTEXT_SAFETY_MARGIN_TOKENS,
                context_provider=lambda role=role, workspace=workspace:
                    domain_context(context, role, workspace),
                metadata=metadata,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
                tools=tools,
            )
            break
        except APIError as error:
            if error.code == "session_changed" and attempt < 2:
                continue
            raise
    return WorkerSpec(role, f"dm_{role.lower()}", target, session, str(path), workspace)


def phase(context, client, steps, name):
    # Two-pool budget: open-research workers stop when global decisions reach
    # (total - loop_reserve). The same sessions continue for the closure slice
    # (loop_reserve decisions) so workers with pending evaluations can finish.
    snap = context.budget.snapshot()
    remaining = snap["remaining"]["decisions"]
    reserve = int(context.config.get("budget", {}).get("loop_reserve", 0))
    open_limit = max(1, remaining - reserve)
    # open_used_at_start lets us track decisions spent in this phase only.
    open_used_at_start = snap["used"]["decisions"]
    open_ceiling = open_used_at_start + open_limit

    # Phase-stop event: set by a watcher thread when the open quota is consumed.
    phase_stop = threading.Event()

    def _watcher():
        while not phase_stop.is_set():
            try:
                used = context.budget.snapshot()["used"]["decisions"]
                if used >= open_ceiling:
                    phase_stop.set()
                    return
            except Exception:
                pass
            time.sleep(0.5)

    watcher = threading.Thread(target=_watcher, daemon=True, name="budget-watcher")
    watcher.start()

    specs = [build_expert(role, context, client) for role in EXPERTS]
    runner = ParallelResearch(specs, budget=context.budget,
                              trajectory_path=context.trajectory_path)
    # Exploration phase: each worker loops up to `remaining` times but the
    # phase_stop_event cuts them off at the open quota.
    explore_result = runner.run(remaining, phase_stop_event=phase_stop)
    phase_stop.set()  # Ensure watcher exits even if budget ran out.
    watcher.join(timeout=2)

    # Closure phase: workers reuse their existing sessions with the residual
    # global budget (up to loop_reserve decisions).
    closure_result = None
    if reserve > 0 and context.budget.snapshot()["remaining"]["decisions"] > 0:
        closure_runner = ParallelResearch(specs, budget=context.budget,
                                          trajectory_path=context.trajectory_path)
        closure_result = closure_runner.run(reserve)

    result = {
        "explore": explore_result,
        "closure": closure_result,
        "decisions": (explore_result.get("decisions", 0)
                      + (closure_result.get("decisions", 0) if closure_result else 0)),
        "budget": context.budget.snapshot(),
    }
    write_json(DM / f"wave-{name}-g{context.generation}.json", result)
    return result


def trajectory_events(context):
    path = context.trajectory_path
    if not path.is_file() and (DM / "trajectory.jsonl").is_file():
        path = DM / "trajectory.jsonl"
    if not path.is_file():
        return []
    return [entry["event"] for entry in Journal(path).verify()]


def finalize_episodes(context, since=None):
    cutoff = context.run_start if since is None else since
    count = rsi_v1.finalize_episodes(context, since=cutoff)
    for item in context.predictions.list(limit=1000):
        full = context.predictions.get(item["version"])
        if not full or full.get("actual") is None:
            continue
        if full["created"] < cutoff:
            continue
        episode_id = f"E-g{context.generation}-{item['version']}"
        episode = context.episodes.get(episode_id)
        if episode is None:
            continue
        if any(revision.get("dm_v2") for revision in episode.get("revisions", [])):
            continue
        record = context.adapter().registry().metadata(item["version"])
        metadata = record.get("metadata") or {}
        track_id = metadata.get("track")
        track = context._tracks.get(track_id, {})
        trace_events = []
        program_events = []
        journal_events = []
        for event in trajectory_events(context):
            if event.get("kind") == "trace_case" and event.get("version") == item["version"]:
                trace_events.append(event)
            elif event.get("kind") == "program" and event.get("analysis_version") == item["version"]:
                program_events.append(event)
        for entry in context.journal.verify():
            event = entry["event"]
            observation = event.get("observation") or {}
            if (observation.get("version") == item["version"]
                    or observation.get("analysis_version") == item["version"]):
                journal_events.append(event)
        job_id = metadata.get("job_id")
        program_path = None
        if job_id:
            candidate = (DM_RUNTIME / "workers" / metadata.get("expert", "") /
                         "sandbox" / "jobs" / job_id / "work" / "program.py")
            if candidate.is_file():
                program_path = str(candidate)
        context.episodes.revise(episode_id, {
            "dm_v2": {
                "generation": context.generation,
                "track": track_id, "target": track.get("target"),
                "research_question": track.get("focus"),
                "provenance": metadata,
                "program": {"job_id": job_id,
                            "program_sha256": metadata.get("program_sha256"),
                            "path": program_path},
                "independent_predictions": context.predictions.list_independent(
                    version=item["version"]),
                "observations": context.observations.list(
                    version=item["version"], limit=50),
                "journal_events": journal_events[-40:],
                "trace_events": trace_events[-20:],
                "program_events": program_events[-20:],
            }
        })
    return count


def handoff_audit(context):
    events = trajectory_events(context)
    if (not (DM / f"trajectory-g{context.generation}.jsonl").is_file()
            and (DM / "trajectory.jsonl").is_file()):
        tag = f"g{context.generation}"
        filtered = [event for event in events
                    if tag in str(event.get("request_id", ""))]
        if filtered:
            events = filtered
    per_role = {role: {"decisions": 0, "tools": {}, "errors": 0} for role in EXPERTS}
    for event in events:
        role = event.get("worker")
        if event.get("kind") == "decision" and role in per_role:
            per_role[role]["decisions"] += 1
            for call in event.get("tool_calls", []):
                name = call.get("name")
                if name == "research_action":
                    try:
                        name = json.loads(call.get("arguments") or "{}").get("action", name)
                    except Exception:
                        pass
                per_role[role]["tools"][name] = per_role[role]["tools"].get(name, 0) + 1
        elif event.get("kind") == "worker_error" and role in per_role:
            per_role[role]["errors"] += 1
    programs = [item for item in context.data_programs.list(200)
                if item["created"] >= context.artifact_since]
    knowledge = [item for item in context.knowledge.top(200)
                 if item["created"] >= context.artifact_since]
    candidates = candidate_rows(context, limit=200)
    independent = [item for item in context.predictions.list_independent(limit=500)
                   if item["created"] >= context.artifact_since]
    observations = [item for item in context.observations.list(limit=500)
                    if item["created"] >= context.artifact_since]
    requirements = {
        "D": "register at least one data program or record why none was needed",
        "U": "submit or revise mechanism knowledge",
        "E": "create a candidate and freeze a prediction",
        "V": "freeze an independent prediction or submit a refutation",
    }
    calls = {
        "D": {"register_data_program"},
        "U": {"submit_knowledge", "revise_knowledge"},
        "E": {"submit_replacements", "propose_scaled_tensor", "freeze_prediction"},
        "V": {"freeze_independent_prediction", "submit_knowledge", "revise_knowledge"},
    }
    gaps = []
    for role in EXPERTS:
        if not (calls[role] & set(per_role[role]["tools"])):
            gaps.append({"expert": role, "gap": requirements[role]})
    result = {
        "generation": context.generation, "plan": context.plan,
        "experts": per_role, "requirements": requirements, "gaps": gaps,
        "artifacts": {
            "data_programs": [{"id": item["id"], "name": item["name"],
                               "status": item.get("status")} for item in programs],
            "knowledge": [{"id": item["id"], "author": item["author"]} for item in knowledge],
            "candidates": [{"version": item["version"], "parent": item["parent"],
                            "status": item["status"]} for item in candidates],
            "independent_predictions": [
                {"version": item["version"], "author": item["author"],
                 "before_actual": item["before_actual"]} for item in independent],
            "observations": [{"id": item["id"], "version": item["version"],
                              "author": item["author"], "label": item["label"]}
                             for item in observations],
        },
    }
    write_json(DM / f"handoff-audit-g{context.generation}.json", result)
    return result


def pre_generation_universe(context):
    """Return the versions that existed before this generation started.

    A version belongs to the current generation when its registry metadata carries
    this generation, or when its record was written after the generation plan was
    created.  Everything else is part of the frozen pre-generation universe.
    """
    registry = context.adapter().registry()
    plan_created = float((context.plan or {}).get("created") or 0.0)
    before = set()
    for path in registry.versions.glob("W*"):
        record_path = path / "record.json"
        if not record_path.is_file():
            continue
        try:
            metadata = registry.metadata(path.name).get("metadata") or {}
        except Exception:
            metadata = {}
        current = metadata.get("dm_generation") == context.generation
        if not current and plan_created:
            try:
                current = record_path.stat().st_mtime >= plan_created - 0.001
            except OSError:
                current = False
        if not current:
            before.add(path.name)
    return before


def selection_fingerprint(selection):
    """Stable identity of the real inputs that produced a selection decision."""
    return sha256(canonical_json({
        "generation": selection.get("generation"),
        "global_best": selection.get("global_best"),
        "promoted": selection.get("promoted"),
        "best_new": selection.get("best_new"),
        "candidates": [
            {"version": item.get("version"), "status": item.get("status"),
             "precision": (item.get("metrics") or {}).get("precision"),
             "recall": (item.get("metrics") or {}).get("recall"),
             "duplicate_of": item.get("duplicate_of"),
             "eligible": item.get("eligible")}
            for item in selection.get("candidates", [])
        ],
        "rejected": selection.get("rejected"),
        "full_evaluation": selection.get("full_evaluation"),
    }))


def write_selection(context, selection, *, reason="generation"):
    """Write the latest selection while preserving every earlier revision.

    The canonical `selection-gN.json` always points at the newest revision.  Older
    revisions are archived under `selections/generation-N/revision-K.json`, so a
    later candidate or evaluation can never silently overwrite historical evidence.
    """
    generation = int(selection.get("generation") or context.generation)
    path = DM / f"selection-g{generation}.json"
    fingerprint = selection_fingerprint(selection)
    previous = read_json(path)
    if previous is not None and previous.get("input_fingerprint") == fingerprint:
        return previous
    old_revision = int(previous.get("revision", 1)) if previous is not None else 0
    revision = old_revision + 1 if previous is not None else 1
    archive_dir = DM / "selections" / f"generation-{generation}"
    archive_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if previous is not None:
        archive = archive_dir / f"revision-{old_revision}.json"
        if not archive.is_file():
            write_json(archive, previous)
    selection = dict(selection)
    selection["revision"] = revision
    selection["supersedes"] = old_revision if previous is not None else None
    selection["input_fingerprint"] = fingerprint
    selection["written_at"] = time.time()
    selection["written_reason"] = reason
    write_json(path, selection)
    target = archive_dir / f"revision-{revision}.json"
    if target.is_file():
        existing = read_json(target) or {}
        if existing.get("input_fingerprint") != fingerprint:
            raise RuntimeError(
                f"Selection revision {revision} already exists with different inputs")
    write_json(target, selection)
    return selection


def select_generation(context, *, reason="generation"):
    context.refresh_metrics()
    candidates = candidate_rows(context, limit=200, scan_duplicates=True)
    universe = context.before if context.before else None
    best_version, best_metrics = global_best(context.metric_lookup, universe)
    selection = promotion.select_candidate(
        candidates, global_best=best_version, global_best_metrics=best_metrics,
        require_independent=bool(context.config["require_independent_prediction"]))
    selection["generation"] = context.generation
    selection["plan"] = context.plan
    selection["unevaluated"] = [item["version"] for item in candidates
                                if item["status"] == "unevaluated"]
    return write_selection(context, selection, reason=reason)


def update_champion(context, selection, *, apply=False):
    champion = read_json(DM / "champions.json", {
        "schema_version": 1,
        "champion": selection.get("global_best") or "W000",
        "metrics": selection.get("global_best_metrics") or {},
        "history": [],
    })
    entry = {
        "generation": context.generation,
        "status": selection["status"],
        "promoted": selection.get("promoted"),
        "best_new": selection.get("best_new"),
        "candidates": len(selection.get("candidates", [])),
        "champion": champion["champion"],
        "created": time.time(),
    }
    if apply and selection.get("promoted"):
        version = selection["promoted"]
        champion["champion"] = version
        champion["metrics"] = next(
            (item["metrics"] for item in selection.get("candidates", [])
             if item["version"] == version), {})
        entry["champion"] = version
        context.adapter().registry().activate(version)
        write_json(DM / "promotions" / f"generation-{context.generation}.json", {
            "schema_version": 1, "generation": context.generation,
            "status": "promoted", "promoted": version,
            "champion": version, "selection": selection, "created": time.time(),
        })
    elif apply:
        write_json(DM / "promotions" / f"generation-{context.generation}.json", {
            "schema_version": 1, "generation": context.generation,
            "status": "no_improvement", "promoted": None,
            "champion": champion["champion"], "selection": selection,
            "created": time.time(),
        })
    champion["history"] = [item for item in champion["history"]
                           if item.get("generation") != context.generation]
    champion["history"].append(entry)
    champion["history"] = champion["history"][-100:]
    write_json(DM / "champions.json", champion)
    context.champion = champion
    return champion


def full_evaluate(context, version):
    payload_path = DM / f"full-eval-{version}.json"
    if payload_path.is_file():
        return read_json(payload_path)
    adapter = context.adapter()
    state = adapter.read(version)
    checkpoint = adapter.checkpoint_for(version, state, DM / "exports")
    command = [
        sys.executable, "-I", "-B", str(ROOT.parent / "stage-1" / "run_baseline.py"),
        "--weights", str(checkpoint),
        "--images", str(ROOT.parent / "datasets" / "images" / "val_coco_part_4"),
        "--labels", str(ROOT.parent / "datasets" / "labels" / "val_coco_part_4"),
        "--gpus", str(context.config.get("full_eval_gpus", "0,1,2,3")),
        "--batch", "1",
    ]
    log_path = DM / f"full-eval-{version}.log"
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=str(ROOT.parent / "stage-1"),
                                   stdout=log, stderr=subprocess.STDOUT, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Full evaluation failed; see {log_path}")
    run_dir = None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Run directory: "):
            run_dir = Path(line.split(": ", 1)[1].strip())
    if run_dir is None or not (run_dir / "metrics.json").is_file():
        raise RuntimeError(f"Full evaluation produced no metrics; see {log_path}")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    payload = {"version": version, "checkpoint": str(checkpoint),
               "run_dir": str(run_dir), "log": str(log_path),
               "elapsed_seconds": time.time() - started, "metrics": metrics}
    write_json(payload_path, payload)
    return payload


def stage1_metrics(version, split):
    path = STAGE1_METRICS / f"{version}-{split}.json"
    if not path.is_file():
        return None
    return read_json(path).get("metrics")


def development_evaluate(context, version):
    """Run the frozen Stage-1 evaluator on the larger development split."""
    payload_path = DM / f"dev-eval-{version}.json"
    if payload_path.is_file():
        return read_json(payload_path)
    adapter = context.adapter()
    state = adapter.read(version)
    checkpoint = adapter.checkpoint_for(version, state, DM / "exports")
    command = [
        sys.executable, "-I", "-B", str(ROOT.parent / "stage-1" / "run_baseline.py"),
        "--weights", str(checkpoint), "--images", str(DEV_IMAGES),
        "--labels", str(DEV_LABELS),
        "--gpus", str(context.config.get("full_eval_gpus", "0,1,2,3")),
        "--batch", "1",
    ]
    log_path = DM / f"dev-eval-{version}.log"
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=str(ROOT.parent / "stage-1"),
                                   stdout=log, stderr=subprocess.STDOUT, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Development evaluation failed; see {log_path}")
    run_dir = None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Run directory: "):
            run_dir = Path(line.split(": ", 1)[1].strip())
    if run_dir is None or not (run_dir / "metrics.json").is_file():
        raise RuntimeError(f"Development evaluation produced no metrics; see {log_path}")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    payload = {"version": version, "split": "dev_8381",
               "checkpoint": str(checkpoint), "run_dir": str(run_dir),
               "log": str(log_path), "elapsed_seconds": time.time() - started,
               "metrics": metrics}
    write_json(payload_path, payload)
    return payload


def fixed_metrics(payload):
    if not payload:
        return {}
    fixed = (payload.get("metrics") or payload).get("fixed_confidence") or {}
    return {"precision": fixed.get("precision_micro"),
            "recall": fixed.get("recall_micro"),
            "f1": fixed.get("f1_micro"),
            "tp": fixed.get("tp"), "fp": fixed.get("fp"), "fn": fixed.get("fn"),
            "images": (payload.get("metrics") or payload).get("images"),
            "map50": (payload.get("metrics") or payload).get("map50"),
            "map50_95": (payload.get("metrics") or payload).get("map50_95")}


def promotion_gate(context, selection):
    """Confirm a promotion candidate on dev_8381 before activation.

    Compares the candidate against *both* the real parent and the current
    champion on the same dev_8381 manifest:

    - Must Pareto-improve (P/R, with one strict) over the real parent.
    - Must not regress P/R versus the current champion.
    - Champion must not be replaced by a model that is weaker on dev_8381.

    If the real parent has no dev_8381 metrics, the gate fails with
    'missing_parent_dev_metrics' — champion metrics are never substituted
    for missing parent metrics.
    """
    version = selection.get("promoted")
    row = next((item for item in selection.get("candidates", [])
                if item["version"] == version), None)
    if version is None or row is None:
        return {"passed": False, "reason": "no promoted candidate"}

    parent = row.get("parent")
    champion_version = context.champion.get("champion", "W003")
    via = row.get("eligible_via", "128")

    candidate = fixed_metrics(development_evaluate(context, version))

    # Parent dev_8381: use cached dev-eval payload first, then stage1_metrics
    parent_payload = read_json(DM / f"dev-eval-{parent}.json") if parent else None
    if parent_payload is None and parent:
        raw = stage1_metrics(parent, "dev_8381")
        parent_payload = {"metrics": raw} if raw else None
    parent_metrics = fixed_metrics(parent_payload) if parent_payload else {}

    # Champion dev_8381
    champ_payload = None
    if champion_version != parent:
        champ_payload = read_json(DM / f"dev-eval-{champion_version}.json")
        if champ_payload is None:
            raw = stage1_metrics(champion_version, "dev_8381")
            champ_payload = {"metrics": raw} if raw else None
    else:
        champ_payload = parent_payload
    champ_metrics = fixed_metrics(champ_payload) if champ_payload else {}

    if not candidate or candidate.get("precision") is None:
        result = {"passed": False, "version": version, "parent": parent,
                  "champion": champion_version, "via": via,
                  "reason": "missing candidate dev_8381 metrics",
                  "candidate": candidate}
    elif not parent_metrics or parent_metrics.get("precision") is None:
        result = {"passed": False, "version": version, "parent": parent,
                  "champion": champion_version, "via": via,
                  "reason": "missing_parent_dev_metrics",
                  "note": ("parent dev_8381 metrics unavailable; run evaluate_on_dev "
                           f"on {parent} before promoting this candidate"),
                  "candidate": candidate}
    else:
        # Must Pareto-improve over parent on dev_8381
        cp, cr = candidate["precision"], candidate["recall"]
        pp, pr = parent_metrics["precision"], parent_metrics["recall"]
        beats_parent = (cp >= pp and cr >= pr and (cp > pp or cr > pr))

        # Must not regress vs champion on dev_8381 (flat is acceptable)
        chp = champ_metrics.get("precision")
        chr_ = champ_metrics.get("recall")
        if chp is not None and chr_ is not None:
            not_below_champion = cp >= chp and cr >= chr_
        else:
            # Cannot confirm no regression vs champion without dev_8381 metrics.
            # Fail explicitly rather than silently allowing promotion.
            result = {
                "passed": False, "version": version, "parent": parent,
                "champion": champion_version, "via": via,
                "reason": "missing_champion_dev_metrics",
                "note": (f"run evaluate_on_dev('{champion_version}') to obtain "
                         "dev_8381 champion metrics before promoting"),
                "candidate": candidate,
                "parent_metrics": parent_metrics,
            }
            write_json(DM / f"promotion-gate-g{context.generation}.json", result)
            return result

        passed = beats_parent and not_below_champion
        reasons = []
        if not beats_parent:
            reasons.append("does_not_dominate_parent_on_dev")
        if not not_below_champion:
            reasons.append("regresses_vs_champion_on_dev")
        result = {
            "passed": passed,
            "version": version, "parent": parent, "champion": champion_version,
            "via": via, "split": "dev_8381",
            "candidate": candidate,
            "parent_metrics": parent_metrics,
            "champion_metrics": champ_metrics,
            "reasons": reasons,
            "delta_vs_parent": {key: candidate[key] - parent_metrics[key]
                                 for key in ("precision", "recall", "map50", "map50_95")
                                 if candidate.get(key) is not None
                                 and parent_metrics.get(key) is not None},
            "delta_vs_champion": {key: candidate[key] - champ_metrics[key]
                                   for key in ("precision", "recall")
                                   if candidate.get(key) is not None
                                   and champ_metrics.get(key) is not None},
        }
    write_json(DM / f"promotion-gate-g{context.generation}.json", result)
    return result


def compare_stage1(context, version, split):
    if split == "dev_8381":
        payload = development_evaluate(context, version)
    elif split == "full_13356":
        payload = full_evaluate(context, version)
    else:
        raise ValueError("split must be dev_8381 or full_13356")
    candidate = fixed_metrics(payload)
    rows = []
    for case in ("W000", "W003", "W007"):
        metrics = stage1_metrics(case, split)
        rows.append({"version": case, **fixed_metrics({"metrics": metrics})})
    rows.append({"version": version, **candidate})
    result = {"split": split, "candidate": version, "rows": rows,
              "stage1_source": str(STAGE1_METRICS)}
    write_json(DM / f"stage1-compare-{version}-{split}.json", result)
    return result


def write_report(context, wave_results, handoff, selection, full):
    decisions = {role: 0 for role in EXPERTS}
    for result in wave_results.values():
        for worker in result.get("workers", []):
            role = worker.get("worker")
            if role in decisions:
                decisions[role] += int(worker.get("decisions", 0))
    lines = [f"# DM-RSI generation {context.generation}", "",
             "## Plan", "",
             f"- mode: `{context.plan.get('mode')}`",
             f"- tracks: {[(t['id'], t['target']) for t in context.plan['tracks']]}",
             f"- assignments: {context.plan['assignments']}",
             f"- rationale: {context.plan.get('rationale')}", "",
             "## Experts", "",
             "| expert | track | target | decisions |", "|---|---|---|---|"]
    for role in EXPERTS:
        lines.append(f"| {role} | {context._assignments[role]} | "
                     f"{context.target_for(role)} | {decisions[role]} |")
    lines += ["", "## Handoff gaps", ""]
    if handoff.get("gaps"):
        for gap in handoff["gaps"]:
            lines.append(f"- **{gap['expert']}**: {gap['gap']}")
    else:
        lines.append("- none recorded")
    lines += ["", "## Data programs", ""]
    for program in context.data_programs.list(30):
        lines.append(f"- **{program['id']} {program['name']}** "
                     f"status={program.get('status')} parent={program.get('parent_id')} "
                     f"files={[item['name'] for item in program['files']]}")
    lines += ["", "## Knowledge", ""]
    for item in context.knowledge.top(50):
        lines.append(f"- **K{item['id']} [{item['kind']}]** {item['statement']} "
                     f"(author={item['author']}, confidence={item['confidence']})")
    lines += ["", "## Candidates and selection", ""]
    for item in selection.get("candidates", []):
        lines.append(
            f"- **{item['version']}** parent={item['parent']} "
            f"P/R={item['metrics'].get('precision')}/{item['metrics'].get('recall')} "
            f"vs_parent={item['vs_parent']} vs_w000={item.get('vs_w000')} "
            f"vs_global={item['vs_global']} "
            f"duplicate={item.get('duplicate_of')} "
            f"independent={item.get('independent_verified')} "
            f"eligible={item.get('eligible')} reasons={item.get('rejection_reasons')}")
    lines += ["", f"- status: **{selection.get('status')}**",
              f"- promoted: **{selection.get('promoted')}**",
              f"- best new for diagnostics: **{selection.get('best_new_for_diagnostics')}**",
              f"- champion: **{context.champion.get('champion')}**", ""]
    if full:
        metrics = full["metrics"]
        fixed = metrics["fixed_confidence"]
        lines += ["## Full evaluation (diagnostic)", "",
                  f"- version: **{full['version']}**",
                  f"- images: {metrics['images']}",
                  f"- P/R/F1: {fixed['precision_micro']:.6f} / "
                  f"{fixed['recall_micro']:.6f} / {fixed['f1_micro']:.6f}",
                  f"- TP/FP/FN: {fixed['tp']}/{fixed['fp']}/{fixed['fn']}",
                  f"- mAP50 / mAP50-95: {metrics['map50']:.6f} / "
                  f"{metrics.get('map50_95')}", ""]
        per_class = metrics.get("per_class") or []
        if per_class:
            lines += ["### Per-class AP (full evaluation)", "",
                      "| class | name | instances | AP50 | AP50-95 |",
                      "|---|---|---|---|---|"]
            for item in per_class:
                ap50 = item.get("ap50")
                ap50_95 = item.get("ap50_95")
                ap50_text = f"{ap50:.4f}" if ap50 is not None else "-"
                ap95_text = f"{ap50_95:.4f}" if ap50_95 is not None else "-"
                lines.append(f"| {item['class_id']} | {item.get('class_name', '')} "
                              f"| {item.get('instances', 0)} "
                              f"| {ap50_text} | {ap95_text} |")
            lines.append("")
    lines += ["## AP summary across evaluated versions", ""]
    for version, metrics in sorted(context.metric_lookup.items()):
        pc_ap50 = metrics.get("per_class_ap50")
        if not pc_ap50:
            continue
        worst = sorted(pc_ap50.items(), key=lambda kv: kv[1])[:5]
        names = metrics.get("per_class_names") or {}
        worst_text = ", ".join(
            f"{names.get(cid, cid)}({value:.3f})" for cid, value in worst)
        lines.append(
            f"- **{version}** mAP50={metrics.get('full_map50'):.4f} "
            f"mAP50-95={metrics.get('full_map50_95'):.4f} "
            f"worst-5 AP50: {worst_text}")
    lines.append("")
    lines += ["## Artifacts", "",
              f"- trajectory: `{context.trajectory_path}`",
              f"- selection: `{DM / f'selection-g{context.generation}.json'}`",
              f"- handoff audit: `{DM / f'handoff-audit-g{context.generation}.json'}`",
              f"- waves: `{DM / f'wave-*-g{context.generation}.json'}`", ""]
    text = "\n".join(lines) + "\n"
    (DM / f"INTERMEDIATE-g{context.generation}.md").write_text(text, encoding="utf-8")
    (DM / "INTERMEDIATE.md").write_text(text, encoding="utf-8")


def run(args):
    config = load_dm_config()
    if args.generation:
        config = dict(config, generation=int(args.generation))
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    if context.plan is None and config["generation"] > 1:
        raise RuntimeError(
            f"No plan for generation {config['generation']}. Run "
            f"`dm_rsi.py plan --generation {config['generation']}` first."
        )
    plan = context.plan or bootstrap_plan(config)
    context.validate_plan(plan)
    if any(track.get("mode", "A") == "C" for track in plan["tracks"]):
        raise RuntimeError(
            "Mode C (answer-hidden diagnosis) is reserved but not implemented; "
            "use mode A/B, or add the host-side blind workspace first."
        )
    context.set_plan(plan)
    if context.plan.get("schema_version") is None:
        context.plan["schema_version"] = 1
    if context.plan is plan and not (DM / "plans" / f"generation-{context.generation}.json").is_file():
        save_plan(DM / "plans" / f"generation-{context.generation}.json", plan)
    adapter = context.validate_targets()
    context.before = {path.name for path in adapter.registry().versions.glob("W*")}
    client = rsi_v1.rsi_client()
    wave_results = {}
    for wave in range(int(config["waves"])):
        remaining = context.budget.snapshot()["remaining"]["decisions"]
        if remaining <= 0:
            break
        name = f"{wave + 1}"
        result = phase(context, client, config["steps_per_expert"], name)
        wave_results[name] = result
        if result.get("decisions", 0) == 0:
            break
    episodes = finalize_episodes(context)
    handoff = handoff_audit(context)
    selection = select_generation(context)
    champion = update_champion(context, selection, apply=bool(config.get("auto_promote")))
    full = None
    diagnostic = selection.get("best_new_for_diagnostics")
    if config.get("full_evaluate_best") and diagnostic:
        try:
            full = full_evaluate(context, diagnostic)
            selection["full_evaluation"] = {"version": diagnostic,
                                            "status": "diagnostic_only",
                                            "payload": str(DM / f"full-eval-{diagnostic}.json")}
            write_selection(context, selection, reason="full-evaluation")
        except Exception as error:
            selection["full_evaluation"] = {"version": diagnostic,
                                            "status": "failed", "error": str(error)}
            write_selection(context, selection, reason="full-evaluation")
    if full is None:
        full = read_json(DM / f"full-eval-{diagnostic}.json") if diagnostic else None
    write_report(context, wave_results, handoff, selection, full)
    summary = {
        "generation": context.generation, "plan": context.plan,
        "waves": wave_results, "episodes": episodes, "handoff": handoff,
        "selection": selection, "champion": champion, "full_evaluation": full,
        "budget": context.budget.snapshot(),
        "data_programs": context.data_programs.list(20),
        "knowledge": context.knowledge.summary(20),
        "observations": context.observations.summary(20),
        "report": str(DM / "INTERMEDIATE.md"),
    }
    write_json(DM / f"run-g{context.generation}.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def promote(args):
    config = load_dm_config()
    if args.generation:
        config = dict(config, generation=int(args.generation))
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    plan = context.plan or bootstrap_plan(config)
    context.set_plan(plan)
    context.before = pre_generation_universe(context)
    selection = select_generation(context, reason="promote")
    if selection is None:
        raise RuntimeError("No selection for this generation; run the generation first")
    gate = None
    if selection.get("promoted"):
        gate = promotion_gate(context, selection)
        if not gate.get("passed"):
            write_json(DM / "promotions" / f"generation-{context.generation}.json", {
                "schema_version": 1, "generation": context.generation,
                "status": "gate_failed", "promoted": None,
                "candidate": selection.get("promoted"),
                "champion": context.champion.get("champion"),
                "gate": gate, "selection": selection, "created": time.time(),
            })
            failures = {
                "generation": context.generation, "status": "gate_failed",
                "promoted": None, "candidate": selection.get("promoted"),
                "champion": context.champion.get("champion"), "gate": gate,
                "rejected": selection.get("rejected", []),
                "unevaluated": selection.get("unevaluated", []),
                "candidates": selection.get("candidates", []),
            }
            write_json(DM / "failures" / f"generation-{context.generation}.json", failures)
            print(json.dumps({"promotion": failures,
                              "champion": context.champion},
                             ensure_ascii=False, indent=2))
            return
    champion = update_champion(context, selection, apply=True)
    failures = {
        "generation": context.generation,
        "status": selection["status"],
        "promoted": selection.get("promoted"),
        "champion": champion["champion"],
        "gate": gate,
        "rejected": selection.get("rejected", []),
        "unevaluated": selection.get("unevaluated", []),
        "candidates": selection.get("candidates", []),
    }
    write_json(DM / "failures" / f"generation-{context.generation}.json", failures)
    print(json.dumps({"promotion": failures, "champion": champion},
                     ensure_ascii=False, indent=2))


def plan_command(args):
    config = load_dm_config()
    generation = args.generation or config["generation"]
    config = dict(config, generation=generation)
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    members = population(context.adapter().registry(), context.metric_lookup)
    views = context.data_views.list(500)
    prompt = prompts.load(
        "dm_plan", generation=generation, workers=len(EXPERTS),
        population=json.dumps(members, ensure_ascii=False),
        knowledge=json.dumps(context.knowledge.summary(40), ensure_ascii=False),
        claims=json.dumps(context.claims.summary(30), ensure_ascii=False),
        data_views=json.dumps(context.data_views.summary(100), ensure_ascii=False),
        data_programs=json.dumps(active_data_programs(context, 50), ensure_ascii=False),
        champion=json.dumps(context.champion, ensure_ascii=False),
        promotions=json.dumps([read_json(path) for path in
                               sorted((DM / "promotions").glob("generation-*.json"))],
                              ensure_ascii=False),
        observations=json.dumps(context.observations.summary(30), ensure_ascii=False),
        experts=", ".join(EXPERTS),
    )["text"]
    prompt_dir = DM_RUNTIME / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    (prompt_dir / f"planning-g{generation}.md").write_text(prompt, encoding="utf-8")

    def list_population(arguments, *, call_id=None):
        return {"members": members[-min(int(arguments.get("limit", 50)), 200):]}

    def read_member(arguments, *, call_id=None):
        version = arguments["version"]
        member = next((item for item in members if item["version"] == version), None)
        if member is None:
            raise APIError("unknown_version", "Unknown population member")
        record = context.adapter().registry().metadata(version)
        return {"member": member,
                "record": {"id": record["id"], "kind": record["kind"],
                           "parents": [parent["id"] for parent in record["parents"]],
                           "metadata": record["metadata"],
                           "changes": {key: len(value)
                                       for key, value in record["changes"].items()}},
                "episodes": context.episodes.by_version(version, limit=20),
                "observations": context.observations.list(version=version, limit=30)}

    def propose_view(arguments, *, call_id=None):
        try:
            return context.data_views.submit(
                name=arguments["name"], description=arguments.get("description"),
                spec=arguments["spec"], author=arguments.get("author", "astra-plan"))
        except Exception as error:
            raise APIError("invalid_data_view", str(error)) from None

    def propose_plan(arguments, *, call_id=None):
        candidate = {
            "schema_version": 1,
            "generation": int(arguments["generation"]),
            "workers": int(arguments["workers"]),
            "mode": arguments.get("mode", "mixed"),
            "tracks": arguments["tracks"],
            "assignments": arguments["assignments"],
            "rationale": arguments["rationale"],
        }
        try:
            if set(candidate["assignments"]) != set(EXPERTS):
                raise ValueError("assignments must cover exactly D/U/E/V")
            validate_dm_plan(candidate, members, workers=len(EXPERTS),
                             data_view_ids={view["id"] for view in views})
        except Exception as error:
            raise APIError("invalid_generation_plan", str(error)) from None
        saved = save_plan(DM / "plans" / f"generation-{candidate['generation']}.json",
                          candidate)
        return {"saved": str(DM / "plans" / f"generation-{candidate['generation']}.json"),
                "plan": saved}

    tools = {
        "list_population": {
            "description": "List evaluated model versions with real metrics, lineage and flags.",
            "schema": {"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            }, "additionalProperties": False},
            "handler": list_population,
        },
        "read_population_member": {
            "description": "Read one population member, its registry record, episodes and observations.",
            "schema": {"type": "object", "properties": {
                "version": {"type": "string"},
            }, "required": ["version"], "additionalProperties": False},
            "handler": read_member,
        },
        "list_data_views": {
            "description": "List versioned evidence views available to the next generation.",
            "schema": {"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            }, "additionalProperties": False},
            "handler": lambda arguments, call_id=None: {
                "views": context.data_views.summary(
                    limit=min(int(arguments.get("limit", 50)), 200))},
        },
        "propose_data_view": {
            "description": "Create a versioned data view that selects and groups real evidence.",
            "schema": {"type": "object", "properties": {
                "name": {"type": "string"}, "description": {"type": "string"},
                "spec": {"type": "object"}, "author": {"type": "string"},
            }, "required": ["name", "spec"], "additionalProperties": False},
            "handler": propose_view,
        },
        "propose_dm_plan": {
            "description": "Freeze the next generation's tracks, targets, expert assignments and rationale.",
            "schema": {"type": "object", "properties": {
                "generation": {"type": "integer", "minimum": 1},
                "workers": {"type": "integer", "minimum": 1, "maximum": 4},
                "mode": {"type": "string", "enum": ["shared_target", "independent",
                                                    "pairs", "mixed"]},
                "tracks": {"type": "array", "items": {"type": "object"}, "minItems": 1,
                           "maxItems": 4},
                "assignments": {"type": "object"},
                "rationale": {"type": "string"},
            }, "required": ["generation", "workers", "tracks", "assignments", "rationale"],
                "additionalProperties": False},
            "handler": propose_plan,
        },
    }
    tools.update(context.claims.tools("planner"))
    tools.update(rsi_v1.knowledge_tools(context.knowledge, context.episodes,
                                        context.adapter().registry()))
    tools.update(rsi_v1.episode_tools(context.episodes))
    tools.update(rsi_v1.evaluation_tools(rsi_v1.pilot_evaluations()))
    tools.update(data_tools(context, None, allow_register=False))
    tools.update(observation_tools(context, "planner"))
    tools["list_promotions"] = dm_tools(context, "planner")["list_promotions"]
    base = DM_RUNTIME / "sessions" / f"dm-v2-plan-g{generation}.json"
    session = None
    for attempt in range(3):
        path = base if attempt == 0 else base.with_name(
            f"dm-v2-plan-g{generation}-r{attempt}.json")
        try:
            session = ResearchSession(
                path, rsi_v1.rsi_client(), session_id=path.stem,
                max_decisions=max(1, args.steps), context_mode="compact",
                recent_messages=config["recent_messages"],
                metadata={"dm_rsi": "v2", "role": "planning", "generation": generation,
                          "prompt_sha256": sha256(prompt.encode("utf-8"))},
                messages=[{"role": "system",
                           "content": prompts.load("rsi_research_system")["text"]},
                          {"role": "user", "content": prompt}],
                tools=tools,
            )
            break
        except APIError as error:
            if error.code == "session_changed" and attempt < 2:
                continue
            raise
    records = []
    for _ in range(max(1, args.steps)):
        result = session.advance()
        message = result.get("message") or {}
        record = {"decision": result.get("decisions"),
                  "content": (message.get("content") or "")[:4000],
                  "tools": [call["function"]["name"]
                            for call in message.get("tool_calls", [])],
                  "context": result.get("context")}
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if not message.get("tool_calls"):
            break
    saved = load_plan(DM / "plans" / f"generation-{generation}.json")
    print(json.dumps({"generation": generation, "records": records, "plan": saved},
                     ensure_ascii=False, indent=2))


def learn(args):
    config = load_dm_config()
    if getattr(args, "generation", None):
        config = dict(config, generation=int(args.generation))
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    plan = context.plan or bootstrap_plan(config)
    context.set_plan(plan)
    finalize_episodes(context, since=0)
    episodes = context.episodes.list(limit=100)
    knowledge = context.knowledge.summary(40)
    observations = context.observations.summary(50)
    text = prompts.load(
        "dm_learning", generation=context.generation,
        episodes=json.dumps(episodes, ensure_ascii=False)[:60000],
        knowledge=json.dumps(knowledge, ensure_ascii=False)[:30000],
        observations=json.dumps(observations, ensure_ascii=False)[:20000],
        data_programs=json.dumps(active_data_programs(context, 40), ensure_ascii=False),
        selection=json.dumps(context.selection or {}, ensure_ascii=False)[:20000],
    )["text"]
    prompt_dir = DM_RUNTIME / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    (prompt_dir / f"learning-g{context.generation}.md").write_text(text, encoding="utf-8")
    tools = {}
    tools.update(rsi_v1.knowledge_tools(context.knowledge, context.episodes,
                                        context.adapter().registry()))
    tools.update(rsi_v1.episode_tools(context.episodes))
    tools.update(rsi_v1.evaluation_tools(rsi_v1.pilot_evaluations()))
    tools.update(data_tools(context, None, allow_register=False))
    tools.update(observation_tools(context, "learning"))
    tools.update(dm_tools(context, "learning"))
    base = DM_RUNTIME / "sessions" / f"dm-v2-learn-g{context.generation}.json"
    session = None
    for attempt in range(3):
        path = base if attempt == 0 else base.with_name(
            f"dm-v2-learn-g{context.generation}-r{attempt}.json")
        try:
            session = ResearchSession(
                path, rsi_v1.rsi_client(), session_id=path.stem,
                max_decisions=max(1, args.steps), context_mode="compact",
                recent_messages=config["recent_messages"],
                metadata={"dm_rsi": "v2", "role": "learning",
                          "generation": context.generation,
                          "prompt_sha256": sha256(text.encode("utf-8"))},
                messages=[{"role": "system",
                           "content": prompts.load("rsi_research_system")["text"]},
                          {"role": "user", "content": text}],
                tools=tools,
            )
            break
        except APIError as error:
            if error.code == "session_changed" and attempt < 2:
                continue
            raise
    records = []
    for _ in range(max(1, args.steps)):
        result = session.advance()
        message = result.get("message") or {}
        records.append({"decision": result.get("decisions"),
                        "content": (message.get("content") or "")[:4000],
                        "tools": [call["function"]["name"]
                                  for call in message.get("tool_calls", [])]})
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        if not message.get("tool_calls"):
            break
    try:
        playbook = rsi_cap.build_playbook(context.knowledge, episodes=context.episodes,
                                          strict=True)
        playbook_path = DM / "learned-playbook.json"
        write_json(playbook_path, playbook)
        playbook_summary = {"saved": str(playbook_path), "hash": playbook["hash"],
                            "entries": len(playbook["entries"])}
    except Exception as error:
        playbook_summary = {"error": str(error)[:500]}
    print(json.dumps({"records": records, "knowledge": context.knowledge.summary(),
                      "playbook": playbook_summary},
                     ensure_ascii=False, indent=2))


def playbook_command(args):
    config = load_dm_config()
    if args.generation:
        config = dict(config, generation=int(args.generation))
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    playbook = rsi_cap.build_playbook(context.knowledge, episodes=context.episodes,
                                      strict=True)
    path = DM / "learned-playbook.json"
    write_json(path, playbook)
    print(json.dumps({
        "saved": str(path), "hash": playbook["hash"],
        "entries": [{"id": entry["id"], "title": entry["title"],
                     "evidence": entry["evidence"]}
                    for entry in playbook["entries"]],
    }, ensure_ascii=False, indent=2))


def status(args):
    config = load_dm_config()
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    plan = context.plan or bootstrap_plan(config)
    context.set_plan(plan)
    sessions = {}
    for path in sorted((DM_RUNTIME / "sessions").glob("*.json")):
        try:
            state = rsi_v1.read_json(path)
            sessions[path.stem] = {"decisions": state["decisions"],
                                   "pending": state["pending"] is not None}
        except Exception:
            sessions[path.stem] = {"error": "unreadable"}
    champion = read_json(DM / "champions.json", context.champion)
    print(json.dumps({
        "generation": context.generation, "plan": plan,
        "budget": context.budget.snapshot(),
        "champion": champion,
        "selection": context.selection,
        "sessions": sessions,
        "data_programs": active_data_programs(context, 30),
        "knowledge": context.knowledge.summary(30),
        "observations": context.observations.summary(30),
        "predictions": context.predictions.list(20),
        "independent_predictions": context.predictions.list_independent(limit=20),
        "candidates": candidate_rows(context, limit=30),
        "learned_playbook": playbook_status(),
        "report": str(DM / "INTERMEDIATE.md"),
    }, ensure_ascii=False, indent=2))


def write_audit_markdown(context, report):
    selection = report.get("selection") or {}
    handoff = report.get("handoff") or {}
    lines = [f"# DM-RSI generation {context.generation} failure audit", "",
             "本报告由落盘轨迹、registry、prediction/data-program/knowledge 库自动生成。",
             "", "## 1. Plan and outcome", "",
             f"- generation: {context.generation}",
             f"- mode: `{(report.get('plan') or {}).get('mode')}`",
             f"- tracks: {[(t.get('id'), t.get('target')) for t in (report.get('plan') or {}).get('tracks', [])]}",
             f"- assignments: {(report.get('plan') or {}).get('assignments')}",
             f"- selection status: **{selection.get('status')}**",
             f"- promoted: **{selection.get('promoted')}**",
             f"- best new for diagnostics: **{selection.get('best_new_for_diagnostics')}**",
             f"- champion: **{(report.get('champion') or {}).get('champion')}**", "",
             "## 2. Expert behaviour", "",
             "| expert | decisions | errors | tools |", "|---|---:|---:|---|"]
    for role, value in (handoff.get("experts") or {}).items():
        tools = ", ".join(f"{name}:{count}"
                          for name, count in sorted(value.get("tools", {}).items()))
        lines.append(f"| {role} | {value.get('decisions')} | {value.get('errors')} | {tools} |")
    if report.get("legacy"):
        lines += ["", "> Legacy audit: candidate rows include all historical versions; "
                  "`best_new_for_diagnostics` is a reconstruction, not a new candidate. "
                  "Trace calls in this generation predate the coordinate/identity fixes, "
                  "so their old observations are not automatically valid."]
    lines += ["", "### Handoff gaps", ""]
    if handoff.get("gaps"):
        for gap in handoff["gaps"]:
            lines.append(f"- **{gap['expert']}**: {gap['gap']}")
    else:
        lines.append("- none recorded")
    lines += ["", "## 3. Information transfer", "", "### Data programs", ""]
    programs = report.get("data_programs") or []
    if programs:
        for program in programs:
            lines.append(f"- **{program['id']} {program['name']}** status={program.get('status')} "
                         f"parent={program.get('parent_id')} author={program.get('author')} "
                         f"files={program.get('files')}")
    else:
        lines.append("- none")
    lines += ["", "### Knowledge", ""]
    knowledge = report.get("knowledge") or []
    if knowledge:
        for item in knowledge:
            lines.append(f"- **K{item['id']} [{item['kind']}]** author={item.get('author')} "
                         f"confidence={item.get('confidence')}: {item.get('statement')}")
    else:
        lines.append("- none")
    lines += ["", "### Independent predictions", ""]
    independent = report.get("independent_predictions") or []
    if independent:
        for item in independent:
            lines.append(f"- **{item['version']}** author={item['author']} "
                         f"before_actual={item['before_actual']} "
                         f"prediction={json.dumps(item.get('prediction'), ensure_ascii=False)[:400]}")
    else:
        lines.append("- none")
    lines += ["", "## 4. Candidates and promotion", "",
              "| version | parent | P | R | vs parent | vs W000 | vs global | duplicate | independent | eligible | reasons |",
              "|---|---|---:|---:|---|---|---|---|---|---|---|"]
    rows = selection.get("candidates") or report.get("candidates") or []
    for item in rows:
        metrics = item.get("metrics") or {}
        lines.append(
            f"| {item['version']} | {item.get('parent')} | {metrics.get('precision')} | "
            f"{metrics.get('recall')} | {item.get('vs_parent')} | {item.get('vs_w000')} | "
            f"{item.get('vs_global')} | {item.get('duplicate_of')} | "
            f"{item.get('independent_verified')} | {item.get('eligible')} | "
            f"{item.get('rejection_reasons')} |")
    if not rows:
        lines.append("| — | — | — | — | — | — | — | — | — | — | no candidates |")
    lines += ["", "## 5. Trace and coordinate integrity", ""]
    traces = report.get("trace_events") or []
    lines.append(f"- trace/intervention journal events: {len(traces)}")
    lines.append(f"- trace_case calls by expert: {report.get('trace_calls')}")
    for event in traces[-20:]:
        lines.append(f"- `{event.get('kind')}` version={event.get('version')} "
                     f"case={event.get('case_id')} cross_version={event.get('cross_version')} "
                     f"consistent={event.get('consistent')} tracking={event.get('tracking')} "
                     f"ambiguous={event.get('identity_ambiguous')}")
    lines += ["", "## 6. Confirmed / possible / insufficient", "",
              "### Confirmed by this generation", "",
              "- 专家决策、工具调用、候选、预测和预算来自真实落盘记录；本报告不把 mock 当 Astra。",
              "- 模型选择使用真实父模型和固定 128 图协议；全量结果仅作诊断。",
              "- 候选晋升要求 P/R 同时不劣于父模型和全局最佳；近重复候选被标记。",
              "", "### Confirmed implementation defects (fixed in V2)", "",
              "- 旧 `dm_rsi.py` 按岗位裁剪工具：U 不能提交候选，V 不能跑研究程序，E 只被要求改权重。",
              "- 旧 `configs/dm_rsi.yaml` 把 D/U/E/V 的父模型写死；没有接回 Astra 自主 plan。",
              "- 旧编排固定 `phase1/1b/2/3` 串行，四路并发没有用于权重研究。",
              "- 旧 `trace_case`/`case_intervention` 使用 `predictions[0]`，实际只读取第一个检测行；"
              "    现已改为读取完整检测列表，并真实前向验证 300/300 行映射。",
              "- 旧 `case_intervention` 前后各自重新选择最大 IoU 候选，可能比较两个不同目标；"
              "    现优先按解码前 anchor/level/cell 追踪，无法确认时标记歧义。",
              "- 旧 `DataProgramStore.artifact_path` 的 artifact 存在性检查写反，"
              "    多个文件时会误报 Unknown artifact；已修复并加测试。",
              "- 旧 `best_new_candidate` 只按本轮 `precision + recall` 选新候选，可能强选低于父模型/历史最佳的模型。",
              "- 旧 V 没有独立预测存储，只做事后审计；现按 `(version, author)` 保存并记录 `before_actual`。",
              "- 旧数据程序的 `map50_95` 与全量 `map50_95` 混在同一字段；现分开 `map50_95_128` 与 `full_map50_95`。",
              "", "### Possible", "",
              "- 本轮性能是否超过历史最佳，取决于候选是否真正同时提升 P/R；没有晋升时不得声称进步。",
              "- 数据程序是否改善诊断，需要后续同任务对照，不以 artifact 数量判断。",
              "", "### Insufficient evidence", "",
              "- 未运行的候选、未验证的数据程序、未完成的严格盲测，均不足以证明机制或迁移能力。",
              "- 时间戳只能证明预测记录先后，不能单独证明没有提前看到答案；严格测试需要宿主隔离。",
              "", "## 7. V2 fixes applied", "",
              "- 四专家共享完整工具集，通过 `research_action` 路由额外动作，保持 ≤32 工具。",
              "- Astra 提交多 track 计划；target 必须真实评测；允许退化/控制分支并记录理由。",
              "- 独立预测按 (version, author) 存储，并记录 `before_actual`。",
              "- 候选选择分离 Champion / Research Population / Failed Archive；允许无晋升。",
              "- trace/intervention 返回解码前 anchor/level/cell 身份；Top-K 重排时标记歧义。",
              "- 数据程序支持 lineage、validation 状态和按需挂载。",
              "", "## 8. Evidence paths", "",
              f"- trajectory: `{context.trajectory_path if context.trajectory_path.is_file() else DM / 'trajectory.jsonl'}`",
              f"- handoff audit: `{DM / f'handoff-audit-g{context.generation}.json'}`",
              f"- selection: `{DM / f'selection-g{context.generation}.json'}`",
              f"- audit json: `{DM / f'audit-g{context.generation}.json'}`", ""]
    text = "\n".join(lines) + "\n"
    (DM / "DM_RSI_FAILURE_AUDIT.md").write_text(text, encoding="utf-8")
    (ROOT / "DM_RSI_FAILURE_AUDIT.md").write_text(text, encoding="utf-8")


def audit(args):
    config = load_dm_config()
    if args.generation:
        config = dict(config, generation=args.generation)
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    plan = context.plan or bootstrap_plan(config)
    context.set_plan(plan)
    selection = context.selection or read_json(
        DM / f"selection-g{context.generation}.json") or {}
    handoff = read_json(DM / f"handoff-audit-g{context.generation}.json")
    if handoff is None:
        if context.generation == 2 and not (DM / "trajectory-g2.jsonl").is_file():
            context.artifact_since = 0
        handoff = handoff_audit(context)
    rows = candidate_rows(context, limit=200, scan_duplicates=True)
    if not selection:
        best_version, best_metrics = global_best(context.metric_lookup)
        selection = promotion.select_candidate(
            rows, global_best=best_version, global_best_metrics=best_metrics,
            require_independent=bool(context.config["require_independent_prediction"]))
        selection["generation"] = context.generation
        selection["note"] = "reconstructed for audit; no selection file was present"
    traces = []
    for event in trajectory_events(context):
        if event.get("kind") in {"trace_case", "case_intervention"}:
            traces.append(event)
    report = {
        "generation": context.generation,
        "legacy": (not (DM / f"trajectory-g{context.generation}.jsonl").is_file()
                   and (DM / "trajectory.jsonl").is_file()),
        "plan": plan,
        "champion": read_json(DM / "champions.json", context.champion),
        "selection": selection,
        "handoff": handoff,
        "candidates": rows,
        "trace_events": traces,
        "trace_calls": {role: (handoff.get("experts", {}).get(role, {})
                              .get("tools", {}) or {}).get("trace_case", 0)
                        for role in EXPERTS},
        "data_programs": active_data_programs(context, 100),
        "knowledge": context.knowledge.top(100),
        "observations": context.observations.summary(100),
        "independent_predictions": context.predictions.list_independent(limit=200),
        "budget": context.budget.snapshot(),
    }
    write_json(DM / f"audit-g{context.generation}.json", report)
    write_audit_markdown(context, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def recover_knowledge(args):
    """Replay Astra-authored submit_knowledge calls that the host rejected by bug.

    Only failed calls from the durable trajectory are replayed, with their exact
    arguments and author. This recovers Astra's knowledge; it does not synthesize
    new claims.
    """
    config = load_dm_config()
    if args.generation:
        config = dict(config, generation=int(args.generation))
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    plan = context.plan or bootstrap_plan(config)
    context.set_plan(plan)
    tools = rsi_v1.knowledge_tools(context.knowledge, context.episodes,
                                   context.adapter().registry())
    submit = tools["submit_knowledge"]["handler"]
    existing = {item["statement"] for item in context.knowledge.top(1000)}
    recovered, failed, skipped = [], [], 0
    for event in trajectory_events(context):
        observations = event.get("observations", [])
        for call, observation in zip(event.get("tool_calls", []), observations):
            if call.get("name") != "submit_knowledge" or observation.get("ok"):
                continue
            try:
                arguments = json.loads(call["arguments"])
            except Exception as error:
                failed.append({"arguments": call.get("arguments"),
                               "error": f"invalid arguments: {error}"})
                continue
            if arguments.get("statement") in existing:
                skipped += 1
                continue
            try:
                value = submit(arguments)
                existing.add(arguments["statement"])
                recovered.append({"id": value["id"], "author": value["author"],
                                  "kind": value["kind"],
                                  "statement": value["statement"][:200]})
            except Exception as error:
                failed.append({"statement": arguments.get("statement", "")[:200],
                               "error": str(error)})
    result = {"generation": context.generation, "recovered": recovered,
              "failed": failed, "skipped_duplicates": skipped}
    write_json(DM / f"recovered-knowledge-g{context.generation}.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def last_public_content(context, role, generation=None):
    text = ""
    path = DM / f"trajectory-g{generation or context.generation}.jsonl"
    if not path.is_file():
        return text
    try:
        entries = Journal(path).verify()
    except Exception:
        return text
    for entry in entries:
        event = entry["event"]
        if event.get("worker") == role and event.get("content"):
            text = event["content"]
    return text[-5000:]


def build_continuation_expert(role, context, client, session_decisions,
                               *, context_generation=None, candidate_first=False):
    """Build one compressed continuation session without starting research."""
    track = context.track_for(role)
    target = track["target"]
    adapter = context.adapter()
    workspace = rsi_v1.workspace_for(
        role, adapter, context, target, data_view=track.get("_view_spec"),
        runtime_root=DM_RUNTIME, data_programs=context.data_programs,
        provenance={"dm_generation": context.generation, "expert": role,
                    "track": track["id"], "target": target, "continuation": True},
        prediction_author=f"Astra-{role}")
    evidence_dir = workspace._evidence_dir(target)
    if not (evidence_dir / "manifest.json").is_file():
        workspace.build_evidence(limit=len(context.pilot["research_images"]),
                                 version=target)
    board = compact_collaboration_board(context)
    board["your_role"] = role
    board["your_track"] = {"id": track["id"], "target": target,
                           "focus": track["focus"], "mode": track.get("mode", "A")}
    board["last_public_content"] = last_public_content(
        context, role, generation=context_generation)
    board["collaborators_last_public"] = {
        other: last_public_content(context, other, generation=context_generation)
        for other in EXPERTS
        if other != role and context._assignments.get(other) == track["id"]
    }
    template = prompts.load(
        f"dm_{ {'D': 'data', 'U': 'mechanism', 'E': 'editor', 'V': 'critic'}[role] }")["text"]
    prompt = template + (
        "\n## Continuation\n\n"
        "This is a continuation of your own current-generation track after a "
        "context-window failure. The original transcript is preserved and readable "
        "with read_transcript; the host state below is a compact index, not a new "
        "research start. The project explicitly allows exploratory candidates that "
        "may be temporarily worse; they are not promoted unless they pass the "
        "Champion rules. Automatic promotion is disabled for this recovery. Do not "
        "wait for a global safety proof before materialising a candidate you already "
        "derived. If you have an executable edit, save the exact replacement archive, "
        "submit it, freeze a prediction including side effects, and evaluate it. If "
        "you conclude no executable edit is justified, submit knowledge with the "
        "concrete blocker. Use the remaining decisions efficiently; combine actions "
        "where possible.\n\n"
        + ("""## Candidate-first probe contract

This is a focused 12-decision intervention probe, not another audit. A failed
candidate (P/R down) is an acceptable and required result.

- Decision 1: choose one executable edit and one target tensor. Use established
  hashes/evidence; do not start a new identity audit.
- Decisions 2-4: build the exact replacement archive and run at most one
  validation program.
- Decisions 5-6: call submit_replacements with the required layout conversion.
- Decisions 7-8: call freeze_prediction with P/R direction and side effects.
- Decisions 9-10: call evaluate_candidate on the fixed 128-image manifest.
- Then read prediction_status and report the actual P/R and mechanism.

Do not wait for a global safety proof. If a tool rejects the edit, fix exactly
that rejection and retry; do not abandon the intervention for a new audit.
""") + "\n"
        "## Established in G3 - do not spend decisions re-verifying\n\n"
        "- W003 detection head is Detect with reg_max=1; the runtime dfl is Identity.\n"
        "- W010/W011 are host-authored diagnostic/control versions, not Astra candidates.\n"
        "- The fixed-128 protocol is blind to the class-11 conf 0.200-0.254 tail; "
        "W011 removed 21 FP with 0 TP loss on full_13356.\n"
        "- The 16 G3 CLI failures were caused by the 200K context window, not by a "
        "broken parser or a general service outage.\n\n"
        "## Last public conclusion\n\n" + last_public_content(
            context, role, generation=context_generation) +
        "\n\n## Host collaboration board\n\n```json\n" +
        json.dumps(board, ensure_ascii=False, indent=1) + "\n```\n"
    )
    tools = expert_tools(role, workspace, context)
    base = DM_RUNTIME / "sessions" / f"dm-v2-g{context.generation}-{role}-cont.json"
    session = None
    for attempt in range(3):
        path = base if attempt == 0 else base.with_name(
            f"dm-v2-g{context.generation}-{role}-cont-r{attempt}.json")
        try:
            session = ResearchSession(
                path, client, session_id=path.stem,
                max_decisions=max(1, session_decisions), context_mode="compact",
                recent_messages=context.config["recent_messages"],
                max_context_tokens=CONTEXT_MAX_TOKENS,
                reserved_output_tokens=CONTEXT_RESERVED_OUTPUT_TOKENS,
                safety_margin_tokens=CONTEXT_SAFETY_MARGIN_TOKENS,
                context_provider=lambda role=role, workspace=workspace:
                    domain_context(context, role, workspace),
                metadata={"dm_rsi": "v2", "role": "continuation",
                          "expert": role, "generation": context.generation,
                          "track": track["id"], "target": target,
                          "prompt_sha256": sha256(prompt.encode("utf-8"))},
                messages=[{"role": "system",
                           "content": prompts.load("rsi_research_system")["text"]},
                          {"role": "user", "content": prompt}],
                tools=tools,
            )
            break
        except APIError as error:
            if error.code == "session_changed" and attempt < 2:
                continue
            raise
    return WorkerSpec(role, f"dm_{role.lower()}", target, session, str(path), workspace)


def continue_session(args):
    """Continue one or all experts with the remaining generation budget."""
    config = load_dm_config()
    if args.generation:
        config = dict(config, generation=int(args.generation))
    if getattr(args, "budget_decisions", None):
        config = dict(config, budget=dict(config["budget"],
                                          decisions=int(args.budget_decisions)))
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    plan = context.plan or bootstrap_plan(config)
    context.set_plan(plan)
    roles = list(EXPERTS) if getattr(args, "all", False) else [args.expert]
    if not roles or roles[0] is None:
        raise SystemExit("continue requires --expert ROLE or --all")
    remaining = context.budget.snapshot()["remaining"]["decisions"]
    if remaining <= 0:
        raise SystemExit("no decisions remain in the frozen generation budget")
    per_worker = max(1, remaining if getattr(args, "all", False)
                     else min(args.steps, remaining))
    # Keep the contract stable across invocations: the session may be resumed
    # later, so its capacity is the frozen generation budget, not the current
    # remaining count. The global budget still stops actual spending.
    session_decisions = max(1, int(context.config["budget"]["decisions"]))
    client = rsi_v1.rsi_client()
    specs = [build_continuation_expert(
                 role, context, client, session_decisions,
                 context_generation=getattr(args, "context_from", None),
                 candidate_first=bool(getattr(args, "candidate_first", False)))
             for role in roles]
    runner = ParallelResearch(
        specs, budget=context.budget,
        trajectory_path=DM / f"trajectory-g{context.generation}.jsonl")
    result = runner.run(per_worker)
    write_json(DM / f"continue-g{context.generation}.json",
               {"roles": roles, "result": result,
                "budget": context.budget.snapshot()})
    for worker in result["workers"]:
        for record in worker["records"]:
            print(json.dumps({
                "worker": record.get("worker"),
                "decision": record.get("decision"),
                "request_id": record.get("request_id"),
                "content": record.get("content"),
                "tools": [call.get("name") for call in record.get("tool_calls", [])],
                "usage": record.get("usage"),
                "context": record.get("context"),
            }, ensure_ascii=False), flush=True)
        for error in worker.get("errors", []):
            print(json.dumps({"worker": error.get("worker"),
                              "error": error.get("error"),
                              "message": error.get("message")},
                             ensure_ascii=False), flush=True)
    episodes = finalize_episodes(context)
    context.before = pre_generation_universe(context)
    selection = select_generation(context, reason="continuation")
    print(json.dumps({
        "decisions": result.get("decisions"),
        "tokens": result.get("tokens"),
        "cost_usd": result.get("cost_usd"),
        "budget": context.budget.snapshot(),
        "episodes": episodes,
        "selection": selection,
    }, ensure_ascii=False, indent=2))


def reselect(args):
    """Recompute a generation's selection from the registry and evaluation records."""
    config = load_dm_config()
    if args.generation:
        config = dict(config, generation=int(args.generation))
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    plan = context.plan or bootstrap_plan(config)
    context.set_plan(plan)
    context.before = pre_generation_universe(context)
    selection = select_generation(context, reason="reselect")
    print(json.dumps({"generation": context.generation,
                      "before": sorted(context.before),
                      "selection": selection}, ensure_ascii=False, indent=2))


def compare(args):
    config = load_dm_config()
    if args.generation:
        config = dict(config, generation=int(args.generation))
    pilot = rsi_v1.load_pilot(config)
    context = DMContext(config, pilot)
    plan = context.plan or bootstrap_plan(config)
    context.set_plan(plan)
    selection = context.selection or read_json(
        DM / f"selection-g{context.generation}.json") or {}
    version = (args.version or selection.get("promoted")
               or selection.get("best_new_for_diagnostics")
               or context.champion.get("champion") or "W003")
    splits = (["dev_8381", "full_13356"] if args.split == "both"
              else [args.split])
    results = [compare_stage1(context, version, split) for split in splits]
    print(json.dumps({"version": version, "results": results},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--generation", type=int, default=None)
    promote_parser = sub.add_parser("promote")
    promote_parser.add_argument("--generation", type=int, default=None)
    plan_parser = sub.add_parser("plan")
    plan_parser.add_argument("--generation", type=int, default=None)
    plan_parser.add_argument("--steps", type=int, default=6)
    learn_parser = sub.add_parser("learn")
    learn_parser.add_argument("--steps", type=int, default=4)
    learn_parser.add_argument("--generation", type=int, default=None)
    playbook_parser = sub.add_parser("playbook")
    playbook_parser.add_argument("--generation", type=int, default=None)
    audit_parser = sub.add_parser("audit")
    audit_parser.add_argument("--generation", type=int, default=None)
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("--generation", type=int, default=None)
    compare_parser.add_argument("--version", type=str, default=None)
    compare_parser.add_argument("--split", default="both",
                                choices=["dev_8381", "full_13356", "both"])
    reselect_parser = sub.add_parser("reselect")
    reselect_parser.add_argument("--generation", type=int, default=None)
    recover_parser = sub.add_parser("recover-knowledge")
    recover_parser.add_argument("--generation", type=int, default=None)
    continue_parser = sub.add_parser("continue")
    continue_parser.add_argument("--generation", type=int, default=None)
    continue_parser.add_argument("--expert", default=None,
                                 choices=list(EXPERTS))
    continue_parser.add_argument("--all", action="store_true",
                                 help="continue all four workers with one shared client and budget")
    continue_parser.add_argument("--steps", type=int, default=3)
    continue_parser.add_argument("--budget-decisions", type=int, default=None)
    continue_parser.add_argument("--context-from", type=int, default=None)
    continue_parser.add_argument("--candidate-first", action="store_true")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "promote":
        promote(args)
    elif args.command == "plan":
        plan_command(args)
    elif args.command == "learn":
        learn(args)
    elif args.command == "playbook":
        playbook_command(args)
    elif args.command == "audit":
        audit(args)
    elif args.command == "compare":
        compare(args)
    elif args.command == "reselect":
        reselect(args)
    elif args.command == "recover-knowledge":
        recover_knowledge(args)
    elif args.command == "continue":
        continue_session(args)
    else:
        status(args)


if __name__ == "__main__":
    if __import__("os").environ.get("RSI_ENABLE_LEGACY_WORKFLOWS") != "1":
        raise SystemExit("Legacy DM workflow is retired; data_tools remains available to the single-subject runner.")
    main()
