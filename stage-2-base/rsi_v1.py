#!/usr/bin/env python
"""RSI V1: four-way research, frozen predictions, episodes and MechanismBank."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from adapters.yolo26 import Yolo26Adapter  # noqa: E402
from agent.session import ResearchSession  # noqa: E402
from astra_api import APIError, AstraClient  # noqa: E402
from astra_api.config import load_settings  # noqa: E402
from experience.episode_store import EpisodeStore  # noqa: E402
from experience.prediction_records import PredictionStore  # noqa: E402
from evolution.data_view import DataViewStore, materialize  # noqa: E402
from evolution.population import (load_plan, population, save_plan,  # noqa: E402
                                  validate_plan)
from kernel.budget import Budget  # noqa: E402
from kernel.common import Journal, canonical_json, sha256, sha256_file  # noqa: E402
from lab import evidence as evidence_lib  # noqa: E402
from lab.config import load as load_experiment  # noqa: E402
from lab.sandbox import LabSandbox  # noqa: E402
from lab.workspace import ResearchWorkspace  # noqa: E402
from learning.mechanism_bank import MechanismBank  # noqa: E402
from scheduler.parallel_research import ParallelResearch, WorkerSpec  # noqa: E402
from scheduler.research_claims import ResearchClaims  # noqa: E402
from scheduler.resource_broker import ResourceBroker  # noqa: E402
import prompts  # noqa: E402

SOURCE = ROOT.parent / "checkpoint" / "last.pt"
SOURCE_SHA = "7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2"
PILOT = ROOT / "pilot-01"
BASE = ROOT / "rsi-v1"
STATE = BASE / "state"
RUNTIME = ROOT / ".runtime" / "model" / "rsi-v1"
CONFIG = ROOT / "configs" / "rsi_v1.yaml"

TRACKS = {
    "open": (
        "Open research. Start from the remaining real task errors and search any "
        "authorized parameter, computation or structural intervention. Do not "
        "assume the output head is sufficient."
    ),
    "internal_mechanism": (
        "Internal mechanism research. Establish a measurable relationship between "
        "hidden-layer computation/representations and task behavior. Use captures, "
        "multi-layer observations, counterfactual interventions and executable "
        "programs. A final output bias alone does not satisfy this track; if you "
        "find one, treat it as a baseline and continue inward."
    ),
    "independent": (
        "Independent hypothesis track. Read the shared claims and knowledge, then "
        "choose a mechanism or failure mode that is not already being studied. "
        "Avoid duplicating another researcher's exact experiment; verification or "
        "refutation of a claim is allowed and should be labelled as such."
    ),
    "counterfactual": (
        "Counterfactual and composition track. Test why claimed improvements work, "
        "find counterexamples, measure side effects, and test combinations or "
        "rollbacks of existing candidates. Re-evaluate every composed candidate; "
        "do not assume effects add."
    ),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True),
                         encoding="utf-8")
    os.replace(temporary, path)


def rsi_client():
    return AstraClient(load_settings(path=ROOT / "configs" / "api_rsi.yaml"))


def load_config():
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    required = {"schema_version", "generation", "workers", "steps_per_worker",
                "max_decisions", "recent_messages", "research_size", "eval_manifest",
                "baseline", "registry_root", "parents", "tracks", "budget", "resources"}
    if not isinstance(value, dict) or set(value) != required or value["schema_version"] != 1:
        raise ValueError("Invalid rsi_v1.yaml")
    if value["workers"] != len(value["parents"]) or value["workers"] != len(value["tracks"]):
        raise ValueError("workers, parents and tracks must have the same length")
    if value["max_decisions"] != value["workers"] * value["steps_per_worker"]:
        raise ValueError("max_decisions must equal workers * steps_per_worker")
    return value


def load_pilot(config):
    setup = read_json(PILOT / "setup.json")
    research = read_json(PILOT / "research_images.json")[:config["research_size"]]
    eval_manifest = ROOT / config["eval_manifest"]
    baseline = read_json(ROOT / config["baseline"])
    if sha256_file(eval_manifest) != setup["eval_manifest_sha256"]:
        raise RuntimeError("Evaluation manifest changed")
    return {
        "research_images": research,
        "research_sha256": sha256(canonical_json(research)),
        "eval_manifest": eval_manifest,
        "eval_manifest_sha256": sha256_file(eval_manifest),
        "eval_images": len(read_json(eval_manifest)),
        "baseline": {
            "version": baseline["version"], "precision": baseline["precision"],
            "recall": baseline["recall"], "f1": baseline["f1"], "map50": baseline["map50"],
            "tp": baseline["tp"], "fp": baseline["fp"], "fn": baseline["fn"],
            "images": baseline["eval_images"],
        },
        "baseline_sha256": sha256_file(ROOT / config["baseline"]),
    }


def pilot_evaluations():
    path = ROOT / ".runtime" / "model" / "pilot-01" / "lab" / "journal.jsonl"
    records = []
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)["event"]
        if event.get("kind") != "evaluation":
            continue
        observation = event.get("observation", {})
        records.append({
            "version": observation.get("version"),
            "images": observation.get("images"),
            "precision": observation.get("precision"),
            "recall": observation.get("recall"),
            "f1": observation.get("f1"),
            "tp": observation.get("tp"), "fp": observation.get("fp"),
            "fn": observation.get("fn"), "map50": observation.get("map50"),
            "delta": observation.get("delta"),
            "evaluation_set": observation.get("evaluation_set"),
        })
    return records


def evaluation_tools(records):
    def listing(arguments, *, call_id=None):
        version = arguments.get("version")
        rows = [item for item in records if version is None or item["version"] == version]
        return {"evaluations": rows[-min(int(arguments.get("limit", 50)), 200):]}

    return {
        "list_evaluations": {
            "description": "Read real prior candidate evaluations (P/R/F1, TP/FP/FN, mAP50, deltas).",
            "schema": {"type": "object", "properties": {
                "version": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            }, "additionalProperties": False},
            "handler": listing,
        },
    }


def seed_prior_knowledge(shared):
    existing = " ".join(item["statement"] for item in shared.knowledge.top(limit=100))
    if "Pilot-01 fixed-128" not in existing:
        shared.knowledge.submit(
            kind="experimental",
            statement=("Pilot-01 fixed-128 observation: scaling the stride-8 one-to-one "
                       "regression bias by 1.15 (W003) and a center-preserving equivalent "
                       "(W007) both changed P 0.748441 -> 0.765073 and R 0.839161 -> "
                       "0.857809 on 128 development images (TP/FP/FN 360/121/69 -> "
                       "368/113/61). W007 matched W003 at the frozen threshold. This is "
                       "a local subset result, not full-data evidence."),
            conditions={"split": "development-fixed-128", "task": "YOLO26 detection"},
            evidence=["W003", "W007"], confidence=1.0, author="host-pilot-record",
        )
    if "Pilot-01 full validation" not in existing:
        shared.knowledge.submit(
            kind="experimental",
            statement=("Pilot-01 full validation (13,356 images, Stage-1 frozen evaluator): "
                       "W003 changed P 0.749549 -> 0.754616, R 0.862844 -> 0.868677, "
                       "TP/FP/FN 37425/12505/5949 -> 37678/12252/5696, but mAP50-95 "
                       "fell 0.595529 -> 0.541328 (-0.054201). Holdout 2,725 showed "
                       "the same direction: P +0.004150, R +0.004671, mAP50-95 -0.057529. "
                       "This is a fixed conf=0.2 / IoU=0.5 boundary-calibration effect, "
                       "not evidence of uniformly better localization."),
            conditions={"splits": ["development", "holdout", "full_13356"],
                        "task": "YOLO26 detection", "metric": "P/R at IoU 0.5"},
            evidence=["W003", "W007"], confidence=1.0,
            author="host-pilot-record",
        )
    if "Pilot-01 plateau" not in existing:
        shared.knowledge.submit(
            kind="experimental",
            statement=("Pilot-01 plateau: W005 (1.125x) and W006 (1.175x) had identical "
                       "fixed-threshold P/R (0.762994/0.855478, TP/FP/FN 367/114/62), "
                       "while W003 (1.15x) was better. Treat 1.15 as a local observation, "
                       "not a universal optimum."),
            conditions={"split": "development-fixed-128"},
            evidence=["W003", "W005", "W006"], confidence=1.0,
            author="host-pilot-record",
        )


def build_metric_lookup():
    records = {}
    baseline_path = PILOT / "w000_eval_128.json"
    if baseline_path.is_file():
        baseline = read_json(baseline_path)
        records["W000"] = {
            "precision": baseline.get("precision"), "recall": baseline.get("recall"),
            "f1": baseline.get("f1"), "map50": baseline.get("map50"),
        }
    for item in pilot_evaluations():
        if item.get("version"):
            records.setdefault(item["version"], {}).update({
                "precision": item.get("precision"), "recall": item.get("recall"),
                "f1": item.get("f1"), "map50": item.get("map50"),
            })
    # Full-validation mAP50-95 is a diagnostic from a different split; keep it
    # labelled and never use it as the selection P/R.
    for case in ("W000", "W003", "W007"):
        path = PILOT / "validation" / "metrics" / f"{case}-full_13356.json"
        if path.is_file():
            metrics = read_json(path)["metrics"]
            records.setdefault(case, {})["map50_95"] = metrics.get("map50_95")
            records[case]["map50_95_source"] = "full_13356"
    for generation_dir in sorted(STATE.glob("generation-*")):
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
                "map50_95": observation.get("map50_95"),
            })
    return records


class Shared:
    def __init__(self, config, pilot):
        STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
        RUNTIME.mkdir(parents=True, exist_ok=True, mode=0o700)
        (RUNTIME / "workers").mkdir(parents=True, exist_ok=True, mode=0o700)
        self.config = config
        self.pilot = pilot
        generation_state = STATE / f"generation-{config['generation']}"
        generation_state.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.budget = Budget(generation_state / "budget", config["budget"])
        self.journal = Journal(generation_state / "journal.jsonl")
        self.claims = ResearchClaims(STATE / "claims.sqlite3")
        self.knowledge = MechanismBank(STATE / "knowledge.sqlite3")
        self.episodes = EpisodeStore(STATE / "episodes.sqlite3")
        self.predictions = PredictionStore(STATE / "predictions.sqlite3")
        self.data_views = DataViewStore(STATE / "data_views.sqlite3")
        self.metric_lookup = build_metric_lookup()
        self.broker = ResourceBroker(**config["resources"])
        self.registry_root = ROOT / config["registry_root"]
        self.trajectory_path = BASE / f"trajectory-g{config['generation']}.jsonl"

    def adapter(self):
        return Yolo26Adapter(SOURCE, expected_sha256=SOURCE_SHA,
                             registry_root=self.registry_root)

    def validate_versions(self):
        adapter = self.adapter()
        for version in set(self.config["parents"]) | {"W000"}:
            adapter.registry().record(version)
        return adapter


def evidence_files():
    return ("cases.jsonl", "images.json", "manifest.json", "predictions.jsonl",
            "predictions_raw.jsonl", "images_manifest.json")


def workspace_for(worker_id, adapter, shared, parent, data_view=None, *,
                  runtime_root=None, data_programs=None, provenance=None,
                  prediction_author="astra"):
    pilot = shared.pilot
    runtime = load_experiment()["runtime"]
    root = Path(runtime_root or RUNTIME) / "workers" / worker_id
    sandbox = LabSandbox(
        root / "sandbox", timeout=runtime["python_timeout_seconds"],
        memory_bytes=runtime["memory_limit_bytes"],
        file_bytes=runtime["output_limit_bytes"],
    )
    return ResearchWorkspace(
        adapter, root=root, images=[ROOT.parent / "datasets" / "images" /
                                     "val_coco_part_4" / name
                                     for name in pilot["research_images"]],
        eval_limit=pilot["eval_images"], eval_manifest=pilot["eval_manifest"],
        eval_baseline=pilot["baseline"], budget=shared.budget, journal=shared.journal,
        broker=shared.broker, prediction_store=shared.predictions,
        require_prediction=True, sandbox=sandbox,
        working_version=parent, evidence_version=parent,
        metric_lookup=shared.metric_lookup, allow_activate=False,
        data_view=data_view, data_programs=data_programs,
        provenance=provenance, prediction_author=prediction_author,
    )


def ensure_evidence(shared, parents):
    for index, parent in enumerate(parents):
        worker = f"A{index}"
        adapter = shared.adapter()
        workspace = workspace_for(worker, adapter, shared, parent)
        directory = workspace._evidence_dir(parent)
        if not (directory / "manifest.json").is_file():
            workspace.build_evidence(limit=len(shared.pilot["research_images"]),
                                     version=parent)
    return [RUNTIME / "workers" / f"A{index}" / "evidence"
            for index in range(len(parents))]


PREDICTION_DIRECTIONS = ["up", "down", "flat", "mixed", "unchanged", "fails",
                         "succeeds", "not_comparable", "invalid", "unknown"]
PREDICTION_SCHEMA = {
    "type": "array", "maxItems": 32,
    "items": {"type": "object", "properties": {
        "quantity": {"type": "string"},
        "direction": {"type": "string", "enum": PREDICTION_DIRECTIONS},
        "note": {"type": "string"},
        "tolerance": {"type": "number", "minimum": 0},
    }, "required": ["quantity", "direction"], "additionalProperties": False},
}
COUNTEREXAMPLE_SCHEMA = {"type": "array", "maxItems": 32,
                        "items": {"type": "string"}}


def knowledge_tools(bank, episodes, registry):
    def validate_refs(evidence):
        if not isinstance(evidence, list) or not evidence:
            raise APIError("invalid_evidence", "evidence must be a nonempty list")
        known = ("case", "image", "file", "prediction", "call", "tool", "job", "capture",
                 "program", "artifact", "version", "episode", "knowledge",
                 "observation", "data_program", "promotion", "selection", "handoff",
                 "dev-eval", "full-eval", "prediction_status", "independent",
                 "list_", "read_", "compare_", "trace_", "register_", "submit_",
                 "freeze_", "revise_", "host-")
        for item in evidence:
            if not isinstance(item, str) or not item.strip():
                raise APIError("invalid_evidence", "evidence entries must be nonempty strings")
            if len(item) > 600:
                raise APIError("invalid_evidence", "each evidence entry must be <=600 chars")
            if re.fullmatch(r"W[0-9]{3,}", item):
                registry.record(item)
            elif item.startswith("E-"):
                if episodes.get(item) is None:
                    raise APIError("invalid_evidence", f"Unknown episode: {item}")
            elif re.match(r"p-[0-9a-f]+(?:/.*)?$", item):
                continue
            elif re.fullmatch(r"c-[0-9a-f]{32}", item):
                continue
            elif item.startswith(known) or ":" in item or "=" in item:
                continue
            else:
                raise APIError(
                    "invalid_evidence",
                    f"Unsupported evidence reference: {item[:120]}. Use a real "
                    "version, episode, program/job/artifact id, case id, or tool call id.")
        return evidence

    def submit(arguments, *, call_id=None):
        try:
            evidence = validate_refs(arguments.get("evidence"))
            return bank.submit(
                kind=arguments["kind"], statement=arguments["statement"],
                conditions=arguments.get("conditions"), evidence=evidence,
                confidence=arguments.get("confidence"),
                author=arguments.get("author", "astra"),
                procedure=arguments.get("procedure"),
                predicts=arguments.get("predicts"),
                counterexamples=arguments.get("counterexamples"),
            )
        except APIError:
            raise
        except Exception as error:
            raise APIError("invalid_knowledge", str(error)) from None

    def revise(arguments, *, call_id=None):
        try:
            evidence = validate_refs(arguments.get("evidence"))
            return bank.revise(
                arguments["knowledge_id"], statement=arguments["statement"],
                evidence=evidence, conditions=arguments.get("conditions"),
                confidence=arguments.get("confidence"), kind=arguments.get("kind"),
                author=arguments.get("author", "astra"),
                procedure=arguments.get("procedure"),
                predicts=arguments.get("predicts"),
                counterexamples=arguments.get("counterexamples"),
            )
        except APIError:
            raise
        except Exception as error:
            raise APIError("invalid_knowledge", str(error)) from None

    def search(arguments, *, call_id=None):
        return {"entries": bank.search(arguments["query"],
                                       limit=min(int(arguments.get("limit", 20)), 100),
                                       module=arguments.get("module"))}

    def listing(arguments, *, call_id=None):
        return {"entries": bank.top(limit=min(int(arguments.get("limit", 20)), 100),
                                    kind=arguments.get("kind"))}

    return {
        "search_knowledge": {
            "description": "Search active MechanismBank entries by text.",
            "schema": {"type": "object", "properties": {
                "query": {"type": "string"},
                "module": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            }, "required": ["query"], "additionalProperties": False},
            "handler": search,
        },
        "submit_knowledge": {
            "description": ("Submit a versioned mechanism or tool-use knowledge entry with real "
                            "evidence references. Predictive entries must name a quantity, a "
                            "direction, applicability conditions and counterexamples."),
            "schema": {"type": "object", "properties": {
                "kind": {"type": "string", "enum": sorted(
                    ["mathematical", "experimental", "hypothesis", "tool_experience",
                     "cross_model"])},
                "statement": {"type": "string"},
                "conditions": {"type": "object"},
                "evidence": {"type": "array", "items": {"type": "string"}},
                "procedure": {"type": "object"},
                "predicts": PREDICTION_SCHEMA,
                "counterexamples": COUNTEREXAMPLE_SCHEMA,
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "author": {"type": "string"},
            }, "required": ["kind", "statement", "evidence"], "additionalProperties": False},
            "handler": submit,
        },
        "list_knowledge": {
            "description": "List active knowledge entries, highest confidence first.",
            "schema": {"type": "object", "properties": {
                "kind": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            }, "additionalProperties": False},
            "handler": listing,
        },
        "revise_knowledge": {
            "description": "Revise an existing knowledge entry; the old entry is superseded and evidence is revalidated.",
            "schema": {"type": "object", "properties": {
                "knowledge_id": {"type": "integer", "minimum": 1},
                "kind": {"type": "string", "enum": sorted(
                    ["mathematical", "experimental", "hypothesis", "tool_experience",
                     "cross_model"])},
                "statement": {"type": "string"},
                "conditions": {"type": "object"},
                "evidence": {"type": "array", "items": {"type": "string"}},
                "procedure": {"type": "object"},
                "predicts": PREDICTION_SCHEMA,
                "counterexamples": COUNTEREXAMPLE_SCHEMA,
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "author": {"type": "string"},
            }, "required": ["knowledge_id", "statement", "evidence"],
                "additionalProperties": False},
            "handler": revise,
        },
    }


def episode_tools(episodes):
    def listing(arguments, *, call_id=None):
        return {"episodes": episodes.list(limit=min(int(arguments.get("limit", 20)), 200))}

    def read(arguments, *, call_id=None):
        value = episodes.get(arguments["episode_id"])
        if value is None:
            raise ValueError("Unknown episode")
        return value

    return {
        "list_episodes": {
            "description": "List recent Mechanism Episodes.",
            "schema": {"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            }, "additionalProperties": False},
            "handler": listing,
        },
        "read_episode": {
            "description": "Read one full Mechanism Episode including prediction and actual comparison.",
            "schema": {"type": "object", "properties": {
                "episode_id": {"type": "string"},
            }, "required": ["episode_id"], "additionalProperties": False},
            "handler": read,
        },
    }


def view_summary(shared, config, worker_index=0):
    view_id = config.get("data_view")
    if view_id is None:
        return "Default view: all approved research evidence (all error types, all classes)."
    view = shared.data_views.get(view_id)
    if view is None:
        raise RuntimeError(f"Unknown data view: {view_id}")
    parent = config["parents"][worker_index]
    directory = (RUNTIME / "workers" / f"A{worker_index}" / "evidence" if parent == "W000"
                 else RUNTIME / "workers" / f"A{worker_index}" / "evidence" / parent)
    path = directory / "cases.jsonl"
    cases = evidence_lib.cases(path) if path.is_file() else []
    return json.dumps(materialize(view, cases), ensure_ascii=False)


def write_prompts(shared):
    prompt_dir = BASE / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    system = prompts.load("rsi_research_system")["text"]
    system_path = prompt_dir / "system.md"
    if not system_path.is_file():
        system_path.write_text(system, encoding="utf-8")
    claims = json.dumps(shared.claims.summary(), ensure_ascii=False)
    knowledge = json.dumps(shared.knowledge.summary(), ensure_ascii=False)
    budget = json.dumps(shared.budget.snapshot(), ensure_ascii=False)
    hashes = {}
    for index, (parent, track) in enumerate(zip(shared.config["parents"],
                                                shared.config["tracks"])):
        worker = f"A{index}"
        text = prompts.load(
            "rsi_task", generation=shared.config["generation"], worker=worker,
            track=track, parent=parent, active=parent,
            track_instruction=TRACKS[track],
            image_count=len(shared.pilot["research_images"]),
            images=", ".join(shared.pilot["research_images"]),
            eval_images=shared.pilot["eval_images"],
            baseline_precision=shared.pilot["baseline"]["precision"],
            baseline_recall=shared.pilot["baseline"]["recall"],
            baseline_f1=shared.pilot["baseline"]["f1"],
            baseline_map50=shared.pilot["baseline"]["map50"],
            data_view=view_summary(shared, shared.config, index),
            claims=claims, knowledge=knowledge, budget=budget,
        )["text"]
        path = prompt_dir / f"task-g{shared.config['generation']}-{worker}.md"
        if not path.is_file():
            path.write_text(text, encoding="utf-8")
        hashes[worker] = {
            "system": sha256(system_path.read_bytes()),
            "task": sha256(path.read_bytes()),
        }
    return hashes


def prompt_text(worker, generation):
    return ((BASE / "prompts" / "system.md").read_text(encoding="utf-8"),
            (BASE / "prompts" / f"task-g{generation}-{worker}.md").read_text(encoding="utf-8"))


def build_session(worker, track, parent, generation, shared, client, steps,
                  data_view=None):
    adapter = shared.adapter()
    workspace = workspace_for(worker, adapter, shared, parent, data_view=data_view)
    system, task = prompt_text(worker, generation)
    tools = dict(workspace.tools())
    tools.update(shared.claims.tools(worker))
    tools.update(knowledge_tools(shared.knowledge, shared.episodes, adapter.registry()))
    tools.update(episode_tools(shared.episodes))
    tools.update(evaluation_tools(pilot_evaluations()))
    metadata = {
        "rsi_version": "v1", "generation": generation, "worker": worker,
        "track": track, "parent": parent,
        "system_prompt_sha256": sha256(system.encode("utf-8")),
        "task_prompt_sha256": sha256(task.encode("utf-8")),
    }
    session = ResearchSession(
        RUNTIME / "sessions" / f"rsi-g{generation}-{worker}.json", client,
        session_id=f"rsi-g{generation}-{worker}", max_decisions=steps,
        context_mode="compact", recent_messages=shared.config["recent_messages"],
        context_provider=workspace.context_state, metadata=metadata,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": task}],
        tools=tools,
    )
    return WorkerSpec(worker, track, parent, session,
                      str(RUNTIME / "sessions" / f"rsi-g{generation}-{worker}.json"),
                      workspace)


def prepare(args):
    base_config = load_config()
    generation = args.generation or base_config["generation"]
    pilot = load_pilot(base_config)
    plan = load_plan(BASE / "plans" / f"generation-{generation}.json")
    if plan is not None:
        adapter = Yolo26Adapter(SOURCE, expected_sha256=SOURCE_SHA,
                                registry_root=ROOT / base_config["registry_root"])
        members = population(adapter.registry(), build_metric_lookup())
        views = DataViewStore(STATE / "data_views.sqlite3").list(500)
        validate_plan(plan, members, workers=base_config["workers"],
                      data_view_ids={view["id"] for view in views})
        config = dict(base_config, generation=generation,
                      parents=list(plan["parents"]), tracks=list(plan["tracks"]),
                      data_view=plan.get("data_view"), plan=plan)
    elif generation == 1:
        config = dict(base_config, generation=generation, data_view=None)
    else:
        raise RuntimeError(
            f"No plan for generation {generation}. Run `rsi_v1.py plan --generation "
            f"{generation}` first; parents must be chosen from the evaluated population."
        )
    shared = Shared(config, pilot)
    shared.validate_versions()
    ensure_evidence(shared, config["parents"])
    if shared.knowledge.max_id() == 0:
        shared.knowledge.submit(
            kind="tool_experience",
            statement=("Use lab_api.save_replacements({tensor: tensor}) or "
                       "kernel.state.save_archive for exact replacement archives. "
                       "A plain np.savez with exact param:/buffer: keys is also accepted "
                       "by the current host, but the canonical archive is preferred."),
            conditions={"host": "rsi-yolo stage-2-base", "tool": "submit_replacements"},
            evidence=["W007"], confidence=1.0, author="host-observed",
        )
    seed_prior_knowledge(shared)
    hashes = write_prompts(shared)
    setup = {
        "schema_version": 1, "created_at": time.time(),
        "config": config, "plan": plan,
        "pilot": {key: value for key, value in pilot.items()
                  if key != "eval_manifest"},
        "research_images": pilot["research_images"],
        "research_images_sha256": pilot["research_sha256"],
        "eval_manifest": str(pilot["eval_manifest"].relative_to(ROOT)),
        "eval_manifest_sha256": pilot["eval_manifest_sha256"],
        "baseline": pilot["baseline"], "baseline_sha256": pilot["baseline_sha256"],
        "prompt_hashes": hashes,
    }
    write_json(BASE / "setup.json", setup)
    print(json.dumps({"prepared": True, "generation": generation,
                      "workers": config["workers"],
                      "parents": config["parents"], "tracks": config["tracks"],
                      "data_view": config.get("data_view"),
                      "plan": bool(plan),
                      "research_images": len(pilot["research_images"]),
                      "eval_images": pilot["eval_images"],
                      "budget": shared.budget.snapshot(),
                      "setup": str(BASE / "setup.json")},
                     ensure_ascii=False, indent=2))


def verify_setup(setup):
    if setup.get("schema_version") != 1:
        raise RuntimeError("Invalid rsi-v1/setup.json")
    if sha256_file(ROOT / setup["eval_manifest"]) != setup["eval_manifest_sha256"]:
        raise RuntimeError("Evaluation manifest changed")
    if sha256(canonical_json(setup["research_images"])) != setup["research_images_sha256"]:
        raise RuntimeError("Research images changed")
    if sha256_file(PILOT / "w000_eval_128.json") != setup["baseline_sha256"]:
        raise RuntimeError("Baseline changed")
    if sha256_file(SOURCE) != SOURCE_SHA:
        raise RuntimeError("Source weights changed")


def evaluation_index(shared):
    result = {}
    for entry in shared.journal.verify():
        event = entry["event"]
        if event.get("kind") == "evaluation":
            observation = event.get("observation", {})
            result[observation.get("version")] = observation
    return result


def worker_index(shared):
    mapping = {}
    path = shared.trajectory_path
    if not path.is_file():
        return mapping
    try:
        entries = Journal(path).verify()
    except Exception:
        return mapping
    for entry in entries:
        event = entry["event"]
        if event.get("kind") != "decision":
            continue
        worker = event.get("worker")
        text = json.dumps(event, ensure_ascii=False)
        for token in text.split('"'):
            if token.startswith("W") and token[1:].isdigit() and len(token) >= 4:
                mapping.setdefault(token, worker)
    return mapping


def finalize_episodes(shared, *, since=None):
    evaluations = evaluation_index(shared)
    workers = worker_index(shared)
    registry = shared.adapter().registry()
    count = 0
    for item in shared.predictions.list(limit=1000):
        full = shared.predictions.get(item["version"])
        if not full or full.get("actual") is None:
            continue
        if since is not None and full["created"] < since:
            continue
        version = full["version"]
        record = registry.record(version)
        episode = {
            "id": f"E-g{shared.config['generation']}-{version}",
            "generation": shared.config["generation"],
            "worker": workers.get(version),
            "version": version, "parent": full.get("parent"),
            "prediction_version": version,
            "model": {"registry": str(shared.registry_root),
                      "state_sha256": record["state_sha256"],
                      "architecture_sha256": record["architecture_sha256"],
                      "parents": [parent["id"] for parent in record["parents"]]},
            "data": {"research_images_sha256": shared.pilot["research_sha256"],
                     "eval_manifest_sha256": shared.pilot["eval_manifest_sha256"],
                     "eval_images": shared.pilot["eval_images"]},
            "knowledge_version": shared.knowledge.max_id(),
            "prediction": full["prediction"],
            "prediction_sha256": full["prediction_sha256"],
            "actual": full["actual"],
            "comparison": full["comparison"],
            "intervention": {"metadata": record["metadata"],
                             "changes": record["changes"],
                             "noop": record["noop"]},
            "evaluation": evaluations.get(version),
            "created": full["created"], "actual_at": full["actual_at"],
        }
        try:
            shared.episodes.commit(episode)
        except ValueError:
            if shared.episodes.get(episode["id"]) is None:
                raise
            continue
        count += 1
    return count


def write_learning_prompt(shared):
    prompt_dir = BASE / "prompts"
    path = prompt_dir / f"learning-g{shared.config['generation']}.md"
    if path.is_file():
        return path
    episodes = shared.episodes.list(limit=100)
    knowledge = shared.knowledge.summary(limit=30)
    text = f"""# RSI V1 generation {shared.config['generation']} learning

You are the learning/consolidation researcher. Read the real Mechanism Episodes
and active knowledge. Propose knowledge revisions only when the evidence supports
them. Distinguish mathematical relations, experimental observations, hypotheses,
local regularities, contradicted claims and tool-use lessons.

Do not invent experiments. Do not turn a single successful candidate into a
universal law. Preserve applicability conditions, counterexamples and uncertainty.

## Episodes

{json.dumps(episodes, ensure_ascii=False)[:60000]}

## Active knowledge

{json.dumps(knowledge, ensure_ascii=False)[:30000]}

Use `read_episode`, `search_knowledge` and `submit_knowledge`. Cite episode ids or
model versions. You may also revise knowledge with `submit_knowledge` only if the
bank exposes revision; otherwise submit a new entry that explicitly supersedes
the old statement by id in its conditions.
"""
    path.write_text(text, encoding="utf-8")
    return path


def learning_session(shared, client, steps):
    path = RUNTIME / "sessions" / f"rsi-learn-g{shared.config['generation']}.json"
    prompt_path = write_learning_prompt(shared)
    text = prompt_path.read_text(encoding="utf-8")
    tools = {}
    tools.update(shared.claims.tools("learner"))
    tools.update(knowledge_tools(shared.knowledge, shared.episodes,
                                 shared.adapter().registry()))
    tools.update(episode_tools(shared.episodes))
    tools.update(evaluation_tools(pilot_evaluations()))
    metadata = {"rsi_version": "v1", "role": "learning",
                "generation": shared.config["generation"],
                "prompt_sha256": sha256(text.encode("utf-8"))}
    return ResearchSession(
        path, client, session_id=f"rsi-learn-g{shared.config['generation']}",
        max_decisions=max(1, int(steps)), context_mode="compact",
        recent_messages=shared.config["recent_messages"],
        metadata=metadata,
        messages=[{"role": "system", "content": prompts.load("rsi_research_system")["text"]},
                  {"role": "user", "content": text}],
        tools=tools,
    )


def run_learning(shared, client, steps, print_step=True):
    session = learning_session(shared, client, steps)
    records = []
    for _ in range(max(1, int(steps))):
        before = session.snapshot()["decisions"]
        result = session.advance()
        state = session.snapshot()
        message = result.get("message") or {}
        calls = message.get("tool_calls", [])
        record = {"decision": result.get("decisions"),
                  "request_id": f"rsi-learn-g{shared.config['generation']}-d{before:04d}",
                  "content": (message.get("content") or "")[:4000],
                  "tools": [call["function"]["name"] for call in calls],
                  "context": result.get("context")}
        records.append(record)
        if print_step:
            print(json.dumps(record, ensure_ascii=False), flush=True)
        if not calls:
            break
    return records


def planning_tools(shared, members):
    def list_population(arguments, *, call_id=None):
        return {"members": members[-min(int(arguments.get("limit", 50)), 200):]}

    def read_member(arguments, *, call_id=None):
        version = arguments["version"]
        member = next((item for item in members if item["version"] == version), None)
        if member is None:
            raise ValueError("Unknown population member")
        record = shared.adapter().registry().record(version)
        return {"member": member,
                "record": {"id": record["id"], "kind": record["kind"],
                           "parents": [parent["id"] for parent in record["parents"]],
                           "metadata": record["metadata"],
                           "changes": {key: len(value)
                                       for key, value in record["changes"].items()}},
                "episodes": shared.episodes.by_version(version, limit=20)}

    def list_data_views(arguments, *, call_id=None):
        return {"views": shared.data_views.summary(
            limit=min(int(arguments.get("limit", 50)), 200))}

    def propose_data_view(arguments, *, call_id=None):
        try:
            return shared.data_views.submit(
                name=arguments["name"], description=arguments.get("description"),
                spec=arguments["spec"], author=arguments.get("author", "astra-plan"),
            )
        except Exception as error:
            raise APIError("invalid_data_view", str(error)) from None

    def propose_plan(arguments, *, call_id=None):
        plan = {
            "generation": int(arguments["generation"]),
            "workers": int(arguments["workers"]),
            "parents": list(arguments["parents"]),
            "tracks": list(arguments["tracks"]),
            "data_view": arguments.get("data_view"),
            "rationale": arguments["rationale"],
        }
        try:
            validate_plan(
                plan, members, workers=shared.config["workers"],
                data_view_ids={view["id"] for view in shared.data_views.list(500)})
        except Exception as error:
            raise APIError("invalid_generation_plan", str(error)) from None
        path = BASE / "plans" / f"generation-{plan['generation']}.json"
        saved = save_plan(path, plan)
        return {"saved": str(path), "plan": saved}

    tools = {
        "list_population": {
            "description": "List evaluated model versions with real metrics, lineage and flags.",
            "schema": {"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            }, "additionalProperties": False},
            "handler": list_population,
        },
        "read_population_member": {
            "description": "Read one population member, its registry record and episodes.",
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
            "handler": list_data_views,
        },
        "propose_data_view": {
            "description": "Create a versioned data view that selects and groups real evidence for future research.",
            "schema": {"type": "object", "properties": {
                "name": {"type": "string"},
                "description": {"type": "string"},
                "spec": {"type": "object"},
                "author": {"type": "string"},
            }, "required": ["name", "spec"], "additionalProperties": False},
            "handler": propose_data_view,
        },
        "propose_generation_plan": {
            "description": "Propose and freeze the next generation's parents, tracks, data view and rationale.",
            "schema": {"type": "object", "properties": {
                "generation": {"type": "integer", "minimum": 1},
                "workers": {"type": "integer", "minimum": 1, "maximum": 4},
                "parents": {"type": "array", "items": {"type": "string"}},
                "tracks": {"type": "array", "items": {"type": "string"}},
                "data_view": {"type": ["integer", "null"]},
                "rationale": {"type": "string"},
            }, "required": ["generation", "workers", "parents", "tracks", "rationale"],
            "additionalProperties": False},
            "handler": propose_plan,
        },
    }
    tools.update(shared.claims.tools("planner"))
    tools.update(knowledge_tools(shared.knowledge, shared.episodes,
                                 shared.adapter().registry()))
    tools.update(episode_tools(shared.episodes))
    tools.update(evaluation_tools(pilot_evaluations()))
    return tools


def plan(args):
    config = load_config()
    generation = args.generation or config["generation"]
    pilot = load_pilot(config)
    shared = Shared(dict(config, generation=generation), pilot)
    adapter = shared.adapter()
    members = population(adapter.registry(), shared.metric_lookup)
    prompt = prompts.load(
        "rsi_select_parents", generation=generation, workers=config["workers"],
        population=json.dumps(members, ensure_ascii=False),
        knowledge=json.dumps(shared.knowledge.summary(30), ensure_ascii=False),
        claims=json.dumps(shared.claims.summary(), ensure_ascii=False),
        data_views=json.dumps(shared.data_views.summary(50), ensure_ascii=False),
        tracks=", ".join(sorted(TRACKS)),
    )["text"]
    prompt_dir = BASE / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    prompt_path = prompt_dir / f"planning-g{generation}.md"
    prompt_path.write_text(prompt, encoding="utf-8")
    metadata = {"rsi_version": "v1", "role": "planning", "generation": generation,
                "prompt_sha256": sha256(prompt.encode("utf-8"))}
    session_path = RUNTIME / "sessions" / f"rsi-plan-g{generation}.json"
    retry = 0
    while session_path.exists():
        state = read_json(session_path)
        if state.get("decisions", 0) < max(1, args.steps):
            break
        retry += 1
        session_path = RUNTIME / "sessions" / f"rsi-plan-g{generation}-r{retry}.json"
    session = ResearchSession(
        session_path, rsi_client(),
        session_id=session_path.stem, max_decisions=max(1, args.steps),
        context_mode="compact", recent_messages=config["recent_messages"],
        metadata=metadata,
        messages=[{"role": "system", "content": prompts.load("rsi_research_system")["text"]},
                  {"role": "user", "content": prompt}],
        tools=planning_tools(shared, members),
    )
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
    print(json.dumps({"generation": generation, "records": records,
                      "plan": load_plan(BASE / "plans" / f"generation-{generation}.json")},
                     ensure_ascii=False, indent=2))


def run(args):
    setup = read_json(BASE / "setup.json")
    verify_setup(setup)
    config = setup["config"]
    pilot = load_pilot(config)
    shared = Shared(config, pilot)
    client = rsi_client()
    view_id = config.get("data_view")
    view = shared.data_views.get(view_id) if view_id is not None else None
    data_view = view["spec"] if view else None
    specs = []
    for index, (parent, track) in enumerate(zip(config["parents"], config["tracks"])):
        worker = f"A{index}"
        specs.append(build_session(worker, track, parent, config["generation"],
                                   shared, client, config["steps_per_worker"],
                                   data_view=data_view))
    runner = ParallelResearch(specs, budget=shared.budget,
                              trajectory_path=shared.trajectory_path)
    result = runner.run(args.steps_per_worker)
    episodes = finalize_episodes(shared)
    learning_prompt = write_learning_prompt(shared)
    result.update({"episodes_committed": episodes,
                   "learning_prompt": str(learning_prompt),
                   "claims": shared.claims.summary(),
                   "knowledge": shared.knowledge.summary(),
                   "predictions": shared.predictions.list(20),
                   "sessions": [spec.session_path for spec in specs]})
    write_json(BASE / f"run-g{config['generation']}.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def learn(args):
    setup = read_json(BASE / "setup.json")
    verify_setup(setup)
    config = setup["config"]
    pilot = load_pilot(config)
    shared = Shared(config, pilot)
    client = rsi_client()
    finalize_episodes(shared)
    records = run_learning(shared, client, args.steps)
    print(json.dumps({"records": records, "knowledge": shared.knowledge.summary()},
                     ensure_ascii=False, indent=2))


def status(args):
    if not (BASE / "setup.json").is_file():
        print(json.dumps({"prepared": False}, indent=2))
        return
    setup = read_json(BASE / "setup.json")
    config = setup["config"]
    pilot = load_pilot(config)
    shared = Shared(config, pilot)
    sessions = {}
    for path in sorted((RUNTIME / "sessions").glob("*.json")):
        try:
            state = read_json(path)
            sessions[path.stem] = {"decisions": state["decisions"],
                                   "pending": state["pending"] is not None}
        except (OSError, ValueError):
            sessions[path.stem] = {"error": "unreadable"}
    adapter = shared.validate_versions()
    members = population(adapter.registry(), shared.metric_lookup)
    print(json.dumps({
        "prepared": True, "generation": config["generation"],
        "workers": config["workers"], "parents": config["parents"],
        "tracks": config["tracks"], "data_view": config.get("data_view"),
        "plan": load_plan(BASE / "plans" / f"generation-{config['generation']}.json"),
        "budget": shared.budget.snapshot(),
        "active": adapter.registry().active,
        "population": members,
        "data_views": shared.data_views.summary(),
        "sessions": sessions, "claims": shared.claims.summary(),
        "knowledge": shared.knowledge.summary(),
        "predictions": shared.predictions.list(20),
        "episodes": len(shared.episodes.list(1)),
        "trajectory": str(shared.trajectory_path),
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--generation", type=int, default=None)
    planner = sub.add_parser("plan")
    planner.add_argument("--generation", type=int, default=None)
    planner.add_argument("--steps", type=int, default=6)
    runner = sub.add_parser("run")
    runner.add_argument("--steps-per-worker", type=int, default=None)
    learner = sub.add_parser("learn")
    learner.add_argument("--steps", type=int, default=4)
    sub.add_parser("status")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "plan":
        plan(args)
    elif args.command == "run":
        if args.steps_per_worker is None:
            args.steps_per_worker = load_config()["steps_per_worker"]
        run(args)
    elif args.command == "learn":
        learn(args)
    else:
        status(args)


if __name__ == "__main__":
    if __import__("os").environ.get("RSI_ENABLE_LEGACY_WORKFLOWS") != "1":
        raise SystemExit("Legacy multi-worker workflow is retired; knowledge_tools remains available to the single-subject runner.")
    main()
