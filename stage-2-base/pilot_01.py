#!/usr/bin/env python
"""Pilot-01: bounded, observable, real-Astra weight research.

The script only prepares a fixed research/evaluation set and drives the
existing ResearchSession. It never injects a hypothesis, a tensor name or an
editing method into the model prompt.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from adapters.yolo26 import Yolo26Adapter  # noqa: E402
from agent.session import ResearchSession  # noqa: E402
from astra_api import AstraClient  # noqa: E402
from kernel.common import sha256_file  # noqa: E402
from kernel.budget import Budget  # noqa: E402
from lab import evidence as evidence_lib  # noqa: E402
from lab.config import load as load_experiment  # noqa: E402
from lab.sandbox import LabSandbox  # noqa: E402
from lab.splits import verify as verify_split  # noqa: E402
from lab.workspace import ResearchWorkspace  # noqa: E402
import prompts  # noqa: E402

SOURCE = ROOT.parent / "checkpoint" / "last.pt"
SOURCE_SHA = "7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2"
IMAGES_DIR = ROOT.parent / "datasets" / "images" / "val_coco_part_4"
LABELS_DIR = ROOT.parent / "datasets" / "labels" / "val_coco_part_4"
PILOT = ROOT / "pilot-01"
RUNTIME = ROOT / ".runtime" / "model" / "pilot-01"

SESSION_ID = "pilot-01"
MAX_DECISIONS = 30
RECENT_MESSAGES = 8
POOL_SIZE = 96
RESEARCH_SIZE = 24
EVAL_SIZE = 128
SEED = "pilot-01-v1"
LIMITS = {"forwards": 120, "evaluations": 50, "candidates": 60, "programs": 40}
ERROR_TYPES = ["tp", "class_confusion_fp", "class_confusion_fn", "localization_fp",
               "localization_fn", "duplicate_fp", "background_fp", "missed_fn"]
FULL_BASELINE = ("Stage-1 full-data reference: Precision 0.749549, Recall 0.862844 "
                 "on 13,356 images (GPU).")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True),
                         encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def rank(name):
    return hashlib.sha256(f"{SEED}|{name}".encode("utf-8")).hexdigest()


def sample(names, count):
    return sorted(names, key=lambda name: (rank(name), name))[:count]


def available(names):
    return [name for name in names
            if (IMAGES_DIR / name).is_file() and (LABELS_DIR / Path(name).with_suffix(".txt")).is_file()]


def load_proposal():
    path = ROOT / "splits" / "proposal.json"
    proposal = read_json(path)
    verify_split(proposal)
    return proposal


def make_adapter():
    return Yolo26Adapter(SOURCE, expected_sha256=SOURCE_SHA,
                         registry_root=RUNTIME / "registry")


def workspace_kwargs(setup, sandbox=None):
    return dict(
        root=RUNTIME / "lab", images=[IMAGES_DIR / name for name in setup["research_images"]],
        eval_limit=len(setup["eval_images"]), eval_manifest=ROOT / setup["eval_manifest"],
        eval_baseline=setup["baseline"], sandbox=sandbox,
    )


def make_workspace(adapter, setup, sandbox=None):
    return ResearchWorkspace(adapter, limits=LIMITS, **workspace_kwargs(setup, sandbox))


# ---------------------------------------------------------------- selection

def image_signature(cases, row):
    counts = Counter(case["error_type"] for case in cases)
    classes = sorted({int(case["gt_class"]) for case in cases
                      if case.get("gt_class") is not None})
    gt_count = max(1, int(row.get("ground_truth", 0)))
    return {"counts": dict(counts), "classes": classes, "gt": int(row.get("ground_truth", 0)),
            "tp": int(row.get("tp", 0)), "fp": int(row.get("fp", 0)),
            "fn": int(row.get("fn", 0)), "gt_count": gt_count}


def select_research(names, cases, rows):
    grouped = defaultdict(list)
    for case in cases:
        grouped[case["image"]].append(case)
    row_by_image = {row["image"]: row for row in rows}
    candidates = [name for name in names
                  if name in row_by_image and row_by_image[name].get("ground_truth", 0) > 0]
    signature = {name: image_signature(grouped.get(name, []), row_by_image[name])
                 for name in candidates}
    selected, reasons = [], {}

    def add(name, reason):
        if name not in selected:
            selected.append(name)
            reasons[name] = reason

    # Stable controls: images where W000 is mostly correct, so a candidate's
    # collateral damage is observable rather than hidden by a wall of errors.
    stable = sorted(candidates, key=lambda name: (
        -(signature[name]["tp"] - signature[name]["fp"] - signature[name]["fn"]),
        rank(name)))
    for name in stable:
        if len([value for value in reasons.values() if value == "stable_tp"]) >= 4:
            break
        if signature[name]["tp"] >= 2:
            add(name, "stable_tp")

    # One image per behavior/error type, rarest first.
    totals = Counter()
    for name in candidates:
        for kind in signature[name]["counts"]:
            totals[kind] += 1
    for kind in sorted(ERROR_TYPES, key=lambda item: (totals.get(item, 0), item)):
        if totals.get(kind, 0) == 0:
            continue
        choice = max((name for name in candidates if signature[name]["counts"].get(kind, 0)),
                     key=lambda name: (signature[name]["counts"].get(kind, 0),
                                       rank(name)))
        add(choice, f"type:{kind}")

    covered_types = set()
    covered_classes = set()
    for name in selected:
        covered_types.update(signature[name]["counts"])
        covered_classes.update(signature[name]["classes"])
    while len(selected) < RESEARCH_SIZE:
        remaining = [name for name in candidates if name not in selected]
        if not remaining:
            break
        best = max(remaining, key=lambda name: (
            4 * len(set(signature[name]["counts"]) - covered_types)
            + 2 * len(set(signature[name]["classes"]) - covered_classes)
            + min(5.0, sum(signature[name]["counts"].values()) / signature[name]["gt_count"])
            + 0.1 * min(5, signature[name]["tp"])
            - (3 if signature[name]["gt"] > 20 else 0),
            rank(name)))
        add(best, "coverage")
        covered_types.update(signature[best]["counts"])
        covered_classes.update(signature[best]["classes"])

    details = []
    for name in selected:
        sig = signature[name]
        details.append({"image": name, "reason": reasons[name], "ground_truth": sig["gt"],
                        "tp": sig["tp"], "fp": sig["fp"], "fn": sig["fn"],
                        "types": sig["counts"], "gt_classes": sig["classes"]})
    coverage = {
        "types": {kind: sum(1 for detail in details if kind in detail["types"])
                  for kind in ERROR_TYPES},
        "classes": sorted({value for detail in details for value in detail["gt_classes"]}),
        "images": len(details),
        "ground_truth_objects": sum(detail["ground_truth"] for detail in details),
        "tp": sum(detail["tp"] for detail in details),
        "fp": sum(detail["fp"] for detail in details),
        "fn": sum(detail["fn"] for detail in details),
    }
    return selected, details, coverage


# ---------------------------------------------------------------- precheck

def prompt_checks():
    research = prompts.load("research_system")["text"]
    lower = research.lower()
    normalized = " ".join(lower.split())
    restrictions = ["single candidate", "only one candidate", "exactly one candidate",
                    "single tensor", "only one tensor", "exactly one tensor",
                    "only the backbone", "fixed order", "must edit"]
    required = {
        "multiple_candidates": "multiple candidates" in normalized,
        "multiple_layers": "multiple layers" in normalized,
        "individual_parameters": "individual parameters" in normalized,
        "complete_tensors": "complete tensors" in normalized,
        "no_predefined_order": "not required to follow a predefined diagnostic order" in normalized,
        "ground_truth": "ground-truth annotations" in normalized,
        "error_records": "error records" in normalized,
        "arbitrary_math": "mathematical" in normalized,
        "no_retraining": ("gradient-based retraining" in normalized
                          and "not permitted" in normalized),
    }
    return {
        "sha256": prompts.load("research_system")["sha256"],
        "bytes": len(research.encode("utf-8")),
        "restriction_phrases_present": [value for value in restrictions
                                         if value in normalized],
        "required_capabilities_present": required,
        "all_required_present": all(required.values()),
    }


def tool_checks(workspace):
    tools = workspace.tools()
    program = tools["run_research_program"]["schema"]["properties"]
    forward = tools["forward_capture"]["schema"]["properties"]
    evidence_manifest_path = workspace.root / "evidence" / "manifest.json"
    evidence_manifest = read_json(evidence_manifest_path) if evidence_manifest_path.is_file() else {}
    raw_path = evidence_manifest.get("raw_predictions_file")
    names = sorted(set(tools) | {"read_transcript"})
    return {
        "count": len(names),
        "names": names,
        "program_version_and_code": {"version", "code"} <= set(program),
        "program_layer_filter": [key for key in ("layer", "tensor", "name") if key in program],
        "submit_any_npz": "file" in tools["submit_replacements"]["schema"]["properties"],
        "forward_modes": forward["mode"]["enum"],
        "fixed_eval_manifest": workspace.eval_manifest is not None,
        "eval_images": workspace.eval_manifest_images,
        "error_types_tool": "compare_candidate_errors" in tools,
        "raw_predictions_file": raw_path,
        "raw_predictions_preserved": bool(raw_path and Path(raw_path).is_file()),
        "transcript_tool": "read_transcript (added by ResearchSession)",
    }


def build_precheck(adapter, workspace, proposal, setup):
    info = adapter.inspect()
    pool_manifest = read_json(PILOT / "research_pool_evidence" / "manifest.json")
    return {
        "schema_version": 1, "created_at": time.time(), "pilot": "01",
        "source": {"path": str(SOURCE), "sha256": info["source"]["sha256"]},
        "model": {
            "adapter": info["adapter"], "class": info["model_class"],
            "end2end": info["end2end"], "fused": info["fused"],
            "parameters": info["counts"]["parameters"],
            "buffers": info["counts"]["buffers"],
            "parameter_tensors": info["counts"]["parameter_tensors"],
            "buffer_tensors": info["counts"]["buffer_tensors"],
            "state_tensors": len(info["state"]), "state_sha256": info["state_sha256"],
            "architecture_sha256": info["architecture_sha256"],
            "head": info["head"],
        },
        "prompts": prompt_checks(),
        "tools": tool_checks(workspace),
        "splits": {
            "proposal_sha256": proposal["proposal_sha256"],
            "research_images": len(proposal["splits"]["research"]),
            "development_images": len(proposal["splits"]["development"]),
            "holdout_images": len(proposal["splits"]["holdout"]),
            "selected_research": len(setup["research_images"]),
            "eval_images": len(setup["eval_images"]),
            "research_subset_of_research": set(setup["research_images"])
            <= set(proposal["splits"]["research"]),
            "eval_subset_of_development": set(setup["eval_images"])
            <= set(proposal["splits"]["development"]),
            "holdout_overlap": len((set(setup["research_images"]) | set(setup["eval_images"]))
                                    & set(proposal["splits"]["holdout"])),
        },
        "pool_evidence": {
            "images": pool_manifest["images"], "cases": pool_manifest["cases"],
            "by_type": pool_manifest["by_type"],
            "predictions": pool_manifest["predictions_file"],
            "raw_predictions": pool_manifest.get("raw_predictions_file"),
        },
        "selected_evidence": read_json(PILOT / "research_selection.json")["coverage"],
        "baseline": setup["baseline"],
        "evaluation_manifest": {"path": setup["eval_manifest"],
                                "sha256": setup["eval_manifest_sha256"]},
        "budget": workspace.budget.snapshot(),
        "error_comparison": {
            "logic": ("objects matched by image and GT index; TP/wrong-class/miss states "
                      "are compared separately; FP changes use rounded boxes"),
            "class_fix_rule": "wrong-class box at IoU >= 0.5 -> correct TP",
            "unit_test": ("test_compare_candidate_errors_detects_class_and_localization_"
                          "changes"),
            "raw_predictions_preserved": True,
        },
        "hashes": {
            "research_images_sha256": setup["research_images_sha256"],
            "eval_manifest_sha256": setup["eval_manifest_sha256"],
            "baseline_sha256": setup["baseline_sha256"],
        },
    }


# ---------------------------------------------------------------- prepare

def prepare(args):
    PILOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    RUNTIME.mkdir(parents=True, exist_ok=True, mode=0o700)
    proposal = load_proposal()
    research_pool = available(proposal["splits"]["research"])
    development = available(proposal["splits"]["development"])
    holdout = set(proposal["splits"]["holdout"])
    adapter = make_adapter()
    baseline_version = adapter.ensure_baseline()
    if baseline_version != "W000":
        raise RuntimeError("The fresh pilot registry did not initialize W000")

    pool_names_path = PILOT / "research_pool_images.json"
    if pool_names_path.is_file() and not args.rebuild:
        pool_names = read_json(pool_names_path)
    else:
        pool_names = sample(research_pool, min(POOL_SIZE, len(research_pool)))
    pool_dir = PILOT / "research_pool_evidence"
    pool_manifest_path = pool_dir / "manifest.json"

    def pool_ready():
        if args.rebuild or not pool_manifest_path.is_file():
            return False
        manifest = read_json(pool_manifest_path)
        return (manifest.get("version") == "W000"
                and read_json(pool_dir / "images_manifest.json") == pool_names
                and set(manifest.get("by_type", {})) >= set(ERROR_TYPES))

    if not pool_ready():
        print(f"[prepare] W000 research-pool evidence: {len(pool_names)} images", flush=True)
        manifest = evidence_lib.build(
            adapter, [IMAGES_DIR / name for name in pool_names], pool_dir,
            version="W000", force=args.rebuild,
        )
        if not set(manifest.get("by_type", {})) >= set(ERROR_TYPES):
            # Expand once so every behavior/error type has a real example.
            expanded = sample(research_pool, min(240, len(research_pool)))
            print(f"[prepare] expanding pool to {len(expanded)} images for full coverage",
                  flush=True)
            pool_names = expanded
            manifest = evidence_lib.build(
                adapter, [IMAGES_DIR / name for name in pool_names], pool_dir,
                version="W000", force=True,
            )
    else:
        manifest = read_json(pool_manifest_path)
        print("[prepare] reusing research-pool evidence", flush=True)
    write_json(pool_names_path, pool_names)

    cases = evidence_lib.cases(pool_dir / "cases.jsonl")
    rows = read_json(pool_dir / "images.json")
    selected, details, coverage = select_research(pool_names, cases, rows)
    if len(selected) < 12:
        raise RuntimeError("Research selection is too small")
    research_images = selected
    research_sha = digest(research_images)
    write_json(PILOT / "research_images.json", research_images)
    write_json(PILOT / "research_selection.json", {
        "schema_version": 1, "seed": SEED, "pool": len(pool_names),
        "selected": details, "coverage": coverage,
        "research_images_sha256": research_sha,
    })

    eval_names = sample(development, min(EVAL_SIZE, len(development)))
    if len(eval_names) != EVAL_SIZE:
        raise RuntimeError("The development split cannot supply a fixed 128-image set")
    if set(eval_names) & holdout:
        raise RuntimeError("Evaluation images overlap the holdout")
    eval_manifest = PILOT / "eval_128.json"
    eval_manifest.write_text(json.dumps(eval_names, ensure_ascii=False), encoding="utf-8")
    eval_sha = sha256_file(eval_manifest)

    baseline_path = PILOT / "w000_eval_128.json"
    baseline = read_json(baseline_path) if baseline_path.is_file() else None
    if (args.rebuild or baseline is None
            or baseline.get("eval_manifest_sha256") != eval_sha):
        print(f"[prepare] W000 baseline on fixed {len(eval_names)} development images",
              flush=True)
        state = adapter.read("W000")
        checkpoint = adapter.checkpoint_for("W000", state, PILOT / "checkpoints")
        raw = adapter.evaluate(
            checkpoint, manifest=eval_manifest, limit=len(eval_names),
            save_predictions=PILOT / "predictions" / "W000-128.jsonl",
            save_raw_predictions=PILOT / "predictions" / "W000-128-raw.jsonl",
        )
        fixed = raw["metrics"]["fixed_confidence"]
        baseline = {
            "schema_version": 1, "version": "W000", "subset": "development-fixed-128",
            "eval_manifest": str(eval_manifest), "eval_manifest_sha256": eval_sha,
            "eval_images": len(eval_names), "weights_sha256": raw["weights_sha256"],
            "precision": fixed["precision_micro"], "recall": fixed["recall_micro"],
            "f1": fixed["f1_micro"], "map50": raw["metrics"]["map50"],
            "tp": fixed["tp"], "fp": fixed["fp"], "fn": fixed["fn"],
            "ground_truth": raw["ground_truth"],
            "detections_sha256": raw["detections_sha256"],
            "predictions_file": raw.get("predictions_file"),
            "raw_predictions_file": raw.get("raw_predictions_file"),
            "latency_seconds": raw.get("latency_seconds"),
            "contract": raw.get("contract"),
        }
        write_json(baseline_path, baseline)
    else:
        print("[prepare] reusing W000 fixed-128 baseline", flush=True)

    setup = {
        "schema_version": 1, "pilot": "01", "created_at": time.time(),
        "source": {"path": str(SOURCE), "sha256": SOURCE_SHA},
        "registry_root": str(RUNTIME / "registry"), "workspace_root": str(RUNTIME / "lab"),
        "session_path": str(RUNTIME / "sessions" / f"{SESSION_ID}.json"),
        "research_images": research_images, "research_images_sha256": research_sha,
        "eval_images": eval_names, "eval_manifest": str(eval_manifest.relative_to(ROOT)),
        "eval_manifest_sha256": eval_sha,
        "baseline": {key: baseline[key] for key in
                     ("version", "precision", "recall", "f1", "map50", "tp", "fp", "fn",
                      "ground_truth", "eval_images", "eval_manifest_sha256")},
        "baseline_sha256": sha256_file(baseline_path),
        "budget_limits": LIMITS, "max_decisions": MAX_DECISIONS,
        "recent_messages": RECENT_MESSAGES, "seed": SEED,
        "pool_size": len(pool_names), "research_size": len(research_images),
    }
    write_json(PILOT / "setup.json", setup)

    workspace = make_workspace(adapter, setup)
    evidence_dir = RUNTIME / "lab" / "evidence"
    evidence_ready = False
    if not args.rebuild and (evidence_dir / "manifest.json").is_file():
        try:
            evidence_ready = (read_json(evidence_dir / "images_manifest.json")
                              == research_images)
        except (OSError, ValueError):
            evidence_ready = False
    if not evidence_ready:
        print(f"[prepare] W000 evidence on the {len(research_images)} selected research images",
              flush=True)
        workspace.build_evidence(limit=len(research_images), force=args.rebuild)

    precheck = build_precheck(adapter, workspace, proposal, setup)
    write_json(PILOT / "precheck.json", precheck)
    print(json.dumps({
        "prepared": True, "research_images": len(research_images),
        "pool_images": len(pool_names), "eval_images": len(eval_names),
        "baseline": setup["baseline"], "coverage": coverage,
        "setup": str(PILOT / "setup.json"), "precheck": str(PILOT / "precheck.json"),
    }, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- run

def verify_setup(setup):
    if setup.get("schema_version") != 1 or setup.get("pilot") != "01":
        raise RuntimeError("pilot-01/setup.json is invalid")
    if sha256_file(SOURCE) != SOURCE_SHA:
        raise RuntimeError("Source weights changed")
    research = read_json(PILOT / "research_images.json")
    if research != setup["research_images"] or digest(research) != setup["research_images_sha256"]:
        raise RuntimeError("Research image set changed")
    if sha256_file(ROOT / setup["eval_manifest"]) != setup["eval_manifest_sha256"]:
        raise RuntimeError("Evaluation manifest changed")
    if sha256_file(PILOT / "w000_eval_128.json") != setup["baseline_sha256"]:
        raise RuntimeError("Baseline result changed")


def ensure_prompts(setup, workspace):
    prompt_dir = PILOT / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    research_path = prompt_dir / "research_system.md"
    task_path = prompt_dir / "task_context.md"
    if not research_path.is_file() or not task_path.is_file():
        research = prompts.load("research_system")["text"]
        baseline = setup["baseline"]
        baseline_text = (
            f"{FULL_BASELINE} Host W000 on the fixed {baseline['eval_images']}-image "
            f"development subset: P={baseline['precision']:.6f}, "
            f"R={baseline['recall']:.6f}, F1={baseline['f1']:.6f}, "
            f"mAP50={baseline['map50']:.6f}. Candidate evaluations use exactly these "
            "development images; compare candidate deltas to the W000 subset baseline."
        )
        task = prompts.load(
            "task_context", active=workspace.adapter.registry().active or "W000",
            baseline=baseline_text, image_count=len(setup["research_images"]),
            images=", ".join(setup["research_images"]),
            budget=json.dumps(workspace.budget.snapshot(), ensure_ascii=False),
        )["text"]
        research_path.write_text(research, encoding="utf-8")
        task_path.write_text(task, encoding="utf-8")
    return research_path, task_path


def parse_observation(content):
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        return None
    return value


def print_step(record):
    print(f"\n=== decision {record['decision']}/{record['max_decisions']} "
          f"({record['request_id']}) ===", flush=True)
    if record.get("rejected"):
        print(f"rejected: {record['rejected']}", flush=True)
        return
    content = record.get("content")
    if content:
        print(content, flush=True)
    for call, observation in zip(record["tool_calls"], record["observations"]):
        arguments = call["arguments"]
        shown = {key: value for key, value in arguments.items() if key != "code"}
        suffix = " (code saved)" if "code" in arguments else ""
        print(f"\n[tool] {call['name']}{suffix} {json.dumps(shown, ensure_ascii=False)[:1200]}",
              flush=True)
        parsed = observation.get("parsed")
        if not observation.get("ok"):
            print(f"[observation] error: {json.dumps(parsed, ensure_ascii=False)[:1500]}",
                  flush=True)
            continue
        name = call["name"]
        body = parsed.get("observation", parsed) if isinstance(parsed, dict) else parsed
        if name == "run_research_program" and isinstance(body, dict):
            print(f"[program] exit={body.get('exit_code')} timeout={body.get('timed_out')} "
                  f"seconds={body.get('seconds')} job={body.get('job_id')} "
                  f"files={body.get('files')}", flush=True)
            stdout = body.get("stdout") or ""
            if stdout:
                print("[stdout] " + stdout[:2000].replace("\n", "\n[stdout] "), flush=True)
        elif name == "evaluate_candidate" and isinstance(body, dict):
            print(f"[evaluate] {body.get('version')} images={body.get('images')} "
                  f"P={body.get('precision')} R={body.get('recall')} F1={body.get('f1')} "
                  f"TP/FP/FN={body.get('tp')}/{body.get('fp')}/{body.get('fn')} "
                  f"delta={body.get('delta')}", flush=True)
        elif name == "compare_candidate_errors" and isinstance(body, dict):
            print(f"[delta] recovered={body.get('recovered_fn')} broken={body.get('broken_tp')} "
                  f"class_fixed={body.get('class_fixed')} class_broken={body.get('class_broken')} "
                  f"removed_fp={body.get('removed_fp')} new_fp={body.get('new_fp')}", flush=True)
        else:
            print("[observation] " + json.dumps(body, ensure_ascii=False)[:2000], flush=True)
    meta = record.get("model") or {}
    usage = meta.get("usage") or {}
    print(f"\n[context] full={record['context']['full_bytes']}B "
          f"sent={record['context']['sent_bytes']}B messages={record['context']['sent_messages']}"
          f" | tokens={usage.get('total_tokens')} cost=${meta.get('cost_usd')} "
          f"time={meta.get('duration_ms')}ms", flush=True)


def run(args):
    setup = read_json(PILOT / "setup.json")
    verify_setup(setup)
    adapter = make_adapter()
    runtime = load_experiment()["runtime"]
    sandbox = LabSandbox(
        RUNTIME / "lab" / "sandbox",
        timeout=runtime["python_timeout_seconds"],
        memory_bytes=runtime["memory_limit_bytes"],
        file_bytes=runtime["output_limit_bytes"],
    )
    workspace = make_workspace(adapter, setup, sandbox=sandbox)
    research_path, task_path = ensure_prompts(setup, workspace)
    research_text = research_path.read_text(encoding="utf-8")
    task_text = task_path.read_text(encoding="utf-8")
    research_sha = hashlib.sha256(research_text.encode("utf-8")).hexdigest()
    task_sha = hashlib.sha256(task_text.encode("utf-8")).hexdigest()
    motion = {
        "research_prompt_sha256": research_sha,
        "task_prompt_sha256": task_sha,
        "pilot": "01",
    }
    client = AstraClient()
    session = ResearchSession(
        ROOT / setup["session_path"], client, session_id=SESSION_ID,
        max_decisions=setup["max_decisions"], context_mode="compact",
        recent_messages=setup["recent_messages"], context_provider=workspace.context_state,
        metadata=motion,
        messages=[{"role": "system", "content": research_text},
                  {"role": "user", "content": task_text}],
        tools=workspace.tools(),
    )
    trajectory_path = PILOT / "trajectory.jsonl"
    trajectory_path.touch()
    started = time.time()
    steps = max(1, args.steps)
    for _ in range(steps):
        state = session.snapshot()
        if state["decisions"] >= setup["max_decisions"]:
            print("[pilot] max decisions reached", flush=True)
            break
        before = state["decisions"]
        request_id = f"{SESSION_ID}-d{before:04d}"
        try:
            result = session.advance()
        except KeyboardInterrupt:
            print("[pilot] interrupted between decisions", flush=True)
            break
        except Exception as error:
            blocker = {"time": time.time(), "request_id": request_id,
                       "error": type(error).__name__, "message": str(error)}
            with (PILOT / "errors.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(blocker, ensure_ascii=False) + "\n")
            print(f"[pilot] blocked: {blocker}", flush=True)
            raise
        state = session.snapshot()
        record = {
            "step": len([line for line in trajectory_path.read_text(encoding="utf-8").splitlines()
                         if line.strip()]) + 1,
            "decision": result["decisions"], "max_decisions": setup["max_decisions"],
            "request_id": request_id, "time": time.time(),
            "context": result.get("context"), "model_mode": result.get("model_mode"),
            "budget": workspace.budget.snapshot(), "active": adapter.registry().active,
        }
        if result.get("rejected"):
            record["rejected"] = result["rejected"]
            record["content"] = None
            record["tool_calls"] = []
            record["observations"] = []
        else:
            message = result["message"] or {}
            record["content"] = message.get("content")
            calls = message.get("tool_calls", [])
            record["tool_calls"] = [
                {"call_id": call["id"], "name": call["function"]["name"],
                 "arguments": json.loads(call["function"]["arguments"])} for call in calls]
            record["observations"] = []
            for call in calls:
                tool_record = state["tools"].get(call["id"], {})
                content = tool_record.get("content")
                parsed = parse_observation(content) if content else None
                ok = bool(isinstance(parsed, dict) and parsed.get("ok"))
                record["observations"].append({
                    "call_id": call["id"], "name": call["function"]["name"],
                    "ok": ok, "parsed": parsed,
                })
        model_event = next((event for event in reversed(state["events"])
                            if event.get("kind") == "model_response"
                            and event.get("request_id") == request_id), None)
        if model_event:
            record["model"] = {key: model_event.get(key) for key in
                               ("usage", "duration_ms", "cost_usd", "mode")}
        else:
            record["model"] = {}
        with trajectory_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        for index, call in enumerate(record["tool_calls"]):
            if call["name"] == "run_research_program" and "code" in call["arguments"]:
                code_dir = PILOT / "programs"
                code_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                job = None
                observation = record["observations"][index].get("parsed") or {}
                body = observation.get("observation") if isinstance(observation, dict) else None
                if isinstance(body, dict):
                    job = body.get("job_id")
                name = f"d{record['decision']:02d}-{job or index}.py"
                (code_dir / name).write_text(call["arguments"]["code"], encoding="utf-8")
        print_step(record)
        if result.get("message") is not None and not record["tool_calls"]:
            print("[pilot] model returned a final answer without a tool call", flush=True)
            break
    final = session.snapshot()
    print(json.dumps({
        "session_id": SESSION_ID, "decisions": final["decisions"],
        "max_decisions": setup["max_decisions"],
        "active": adapter.registry().active,
        "budget": workspace.budget.snapshot(),
        "ledger": client.store.snapshot(),
        "trajectory": str(trajectory_path),
        "elapsed_seconds": time.time() - started,
    }, ensure_ascii=False, indent=2))


def status(args):
    if not (PILOT / "setup.json").is_file():
        print(json.dumps({"prepared": False, "pilot_dir": str(PILOT)}, indent=2))
        return
    setup = read_json(PILOT / "setup.json")
    session_path = ROOT / setup["session_path"]
    state = read_json(session_path) if session_path.is_file() else None
    trajectory = PILOT / "trajectory.jsonl"
    records = []
    if trajectory.is_file():
        records = [json.loads(line) for line in trajectory.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
    total_cost = sum((record.get("model") or {}).get("cost_usd") or 0 for record in records)
    total_tokens = sum(((record.get("model") or {}).get("usage") or {}).get("total_tokens") or 0
                       for record in records)
    active_path = RUNTIME / "registry" / "active.json"
    budget = Budget(RUNTIME / "lab" / "budget", LIMITS).snapshot()
    print(json.dumps({
        "prepared": (PILOT / "setup.json").is_file(),
        "session_decisions": (state or {}).get("decisions"),
        "max_decisions": setup.get("max_decisions"),
        "active": (read_json(active_path).get("id")
                   if active_path.is_file() else None),
        "budget": budget,
        "steps_recorded": len(records), "total_cost_usd": total_cost,
        "total_tokens": total_tokens,
        "last": records[-1] if records else None,
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--rebuild", action="store_true",
                      help="Rebuild pool evidence, baseline and selected evidence.")
    runner = sub.add_parser("run")
    runner.add_argument("--steps", type=int, default=8,
                        help="Decisions to run this invocation (session total is capped).")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "run":
        run(args)
    else:
        status(args)


if __name__ == "__main__":
    if __import__("os").environ.get("RSI_ENABLE_LEGACY_WORKFLOWS") != "1":
        raise SystemExit("Legacy Pilot workflow is retired; use the current traffic research entry.")
    main()
