"""Business data/task wiring for the existing single ResearchSession."""

import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from astra_api import APIError, AstraClient
from astra_api.config import load_settings
from kernel.common import Journal, atomic_json, canonical_json, decode_json, read_json, safe_id, sha256_file
from .research_coverage import continuation_feedback, requirements_for

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
SOURCE_SHA = "7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2"
W000_SHA = "5d332956418d59a3533002e1480135b3cc50b46b989c01a87d43684feafb5b68"


def recoverable_model_error(error):
    """Candidate errors only; Session verifies durable delivery/budget before recovery."""
    return (error.code in {"invalid_json", "ambiguous_json", "schema_mismatch",
                           "cli_invalid_result", "cli_invalid_json", "cli_structured_output_failed"}
            or getattr(error, "delivery", None) == "not_sent"
            and error.code in {"cli_unavailable", "api_busy", "response_not_found"})


def compact_feedback(value):
    """Drop repeated histograms, not exact metrics, evidence IDs or predictions."""
    if isinstance(value, dict):
        return {key: compact_feedback(item) for key, item in value.items()
                if key not in {"confusion", "control_pairs"}
                and not (key == "confidence" and isinstance(item, (dict, list)))}
    if isinstance(value, list):
        return [compact_feedback(item) for item in value]
    return value


def round_clock(root, *, seconds, reserve):
    """Freeze one original wallclock; resume never grants a fresh two hours."""
    path = root / "round-clock.json"
    if path.is_file():
        value = read_json(path)
        if (value.get("wall_seconds") != seconds or value.get("closing_reserve") != reserve
                or type(value.get("started_unix")) not in (int, float)):
            raise ValueError("Original round clock or frozen time budget changed")
        return float(value["started_unix"])
    if (root / "session.json").exists():
        raise ValueError("Legacy session has no original round clock; inherit assets in a fresh round")
    started = time.time()
    atomic_json(path, {"started_unix": started, "wall_seconds": seconds,
                       "closing_reserve": reserve}, create=True)
    return started


def metric_summary(value):
    if not isinstance(value, dict):
        return value
    keys = ("version", "images", "image_count", "precision", "precision_micro", "recall",
            "recall_micro", "f1", "f1_micro", "tp", "fp", "fn", "map50", "map50_95",
            "manifest_sha256", "metric_scope", "matching_iou")
    result = {key: value[key] for key in keys if key in value}
    if isinstance(value.get("business"), dict):
        result["business"] = metric_summary(value["business"])
    if isinstance(value.get("fixed_confidence"), dict):
        result["fixed_confidence"] = metric_summary(value["fixed_confidence"])
    return result


def knowledge_summary(rows, limit=4):
    """Only task-relevant mathematical/experimental knowledge, not old protocols."""
    result = []
    for row in rows:
        if row.get("kind") not in {"mathematical", "experimental", "hypothesis"}:
            continue
        result.append({
            "id": row.get("id"), "kind": row.get("kind"),
            "statement": str(row.get("statement", ""))[:700],
            "evidence": (row.get("evidence") or [])[:5],
            "predicts": (row.get("predicts") or [])[:3],
            "counterexamples": [str(item)[:250] for item in (row.get("counterexamples") or [])[:2]],
            "note": "Full conditions/procedure are retrievable by search_knowledge.",
        })
        if len(result) >= limit:
            break
    return result


def dataset_baseline(value):
    """Normalize the frozen scientific/ business cache baseline without re-inference."""
    scientific = value["scientific"]
    fixed = scientific["fixed_confidence"]
    return {
        "version": "W000", "images": value["eval_images"],
        "manifest_sha256": value["eval_manifest_sha256"],
        "precision": fixed["precision_micro"], "recall": fixed["recall_micro"],
        "f1": fixed["f1_micro"], "tp": fixed["tp"], "fp": fixed["fp"], "fn": fixed["fn"],
        "map50": scientific["map50"], "map50_95": scientific["map50_95"],
        "business": value["business"], "metric_scope": "research-derived fixed evaluation",
    }


def compact_handoff(root):
    """Inherit objective assets, never the old conversation or pending actions."""
    if root is None:
        return {}
    status = read_json(root / "status.json", max_bytes=32 * 1024**2)
    if status["state"] in {"running", "prepared_no_astra_call"} or status.get("pending"):
        raise ValueError("Only a stopped, non-pending round can be inherited")
    programs, observations = [], []
    session_path = root / "session.json"
    if session_path.is_file():
        prior = read_json(session_path, max_bytes=32 * 1024**2)
        for record in prior.get("tools", {}).values():
            if record.get("status") != "done" or not record.get("content"):
                continue
            envelope = decode_json(record["content"].encode("utf-8"))
            if not envelope.get("ok"):
                continue
            value = envelope.get("observation", {})
            if not isinstance(value, dict):
                continue
            if record.get("name") == "register_data_program":
                programs.append({key: value.get(key) for key in (
                    "id", "name", "job_id", "program_sha256", "source_available", "status")})
            elif record.get("name") == "record_observation":
                observations.append({key: value.get(key) for key in
                                     ("id", "version", "label", "evidence")})
    return {
        "prior_round": root.name, "prior_state": status["state"],
        "prior_research_coverage": status.get("research_coverage"),
        "prior_api_cost_usd": status.get("api_cost_usd"),
        "evaluations": [{
            "version": row.get("version"), "parent": row.get("parent"),
            "scientific": metric_summary(row), "business": metric_summary(row.get("business")),
            "prediction_hits": row.get("prediction_comparison", {}).get("direction_hits"),
            "changed_keys": row.get("upstream_proof", {}).get("changed_keys", [])[:8],
            "head_unchanged": row.get("upstream_proof", {}).get("head_unchanged"),
            "evaluation_set": row.get("evaluation_set"),
            "object_changes": {
                key: row["object_feedback"][key]
                for key in ("repaired_fn", "broken_tp", "new_fp", "removed_fp")
                if key in row.get("object_feedback", {})},
            "note": "Full evaluation retrievable with prediction_status(version).",
        } for row in status.get("evaluations", [])[-12:]],
        "knowledge": knowledge_summary(status.get("knowledge", [])),
        "programs": programs[-8:],
        "observations": observations[-8:],
        "asset_access": ("Read program source/report with read_data_artifact(program_id,file); "
                         "read full saved observations with history(observation_id). "
                         "Old workspace outputs remain required; do not delete or replay them."),
        "unresolved": ("Saved GPU per-object pairing establishes the recorded repairs/side effects, "
                       "not GPU activation-restoration causality, CPU/GPU parity or generalization. "
                       "Use complete programs and failure feedback without inheriting the old conversation."),
    }


def _traffic_root(name):
    safe_id(name)
    if "." in name:
        raise ValueError("Traffic asset IDs cannot contain dots")
    root = ROOT / "traffic-research" / name
    if not ((root / "registry/versions/W000/record.json").is_file()
            or ((root / "status.json").is_file() and (root / "input-contract.json").is_file())):
        raise ValueError("Inherited traffic assets must already contain W000")
    return root


def _manifest(path, allowed, excluded):
    names = read_json(path)
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or name != Path(name).name for name in names)
            or len(set(names)) != len(names)
            or not set(names) <= allowed or set(names) & excluded):
        raise ValueError("Traffic manifest must be a unique development-only filename list")
    return names


def _episodes(workspace, episodes, predictions):
    """Persist objective feedback; scientific interpretation stays Astra's."""
    for entry in workspace.journal.verify():
        event = entry["event"]
        if event.get("kind") != "evaluation":
            continue
        observed = event["observation"]
        episodes.commit({
            "id": "E-" + entry["hash"][:24], "worker": "Astra",
            "version": observed["version"], "parent": observed.get("parent"),
            "prediction": predictions.get(observed["version"]),
            "intervention": observed.get("upstream_proof"),
            "observation": observed, "scientific_interpretation": None,
            "note": "Automatically recorded real feedback; interpretation belongs to Astra.",
        })


def _hydrate_evaluations(workspace, inherit_root, asset_root, dataset, paired_feedback):
    """Hydrate full objective records from verified journals, never ready/status summaries."""
    target = workspace.root / "evidence/inherited-evaluations.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        for version in read_json(target, max_bytes=32 * 1024**2):
            saved = workspace._stored_evaluation(version)
            if saved.get("object_feedback", {}).get("file"):
                workspace._feedback_rows(version)
        return
    if (workspace.root.parent / "session.json").exists():
        raise ValueError("Legacy session lacks inherited provenance; do not migrate it")
    records, seen = {}, set()
    root = inherit_root
    while root is not None and root not in seen:
        seen.add(root)
        journal_path = root / "workspace/journal.jsonl"
        # _verify is deliberately read-only: no Journal constructor/lock creation.
        entries = Journal._verify(SimpleNamespace(
            path=journal_path, max_entry_bytes=1024 * 1024, GENESIS=Journal.GENESIS))
        for entry in reversed(entries):
            event = entry["event"]
            if event.get("kind") != "evaluation":
                continue
            observed = event["observation"]
            version = observed["version"]
            if version in records:
                continue
            record = workspace.adapter.registry().metadata(version)
            if observed.get("state_sha256", record["state_sha256"]) != record["state_sha256"]:
                raise ValueError("Inherited journal weight state mismatch")
            observed = {**observed, "state_sha256": record["state_sha256"]}
            files = {str(journal_path): sha256_file(journal_path)}
            record_path = asset_root / "registry/versions" / version / "record.json"
            files[str(record_path)] = sha256_file(record_path)
            source_contract = root / "input-contract.json"
            if source_contract.is_file():
                source_inputs = read_json(source_contract)
                if source_inputs["eval_manifest_sha256"] != observed["evaluation_set"]["manifest_sha256"]:
                    raise ValueError("Inherited evaluation manifest differs from source contract")
                files[str(source_contract)] = sha256_file(source_contract)
            weights = root / "workspace/exports" / f"{version}-{record['state_sha256'][:16]}.pt"
            if weights.is_file():
                if sha256_file(weights) != observed["weights_sha256"]:
                    raise ValueError("Inherited evaluation weight export hash mismatch")
                files[str(weights)] = observed["weights_sha256"]
            else:
                observed["weight_export_note"] = (
                    "Original export unavailable; weights hash is journal-recorded, "
                    "registry state/record verified. No reconstruction or inference performed.")
            for key, digest_key in (("raw_predictions_file", None),
                                    ("predictions_file", "detections_sha256")):
                if observed.get(key):
                    path = Path(observed[key]).resolve()
                    if not path.is_relative_to(root / "workspace/evaluations"):
                        raise ValueError("Inherited cache escapes source workspace")
                    digest = sha256_file(path)
                    if digest_key:
                        detection_digest = hashlib.sha256()
                        for line in path.read_bytes().splitlines():
                            row = decode_json(line)
                            detection_digest.update(json.dumps(
                                {key: row[key] for key in ("image", "detections")},
                                ensure_ascii=False, sort_keys=True,
                                separators=(",", ":")).encode() + b"\n")
                        if observed.get(digest_key) != detection_digest.hexdigest():
                            raise ValueError("Inherited detection hash mismatch")
                    files[str(path)] = digest
            feedback = observed.get("object_feedback")
            if feedback and feedback.get("file"):
                path = Path(feedback["file"]).resolve()
                if (not path.is_relative_to(root / "workspace/evaluations") or
                        sha256_file(path) != feedback["sha256"] or
                        sha256_file(observed["raw_predictions_file"]) != feedback["candidate_raw_sha256"]):
                    raise ValueError("Inherited paired cache hash mismatch")
                files[str(path)] = feedback["sha256"]
                copied = target.parent.parent / "evaluations" / path.name
                copied.parent.mkdir(exist_ok=True)
                atomic_json(copied, read_json(path), create=True)
                observed["object_feedback"] = {**feedback, "file": str(copied),
                                               "sha256": sha256_file(copied)}
            observed["inherited_provenance"] = {
                "journal": str(journal_path), "entry_hash": entry["hash"], "files": files}
            records[version] = observed
        previous = root / "inherited-feedback.json"
        prior = read_json(previous).get("prior_round") if previous.is_file() else None
        root = _traffic_root(prior) if prior else None
    # W074 has an independent saved pairing, not W084's equal aggregate.
    for version in ("W070", "W074"):
        summary_path = ROOT / ".runtime/paired-fast128-20261207" / (version + "-summary.json")
        if version not in records or not summary_path.exists():
            continue
        summary = read_json(summary_path)
        changes = Path(summary["changes_file"])
        if (summary["version"] != version or sha256_file(changes) != summary["changes_sha256"]
                or sha256_file(records[version]["raw_predictions_file"]) != summary["candidate_raw_sha256"]
                or sha256_file(summary["parent_subset_file"]) != summary["parent_raw_sha256"]
                or summary["manifest_sha256"] != records[version]["evaluation_set"]["manifest_sha256"]):
            raise ValueError("Independent paired provenance mismatch")
        rows = [decode_json(line) for line in changes.read_bytes().splitlines() if line.strip()]
        copied = workspace.root / "evaluations" / (version + "-inherited-paired.json")
        copied.parent.mkdir(exist_ok=True)
        atomic_json(copied, {**summary, "rows": rows}, create=True)
        records[version]["object_feedback"] = {**summary, "file": str(copied),
                                               "sha256": sha256_file(copied)}
        records[version]["inherited_provenance"]["files"].update({
            str(summary_path): sha256_file(summary_path), str(changes): sha256_file(changes),
            summary["parent_subset_file"]: summary["parent_raw_sha256"]})
    if paired_feedback and dataset:
        version = "W037"
        host = ROOT / "traffic-research/traffic-research-04/host-method-validation.json"
        observed = read_json(host)
        full = observed["sets"]["research1024"]
        integration = dataset["integration"]
        directory = Path(paired_feedback["directory"])
        raw = host.parent / "host-method-validation/research1024-raw.jsonl"
        weights = host.parent / "host-method-validation/W037.pt"
        if (sha256_file(raw) != paired_feedback["candidate_raw_sha256"]
                or sha256_file(weights) != full["weights_sha256"]
                or sha256_file(integration["research_manifest"]) != full["manifest_sha256"]
                or full["metrics"] != paired_feedback["business_after"]):
            raise ValueError("W037 Research1024 host provenance mismatch")
        rows = [decode_json(line) for line in (directory / "changes.jsonl").read_bytes().splitlines()]
        copied = workspace.root / "evaluations/W037-research1024-inherited-paired.json"
        copied.parent.mkdir(exist_ok=True)
        atomic_json(copied, {**paired_feedback, "rows": rows}, create=True)
        record_path = asset_root / "registry/versions/W037/record.json"
        records[version] = {
            "version": version, "parent": "W000", "business": full["metrics"],
            "state_sha256": workspace.adapter.registry().metadata(version)["state_sha256"],
            "weights_sha256": full["weights_sha256"], "evaluation_set": {
                "images": full["images"], "manifest_sha256": full["manifest_sha256"], "fixed": True},
            "object_feedback": {**paired_feedback, "file": str(copied), "sha256": sha256_file(copied)},
            "inherited_provenance": {"source": "host Research1024, not Fast128", "files": {
                str(path): sha256_file(path) for path in (
                    host, raw, weights, record_path, directory / "summary.json",
                    directory / "changes.jsonl", Path(integration["research_manifest"]),
                    Path(integration["profile"]))}}}
    atomic_json(target, records, create=True)
    for version in records:
        workspace._stored_evaluation(version)
        if records[version].get("object_feedback", {}).get("file"):
            workspace._feedback_rows(version)


def _verify_prompt_manifest(session, run_root, effective_prompt, task, source_paths):
    """Bind the actual saved initial messages and final wire declarations before API."""
    messages = session.snapshot()["messages"]
    initial = [{"role": "system", "content": effective_prompt},
               {"role": "user", "content": canonical_json(task).decode("utf-8")}]
    if messages[:2] != initial:
        raise ValueError("Saved effective system/task differ; no legacy session migration")
    sources = set(map(Path, source_paths))
    for tool in session.tools.values():
        path = inspect.getsourcefile(tool["handler"])
        if path:
            sources.add(Path(path).resolve())
    manifest = {
        "system": initial[0], "task": initial[1], "tools": session.declarations,
        "system_sha256": hashlib.sha256(effective_prompt.encode()).hexdigest(),
        "task_sha256": hashlib.sha256(initial[1]["content"].encode()).hexdigest(),
        "tools_sha256": hashlib.sha256(canonical_json(session.declarations)).hexdigest(),
        "sources": {str(path.resolve()): sha256_file(path) for path in sorted(sources)},
    }
    import sys
    manifest["runtime"] = {
        "executable": sys.executable, "prefix": sys.prefix, "cwd": str(Path.cwd()),
        "modules": {name: str(Path(module.__file__).resolve())
                    for name in ("lab.traffic_research", "lab.workspace", "agent.session",
                                 "adapters.yolo26", "prompts")
                    if (module := sys.modules.get(name)) is not None},
    }
    from astra_api.ducc_backend import ACTION_SCHEMA, SYSTEM
    manifest["backend"] = {
        "system": SYSTEM, "action_schema": ACTION_SCHEMA,
        "action_transport": ("text_json_host_validated"
                             if session.client.settings.model == "DeepSeek-V4-Pro"
                             else "cli_structured_output"),
        "model": session.client.settings.model,
        "requested_effort": getattr(session.client.settings, "effort", None),
        "effort_verification": "cli_argument_only",
    }
    for filename, text in (("system_prompt.md", effective_prompt),
                           ("task.json", json.dumps(task, ensure_ascii=False, indent=2, sort_keys=True))):
        artifact = run_root / filename
        if artifact.exists() and artifact.read_text(encoding="utf-8") != text:
            raise ValueError("Saved effective prompt/task artifact changed")
    path = run_root / "prompt-manifest.json"
    if path.exists():
        if read_json(path, max_bytes=32 * 1024**2) != manifest:
            raise ValueError("Effective prompt/tool/source manifest changed on resume")
    elif session.snapshot()["decisions"]:
        raise ValueError("Legacy session has no prompt manifest; do not migrate")
    else:
        atomic_json(path, manifest, create=True)


def _status(path, session, workspace, client, episodes, knowledge, *, state, error=None):
    snapshot = session.snapshot()
    events = snapshot["events"]
    journal = [entry["event"] for entry in workspace.journal.verify()]
    result = {
        "state": state, "session_id": session.session_id, "updated_at": time.time(),
        "decisions": snapshot["decisions"], "max_decisions": snapshot["max_decisions"],
        "pending": snapshot["pending"] is not None, "abandoned": snapshot.get("abandoned", 0),
        "budget": workspace.budget.snapshot(), "api_budget": client.store.snapshot(),
        "upstream_experiments": workspace.upstream_policy.snapshot(),
        "research_coverage": workspace.research_progress(),
        "evaluations": [event["observation"] for event in journal
                        if event.get("kind") == "evaluation"],
        "capture_calls": sum(event.get("kind") == "forward_capture" for event in journal),
        "episodes": len(episodes.list(limit=200)), "knowledge": knowledge.top(limit=30),
        "api_cost_usd": sum(float(event.get("cost_usd") or 0) for event in events
                            if event["kind"] == "model_response"),
        "model_response_count": sum(event["kind"] == "model_response" for event in events),
        "token_usage": {
            key: sum(int((event.get("usage") or {}).get(key) or 0)
                     for event in events if event["kind"] == "model_response")
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        "actual_gpu_forward_calls": (
            sum(event.get("kind") == "forward_capture" for event in journal)
            + sum(event.get("observation", {}).get("gpu_forward_calls", 0) for event in journal
                  if event.get("kind") == "case_intervention"
                  and str(event.get("observation", {}).get("device", "")).startswith("cuda"))),
        "forward_budget_note": "Forward feedback groups are separate from actual GPU forwards; CPU-only programs charge programs only.",
        "conv_evaluations": [{
            "version": event["observation"]["version"],
            "changed_conv_weights": [key for key in event["observation"]
                                     .get("upstream_proof", {}).get("changed_keys", [])
                                     if key.endswith(".conv.weight")],
        } for event in journal if event.get("kind") == "evaluation"],
        "error": error,
        "note": "One complete Astra; no DM roles/generation/exam. Subset results are not full-dev generalization.",
    }
    evolution = getattr(workspace, "task_evolution", None)
    if evolution is not None:
        result["task_evolution"] = evolution.status()
    atomic_json(path, result)
    return result


def run(args, *, client_factory=None):
    if getattr(args, "offline_acceptance", False):
        if args.live or args.prepare_only:
            raise ValueError("Offline acceptance cannot be combined with --live/--prepare-only")
        from diagnostics.traffic_wire_acceptance import WireAcceptanceClient
        client_factory = lambda settings: WireAcceptanceClient(settings, ROOT / "traffic-research" / args.session_id)
    safe_id(args.session_id)
    if "." in args.session_id or len(args.session_id) > 48:
        raise ValueError("Use a short alphanumeric/dash traffic session ID")
    run_root = ROOT / "traffic-research" / args.session_id
    if args.status:
        print(json.dumps(read_json(run_root / "status.json"), ensure_ascii=False, indent=2))
        return
    if not args.live and not args.prepare_only and client_factory is None:
        raise ValueError("--live is required to consume real Astra calls")
    if not args.stage1_setup:
        raise ValueError("--stage1-setup is required")
    if not 1 <= args.decisions <= 180 or args.max_seconds < 1:
        raise ValueError("A run requires 1-180 decisions and a positive time bound")
    steps = args.steps if args.steps is not None else args.decisions
    if not 1 <= steps <= args.decisions:
        raise ValueError("--steps must be within the frozen decision budget")
    if not str(args.device).startswith("cuda:"):
        raise ValueError("Traffic inference/evaluation must use GPU")
    os.environ["RSI_DEVICE"] = args.device
    run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (run_root / "run.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This traffic session is already running") from None
        if client_factory is not None and args.live:
            raise ValueError("Deterministic injection cannot be combined with --live")
        return _run_locked(args, run_root, steps, client_factory=client_factory)


def _run_locked(args, run_root, steps, *, client_factory=None):
    task_driven = bool(getattr(args, "task_driven", False))
    if task_driven and (getattr(args, "research_set_setup", None) or args.freeze_head
                        or args.require_conv_regions or getattr(args, "require_broad_research", False)
                        or getattr(args, "research_requirements", None)
                        or not getattr(args, "open_layer_exploration", False)):
        raise ValueError("Task-driven mode requires full development access and open model edits")
    # Detect edits during initialization instead of claiming disk bytes were loaded.
    startup_sources = [ROOT / name for name in (
        "lab/traffic_research.py", "lab/workspace.py", "agent/session.py",
        "run_research_smoke.py", "run_traffic_twohour.py", "adapters/yolo26.py",
        "astra_api/ducc_backend.py", "astra_api/client.py", "astra_api/process.py")]
    if task_driven:
        startup_sources.extend(ROOT / name for name in ("lab/error_atlas.py", "lab/task_evolution.py",
                                                        "lab/asset_tools.py"))
    startup_hashes = {path: sha256_file(path) for path in startup_sources}
    if client_factory is None:
        os.environ["RSI_CLI_CAPTURE_DIR"] = str(run_root / "private-cli-diagnostics")
    reserve = getattr(args, "closing_reserve", 900)
    focused = getattr(args, "focused_round", False)
    if focused and (args.max_seconds > 7200 or not 300 <= reserve < args.max_seconds):
        raise ValueError("Focused rounds require <=7200 wall seconds and >=300 seconds closing reserve")
    round_started_unix = round_clock(
        run_root, seconds=args.max_seconds, reserve=reserve if focused else 0)
    round_started = time.monotonic() - max(0, time.time() - round_started_unix)
    import shutil
    import torch
    from adapters.yolo26 import Yolo26Adapter
    from agent.session import ResearchSession, atomic as session_atomic
    from experience.data_programs import DataProgramStore
    from experience.episode_store import EpisodeStore
    from experience.mechanism_observations import ObservationStore
    from experience.prediction_records import PredictionStore
    from lab.business import load_profile
    from lab.captures import CaptureStore
    from lab.sandbox import LabSandbox
    from lab.upstream import UpstreamPolicy
    from lab.workspace import ResearchWorkspace
    from learning.mechanism_bank import MechanismBank
    from scheduler.resource_broker import ResourceBroker
    from lab.asset_tools import knowledge_tools, data_tools
    import prompts

    if not torch.cuda.is_available():
        raise ValueError("GPU unavailable; no CPU fallback")
    setup_path = args.stage1_setup.resolve()
    setup = read_json(setup_path)
    if setup.get("status") != "complete" or setup.get("version") != "W000":
        raise ValueError("Only a successfully completed W000 Stage-1 setup can start research")
    base = setup_path.parent

    def input_path(key):
        value = setup.get(key)
        if not isinstance(value, str):
            raise ValueError("Missing Stage-1 setup path: " + key)
        path = Path(value)
        path = (base / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_relative_to(PROJECT) or not path.exists():
            raise ValueError("Stage-1 input must exist inside the project: " + key)
        return path

    proposal = read_json(ROOT / "splits" / "proposal.json")["splits"]
    allowed = set(proposal["development"])
    excluded = set(proposal["holdout"]) | set(proposal["research"])
    development_manifest = input_path("development_manifest")
    development = _manifest(development_manifest, allowed, excluded)
    if set(development) != allowed:
        raise ValueError("Stage-1 must cover all 8381 development images")
    eval_manifest = input_path("eval_manifest")
    eval_names = _manifest(eval_manifest, allowed, excluded)
    pool = _manifest(input_path("research_manifest"), allowed, excluded)
    profile_path = input_path("profile")
    profile = load_profile(profile_path)
    evidence_dir = input_path("evidence_dir")
    dataset_path = getattr(args, "research_set_setup", None)
    dataset = None
    research_names = development
    eval_baseline = setup["baseline"]
    research_baseline = None
    if dataset_path:
        dataset = read_json(dataset_path, max_bytes=32 * 1024**2)
        if dataset.get("status") != "frozen" or dataset.get("schema_version") != 1:
            raise ValueError("Research/Validation manifest is not frozen")
        for path, expected in dataset["files"].items():
            artifact = Path(path).resolve()
            if (not artifact.is_relative_to(Path(dataset_path).resolve().parent)
                    or sha256_file(artifact) != expected):
                raise ValueError("Frozen research artifact changed")
        integration = dataset["integration"]
        research_names = _manifest(integration["research_manifest"], allowed, excluded)
        validation_names = _manifest(integration["validation_manifest"], allowed, excluded)
        from lab.business import group_key
        if set(map(group_key, research_names)) & set(map(group_key, validation_names)):
            raise ValueError("Research and Validation groups overlap")
        eval_manifest = Path(integration["eval_manifest"])
        eval_names = _manifest(eval_manifest, set(research_names), set(validation_names))
        pool = research_names
        evidence_dir = Path(integration["evidence_dir"])
        profile_path = Path(integration["profile"])
        profile = load_profile(profile_path)
        eval_baseline = dataset_baseline(read_json(integration["eval_baseline"], max_bytes=32 * 1024**2))
        research_baseline = dataset_baseline(read_json(
            integration["research_baseline"], max_bytes=32 * 1024**2))
    for artifact, expected in setup.get("files", {}).items():
        artifact_path = Path(artifact).resolve()
        if (not artifact_path.is_relative_to(PROJECT)
                or not artifact_path.is_file()
                or sha256_file(artifact_path) != expected):
            raise ValueError("Verified Stage-1 artifact changed before research")
    source = PROJECT / "checkpoint" / "last.pt"
    if sha256_file(source) != SOURCE_SHA:
        raise ValueError("Original source checkpoint changed")
    asset_root = _traffic_root(args.asset_session) if args.asset_session else run_root
    if not (asset_root / "registry/versions/W000/record.json").is_file() and args.asset_session:
        raise ValueError("asset-session must name the original shared asset owner")
    inherit_root = _traffic_root(args.inherit_from) if args.inherit_from else (
        asset_root if asset_root != run_root else None)
    handoff_path = run_root / "inherited-feedback.json"
    handoff = (read_json(handoff_path, max_bytes=32 * 1024**2) if handoff_path.exists()
               else compact_handoff(inherit_root))
    limits = {"forwards": args.forward_budget, "evaluations": args.evaluation_budget,
              "candidates": args.candidate_budget, "programs": args.program_budget}
    if any(type(value) is not int or value < 1 for value in limits.values()):
        raise ValueError("Round experiment budgets must be positive integers")
    research_requirements = requirements_for(args)
    require_conv_regions = args.require_conv_regions or bool(research_requirements)
    freeze_head = args.freeze_head or bool(research_requirements)
    open_exploration = getattr(args, "open_layer_exploration", False)
    if open_exploration and (freeze_head or require_conv_regions):
        raise ValueError("Open exploration is incompatible with frozen head/independent-region gates")
    prior_fit_groups, capacity = set(), None
    if research_requirements:
        from .research_coverage import historical_fit_groups, transfer_capacity
        prior_fit_groups = historical_fit_groups(ROOT / "traffic-research", run_root)
        capacity = transfer_capacity(research_names, eval_names, prior_fit_groups, research_requirements)
        if not capacity["sufficient"]:
            raise ValueError(
                f"Insufficient untouched research groups before any Astra call: "
                f"{capacity['eligible_groups']}/{capacity['required_groups']} groups, "
                f"{capacity['eligible_images']}/{capacity['required_images']} images. "
                "Authorize a suitable fresh research pool or explicitly adjust the fresh-round "
                "requirements; never borrow Validation or reset budgets.")
    paired_feedback = None
    if dataset:
        from .paired_feedback import prepare_existing_feedback
        paired_feedback = prepare_existing_feedback(asset_root, dataset_path, device=args.device)
    contract = {
        "stage1_setup_sha256": sha256_file(setup_path),
        "development_manifest_sha256": sha256_file(development_manifest),
        "eval_manifest_sha256": sha256_file(eval_manifest),
        "profile_sha256": sha256_file(profile_path), "source_sha256": SOURCE_SHA,
        "device": args.device, "decisions": args.decisions,
        "asset_root": str(asset_root), "experiment_limits": limits,
        "goal_sha256": sha256_file(args.goal_file) if args.goal_file else None,
        "handoff_sha256": sha256_file(args.handoff_file) if args.handoff_file else None,
        "recovery_limit": args.recovery_limit,
        "round_clock_sha256": sha256_file(run_root / "round-clock.json"),
        "api_attempt_ceiling": args.api_attempt_ceiling,
        "api_reserved_ceiling": getattr(args, "api_reserved_ceiling", None),
        "success_budget": args.success_budget, "require_conv_regions": require_conv_regions,
        "freeze_head": freeze_head,
        "research_set_sha256": sha256_file(dataset_path) if dataset_path else None,
    }
    if getattr(args, "offline_acceptance", False):
        contract["offline_acceptance"] = "traffic-wire-v1"
    if research_requirements:
        contract["research_requirements"] = research_requirements
        contract["paired_feedback_sha256"] = (paired_feedback or {}).get("changes_sha256")
    if task_driven:
        contract["task_driven"] = True
    contract_path = run_root / "input-contract.json"
    if focused:
        contract.update(focused_round=True, wall_seconds=args.max_seconds,
                        closing_reserve=reserve, open_layer_exploration=open_exploration)
    if contract_path.exists():
        if read_json(contract_path) != contract:
            raise ValueError("Traffic inputs or frozen budget changed on resume")
    else:
        atomic_json(contract_path, contract, create=True)
    if not handoff_path.exists():
        atomic_json(handoff_path, handoff, create=True)
    images_dir = PROJECT / "datasets" / "images" / "val_coco_part_4"
    # Preferred examples first, all development metadata remains queryable.
    image_names = list(dict.fromkeys(pool + research_names))
    images = [images_dir / name for name in image_names]
    adapter = Yolo26Adapter(source, expected_sha256=SOURCE_SHA,
                            registry_root=asset_root / "registry")
    adapter.ensure_baseline()
    if adapter.registry().record("W000")["state_sha256"] != W000_SHA:
        raise ValueError("Run-local W000 is not the original detector state")
    policy = UpstreamPolicy(
        (run_root if research_requirements or focused or open_exploration else asset_root) / "policy",
        adapter.read("W000"), freeze_head=freeze_head,
        independent_conv=bool(research_requirements),
        evaluation_manifest_sha256=sha256_file(eval_manifest),
        open_exploration=open_exploration)
    captures = CaptureStore(asset_root / "captures", approved_images=images)
    stores = asset_root / "experience"
    data_programs = DataProgramStore(stores / "data_programs.sqlite3")
    episodes = EpisodeStore(stores / "episodes.sqlite3")
    predictions = PredictionStore(stores / "predictions.sqlite3")
    knowledge = MechanismBank(stores / "knowledge.sqlite3")
    observations = ObservationStore(stores / "observations.sqlite3")
    workspace_root = run_root / "workspace"
    workspace = ResearchWorkspace(
        adapter, root=workspace_root, images=images, eval_manifest=eval_manifest,
        eval_baseline=eval_baseline,
        limits=limits,
        sandbox=LabSandbox(workspace_root / "sandbox", timeout=180,
                           memory_bytes=16 * 1024**3, file_bytes=512 * 1024**2),
        broker=ResourceBroker(evaluation_slots=1, program_slots=1, gpu_slots=1),
        upstream_policy=policy, capture_store=captures, business_profile=profile,
        prediction_store=predictions, require_prediction=False, allow_activate=False,
        data_programs=data_programs, program_image_limit=min(64, len(pool)),
        provenance={"run": args.session_id, "task": "traffic-business"},
        research_requirements=research_requirements, prior_fit_groups=prior_fit_groups,
    )
    destination = workspace_root / "evidence"
    destination.mkdir(parents=True, exist_ok=True)
    if not task_driven:
        _hydrate_evaluations(workspace, inherit_root, asset_root, dataset, paired_feedback)
    # All 8381 development error/GT records remain available, not merely the
    # representative JPEG page. Pixel staging stays bounded per math program.
    evidence_sources = {
        "cases.jsonl": input_path("cases"), "images.json": input_path("image_rows"),
        "predictions_raw.jsonl": input_path("raw_predictions"),
        "images_manifest.json": development_manifest,
        "predictions.jsonl": evidence_dir / "predictions.jsonl",
    }
    if dataset:
        # Only the selected research evidence is mounted, not full-dev/Validation.
        evidence_sources = {
            name: evidence_dir / name for name in
            ("cases.jsonl", "images.json", "predictions_raw.jsonl", "images_manifest.json")
        }
    if paired_feedback:
        paired_root = Path(paired_feedback["directory"])
        evidence_sources.update({
            "paired_changes.jsonl": paired_root / "changes.jsonl",
            "paired_summary.json": paired_root / "summary.json",
        })
    if focused:
        prior_pairing = ROOT / ".runtime/paired-fast128-20261207"
        for prior_version in ("W070", "W074"):
            source_file = prior_pairing / (prior_version + "-changes.jsonl")
            if source_file.is_file():
                evidence_sources["prior_" + prior_version + "_changes.jsonl"] = source_file
    for filename, source_file in evidence_sources.items():
        if source_file.exists():
            target = destination / filename
            if target.exists():
                if sha256_file(source_file) != sha256_file(target):
                    raise ValueError("Research evidence changed on resume: " + filename)
            else:
                shutil.copy2(source_file, target)
    evidence_manifest = {
        "version": "W000", "state_sha256": W000_SHA,
        "images": len(research_names), "metric_scope": "business/user_thresholds@IoU.3",
        "raw_predictions_file": str(destination / "predictions_raw.jsonl"),
        "cases_file": str(destination / "cases.jsonl"),
        "images_file": str(destination / "images.json"),
        "note": ("Research1024 only; independent Development Validation is host-only."
                 if dataset else "All development sample-level evidence; no holdout/research split data."),
    }
    if (destination / "manifest.json").exists():
        if read_json(destination / "manifest.json") != evidence_manifest:
            raise ValueError("Research evidence manifest changed on resume")
    else:
        atomic_json(destination / "manifest.json", evidence_manifest, create=True)
    if not (destination / "cases.jsonl").exists():
        raise ValueError("Stage-1 has not generated real research evidence")
    case_images = {case["image"] for case in workspace._cases()}
    if not case_images <= set(research_names) or case_images & excluded:
        raise ValueError("Research evidence contains unauthorized sample-level data")
    all_tools = workspace.tools()
    all_tools.update(knowledge_tools(knowledge, episodes, adapter.registry()))
    all_tools.update(data_tools(SimpleNamespace(data_programs=data_programs),
                                workspace.sandbox, author="Astra"))

    def record_observation(arguments, *, call_id=None):
        adapter.registry().metadata(arguments["version"])
        return observations.record(version=arguments["version"], author="Astra",
                                   label=arguments["label"],
                                   observation=arguments["observation"],
                                   evidence=arguments.get("evidence"))

    all_tools["record_observation"] = {
        "description": "Persist an Astra-authored internal-computation observation with real evidence references.",
        "schema": {"type": "object", "properties": {
            "version": {"type": "string"}, "label": {"type": "string"},
            "observation": {"type": ["object", "array"]},
            "evidence": {"type": "array", "items": {"type": "string"}},
        }, "required": ["version", "label", "observation"], "additionalProperties": False},
        "handler": record_observation,
    }
    original_history = all_tools["history"]["handler"]

    def observation_history(arguments, *, call_id=None):
        if "observation_id" in arguments:
            value = observations.get(arguments["observation_id"])
            if value is None:
                raise APIError("unknown_observation", "Unknown saved research observation")
            adapter.registry().metadata(value["version"])
            return value
        result = original_history(arguments, call_id=call_id)
        return {**result, "observations": observations.summary(
            limit=min(int(arguments.get("limit", 20)), 20)),
            "observation_access": "history(observation_id) returns the complete saved numeric observation."}

    all_tools["history"] = {
        **all_tools["history"],
        "description": "Read version/journal history or a complete saved numeric observation by observation_id.",
        "schema": {**all_tools["history"]["schema"], "properties": {
            **all_tools["history"]["schema"]["properties"],
            "observation_id": {"type": "integer", "minimum": 1}}},
        "handler": observation_history,
    }
    # Reuse two existing tools, rather than growing the catalog: paired changes
    # are queryable and are also mounted read-only for batch programs.
    if paired_feedback:
        from kernel.common import decode_json
        def paired_rows():
            with (destination / "paired_changes.jsonl").open("rb") as stream:
                for index, line in enumerate(stream):
                    if line.strip():
                        yield {"paired_case_id": f"paired:{index}", **decode_json(line)}

        original_list = all_tools["list_cases"]["handler"]
        original_read = all_tools["read_case"]["handler"]

        def list_with_changes(arguments, *, call_id=None):
            if "version" in arguments:
                return workspace.list_cases(arguments, call_id=call_id)
            if not arguments.get("change"):
                return original_list(arguments, call_id=call_id)
            rows = [row for row in paired_rows() if row["change"] == arguments["change"]
                    and (not arguments.get("image") or row["image"] == arguments["image"])]
            for field in ("gt_class", "pred_class"):
                if arguments.get(field) is not None:
                    rows = [row for row in rows if any(
                        (row.get(side) or {}).get(field) == arguments[field]
                        for side in ("before", "after"))]
            offset, limit = int(arguments.get("offset", 0)), min(int(arguments.get("limit", 20)), 100)
            page = rows[offset:offset + limit]
            workspace._record("sample_query", {"images": sorted({row["image"] for row in page})})
            return {"total": len(rows), "offset": offset, "cases": compact_feedback(page)}

        def read_with_changes(arguments, *, call_id=None):
            if "version" in arguments or len(arguments["case_id"].split(":")) == 3:
                return workspace.read_case(arguments, call_id=call_id)
            if not arguments["case_id"].startswith("paired:"):
                return original_read(arguments, call_id=call_id)
            row = next((row for row in paired_rows()
                        if row["paired_case_id"] == arguments["case_id"]), None)
            if row is None:
                raise ValueError("Unknown paired case")
            workspace._record("sample_query", {"images": [row["image"]]})
            return row

        list_schema = {**all_tools["list_cases"]["schema"],
                       "properties": {**all_tools["list_cases"]["schema"]["properties"],
                                      "change": {"type": "string", "enum": [
                                          "repaired_fn", "broken_tp", "new_fp", "removed_fp",
                                          "preserved_tp", "persistent_fn", "persistent_fp"]}}}
        all_tools["list_cases"] = {**all_tools["list_cases"], "schema": list_schema,
                                  "handler": list_with_changes}
        all_tools["read_case"] = {**all_tools["read_case"], "handler": read_with_changes}
    direct = {
        "list_research_images", "list_cases", "read_case", "view_case_image",
        "inspect_model", "list_state", "tensor_info", "read_tensor",
        "forward_capture", "trace_case", "case_intervention",
        "propose_scaled_tensor", "run_research_program", "submit_replacements",
        "validate_replacement_archive", "evaluate_candidate", "evaluate_experiment_batch",
        "compare_versions", "history", "freeze_prediction", "prediction_status",
        "open_joint_edits", "read_program_log", "search_knowledge", "submit_knowledge",
        "revise_knowledge", "list_knowledge", "register_data_program",
        "list_data_programs", "read_data_artifact", "record_observation",
    }
    if task_driven:
        direct -= {"open_joint_edits", "freeze_prediction", "submit_knowledge",
                   "revise_knowledge", "record_observation"}
    tools = {key: value for key, value in all_tools.items() if key in direct}
    evolution = None
    if task_driven:
        from .task_evolution import TaskEvolution, compact_batch
        evolution = TaskEvolution(workspace, base, development, eval_names, profile,
                                  lambda: args.max_seconds - (time.monotonic() - round_started))
        workspace.task_evolution = evolution
        tools["query_error_atlas"] = evolution.tool()
        tools["evaluate_candidate"] = {
            "description": "Evaluate a real edited version: fast fixed128, screen fixed512, or full development8381. "
                           "Only full P/R can select the task champion. No threshold changes.",
            "schema": {"type": "object", "properties": {
                "version": {"type": "string"},
                "scope": {"type": "string", "enum": ["fast", "screen", "full"]}},
                "required": ["version"], "additionalProperties": False},
            "handler": evolution.evaluate,
        }
        def task_batch(arguments, *, call_id=None):
            return compact_batch(workspace.evaluate_experiment_batch(arguments, call_id=call_id))
        tools["evaluate_experiment_batch"] = {**tools["evaluate_experiment_batch"],
                                              "handler": task_batch}
    def prediction_feedback(arguments, *, call_id=None):
        """Deliver exact business/identity fields without repeated histogram payloads."""
        return compact_feedback(workspace.prediction_status(arguments, call_id=call_id))
    tools["prediction_status"] = {**tools["prediction_status"], "handler": prediction_feedback}
    if len(tools) > 31:
        raise ValueError("Tool catalog must leave room for read_transcript")
    prompt_name = "traffic_task_system" if task_driven else "traffic_research_system"
    prompt = prompts.load(prompt_name)
    report = read_json(input_path("report"), max_bytes=32 * 1024**2)
    goal = args.goal_file.read_text(encoding="utf-8") if args.goal_file else None
    task = {
        "task": "真实交通箭头检测，解决错误并通过实际权重干预学习网络功能",
        "baseline": metric_summary(eval_baseline), "development_images": len(development),
        "research_images": len(research_names),
        "research_baseline": metric_summary(research_baseline),
        "evaluation_images": len(eval_names),
        "evaluation_manifest_sha256": sha256_file(eval_manifest),
        "research_pixel_pool": pool[:32], "all_development_evidence_is_queryable": not bool(dataset),
        "validation": "Host-only, group-disjoint; never available for fitting/channel selection.",
        "business_rules": profile,
        "stage1": {
            "business": metric_summary(report["aggregate"]["business"]),
            "scientific": metric_summary(report["scientific"]),
            "research_ranking": report["aggregate"]["research_ranking"],
            "class19": report["aggregate"]["class19_diagnostic"],
            "error_counts": report["aggregate"]["error_counts"],
        },
        "round_goal": goal,
        "inherited": handoff,
        "deterministic_feedback": read_json(args.handoff_file) if args.handoff_file else None,
        "constraints": "目标与预算按本轮任务；真实修改和GPU评价。算法由Astra自主设计。",
        "research_requirements": research_requirements,
        "prior_paired_feedback": paired_feedback,
        "transfer_capacity": capacity,
    }
    if evolution is not None:
        task["task"] = "任务驱动模型进化：使用真实开发集GT自主编辑YOLO26权重，提高业务Precision和Recall"
        task["error_atlas"] = evolution.initial()
        task["validation"] = "All 8381 development images are fitting/selection data; original external holdout/research split remains excluded."
        task["inherited"] = {key: handoff[key] for key in ("prior_round", "evaluations", "programs", "observations") if key in handoff}
        task["constraints"] = "先实际编辑和评价；无需机制证明、知识登记或上游追踪。保留固定业务口径。"
    from .sandbox import sdk_reference, SDK_EXAMPLE, _LAB_API
    task["research_python_api"] = sdk_reference()
    task["research_python_example"] = SDK_EXAMPLE
    task["research_python_sdk_sha256"] = hashlib.sha256(_LAB_API.encode()).hexdigest()
    if focused:
        task["round_protocol"] = {
            "wall_seconds": args.max_seconds, "closing_reserve": reserve,
            "coverage_is_not_a_round_gate": True,
            "layers": "Autonomous Backbone/Neck/Detect exploration" if open_exploration else "Existing boundary",
            "closing": "Host stops admitting new work early and saves deterministic handoff; no forced kill.",
        }
    settings = load_settings(
        args.api_config, **({"mode": "mock"} if client_factory is not None else {}))
    if client_factory is None:
        from run_traffic_twohour import research_settings
        settings = research_settings(args.api_config)
    client = (client_factory or AstraClient)(settings)
    if client.settings.backend != "ducc_cli" and client_factory is None:
        raise ValueError("Traffic research must use the real Astra backend")
    api_budget = client.store.snapshot()
    remaining = min(api_budget["max_attempts"], args.api_attempt_ceiling or api_budget["max_attempts"]) - api_budget["attempts"]
    def context_state():
        value = compact_feedback(workspace.context_state())
        if focused:
            value["round_time"] = {
                "remaining_seconds": max(0, args.max_seconds - (time.monotonic() - round_started)),
                "new_work_remaining_seconds": max(
                    0, args.max_seconds - reserve - (time.monotonic() - round_started)),
                "save_sources_now": time.monotonic() - round_started >= args.max_seconds - 1800,
            }
        value["evaluation_set"]["baseline"] = metric_summary(eval_baseline)
        value["programs"] = [{
            key: item.get(key) for key in
            ("id", "name", "job_id", "source_file", "source_available", "status")
        } for item in data_programs.list(limit=8)]
        value["knowledge"] = knowledge_summary(knowledge.top(limit=8))
        value["observations"] = observations.summary(limit=4)
        value["observation_access"] = "history(observation_id) retrieves the complete numeric observation."
        value["captures"] = [{
            "capture_id": item["capture_id"], "version": item["version"],
            "files": len(item["files"]), "images": [row["image"] for row in item["images"]],
        } for item in captures.list(limit=8)
            if all(row["image"] in set(research_names) for row in item["images"])]
        value["objective"] = goal
        if evolution is not None:
            value["task_evolution"] = evolution.status()
        return value

    def run_program(arguments, *, call_id=None):
        result = workspace.run_research_program(arguments, call_id=call_id)
        # Full per-sample evidence remains in the journal/output files.
        usage = result.get("research_usage", {})
        result = {**result, "research_usage": {
            key: value for key, value in usage.items() if key not in {"samples", "reads"}}}
        result["research_usage"]["recorded_samples"] = len(usage.get("samples", []))
        result["research_coverage"] = workspace.research_progress()
        if evolution is not None and "experiments" in result:
            result["experiments"] = compact_batch(result["experiments"])
        return compact_feedback(result)

    def capture(arguments, *, call_id=None):
        result = workspace.forward_capture(arguments, call_id=call_id)
        artifact = result.get("capture_artifacts")
        if artifact:
            return {
                "version": result["version"], "mode": result["mode"],
                "precision": result.get("precision"),
                "replacement_bindings": result.get("replacement_bindings"),
                "capture_artifacts": {
                    "capture_id": artifact["capture_id"],
                    "files": [{key: row[key] for key in
                               ("image", "module_slot", "name", "shape", "dtype", "sha256")}
                              for row in artifact["files"]],
                },
                "images": [{key: row[key] for key in
                            ("image", "input_shape", "prediction_count", "top_predictions")}
                           for row in result["images"]],
                "object_feedback": result.get("object_feedback"),
                "note": "Exact arrays staged by capture_ids. Process one capture at a time if large.",
            }
        return result

    tools["run_research_program"] = {**tools["run_research_program"], "handler": run_program}
    tools["forward_capture"] = {**tools["forward_capture"], "handler": capture}
    handler_sources = {
        Path(source).resolve() for tool in all_tools.values()
        if (source := inspect.getsourcefile(tool["handler"])) is not None}
    if focused:
        # Check before every tool, not only before a model decision with many tools.
        def timed_handler(handler):
            def invoke(arguments, *, call_id=None):
                if time.monotonic() - round_started >= args.max_seconds - reserve:
                    raise APIError("round_closing", "本轮进入保存交接阶段，不再启动新工具；未执行此请求。")
                return handler(arguments, call_id=call_id)
            return invoke
        tools = {name: {**tool, "handler": timed_handler(tool["handler"])}
                 for name, tool in tools.items()}
        # Automatic batch evaluation bypasses the tool catalogue; guard each
        # candidate too, so a large batch does not start fresh work during closing.
        workspace.evaluate_candidate = timed_handler(workspace.evaluate_candidate)
    effective_prompt = prompt["text"]
    if focused and not task_driven:
        effective_prompt += (
            "\n\n本轮新协议优先于旧提示的每轮广度与完成要求：聚焦一个或少数关联科学问题，"
            "继承已有W/K/P/D，不必本轮重做64图或全部迁移验收。覆盖仍如实记录，不能冒充有效学习。"
            "及时保存完整可执行源码、证据、失败和下一轮问题；没有收益也可以安全结束。")
    if open_exploration and not task_driven:
        effective_prompt += (
            "\n本轮宿主明确允许model.0–23全网络真实权重及内部计算探索，"
            "旧Detect冻结、先两区域独立再联合要求不适用。自主从Head现象追踪Neck/Backbone"
            "因果路径；不限定编辑层，不改类别通道数量、GT、业务阈值，不自动激活权重。")
    session = ResearchSession(
        run_root / "session.json", client, session_id=args.session_id,
        max_decisions=args.decisions, context_mode="compact", recent_messages=8,
        max_tool_message_bytes=24000,
        context_provider=context_state,
        metadata={**contract,
                  "research_prompt_sha256": hashlib.sha256(effective_prompt.encode()).hexdigest(),
                  "research_prompt_source_sha256": prompt["sha256"]},
        messages=[{"role": "system", "content": effective_prompt},
                  {"role": "user", "content": canonical_json(task).decode("utf-8")}],
        tools=tools,
    )
    if any(sha256_file(path) != digest for path, digest in startup_hashes.items()):
        raise APIError("runtime_source_changed", "Source changed during initialization; no API request allowed.")
    _verify_prompt_manifest(session, run_root, effective_prompt, task, [
        Path(__file__).resolve(), ROOT / "lab/workspace.py", ROOT / "agent/session.py",
        ROOT / "prompts" / (prompt_name + ".md"), ROOT / "run_research_smoke.py",
        *([ROOT / "lab/error_atlas.py", ROOT / "lab/task_evolution.py", ROOT / "lab/asset_tools.py"] if task_driven else []),
        ROOT / "lab/upstream.py", ROOT / "lab/paired_feedback.py",
        ROOT / "adapters/yolo26.py", ROOT / "astra_api/client.py",
        ROOT / "astra_api/ducc_backend.py", ROOT / "astra_api/process.py",
        ROOT / "prompts/__init__.py",
        ROOT / "run_traffic_twohour.py",
        args.api_config.resolve(),
        ROOT / "lab/captures.py", ROOT / "adapters/tensors.py",
        ROOT / "lab/research_coverage.py", ROOT / "lab/sandbox.py",
        ROOT / "experience/data_programs.py", ROOT / "experience/mechanism_observations.py",
        ROOT / "learning/mechanism_bank.py", ROOT / "astra_api/store.py",
        ROOT / "astra_api/errors.py", ROOT / "astra_api/config.py",
        *handler_sources,
        *([ROOT / "diagnostics/traffic_wire_acceptance.py"]
          if getattr(args, "offline_acceptance", False) else []),
        *([args.goal_file.resolve()] if args.goal_file else []),
    ])
    if (client_factory is None and not args.prepare_only
            and args.decisions - session.snapshot()["decisions"] > remaining):
        raise ValueError("Run exceeds the existing API ledger's remaining calls")
    remaining_cost = api_budget["max_reserved_units"] - api_budget["reserved_units"]
    if getattr(args, "api_reserved_ceiling", None):
        remaining_cost = min(remaining_cost, args.api_reserved_ceiling - api_budget["reserved_units"])
    from astra_api.config import dollars_to_micro
    if (client_factory is None and not args.prepare_only and (args.decisions - session.snapshot()["decisions"])
            * dollars_to_micro(client.settings.max_budget_usd_per_call) > remaining_cost):
        raise ValueError("Run exceeds the existing API ledger's remaining reserved cost")
    for name, text in (("system_prompt.md", effective_prompt),
                       ("task.json", json.dumps(task, ensure_ascii=False, indent=2, sort_keys=True))):
        target = run_root / name
        if not target.exists():
            target.write_text(text, encoding="utf-8")
    status_path = run_root / "status.json"
    if args.prepare_only:
        result = _status(status_path, session, workspace, client, episodes, knowledge,
                         state="prepared_no_astra_call")
        print(json.dumps({"state": result["state"], "path": str(status_path),
                          "images": len(images), "tool_count": len(session.tools)}, ensure_ascii=False))
        return
    started = round_started
    state_name, error = "running", None
    recovered = sum(event["kind"] == "bounded_recovery" for event in session.snapshot()["events"])
    _status(status_path, session, workspace, client, episodes, knowledge, state=state_name)
    try:
        for _ in range(steps):
            if focused and time.monotonic() - started >= args.max_seconds - reserve:
                state_name = "round_saved_time_bound"
                break
            if time.monotonic() - started >= args.max_seconds:
                state_name = "paused_time_bound"
                break
            if session.snapshot()["decisions"] >= args.decisions:
                state_name = "decision_budget_finished"
                break
            if (args.success_budget and sum(event["kind"] == "model_response"
                    for event in session.snapshot()["events"]) >= args.success_budget):
                state_name = "round_success_budget_finished"
                break
            if args.api_attempt_ceiling and client.store.snapshot()["attempts"] >= args.api_attempt_ceiling:
                state_name = "project_call_budget_finished"
                break
            if (getattr(args, "api_reserved_ceiling", None)
                    and client.store.snapshot()["reserved_units"]
                    + dollars_to_micro(client.settings.max_budget_usd_per_call)
                    > args.api_reserved_ceiling):
                state_name = "round_api_cost_budget_finished"
                break
            try:
                result = session.advance()
            except APIError as caught:
                recoverable = recoverable_model_error(caught)
                same_error = sum(event.get("kind") == "bounded_recovery"
                                 and event.get("error", {}).get("code") == caught.code
                                 for event in session.snapshot()["events"])
                if not recoverable or recovered >= args.recovery_limit or same_error >= 2:
                    raise
                # Admission checks delivery, all pending tools, original time
                # bound and unchanged global budget; no model is invoked here.
                session.recover_model_error(
                    deadline=round_started_unix + args.max_seconds - (reserve if focused else 0),
                    max_recoveries=args.recovery_limit)
                recovered += 1
                continue
            message = result.get("message") or {}
            record = {
                "decisions": result["decisions"], "content": message.get("content"),
                "tool_calls": [call["function"]["name"] for call in message.get("tool_calls", [])],
                "rejected": result.get("rejected"), "context": result.get("context"),
            }
            with (run_root / "trajectory.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False), flush=True)
            _episodes(workspace, episodes, predictions)
            _status(status_path, session, workspace, client, episodes, knowledge, state="running")
            progress = workspace.research_progress()
            # Remind at bounded checkpoints even when every response has tools:
            # waiting for a final text response let old runs exhaust the budget.
            checkpoint = max(1, args.decisions // 4)
            if (research_requirements and progress["missing"]
                    and result["decisions"] % checkpoint == 0
                    and message.get("tool_calls")):
                with session.lock():
                    saved = session.load()
                    saved["messages"].append({"role": "user", "content": continuation_feedback(
                        progress, decisions=result["decisions"], max_decisions=args.decisions)})
                    session_atomic(session.path, saved)
            if message and not message.get("tool_calls"):
                if research_requirements and progress["missing"]:
                    with session.lock():
                        saved = session.load()
                        saved["messages"].append({"role": "user", "content": continuation_feedback(
                            progress, decisions=result["decisions"], max_decisions=args.decisions)})
                        session_atomic(session.path, saved)
                    continue
                coverage = set()
                for entry in workspace.journal.verify():
                    event = entry["event"]
                    if event.get("kind") != "evaluation":
                        continue
                    for key in event["observation"].get("upstream_proof", {}).get("changed_keys", []):
                        if key.endswith(".conv.weight"):
                            from lab.upstream import region
                            coverage.add(region(key))
                if require_conv_regions and not {"backbone", "neck"} <= coverage:
                    with session.lock():
                        saved = session.load()
                        saved["messages"].append({"role": "user", "content":
                            "本轮尚未完成真实Conv.weight干预及GPU评价，缺少区域：" +
                            ", ".join(sorted({"backbone", "neck"} - coverage)) +
                            "。请自主继续实验，失败允许；不要重复旧BN实验或审计链。"
                            "若具体方法无法执行，明确报告阻塞。"})
                        session_atomic(session.path, saved)
                    continue
                if goal or all(policy.snapshot()["evaluated"].values()):
                    state_name = "astra_concluded"
                    break
                with session.lock():
                    saved = session.load()
                    saved["messages"].append({"role": "user", "content":
                        "尚未完成的客观任务：Backbone 与 Neck 都须有实际权重改变及 Head 冻结的 "
                        "GPU 评价。请继续自主实验；若工具/资源阻塞，请明确报告。 "
                        "不必先证明所有假设，算法由你自己选择。"})
                    session_atomic(session.path, saved)
        else:
            state_name = ("decision_budget_finished"
                          if session.snapshot()["decisions"] >= args.decisions else "paused_step_bound")
    except APIError as caught:
        state_name, error = "blocked", caught.public()
    except Exception as caught:
        state_name = "blocked"
        error = {"code": type(caught).__name__, "message": str(caught)[:1000]}
        raise
    finally:
        if (evolution is not None and state_name in {"astra_concluded", "decision_budget_finished",
                "round_saved_time_bound", "round_success_budget_finished",
                "project_call_budget_finished", "round_api_cost_budget_finished"}
                and not session.snapshot().get("pending") and not args.prepare_only):
            try:
                evolution.finalize()
            except Exception as failure:
                atomic_json(evolution.root / "finalization-error.json", {
                    "type": type(failure).__name__, "message": str(failure)[:2000]})
        _episodes(workspace, episodes, predictions)
        result = _status(status_path, session, workspace, client, episodes, knowledge,
                         state=state_name, error=error)
        if focused:
            atomic_json(run_root / "round-report.json", {
                "state": state_name, "elapsed_seconds": time.monotonic() - started,
                "wall_limit_seconds": args.max_seconds, "closing_reserve_seconds": reserve,
                "within_wall_limit": time.monotonic() - started <= args.max_seconds,
                "api_cost_usd": result.get("api_cost_usd"), "status": result,
                "handoff": compact_handoff(run_root) if not session.snapshot().get("pending") else None,
                "handoff_blocked_reason": ("Pending delivery/tool outcome requires reconciliation; state retained"
                                           if session.snapshot().get("pending") else None),
                "pending": session.snapshot().get("pending"),
                "note": "No forced kill. Any operation overrun is reported, not hidden; no maturity claim from coverage.",
            })
        print(json.dumps({"state": result["state"], "decisions": result["decisions"],
                          "evaluations": len(result["evaluations"]),
                          "upstream": result["upstream_experiments"],
                          "status": str(status_path)}, ensure_ascii=False), flush=True)
    return result
