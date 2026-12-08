#!/usr/bin/env python
"""Two authorized sequential research tasks over existing W/K/P/D. No new harness."""

import argparse
import fcntl
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from astra_api import AstraClient
from astra_api.config import load_settings
from astra_api.store import RequestStore
from experience.data_programs import DataProgramStore
from kernel.common import atomic_json, read_json, sha256_file
from lab.r3_feedback import close_existing_r3
from lab.traffic_research import run


def research_readiness(asset, dataset_path):
    """Read-only preflight: no client, store construction, authorization or run."""
    from lab.research_coverage import DEFAULT_REQUIREMENTS, historical_fit_groups, transfer_capacity
    allocation = read_json(asset / "continuous-authorization.json")
    ledger = Path(allocation["ledger"]).resolve()
    if not ledger.is_relative_to(ROOT / ".runtime") or not ledger.is_file():
        raise ValueError("Original authorized ledger must exist under Stage2 .runtime")
    with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
        maximum, reserved, attempts, used = db.execute(
            "SELECT max_attempts,max_units,attempts,units FROM budget WHERE singleton=1").fetchone()
    data = read_json(dataset_path, max_bytes=32 * 1024**2)
    integration = data["integration"]
    names = read_json(integration["research_manifest"])
    selection = read_json(integration["eval_manifest"])
    history = historical_fit_groups(asset.parent, asset.parent / "fresh-round-not-started")
    capacity = transfer_capacity(names, selection, history, DEFAULT_REQUIREMENTS)
    remaining = min(maximum, allocation["attempt_ceiling"]) - attempts
    return {
        "state": "ready_for_new_authorization" if capacity["sufficient"] else "fresh_transfer_pool_insufficient",
        "api_calls": 0, "authorization_changed": False,
        "authorized_calls_remaining": max(0, remaining),
        "full_round_attempts": 48, "complete_round_budget_available": remaining >= 48,
        "global_attempts_used": attempts, "global_reserved_usd": used / 1000000,
        "reserved_usd_note": "Precharged ceiling, not actual billed cost.",
        "research_images": len(names), "research_requirements": DEFAULT_REQUIREMENTS,
        "transfer_capacity": capacity,
        "note": "Keep W000..W037 and the ledger. New paid research requires user authorization; Validation remains sealed.",
    }


def host_method_validation(asset, round_root, result, dataset_path, device):
    """Once per completed method: Research1024 -> sealed Validation -> full dev.

    No sample-level validation data or feedback enters an in-progress Astra session.
    No model is activated automatically.
    """
    target = round_root / "host-method-validation.json"
    if target.exists():
        return read_json(target)
    from adapters.yolo26 import Yolo26Adapter
    from lab import business
    data = read_json(dataset_path, max_bytes=32 * 1024**2)
    progress = result.get("research_coverage")
    if progress and progress.get("requirements") and not progress.get(
            "coverage_requirements_satisfied", progress.get("complete", False)):
        value = {"state": "research_learning_incomplete", "validation_evaluations": 0,
                 "activated": False, "missing": progress["missing"],
                 "note": "Fast-subset gains cannot replace multi-sample/layer learning and method transfer."}
        atomic_json(target, value, create=True)
        return value
    integration = data["integration"]
    fast_base = read_json(integration["eval_baseline"])["business"]
    candidates = [row for row in result["evaluations"]
                  if row.get("business", {}).get("f1", 0) > fast_base["f1"]
                  and row["business"]["precision"] >= fast_base["precision"]
                  and row["business"]["recall"] >= fast_base["recall"]]
    if not candidates:
        value = {"state": "no_research_candidate_passed", "validation_evaluations": 0,
                 "note": "No independent validation or full-dev evaluation spent on failed fast candidates."}
        atomic_json(target, value, create=True)
        return value
    best = max(candidates, key=lambda row: (row["business"]["f1"], row["version"]))
    adapter = Yolo26Adapter(ROOT.parent / "checkpoint/last.pt",
                            registry_root=asset / "registry")
    directory = round_root / "host-method-validation"
    directory.mkdir(exist_ok=True)
    weights = directory / (best["version"] + ".pt")
    if not weights.exists():
        adapter.export(adapter.read(best["version"]), weights)
    value = {"version": best["version"], "state": "research_check", "sets": {},
             "validation_evaluations": 0, "activated": False}
    setup = read_json(data["stage1_setup"])
    specifications = [
        ("research1024", integration["research_manifest"], integration["research_baseline"]),
        ("validation1024", integration["validation_manifest"], integration["validation_baseline"]),
        ("development8381", setup["development_manifest"], setup["report"]),
    ]
    for name, manifest, baseline_path in specifications:
        raw = directory / (name + "-raw.jsonl")
        # Actual inference remains GPU, fixed FP32 and frozen business rules.
        observed = adapter.evaluate(weights, limit=0, manifest=Path(manifest),
                                    save_raw_predictions=raw, timeout=1800)
        names = read_json(manifest)
        metrics = business.analyze_cache(
            raw, adapter.labels_dir(), read_json(integration["profile"]), names, device=device)["business"]
        if name == "development8381":
            baseline = read_json(baseline_path, max_bytes=32 * 1024**2)["aggregate"]["business"]
        else:
            baseline = read_json(baseline_path)["business"]
        summary = {key: metrics[key] for key in ("precision", "recall", "f1", "tp", "fp", "fn")}
        passed = (metrics["precision"] >= baseline["precision"]
                  and metrics["recall"] >= baseline["recall"] and metrics["f1"] > baseline["f1"])
        value["sets"][name] = {"metrics": summary, "passed": passed,
                              "manifest_sha256": sha256_file(manifest), "images": len(names),
                              "weights_sha256": observed["weights_sha256"]}
        if name == "validation1024":
            value["validation_evaluations"] += 1
        atomic_json(target, value)
        if not passed:
            value["state"] = name + "_failed"
            break
    else:
        value["state"] = "full_development_improved_not_independent_holdout"
    atomic_json(target, value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Read remaining authorization and real new-problem capacity, without writes/API calls.")
    parser.add_argument("--authorize-existing-ledger", action="store_true")
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--asset-session", default="traffic-w000-01")
    parser.add_argument("--after-cleanup", action="store_true",
                        help="New research1024 task inside original remaining authorization, never resume giant history.")
    parser.add_argument("--research-set-setup", type=Path,
                        default=ROOT / "splits/traffic-research-1024-v1/manifest.json")
    parser.add_argument("--stage1-setup", type=Path,
                        default=ROOT.parent / "stage-1/business-traffic-w000-gpubound/setup.json")
    args = parser.parse_args()
    if not args.live and not args.prepare_only and not args.preflight_only:
        parser.error("Use --live, --prepare-only or --preflight-only")
    asset = ROOT / "traffic-research" / args.asset_session
    if args.asset_session != "traffic-w000-01":
        parser.error("This authorized continuation is bound to traffic-w000-01")
    if args.preflight_only:
        print(json.dumps(research_readiness(asset, args.research_set_setup), ensure_ascii=False, indent=2))
        return
    with (asset / "continuous.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute(args, asset)


def execute(args, asset):
    from lab.gpu_environment import ensure_compatible_cudnn
    ensure_compatible_cudnn()
    settings = load_settings(ROOT / "configs/api_traffic_continuous.yaml")
    ledger = settings.state_dir / settings.backend / "requests.sqlite3"
    # Read the frozen original limits before constructing a store with new limits.
    with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
        old = db.execute("SELECT max_attempts,max_units,attempts,units FROM budget WHERE singleton=1").fetchone()
    if old[:2] != (500, 700000000):
        if not args.authorize_existing_ledger or old[:2] != (500, 500000000):
            raise ValueError("Existing ledger requires explicit approved amendment, never reset")
        store = RequestStore(ledger, max_attempts=old[0], max_reserved_units=old[1])
        store.authorize_budget(
            max_attempts=500, max_reserved_units=700000000,
            reason="User explicitly approved <=100 new calls, <=$2/call, original $700 reservations; no reset.")
    client = AstraClient(settings)
    budget = client.store.snapshot()
    authorization = asset / "continuous-authorization.json"
    if authorization.exists():
        allocation = read_json(authorization)
    else:
        allocation = {
            "start_attempts": budget["attempts"], "attempt_ceiling": budget["attempts"] + 100,
            "max_new_attempts": 100, "max_call_usd": 2, "global_max_attempts": 500,
            "global_max_reserved_usd": 700, "ledger": str(ledger),
            "rounds": [{"id": "traffic-conv-02", "successful_decisions": 48, "max_decisions": 54},
                       {"id": "traffic-learn-03", "successful_decisions": 40, "max_decisions": 46}],
        }
        if allocation["attempt_ceiling"] > budget["max_attempts"]:
            raise ValueError("Insufficient remaining global attempts for approved continuation")
        atomic_json(authorization, allocation, create=True)
    if (allocation["ledger"] != str(ledger) or allocation["max_new_attempts"] != 100
            or allocation["global_max_reserved_usd"] != 700):
        raise ValueError("Continuation authorization changed")
    # Upgrade existing registrations to include their original verified source;
    # retain old IDs/manifests and register successors with explicit lineage.
    programs = DataProgramStore(asset / "experience/data_programs.sqlite3")
    for program in programs.list(limit=200):
        if program["source_available"]:
            continue
        if any(item.get("parent_id") == program["id"] and item.get("source_available")
               for item in programs.list(limit=200)):
            continue
        job = Path(program["root"]).parent
        programs.register(job_dir=job, name=program["name"] + "_with_source",
                          description=program["description"], author=program["author"],
                          parent_id=program["id"], version_label="source-preserved")
    feedback = close_existing_r3(asset, args.stage1_setup, device=args.device)
    print(json.dumps({"deterministic_r3": feedback["comparisons"], "api_calls": 0}), flush=True)
    previous = args.asset_session
    results = []
    rounds = allocation["rounds"]
    if args.after_cleanup:
        cleanup = ROOT.parent.parent / "rsi-yolo-cleanup-20261206/completed.json"
        if not cleanup.is_file() or not read_json(cleanup).get("protected_files_unchanged"):
            raise ValueError("Protected cleanup acceptance is required before research")
        remaining = allocation["attempt_ceiling"] - budget["attempts"]
        if remaining < 1:
            raise ValueError("Original authorized call budget is exhausted")
        previous = "traffic-conv-02"
        rounds = [{"id": "traffic-research-04", "successful_decisions": 40, "max_decisions": 48}]
        # Do not increase the original authorization. Same round contract on restart.
        if remaining < rounds[0]["max_decisions"] and not (
                ROOT / "traffic-research/traffic-research-04/session.json").exists():
            raise ValueError("Not enough remaining original calls for this complete new task")
    for index, round_info in enumerate(rounds):
        round_root = ROOT / "traffic-research" / round_info["id"]
        status_path = round_root / "status.json"
        if status_path.exists():
            saved = read_json(status_path, max_bytes=32 * 1024**2)
            if saved["state"] in {"decision_budget_finished", "round_success_budget_finished",
                                  "astra_concluded"}:
                results.append(saved)
                previous = round_info["id"]
                continue
        options = SimpleNamespace(
            session_id=round_info["id"], asset_session=args.asset_session, inherit_from=previous,
            stage1_setup=args.stage1_setup, device=args.device, api_config=ROOT / "configs/api_traffic_continuous.yaml",
            goal_file=ROOT / "prompts" / ("traffic_subset_round.md" if args.after_cleanup else
                                        "traffic_conv_round.md" if index == 0 else "traffic_learn_round.md"),
            handoff_file=asset / "r3-feedback.json", decisions=round_info["max_decisions"],
            success_budget=round_info["successful_decisions"], steps=None, max_seconds=10800,
            prepare_only=args.prepare_only, live=args.live, status=False,
            forward_budget=160 if index == 0 else 120, evaluation_budget=40 if index == 0 else 24,
            candidate_budget=64 if index == 0 else 48, program_budget=60, recovery_limit=3,
            api_attempt_ceiling=allocation["attempt_ceiling"],
            require_conv_regions=index == 0, freeze_head=True,
            require_broad_research=args.after_cleanup,
            research_set_setup=args.research_set_setup if args.after_cleanup else None,
        )
        result = run(options)
        if args.prepare_only:
            break
        results.append(result)
        atomic_json(asset / ("after-cleanup-results.json" if args.after_cleanup else "continuous-results.json"), {
            "authorization": allocation,
            "rounds": [{k: item[k] for k in
                       ("session_id", "state", "decisions", "budget", "api_cost_usd", "token_usage")}
                      for item in results],
            "api_budget": client.store.snapshot(),
        })
        if result["state"] not in {
                "astra_concluded", "round_success_budget_finished", "decision_budget_finished"}:
            print(json.dumps({"stop": result["state"], "error": result["error"]}), flush=True)
            break
        if args.after_cleanup:
            feedback = host_method_validation(asset, round_root, result,
                                              args.research_set_setup, args.device)
            print(json.dumps({"method_validation": feedback}, ensure_ascii=False), flush=True)
        previous = round_info["id"]


if __name__ == "__main__":
    main()
