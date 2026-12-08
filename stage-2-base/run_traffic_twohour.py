#!/usr/bin/env python
"""Small detached runner over existing ResearchSession; no scientific agent here."""
import argparse
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from agent.session import atomic
from astra_api.config import load_settings
from astra_api.config import dollars_to_micro
from astra_api.errors import APIError
from astra_api.store import RequestStore

RUNTIME = ROOT / ".runtime" / "traffic-twohour"
CONFIG = ROOT / "configs/api_traffic_learning_09.yaml"


def research_settings(config, *, offline=False):
    settings = load_settings(config, mode="mock" if offline else None)
    validate_research_settings(settings, offline=offline)
    if not offline:
        store = RequestStore.open_existing(settings.state_dir / "ducc_cli/requests.sqlite3")
        settings = replace(settings, max_calls=store.limits[0],
                           max_reserved_cost_microusd=store.limits[1])
    return settings


def validate_research_settings(settings, *, offline=False):
    if not offline and settings.backend != "ducc_cli":
        raise ValueError("Main research requires the real ducc_cli backend; no mock fallback")
    if (settings.model != "gpt-6.2-astra" or settings.effort != "max"
            or settings.model_alias != "astra-max"):
        raise ValueError("Main research requires Astra Max (gpt-6.2-astra / max); no fallback")
    if (settings.state_dir != ROOT / ".runtime/api-rsi-v1"
            or dollars_to_micro(settings.max_budget_usd_per_call) != 2000000
            or settings.max_attempts_per_request != 1):
        raise ValueError("Main research must retain the shared ledger, $2 call reserve and no retries")
    return settings


def recover_interrupted_request(store):
    path = ROOT / "traffic-research/traffic-learning-05/session.json"
    with (path.parent / "run.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Same session lock used by ResearchSession.
        with path.with_suffix(path.suffix + ".lock").open("a+b") as session_lock:
            fcntl.flock(session_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = json.loads(path.read_text())
            pending = state.get("pending")
            if not pending:
                status_path = path.parent / "status.json"
                status = json.loads(status_path.read_text())
                status.update(state="stopped_after_interruption", pending=False,
                              decisions=state["decisions"])
                atomic(status_path, status)
                return
            if pending.get("response") or any(
                    row["status"] != "done" for row in state["tools"].values()):
                raise RuntimeError("Saved response/uncertain tool needs explicit result reconciliation; never replay")
            request_id = pending["request_id"]
            error = APIError("operator_interrupted_unknown",
                             "Host interrupted with no saved response; cost retained, request never resent.")
            # finish() changes only a pending request and cannot overwrite a done result.
            with store.transaction() as db:
                row = db.execute("SELECT status FROM requests WHERE id=?", (request_id,)).fetchone()
            if row is None or row[0] not in {"pending", "failed"}:
                raise RuntimeError("Request has a completed result: recover that result before starting")
            store.finish(request_id, error=error)
            state["events"].append({"kind": "decision_abandoned",
                                    "request_id": request_id, "error": error.public()})
            state["abandoned"] += 1
            state["pending"] = None
            state["messages"].append({"role": "user", "content":
                "中断请求未保存响应，已明确关闭为未知失败，费用与调用保留，不重发。"
                "工具无待裁决调用；已有实验保留，下一轮继承源码与真实反馈。"})
            atomic(path, state)
            status_path = path.parent / "status.json"
            status = json.loads(status_path.read_text())
            status.update(state="stopped_after_interruption", pending=False,
                          decisions=state["decisions"])
            atomic(status_path, status)
            atomic(RUNTIME / "interruption-reconciliation.json", {
                "request_id": request_id, "resolution": "unknown_no_replay",
                "attempts_retained": True, "tools_replayed": 0, "api_calls": 0})


def supervise(args):
    if not args.single_round or not (args.live or args.offline_acceptance):
        raise ValueError("A fresh single-round ID and explicit --live or offline acceptance are required")
    with (RUNTIME / "supervisor.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = research_settings(CONFIG, offline=args.offline_acceptance)
        if args.offline_acceptance:
            from diagnostics.traffic_wire_acceptance import ReadOnlyLedger
            store = ReadOnlyLedger(settings.state_dir / "ducc_cli/requests.sqlite3")
        else:
            store = RequestStore.open_existing(settings.state_dir / "ducc_cli/requests.sqlite3")
            allocation = store.round_allocation(args.single_round)
            if allocation["resources"] != round_resources(args):
                raise ValueError("Frozen round resources changed")
        previous = args.inherit_from
        rounds = [args.single_round]
        for session_id in rounds:
            snapshot = store.snapshot()
            remaining = min(settings.max_calls - snapshot["attempts"],
                            (snapshot["max_reserved_units"] - snapshot["reserved_units"])
                            // dollars_to_micro(settings.max_budget_usd_per_call))
            if not args.offline_acceptance:
                remaining = min(
                    remaining, allocation["attempt_ceiling"] - snapshot["attempts"],
                    (allocation["reserved_ceiling"] - snapshot["reserved_units"])
                    // dollars_to_micro(settings.max_budget_usd_per_call))
            if remaining < 1:
                break
            run_root = ROOT / "traffic-research" / session_id
            if (run_root / "session.json").exists() and not (args.offline_acceptance and args.resume):
                raise RuntimeError("Existing round requires explicit recovery; supervisor never blindly replays")
            decisions = min(args.decisions if args.single_round else 32, remaining)
            command = [
                sys.executable, "-u", str(ROOT / "run_research_smoke.py"),
                "--offline-acceptance" if args.offline_acceptance else "--live",
                "--session-id", session_id, "--asset-session", "traffic-w000-01",
                "--inherit-from", previous, "--stage1-setup",
                str(ROOT.parent / "stage-1/business-traffic-w000-gpubound/setup.json"),
                "--api-config", str(CONFIG), "--goal-file", str(args.goal_file),
                "--decisions", str(decisions), "--max-seconds", str(args.max_seconds),
                "--closing-reserve", str(args.closing_reserve),
                "--api-attempt-ceiling", str(settings.max_calls if args.offline_acceptance
                                             else allocation["attempt_ceiling"]),
                "--forward-budget", str(args.forward_budget),
                "--evaluation-budget", str(args.evaluation_budget),
                "--candidate-budget", str(args.candidate_budget),
                "--program-budget", str(args.program_budget), "--recovery-limit", "3",
                "--focused-round", "--open-layer-exploration", "--device", "cuda:3"]
            if getattr(args, "task_driven", False):
                command.append("--task-driven")
            else:
                command.extend(["--research-set-setup", str(ROOT / "splits/traffic-research-1024-v1/manifest.json")])
            if not args.offline_acceptance:
                command.extend(["--api-reserved-ceiling", str(allocation["reserved_ceiling"])])
            if args.steps is not None:
                command.extend(["--steps", str(args.steps)])
            with (RUNTIME / f"{session_id}.log").open("a") as output:
                child = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
                while True:
                    atomic(RUNTIME / "heartbeat.json", {
                        "supervisor_pid": os.getpid(), "child_pid": child.pid,
                        "session_id": session_id, "updated_at": time.time(),
                        "budget": store.snapshot(), "state": "running"})
                    try:
                        code = child.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            if code:
                raise RuntimeError(f"{session_id} exited {code}; saved state retained, no automatic replay")
            status = json.loads((run_root / "status.json").read_text())
            atomic(RUNTIME / f"{session_id}-summary.json", status)
            report = json.loads((run_root / "round-report.json").read_text())
            if not report["within_wall_limit"]:
                break
            if status["state"] == "blocked" or status.get("pending"):
                break
            previous = session_id
        atomic(RUNTIME / "heartbeat.json", {
            "supervisor_pid": os.getpid(), "state": "safely_stopped",
            "updated_at": time.time(), "budget": store.snapshot()})


def round_resources(args):
    return {name: getattr(args, name) for name in (
        "decisions", "max_seconds", "closing_reserve", "forward_budget",
        "evaluation_budget", "candidate_budget", "program_budget")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervise", action="store_true")
    parser.add_argument("--single-round", required=True)
    parser.add_argument("--live", action="store_true", help="Run real paid research under recorded authorization.")
    parser.add_argument("--authorize-new-round", action="store_true",
                        help="Explicitly allocate this round once on the historical ledger.")
    parser.add_argument("--round-api-calls", type=int, default=120)
    parser.add_argument("--round-max-reserved-usd", default="240")
    parser.add_argument("--inherit-from", default=None)
    parser.add_argument("--legacy-research", action="store_true", help="Explicitly opt in to the old mechanism protocol.")
    parser.add_argument("--api-config", type=Path, default=CONFIG)
    parser.add_argument("--goal-file", type=Path, default=None)
    parser.add_argument("--decisions", type=int, default=120)
    parser.add_argument("--max-seconds", type=int, default=7200)
    parser.add_argument("--closing-reserve", type=int, default=None)
    parser.add_argument("--forward-budget", type=int, default=160)
    parser.add_argument("--evaluation-budget", type=int, default=48)
    parser.add_argument("--candidate-budget", type=int, default=48)
    parser.add_argument("--program-budget", type=int, default=200)
    parser.add_argument("--offline-acceptance", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    args.task_driven = args.live and not args.legacy_research
    if args.goal_file is None:
        args.goal_file = ROOT / "prompts" / ("traffic_task_evolution.md" if args.task_driven else "traffic_astra_round15.md")
    if args.inherit_from is None:
        args.inherit_from = "traffic-astra-15" if args.task_driven else "traffic-sol-14"
    if args.closing_reserve is None:
        args.closing_reserve = min(2400, max(300, args.max_seconds // 3)) if args.task_driven else 900
    if args.live == args.offline_acceptance:
        parser.error("Choose exactly one of --live or --offline-acceptance; configuration changes do not start research")
    if args.offline_acceptance and (not args.single_round or args.decisions != 13):
        parser.error("Offline acceptance requires --single-round and --decisions 13")
    if args.resume and not args.offline_acceptance:
        parser.error("--resume is only for the zero-paid acceptance run")
    if args.authorize_new_round and not args.live:
        parser.error("--authorize-new-round requires --live")
    if (any(value < 1 for value in round_resources(args).values())
            or args.round_api_calls < args.decisions
            or args.closing_reserve >= args.max_seconds
            or dollars_to_micro(args.round_max_reserved_usd) < args.round_api_calls * 2000000):
        parser.error("Invalid round resources or insufficient worst-case API allocation")
    global RUNTIME
    # Keep old logs and allocations immutable; each new one-round launch has its own folder.
    if args.single_round:
        if not args.single_round.replace("-", "").isalnum():
            raise ValueError("Invalid single-round id")
        RUNTIME = RUNTIME / args.single_round
    globals()["CONFIG"] = args.api_config.resolve()
    settings = research_settings(CONFIG, offline=args.offline_acceptance)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if args.supervise:
        supervise(args)
        return
    if args.live:
        run_root = ROOT / "traffic-research" / args.single_round
        if run_root.exists():
            raise RuntimeError("Round already exists; no new allocation or blind replay on restart")
        if not args.goal_file.is_file():
            raise ValueError("Research goal file is missing")
        store = RequestStore.open_existing(settings.state_dir / "ducc_cli/requests.sqlite3")
        with (RUNTIME / "allocation.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.authorize_new_round:
                allocation = store.authorize_round(
                    args.single_round, calls=args.round_api_calls,
                    reserved_units=dollars_to_micro(args.round_max_reserved_usd),
                    resources=round_resources(args),
                    reason="Explicit user authorization: new complete Astra round; preserve history; no auto-renewal.")
            else:
                allocation = store.round_allocation(args.single_round)
            if (allocation["resources"] != round_resources(args)
                    or allocation["calls"] != args.round_api_calls
                    or allocation["reserved_units"] != dollars_to_micro(args.round_max_reserved_usd)):
                raise ValueError("Frozen round authorization changed")
            atomic(RUNTIME / "round-authorization.json", allocation)
    heartbeat = RUNTIME / "heartbeat.json"
    if heartbeat.exists():
        saved = json.loads(heartbeat.read_text())
        if saved.get("state") == "running":
            try:
                os.kill(saved["supervisor_pid"], 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError("Supervisor already alive")
    with (RUNTIME / "supervisor.log").open("a") as output:
        child = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--supervise"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True)
    atomic(RUNTIME / "launch.json", {
        "pid": child.pid, "launched_at": time.time(), "api_config": str(CONFIG),
        "max_rounds": 1 if args.single_round else 3,
        "round_wall_seconds": args.max_seconds, "closing_reserve_seconds": args.closing_reserve,
        "additional_budget_authorized": bool(args.authorize_new_round),
        "round_authorization": allocation if args.live else None})
    print(json.dumps({"supervisor_pid": child.pid, "logs": str(RUNTIME),
                      "detached": True, "budget_reset": False}))


if __name__ == "__main__":
    main()
