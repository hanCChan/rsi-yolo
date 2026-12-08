"""API-path probes T1-T6 for the DM-RSI G3 context diagnosis.

This script never executes a host research tool.  It only sends messages and
records the CLI-reported prompt tokens, context window and structured result.
The historical G3 failure request was not persisted byte-for-byte; T3 rebuilds
the closest available request from the durable transcript and says so in the
result.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import sys
import time

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import dm_rsi  # noqa: E402
import rsi_v1  # noqa: E402
from agent.session import ResearchSession, tool_declarations  # noqa: E402
from astra_api import APIError  # noqa: E402
from prompts import load as load_prompt  # noqa: E402


def _role_assets(role):
    config = dm_rsi.load_dm_config()
    pilot = rsi_v1.load_pilot(config)
    context = dm_rsi.DMContext(config, pilot)
    plan = context.plan or dm_rsi.bootstrap_plan(config)
    context.set_plan(plan)
    track = context.track_for(role)
    target = track["target"]
    workspace = rsi_v1.workspace_for(
        role, context.adapter(), context, target, data_view=track.get("_view_spec"),
        runtime_root=dm_rsi.DM_RUNTIME, data_programs=context.data_programs,
        provenance={"dm_generation": context.generation, "expert": role,
                    "track": track["id"], "target": target, "probe": True},
        prediction_author=f"Astra-{role}")
    tools = dm_rsi.expert_tools(role, workspace, context)
    return context, workspace, tools, tool_declarations(tools)


def _call(client, messages, tools, label):
    request_id = f"probe-{label}-{secrets.token_hex(4)}"
    started = time.time()
    try:
        response = client.chat(messages, request_id=request_id, tools=tools)
        message = response["choices"][0]["message"]
        return {
            "ok": True, "label": label, "request_id": request_id,
            "elapsed_seconds": time.time() - started,
            "usage": response.get("usage"),
            "rsi": {key: response.get("rsi", {}).get(key) for key in
                    ("prompt_bytes", "context_window", "max_output_tokens",
                     "num_turns", "duration_ms", "total_cost_usd", "mode")},
            "content": (message.get("content") or "")[:500],
            "tool_calls": len(message.get("tool_calls") or []),
        }
    except APIError as error:
        return {"ok": False, "label": label, "request_id": request_id,
                "elapsed_seconds": time.time() - started,
                "error": error.public()}
    except Exception as error:
        return {"ok": False, "label": label, "request_id": request_id,
                "elapsed_seconds": time.time() - started,
                "error": {"code": "probe_failed", "message": str(error)[:500]}}


def _legacy_state(role):
    path = dm_rsi.DM_RUNTIME / "sessions" / f"dm-v2-g3-{role}.json"
    if not path.is_file():
        raise SystemExit(f"missing historical session: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _t3_messages(client, role, tools, context, workspace, legacy):
    path = BASE / ".runtime" / "probe" / "sessions" / f"probe-g3-{role}-t3.json"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        path.unlink()
    session = ResearchSession(
        path, client, session_id=f"probe-g3-{role}-t3",
        messages=legacy["messages"], tools=tools, max_decisions=1,
        context_mode="compact", recent_messages=200,
        max_tool_message_bytes=262144, max_assistant_message_bytes=262144,
        max_state_message_bytes=1048576,
        context_provider=lambda: {
            "legacy_full_board": dm_rsi.collaboration_board(context),
            "workspace": workspace.context_state(),
            "working_state": dm_rsi.read_working_state(context, role),
        },
    )
    return session.build_context()["messages"]


def _t4_messages(client, role, tools, context, workspace, legacy):
    board = dm_rsi.compact_collaboration_board(context)
    track = context.track_for(role)
    board["your_role"] = role
    board["your_track"] = {"id": track["id"], "target": track["target"],
                           "focus": track["focus"], "mode": track.get("mode", "A")}
    board["last_public_content"] = dm_rsi.last_public_content(context, role)
    template = load_prompt(
        f"dm_{ {'D': 'data', 'U': 'mechanism', 'E': 'editor', 'V': 'critic'}[role] }")["text"]
    prompt = template + (
        "\n## Continuation\n\n"
        "This is a compressed continuation after a context-window failure. "
        "The original transcript remains on disk and is readable with "
        "read_transcript. Do not re-verify established facts unless new evidence "
        "requires it.\n\n## Host collaboration board\n\n```json\n"
        + json.dumps(board, ensure_ascii=False, indent=1) + "\n```\n"
    )
    path = BASE / ".runtime" / "probe" / "sessions" / f"probe-g3-{role}-t4.json"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        path.unlink()
    messages = [
        {"role": "system", "content": load_prompt("rsi_research_system")["text"]},
        {"role": "user", "content": prompt},
    ] + legacy["messages"][-4:]
    session = ResearchSession(
        path, client, session_id=f"probe-g3-{role}-t4",
        messages=messages, tools=tools, max_decisions=1,
        context_mode="compact", recent_messages=4,
        max_tool_message_bytes=4000, max_assistant_message_bytes=4000,
        context_provider=lambda role=role, workspace=workspace:
            dm_rsi.domain_context(context, role, workspace),
    )
    return session.build_context()["messages"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", default="D", choices=list(dm_rsi.EXPERTS))
    parser.add_argument("--stages", default="t1,t2,t4",
                        help="comma list: t1,t2,t3,t4,t5,t6")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    stages = [item.strip().lower() for item in args.stages.split(",") if item.strip()]
    os.environ.setdefault("RSI_DUCC_USERNAME", "hanchengcheng01")

    print("[probe] building role assets", file=sys.stderr, flush=True)
    context, workspace, tools, declarations = _role_assets(args.role)
    print("[probe] role assets ready", file=sys.stderr, flush=True)
    client = rsi_v1.rsi_client()
    legacy = _legacy_state(args.role) if any(s in stages for s in ("t3", "t4", "t5", "t6")) else None
    system = load_prompt("rsi_research_system")["text"]
    results = {}

    if "t1" in stages:
        results["t1"] = _call(
            client, [{"role": "user", "content": "Reply with exactly: OK"}],
            None, "t1")
    if "t2" in stages:
        results["t2"] = _call(
            client, [{"role": "system", "content": system},
                     {"role": "user", "content": (
                         "Return content 'OK' and an empty tool_calls array. "
                         "Do not call any tool.")}],
            declarations, "t2")
    if "t3" in stages:
        messages = _t3_messages(client, args.role, tools, context, workspace, legacy)
        results["t3"] = _call(client, messages, declarations, "t3")
        results["t3"]["note"] = ("Reconstructed from the durable G3 transcript plus "
                                 "a reconstructed full board; not byte-identical to "
                                 "the lost request.")
    if "t4" in stages:
        messages = _t4_messages(client, args.role, tools, context, workspace, legacy)
        results["t4"] = _call(client, messages, declarations, "t4")
    if "t5" in stages or "t6" in stages:
        messages = _t4_messages(client, args.role, tools, context, workspace, legacy)
        if "t5" in stages:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(_call, client, messages, declarations, "t5")
                           for _ in range(2)]
                results["t5"] = [future.result() for future in futures]
        if "t6" in stages:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(_call, client, messages, declarations, "t6")
                           for _ in range(4)]
                results["t6"] = [future.result() for future in futures]

    output = Path(args.output) if args.output else (
        BASE / "dm-rsi" / "diagnostics" /
        f"api-probe-{time.strftime('%Y%m%d_%H%M%S')}-{args.role}.json")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = {"role": args.role, "stages": stages, "results": results,
               "circuit": client.info().get("circuit")}
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\nsaved {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
