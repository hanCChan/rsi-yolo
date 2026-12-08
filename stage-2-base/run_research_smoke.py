#!/usr/bin/env python
"""One bounded real-Astra research smoke.

It exposes only host-registered tools over the real model. It does not start a
long autonomous run and does not prescribe which tensor Astra must edit.
"""

import argparse
import json
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from lab.gpu_environment import ensure_compatible_cudnn
if __name__ == "__main__":
    ensure_compatible_cudnn()

from adapters.yolo26 import Yolo26Adapter  # noqa: E402
from agent.session import ResearchSession  # noqa: E402
from astra_api import AstraClient  # noqa: E402
from lab.config import load as load_experiment  # noqa: E402
from lab.sandbox import LabSandbox  # noqa: E402
from lab.workspace import ResearchWorkspace  # noqa: E402
import prompts  # noqa: E402

SOURCE = ROOT.parent / "checkpoint" / "last.pt"
SOURCE_SHA = "7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2"
IMAGES = ROOT.parent / "datasets" / "images" / "val_coco_part_4"
BASELINE = "Precision 0.749549, Recall 0.862844 on 13,356 images (Stage-1, GPU)"


def main(*, client_factory=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Required: consumes real Astra calls.")
    parser.add_argument("--decisions", type=int, default=12)
    parser.add_argument("--limit", type=int, default=32, help="Images per evaluation.")
    parser.add_argument("--images", type=int, default=12, help="Approved research image pool.")
    parser.add_argument("--evidence", type=int, default=12,
                        help="Images with GT/prediction evidence; 0 disables.")
    parser.add_argument("--stage1-setup", type=Path,
                        help="Single-subject traffic research from verified business Stage-1 data.")
    parser.add_argument("--session-id", default="traffic-w000-01")
    parser.add_argument("--api-config", type=Path, default=ROOT / "configs" / "api_traffic_learning_09.yaml")
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--steps", type=int, help="Decisions this invocation; total is --decisions.")
    parser.add_argument("--max-seconds", type=int, default=3600)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Prepare traffic inputs without a real Astra call.")
    parser.add_argument("--offline-acceptance", action="store_true",
                        help="Zero-paid deterministic client; real traffic initialization and Session dispatch.")
    parser.add_argument("--status", action="store_true", help="Read saved traffic status.")
    parser.add_argument("--asset-session", help="Inherit W/K/P/D from this traffic session, not its transcript.")
    parser.add_argument("--inherit-from", help="Prior completed round for a compact handoff.")
    parser.add_argument("--goal-file", type=Path, help="Fixed round research objective, not an editing algorithm.")
    parser.add_argument("--handoff-file", type=Path, help="Verified deterministic feedback for the new round.")
    parser.add_argument("--forward-budget", type=int, default=160)
    parser.add_argument("--evaluation-budget", type=int, default=80)
    parser.add_argument("--candidate-budget", type=int, default=100)
    parser.add_argument("--program-budget", type=int, default=60)
    parser.add_argument("--recovery-limit", type=int, default=3,
                        help="Bound recoverable model failures within this round's decision budget.")
    parser.add_argument("--api-attempt-ceiling", type=int,
                        help="Absolute project attempt ceiling on the unchanged shared ledger.")
    parser.add_argument("--api-reserved-ceiling", type=int,
                        help="Frozen absolute micro-USD reservation ceiling for this authorized round.")
    parser.add_argument("--success-budget", type=int,
                        help="Successful model decisions; failed attempts remain charged.")
    parser.add_argument("--require-conv-regions", action="store_true")
    parser.add_argument("--freeze-head", action="store_true")
    parser.add_argument("--research-set-setup", type=Path,
                        help="Frozen research/host-only-validation contract; never expose validation pixels.")
    parser.add_argument("--require-broad-research", action="store_true",
                        help="Enforce multi-sample/layer learning and executable-method transfer, not candidate counts.")
    parser.add_argument("--research-requirements", type=json.loads,
                        help="Optional JSON positive-minimum overrides, frozen for this fresh round.")
    parser.add_argument("--task-driven", action="store_true",
                        help="Optimize business P/R from the full development error atlas.")
    parser.add_argument("--focused-round", action="store_true",
                        help="One focused learning question; coverage is evidence, not a per-round completion gate.")
    parser.add_argument("--open-layer-exploration", action="store_true",
                        help="Fresh-round permission for autonomous Backbone/Neck/Detect edits, without activation.")
    parser.add_argument("--closing-reserve", type=int, default=900,
                        help="Seconds reserved for safe completion and deterministic handoff.")
    args = parser.parse_args()
    if args.stage1_setup or args.status:
        from lab.traffic_research import run as run_traffic
        return run_traffic(args, client_factory=client_factory)
    if not args.live:
        parser.error("--live is required; this calls the real company model")
    args.decisions = max(1, min(args.decisions, 60))
    config = load_experiment()
    runtime = config["runtime"]
    args.images = min(args.images, int(runtime["local_max_images"]))

    names = sorted(path.name for path in IMAGES.iterdir()
                   if path.suffix.lower() in {".jpg", ".jpeg", ".png"})[:max(1, args.images)]
    images = [IMAGES / name for name in names]
    adapter = Yolo26Adapter(SOURCE, expected_sha256=SOURCE_SHA,
                            registry_root=ROOT / ".runtime" / "model" / "registry")
    session_id = "research-" + secrets.token_hex(6)
    workspace_root = ROOT / ".runtime" / "model" / "lab" / session_id
    workspace = ResearchWorkspace(
        adapter, root=workspace_root, images=images, eval_limit=args.limit,
        sandbox=LabSandbox(
            workspace_root / "sandbox",
            timeout=runtime["python_timeout_seconds"],
            memory_bytes=runtime["memory_limit_bytes"],
            file_bytes=runtime["output_limit_bytes"],
        ),
    )
    if args.evidence:
        workspace.build_evidence(limit=min(args.evidence, len(images)))
    research_prompt = prompts.load("research_system")
    task_prompt = prompts.load(
        "task_context", active=adapter.registry().active or "W000",
        baseline=BASELINE, image_count=len(names), images=", ".join(names),
        budget=json.dumps(workspace.budget.snapshot(), ensure_ascii=False),
    )
    client = AstraClient()
    session = ResearchSession(
        ROOT / ".runtime" / "model" / "sessions" / (session_id + ".json"),
        client, session_id=session_id, max_decisions=args.decisions,
        context_mode="compact", recent_messages=12,
        context_provider=workspace.context_state,
        metadata={"research_prompt_sha256": research_prompt["sha256"],
                  "task_prompt_sha256": task_prompt["sha256"]},
        messages=[
            {"role": "system", "content": research_prompt["text"]},
            {"role": "user", "content": task_prompt["text"]},
        ],
        tools=workspace.tools(),
    )
    transcript = []
    try:
        for step in range(args.decisions):
            result = session.advance()
            record = {"step": step + 1, "decisions": result["decisions"]}
            if result.get("rejected"):
                record["rejected"] = result["rejected"]
            elif result["message"] is not None:
                message = result["message"]
                record["content"] = message.get("content")
                record["tool_calls"] = [
                    {"name": call["function"]["name"],
                     "arguments": json.loads(call["function"]["arguments"])}
                    for call in message.get("tool_calls", [])
                ]
                if not record["tool_calls"]:
                    transcript.append(record)
                    break
            transcript.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    except Exception as error:
        transcript.append({"error": type(error).__name__, "message": str(error)})
        print(json.dumps(transcript[-1], ensure_ascii=False), flush=True)
        raise
    finally:
        state = session.snapshot()
        print(json.dumps({
            "session_id": session_id, "decisions": state["decisions"],
            "abandoned": state.get("abandoned", 0),
            "active": adapter.registry().active,
            "budget": workspace.budget.snapshot(),
            "transcript": transcript,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
