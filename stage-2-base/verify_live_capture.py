#!/usr/bin/env python
"""Verify GPU-capture -> CPU-sandbox transport, without a weight intervention."""

import argparse
import json
import os
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    if not args.device.startswith("cuda:"):
        parser.error("Use a CUDA GPU; no CPU fallback")
    os.environ["RSI_DEVICE"] = args.device
    from adapters.yolo26 import Yolo26Adapter
    from kernel.common import atomic_json, read_json
    from lab.captures import CaptureStore
    from lab.sandbox import LabSandbox
    from lab.workspace import ResearchWorkspace

    name = read_json(ROOT / "splits" / "proposal.json")["splits"]["development"][0]
    image = ROOT.parent / "datasets" / "images" / "val_coco_part_4" / name
    directory = ROOT / ".runtime" / "traffic-capture-check" / ("check-" + secrets.token_hex(4))
    directory.mkdir(parents=True, mode=0o700)
    adapter = Yolo26Adapter(
        ROOT.parent / "checkpoint" / "last.pt",
        expected_sha256="7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2",
        registry_root=directory / "registry",
    )
    store = CaptureStore(directory / "captures", [image])
    workspace = ResearchWorkspace(
        adapter, root=directory / "workspace", images=[image],
        sandbox=LabSandbox(directory / "sandbox"), capture_store=store,
    )
    capture = workspace.forward_capture({
        "version": "W000", "image": name, "capture": ["model.4", "model.16"],
        "mode": "raw",
    })
    capture_id = capture["capture_artifacts"]["capture_id"]
    program = '''import sys, json, hashlib
sys.path.insert(0, "/research")
from lab_api import list_captures, load_capture
rows = []
for capture in list_captures():
    for file in capture["files"]:
        x = load_capture(capture["id"], file["name"])
        rows.append({"name": file["name"], "shape": list(x.shape),
                     "dtype": str(x.dtype), "elements": x.numel(),
                     "raw_sha256": hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()})
print(json.dumps({"capture_count": len(list_captures()), "loaded": rows,
                  "note": "transport-only; no model weights changed"}))
'''
    result = workspace.run_research_program({
        "version": "W000", "code": program, "capture_ids": [capture_id], "timeout": 120,
    })
    report = {"device": args.device, "image": name, "capture_id": capture_id,
              "capture": capture, "program": result, "path": str(directory),
              "note": "GPU/CPU numerical transport only; not an Astra intervention/learning result."}
    atomic_json(ROOT / "diagnostics" / "traffic-capture-check.json", report)
    print(json.dumps({"device": args.device, "program_exit": result["exit_code"],
                      "stdout": result["stdout"], "path": str(directory)}, ensure_ascii=False))
    if result["exit_code"] != 0:
        raise RuntimeError("Real GPU -> sandbox capture transport check failed")


if __name__ == "__main__":
    main()
