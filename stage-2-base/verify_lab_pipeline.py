#!/usr/bin/env python
"""Real lab acceptance: isolated Python math -> exact candidate -> real evaluation."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from adapters.yolo26 import Yolo26Adapter  # noqa: E402
from lab.sandbox import LabSandbox  # noqa: E402
from lab.workspace import ResearchWorkspace  # noqa: E402

SOURCE = ROOT.parent / "checkpoint" / "last.pt"
SOURCE_SHA = "7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2"
IMAGES = ROOT.parent / "datasets" / "images" / "val_coco_part_4"

PROGRAM = '''"""Data-dependent edit chosen by the research program, not the host."""
import sys
sys.path.insert(0, "/research")
import torch
from lab_api import load_state, save_replacements

state = load_state()
name = "param:model.23.one2one_cv3.0.2.bias"
bias = state[name]
mean = float(bias.float().mean())
# The classifier bias is negative; move it toward zero by 2% of its magnitude.
factor = 1.0 - 0.02 * (1.0 if mean < 0 else -1.0)
updated = (bias * factor).to(bias.dtype)
assert torch.isfinite(updated).all()
save_replacements({name: updated})
print("mean", mean, "factor", factor, "saved", name)
'''


def main():
    names = sorted(path.name for path in IMAGES.iterdir()
                   if path.suffix.lower() in {".jpg", ".jpeg", ".png"})[:3]
    images = [IMAGES / name for name in names]
    adapter = Yolo26Adapter(SOURCE, expected_sha256=SOURCE_SHA,
                            registry_root=ROOT / ".runtime" / "model" / "registry")
    workspace = ResearchWorkspace(
        adapter, root=ROOT / ".runtime" / "model" / "lab" / "lab-real",
        images=images, eval_limit=32,
        sandbox=LabSandbox(ROOT / ".runtime" / "model" / "lab" / "lab-real" / "sandbox",
                           timeout=120),
    )
    tools = workspace.tools()
    run = tools["run_research_program"]["handler"]({"code": PROGRAM, "timeout": 120})
    report = {"sandbox": {key: run[key] for key in
                          ("job_id", "exit_code", "timed_out", "seconds", "files",
                           "program_sha256")}, "stdout": run["stdout"]}
    if run["exit_code"] != 0:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1
    candidate = tools["submit_replacements"]["handler"](
        {"parent": "W000", "job_id": run["job_id"]})
    report["candidate"] = candidate
    evaluation = tools["evaluate_candidate"]["handler"](
        {"version": candidate["version"], "limit": 32})
    report["evaluation"] = evaluation
    report["passed"] = (not candidate["noop"]
                        and candidate["changes"]["parameters"] == [
                            "param:model.23.one2one_cv3.0.2.bias"]
                        and evaluation["images"] == 32)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
