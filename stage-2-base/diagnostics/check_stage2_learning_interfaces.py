"""One GPU forward plus a CPU sandbox SDK probe; no Astra or weight candidates."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab.gpu_environment import ensure_compatible_cudnn
ensure_compatible_cudnn()

from kernel.common import atomic_json, read_json, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/stage2-learning-interface-check")
    args = parser.parse_args()
    if not args.device.startswith("cuda:"):
        parser.error("GPU is required; do not fall back to CPU")
    os.environ["RSI_DEVICE"] = args.device
    import torch
    if not torch.cuda.is_available():
        raise ValueError("GPU unavailable")
    if args.output.exists():
        raise ValueError("Use a new output directory; existing probe evidence is preserved")
    args.output.mkdir(mode=0o700)
    from adapters.yolo26 import Yolo26Adapter
    from lab.business import load_profile
    from lab.captures import CaptureStore
    from lab.sandbox import LabSandbox
    from lab.workspace import ResearchWorkspace
    from scheduler.resource_broker import ResourceBroker
    asset = ROOT / "traffic-research/traffic-w000-01"
    record_path = asset / "registry/versions/W000/record.json"
    protected = {
        "source": sha256_file(ROOT.parent / "checkpoint/last.pt"),
        "baseline_record": sha256_file(record_path),
        "authorization": sha256_file(asset / "continuous-authorization.json"),
    }
    dataset = read_json(ROOT / "splits/traffic-research-1024-v1/manifest.json", max_bytes=32 * 1024**2)
    evidence = Path(dataset["integration"]["evidence_dir"])
    from lab.business import iter_records
    case = next(row for row in iter_records(evidence / "cases.jsonl")
                if row.get("metric_contribution", {}).get("fn"))
    image = ROOT.parent / "datasets/images/val_coco_part_4" / case["image"]
    adapter = Yolo26Adapter(ROOT.parent / "checkpoint/last.pt", registry_root=asset / "registry")
    workspace = ResearchWorkspace(
        adapter, root=args.output / "workspace", images=[image],
        business_profile=load_profile(dataset["integration"]["profile"]),
        capture_store=CaptureStore(args.output / "captures", approved_images=[image]),
        sandbox=LabSandbox(args.output / "sandbox", timeout=30, memory_bytes=16 * 1024**3),
        broker=ResourceBroker(evaluation_slots=1, program_slots=1, gpu_slots=1),
        allow_activate=False)
    destination = workspace.root / "evidence"
    destination.mkdir()
    for name in ("cases.jsonl", "images.json", "manifest.json"):
        shutil.copy2(evidence / name, destination / name)
    captured = workspace.forward_capture({
        "version": "W000", "images": [image.name], "capture": ["model.4.cv2.conv"], "mode": "raw"})
    artifact = captured["capture_artifacts"]
    file_name = next(row["name"] for row in artifact["files"]
                     if row["module_slot"] == "model.4.cv2.conv")
    code = f'''
import json, sys
from pathlib import Path
sys.path.insert(0, "/research")
from lab_api import load_capture, record_research_use, load_state, save_replacements
x = load_capture({artifact["capture_id"]!r}, {file_name!r})
value = float(x.float().mean())
Path("/out/stats.json").write_text(json.dumps({{"activation_mean":value}}))
exact_state = load_state()
export_key = next(iter(exact_state))
save_replacements({{export_key: exact_state[export_key].numpy()}}, "/out/export_probe.npz")
record_research_use(image={image.name!r}, case_id={case["case_id"]!r}, role="fn",
                    phase="analysis", modules=["model.4.cv2.conv"],
                    artifact="stats.json", measurements={{"activation_mean":value, "stage":"capture_analysis"}},
                    metadata={{"hypothesis":"SDK metadata compatibility", "evidence":{{"capture_id":{artifact["capture_id"]!r}}}}})
print("SDK_CAPTURE_ANALYSIS_OK")
'''
    program = workspace.run_research_program({
        "version": "W000", "images": [image.name], "capture_ids": [artifact["capture_id"]],
        "code": code, "timeout": 30})
    after = {
        "source": sha256_file(ROOT.parent / "checkpoint/last.pt"),
        "baseline_record": sha256_file(record_path),
        "authorization": sha256_file(asset / "continuous-authorization.json"),
    }
    value = {
        "api_calls": 0, "gpu_forward_calls": 1, "candidate_submissions": 0,
        "device": args.device, "image": image.name, "mode": "raw",
        "capture_id": artifact["capture_id"], "object_feedback": captured["object_feedback"],
        "sandbox_exit_code": program["exit_code"], "sandbox_timed_out": program["timed_out"],
        "sandbox_usage_valid": program["research_usage"]["valid"],
        "research_coverage": workspace.research_progress(), "protected_files_unchanged": after == protected,
        "passed": program["exit_code"] == 0 and program["research_usage"]["valid"] and after == protected,
        "note": "One-sample interface verification only; no editing-method improvement or RSI result.",
    }
    atomic_json(args.output / "report.json", value, create=True)
    print(json.dumps({key: item for key, item in value.items() if key != "object_feedback"},
                     ensure_ascii=False, indent=2))
    if not value["passed"]:
        raise ValueError("Live lab interface probe failed; inspect preserved report and sandbox log")


if __name__ == "__main__":
    main()
