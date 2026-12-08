"""Replay the exact failed 07 trace requests, without Astra or candidate evaluation."""
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab.gpu_environment import ensure_compatible_cudnn
ensure_compatible_cudnn()
os.environ["RSI_DEVICE"] = "cuda:3"
from adapters.yolo26 import Yolo26Adapter
from lab.workspace import ResearchWorkspace
from lab.captures import CaptureStore
from kernel.common import atomic_json, read_json

output = Path(sys.argv[1])
output.mkdir(parents=True, exist_ok=False)
asset = ROOT / "traffic-research/traffic-w000-01"
dataset = read_json(ROOT / "splits/traffic-research-1024-v1/manifest.json")
image = ROOT.parent / "datasets/images/val_coco_part_4/20260814601156ra00000017.jpg"
adapter = Yolo26Adapter(ROOT.parent / "checkpoint/last.pt", registry_root=asset / "registry")
workspace = ResearchWorkspace(adapter, root=output / "workspace", images=[image],
                             capture_store=CaptureStore(output / "captures", approved_images=[image]))
evidence = workspace.root / "evidence"
evidence.mkdir()
for name in ("cases.jsonl", "images.json", "manifest.json"):
    shutil.copy2(Path(dataset["integration"]["evidence_dir"]) / name, evidence / name)
results = []
for version in ("W000", "W074"):
    request = {"case_id": "20260814601156ra00000017.jpg:low_confidence_fn:g1:pNone",
               "mode": "raw", "modules": ["model.19", "model.23"], "version": version}
    try:
        value = workspace.trace_case(request)
        results.append({"request": request, "passed": True, "observation": value})
    except Exception as error:
        results.append({"request": request, "passed": False, "error_type": type(error).__name__,
                        "message": str(error), "traceback": traceback.format_exc()})
atomic_json(output / "report.json", {"api_calls": 0, "results": results}, create=True)
print(json.dumps(results, ensure_ascii=False))
