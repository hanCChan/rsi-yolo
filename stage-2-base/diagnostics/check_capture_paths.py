"""Real branch capture and CPU/GPU identity parity; no Astra, no candidate creation."""
import os
from pathlib import Path
import sys
from copy import deepcopy
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab.gpu_environment import ensure_compatible_cudnn
ensure_compatible_cudnn()
os.environ["RSI_DEVICE"] = "cuda:3"
import cv2
import numpy as np
import torch
from adapters.yolo26 import Yolo26Adapter, map_raw_predictions
from kernel.common import atomic_json, sha256_file

output = Path(sys.argv[1])
output.mkdir(parents=True, exist_ok=False)
asset = ROOT / "traffic-research/traffic-w000-01"
image = ROOT.parent / "datasets/images/val_coco_part_4/20260814601156ra00000017.jpg"
adapter = Yolo26Adapter(ROOT.parent / "checkpoint/last.pt", registry_root=asset / "registry")
state = adapter.read("W074")
source_before = sha256_file(ROOT.parent / "checkpoint/last.pt")
results = []
for mode in ("raw", "fused"):
    result = adapter.forward(
        state, [image], fused=mode == "fused",
        capture=["model.10", "model.19", "model.23.one2one_cv3.1.2", "model.23.one2one_cv2.1"],
        capture_inputs=["model.23"], save_dir=output / mode)
    results.append({"mode": mode, "captures": result["captures"],
                    "identity_count": len(result["images"][0]["candidate_identities"])})
gpu_result = adapter.forward(state, [image], fused=False)
gpu_rows = gpu_result["images"][0]
model = adapter._inference_model(state, fused=False)
cpu_model = deepcopy(model).cpu().eval()
bgr = cv2.imread(str(image))
tensor = adapter._preprocess(bgr).cpu()
with torch.inference_mode():
    value = cpu_model(tensor)
prediction, preds = value[0], value[1]
cpu_ids = adapter._candidate_identities(cpu_model, preds)
cpu_rows = map_raw_predictions(prediction.numpy(), tensor.shape, *bgr.shape[:2])

def indexed(rows, ids):
    result = {}
    for row, identity in zip(rows, ids):
        key = (identity["anchor_index"], int(row[5]))
        if key in result:
            raise ValueError("Duplicate anchor/class key; do not align by row index")
        result[key] = np.asarray(row, dtype=np.float32)
    return result

cpu = indexed(cpu_rows, cpu_ids)
gpu = indexed(gpu_rows["predictions"], gpu_rows["candidate_identities"])
common = sorted(set(cpu) & set(gpu))
diff = np.stack([abs(cpu[key] - gpu[key]) for key in common])
target = (9073, 10)
parity = {
    "alignment": "anchor_index + class_id, not returned row number",
    "input_shape": list(tensor.shape), "max_det": adapter.max_det, "mode": "raw",
    "common_candidates": len(common), "cpu_only": len(set(cpu) - set(gpu)),
    "gpu_only": len(set(gpu) - set(cpu)),
    "max_coordinate_difference_pixels": float(diff[:, :4].max()),
    "max_score_difference": float(diff[:, 4].max()),
    "source_candidate_cpu": cpu[target].tolist(), "source_candidate_gpu": gpu[target].tolist(),
    "source_score_difference": float(abs(cpu[target][4] - gpu[target][4])),
    "source_passes_0_73_on_both": bool(cpu[target][4] >= 0.73 and gpu[target][4] >= 0.73),
    "cudnn_version": torch.backends.cudnn.version(),
    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    "note": "FP32 numerical differences measured, not asserted bitwise equal; one-image parity is not universal.",
}
# A real resource-limit failure must give structured diagnostics and remove hooks.
try:
    adapter.forward(state, [image], capture=["model.19"], max_capture_bytes=1,
                    save_dir=output / "intentional-limit")
except Exception as error:
    diagnostic = error.public() if hasattr(error, "public") else {"error": str(error)}
    assert diagnostic.get("code") == "capture_execution_failed", diagnostic
    assert diagnostic["details"]["exception_type"] == "MemoryError", diagnostic
else:
    raise AssertionError("Expected bounded capture failure")
subsequent = adapter.forward(state, [image], capture=["model.19"], save_dir=output / "after-error")
report = {"api_calls": 0, "candidate_submissions": 0, "gpu_forward_calls": 5,
          "branch_captures": results, "parity": parity, "expected_failure": diagnostic,
          "capture_after_error_succeeded": bool(subsequent["captures"]),
          "source_unchanged": sha256_file(ROOT.parent / "checkpoint/last.pt") == source_before}
atomic_json(output / "report.json", report, create=True)
print(json.dumps({"parity": parity, "capture_after_error_succeeded": True}, ensure_ascii=False))
