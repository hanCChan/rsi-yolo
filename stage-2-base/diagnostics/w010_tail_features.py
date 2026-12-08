#!/usr/bin/env python
"""Measure the real level-1 features of the detections W010 removed.

Reads `dm-rsi/diagnostics/w010_lost_detections.json`, replays each source image
with the frozen W003 weights, captures the input of the class-11 projection, and
reports the actual logit change caused by W010's weight row update.
"""

import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rsi_v1  # noqa: E402
from adapters.yolo26 import Yolo26Adapter  # noqa: E402

MODULE = "model.23.one2one_cv3.1.2"
KEY = "param:model.23.one2one_cv3.1.2.weight"
BIAS = "param:model.23.one2one_cv3.1.2.bias"
IMAGES = ROOT.parent / "datasets" / "images" / "val_coco_part_4"
LOST = ROOT / "dm-rsi" / "diagnostics" / "w010_lost_detections.json"
OUTPUT = ROOT / "dm-rsi" / "diagnostics" / "w010_tail_features.json"
PROBE = ROOT / ".runtime" / "model" / "dm-rsi" / "diagnostics" / "tail-probe"


def xyxy(box):
    cx, cy, width, height = box[:4]
    return np.array([cx - width / 2, cy - height / 2,
                     cx + width / 2, cy + height / 2], dtype=np.float64)


def iou_one(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-12)


def sigmoid(value):
    return float(1.0 / (1.0 + np.exp(-value)))


def summarize(rows):
    groups = {"tp": [row for row in rows if row.get("true_tp")],
              "fp": [row for row in rows if not row.get("true_tp")]}
    summary = {}
    for name, items in groups.items():
        if not items:
            summary[name] = {"count": 0}
            continue
        values = lambda key: np.asarray([item[key] for item in items], dtype=np.float64)
        summary[name] = {
            "count": len(items),
            "delta_logit11": {
                "min": float(values("delta_logit11").min()),
                "median": float(np.median(values("delta_logit11"))),
                "max": float(values("delta_logit11").max()),
                "mean": float(values("delta_logit11").mean()),
            },
            "sigmoid_before": {
                "min": float(values("sigmoid_before").min()),
                "median": float(np.median(values("sigmoid_before"))),
                "max": float(values("sigmoid_before").max()),
            },
            "sigmoid_after": {
                "min": float(values("sigmoid_after").min()),
                "median": float(np.median(values("sigmoid_after"))),
                "max": float(values("sigmoid_after").max()),
            },
            "below_report_threshold": int((values("sigmoid_after") < 0.2).sum()),
            "cosine_feature_delta": {
                "min": float(values("cosine_feature_delta").min()),
                "median": float(np.median(values("cosine_feature_delta"))),
                "max": float(values("cosine_feature_delta").max()),
            },
            "margin11_before": {
                "min": float(values("margin11_before").min()),
                "median": float(np.median(values("margin11_before"))),
                "max": float(values("margin11_before").max()),
            },
        }
    return summary


def main():
    rows = json.loads(LOST.read_text(encoding="utf-8"))
    adapter = Yolo26Adapter(rsi_v1.SOURCE, expected_sha256=rsi_v1.SOURCE_SHA,
                            registry_root=ROOT / ".runtime" / "model" / "pilot-01" / "registry")
    state3 = adapter.read("W003")
    state10 = adapter.read("W010")
    weight3 = np.asarray(state3[KEY], dtype=np.float64).reshape(20, 256)
    weight10 = np.asarray(state10[KEY], dtype=np.float64).reshape(20, 256)
    bias = np.asarray(state3[BIAS], dtype=np.float64).reshape(20)
    delta = weight10[11] - weight3[11]
    delta_norm = float(np.linalg.norm(delta))

    by_image = {}
    for row in rows:
        by_image.setdefault(row["image"], []).append(row)

    records = []
    failures = []
    PROBE.mkdir(parents=True, exist_ok=True)
    for index, (name, items) in enumerate(sorted(by_image.items())):
        probe = PROBE / f"i{index:03d}"
        if probe.exists():
            shutil.rmtree(probe)
        probe.mkdir(parents=True)
        try:
            result = adapter.forward(state3, [IMAGES / name],
                                     capture_inputs=[MODULE], save_dir=probe)
            image = result["images"][0]
            capture_file = next(probe.glob("*.npy"))
            features = np.load(capture_file)
            predictions = np.asarray(image["predictions"], dtype=np.float64)
            boxes = predictions[:, :4]
            for row in items:
                target = xyxy(row["box"])
                overlap = iou_one(target, boxes)
                best = int(overlap.argmax())
                if overlap[best] < 0.99:
                    failures.append({"image": name, "box": row["box"],
                                     "reason": "no matching prediction",
                                     "best_iou": float(overlap[best])})
                    continue
                identity = image["candidate_identities"][best]
                level = identity.get("level")
                if level != 1:
                    failures.append({"image": name, "box": row["box"],
                                     "reason": "unexpected level", "identity": identity})
                    continue
                cell_x, cell_y = identity["cell"]
                feature = np.asarray(features[0, :, cell_y, cell_x], dtype=np.float64)
                logits3 = weight3 @ feature + bias
                logits10 = logits3.copy()
                logits10[11] = weight10[11] @ feature + bias[11]
                others = np.delete(logits3, 11)
                records.append({
                    "image": name,
                    "box": row["box"],
                    "conf_forward": float(predictions[best, 4]),
                    "pred_class": int(predictions[best, 5]),
                    "anchor": identity.get("anchor_index"),
                    "cell": identity.get("cell"),
                    "feature_norm": float(np.linalg.norm(feature)),
                    "logit11_before": float(logits3[11]),
                    "logit11_after": float(logits10[11]),
                    "delta_logit11": float(logits10[11] - logits3[11]),
                    "sigmoid_before": sigmoid(float(logits3[11])),
                    "sigmoid_after": sigmoid(float(logits10[11])),
                    "margin11_before": float(logits3[11] - others.max()),
                    "margin11_after": float(logits10[11] - others.max()),
                    "cosine_feature_delta": float(feature @ delta / (
                        np.linalg.norm(feature) * delta_norm + 1e-12)),
                    "projection_on_w11": float(weight3[11] @ feature),
                    "true_tp": bool(row.get("true_tp")),
                    "same_class_iou": row.get("same_class_iou"),
                    "best_gt_class": row.get("best_gt_class"),
                    "required_delta_logit_below_0.2": row.get(
                        "required_delta_logit_below_0.2"),
                })
        finally:
            shutil.rmtree(probe, ignore_errors=True)

    summary = summarize(records)
    payload = {
        "version": "w010_tail_features_v1.0.0",
        "parent": "W003",
        "module": MODULE,
        "delta_norm": delta_norm,
        "detections": len(records),
        "failures": failures,
        "summary": summary,
        "records": sorted(records, key=lambda item: item["conf_forward"]),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                      encoding="utf-8")
    print(json.dumps({"detections": len(records), "failures": len(failures),
                      "summary": summary}, ensure_ascii=False, indent=1))
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
