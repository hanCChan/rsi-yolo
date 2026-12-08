#!/usr/bin/env python
"""Evaluate one real checkpoint with the frozen Stage-1 P/R contract.

Only image inference and metric computation happen here. Source weights, labels
and the Stage-1 evaluator are read-only. JSON goes to stdout; progress to stderr.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

STAGE2 = Path(__file__).resolve().parent
PROJECT = STAGE2.parent
RUNTIME = STAGE2 / ".runtime" / "model"
RUNTIME.mkdir(parents=True, exist_ok=True, mode=0o700)
os.environ["YOLO_CONFIG_DIR"] = str(RUNTIME)
os.environ["MPLCONFIGDIR"] = str(RUNTIME)
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")


def load_stage1(path):
    spec = importlib.util.spec_from_file_location("stage1_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--stage1-evaluator", required=True)
    parser.add_argument("--imgsz", type=int, nargs=2, default=[608, 928])
    parser.add_argument("--report-conf", type=float, default=0.2)
    parser.add_argument("--ap-conf", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--save-predictions", default=None)
    parser.add_argument("--save-raw-predictions", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.metrics import box_iou

    stage1 = load_stage1(args.stage1_evaluator)
    images_dir, labels_dir = Path(args.images), Path(args.labels)
    if args.manifest:
        names = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError("Manifest must be a JSON list of relative image names")
    else:
        names = sorted(path.name for path in images_dir.iterdir()
                       if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if args.limit > 0:
        names = names[:args.limit]
    if not names:
        raise ValueError("No images selected")

    model = YOLO(args.weights)
    if model.task != "detect":
        raise ValueError("Evaluator requires a detection checkpoint")
    class_names = model.names
    if not isinstance(class_names, (dict, list)) or len(class_names) != 20:
        raise ValueError("Unexpected class map; refusing to evaluate with a different task")
    torch.set_num_threads(2)
    cv2.setNumThreads(0)

    stats = dict(tp=[], tp_fixed=[], conf=[], pred_cls=[], target_cls=[])
    digest = hashlib.sha256()
    processed = ground_truth = 0
    started = time.monotonic()
    predictions_file = Path(args.save_predictions).resolve() if args.save_predictions else None
    raw_predictions_file = (Path(args.save_raw_predictions).resolve()
                            if args.save_raw_predictions else None)
    if predictions_file is not None:
        predictions_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        predictions_file.write_text("", encoding="utf-8")
    if raw_predictions_file is not None:
        raw_predictions_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        raw_predictions_file.write_text("", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="predict-", dir=RUNTIME) as scratch:
        for index, name in enumerate(names, 1):
            image = cv2.imread(str(images_dir / name))
            if image is None:
                raise ValueError(f"Unreadable image: {name}")
            label_path = labels_dir / Path(name).with_suffix(".txt")
            labels = (stage1.read_labels(label_path, len(class_names)) if label_path.is_file()
                      else np.empty((0, 5), dtype=np.float32))
            results = model.predict(
                source=[image], imgsz=args.imgsz, rect=True, conf=args.ap_conf,
                iou=args.nms_iou, max_det=args.max_det, batch=1, half=False,
                device=args.device, save=False, save_txt=False, verbose=False,
                augment=False, agnostic_nms=False, project=scratch, name="predict",
                exist_ok=True,
            )
            if len(results) != 1:
                raise RuntimeError("Prediction count differs from the single input image")
            boxes = results[0].boxes
            pred_boxes = boxes.xyxy.cpu().numpy().astype(np.float32)
            conf = boxes.conf.cpu().numpy().astype(np.float32)
            pred_cls = boxes.cls.cpu().numpy().astype(np.int64)
            if len(pred_cls) and (pred_cls.min() < 0 or pred_cls.max() >= len(class_names)):
                raise ValueError(f"{name}: predicted class outside the class map")
            target_cls = labels[:, 0].astype(np.int64)
            height, width = image.shape[:2]
            target_boxes = np.empty((len(labels), 4), dtype=np.float32)
            if len(labels):
                target_boxes[:, :2] = labels[:, 1:3] - labels[:, 3:5] / 2
                target_boxes[:, 2:] = labels[:, 1:3] + labels[:, 3:5] / 2
                target_boxes *= np.asarray([width, height, width, height], dtype=np.float32)
            iou = box_iou(torch.from_numpy(target_boxes), torch.from_numpy(pred_boxes)).numpy()
            correct = stage1.match_predictions(pred_cls, target_cls, iou)
            kept = conf >= args.report_conf
            fixed = np.zeros(len(conf), dtype=bool)
            fixed[kept] = stage1.match_predictions(pred_cls[kept], target_cls, iou[:, kept])[:, 0]
            stats["tp"].append(correct)
            stats["tp_fixed"].append(fixed)
            stats["conf"].append(conf)
            stats["pred_cls"].append(pred_cls)
            stats["target_cls"].append(target_cls)
            xywh = boxes.xywh.cpu().numpy()
            record = {"image": name, "detections": [
                [*map(float, box), float(score), int(cls)]
                for box, score, cls in zip(xywh[kept], conf[kept], pred_cls[kept])]}
            if predictions_file is not None:
                with predictions_file.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({**record, "width": int(width),
                                             "height": int(height)},
                                            ensure_ascii=False, sort_keys=True) + "\n")
            if raw_predictions_file is not None:
                # Preserve every detection above the AP confidence, including
                # those below the report threshold, for later re-analysis.
                raw_record = {"image": name, "width": int(width), "height": int(height),
                              "detections": [
                                  [*map(float, box), float(score), int(cls)]
                                  for box, score, cls in zip(xywh, conf, pred_cls)
                                  if float(score) >= args.ap_conf]}
                with raw_predictions_file.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(raw_record, ensure_ascii=False,
                                            sort_keys=True) + "\n")
            digest.update(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8") + b"\n")
            processed += 1
            ground_truth += len(target_cls)
            print(f"evaluated {index}/{len(names)}: {name}", file=sys.stderr, flush=True)

    arrays = {key: np.concatenate(value, axis=0) for key, value in stats.items()}
    metrics = stage1.metrics_for_arrays(
        arrays["tp"], arrays["tp_fixed"], arrays["conf"], arrays["pred_cls"],
        arrays["target_cls"], class_names, args.report_conf,
    )
    print(json.dumps({
        "weights": str(Path(args.weights).resolve()),
        "weights_sha256": stage1.sha256(args.weights),
        "images": names, "image_count": processed, "ground_truth": ground_truth,
        "detections_sha256": digest.hexdigest(),
        "predictions_file": str(predictions_file) if predictions_file else None,
        "raw_predictions_file": (str(raw_predictions_file)
                                 if raw_predictions_file else None),
        "metrics": metrics, "latency_seconds": time.monotonic() - started,
        "contract": {"imgsz": args.imgsz, "rect": True, "half": False, "batch": 1,
                     "ap_conf": args.ap_conf, "report_conf": args.report_conf,
                     "nms_iou": args.nms_iou, "max_det": args.max_det,
                     "augment": False, "agnostic_nms": False, "device": args.device},
    }, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
