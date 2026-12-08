"""Per-object research evidence: GT, predictions, matches and error types."""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

from kernel import state as state_kernel


def _stage1():
    path = Path(__file__).resolve().parents[1].parent / "stage-1" / "run_baseline.py"
    spec = importlib.util.spec_from_file_location("stage1_evidence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _iou_matrix(gt_boxes, pred_boxes):
    from ultralytics.utils.metrics import box_iou
    import torch
    return box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(pred_boxes)).numpy()


def _match(gt_cls, pred_cls, iou, threshold=0.5):
    """Same greedy one-to-one class-aware matching as the frozen evaluator."""
    if len(gt_cls) == 0 or len(pred_cls) == 0:
        return []
    candidates = np.argwhere((iou >= threshold)
                             & (gt_cls[:, None] == pred_cls[None, :]))
    if not len(candidates):
        return []
    order = iou[candidates[:, 0], candidates[:, 1]].argsort()[::-1]
    candidates = candidates[order]
    pairs, used_gt, used_pred = [], set(), set()
    for gt_index, pred_index in candidates:
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(int(gt_index))
        used_pred.add(int(pred_index))
        pairs.append((int(gt_index), int(pred_index), float(iou[gt_index, pred_index])))
    return pairs


def _boxes(labels, width, height):
    boxes = np.empty((len(labels), 4), dtype=np.float32)
    if len(labels):
        boxes[:, :2] = labels[:, 1:3] - labels[:, 3:5] / 2
        boxes[:, 2:] = labels[:, 1:3] + labels[:, 3:5] / 2
        boxes *= np.asarray([width, height, width, height], dtype=np.float32)
    return boxes


def _pred_boxes(detections):
    boxes = np.asarray(detections, dtype=np.float32).reshape(-1, 6)
    if not len(boxes):
        return np.empty((0, 4), dtype=np.float32), np.empty(0, np.float32), np.empty(0, np.int64)
    xyxy = np.empty((len(boxes), 4), dtype=np.float32)
    xyxy[:, :2] = boxes[:, :2] - boxes[:, 2:4] / 2
    xyxy[:, 2:] = boxes[:, :2] + boxes[:, 2:4] / 2
    return xyxy, boxes[:, 4], boxes[:, 5].astype(np.int64)


def _read_predictions(path):
    records = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                records[record["image"]] = record
    return records


def build(adapter, images, output_dir, *, version="W000", force=False):
    """Build version-specific evidence for an approved research image set."""
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    images = [Path(image).resolve() for image in images]
    names = [image.name for image in images]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate image names")
    if any(image.parent != adapter.images_dir().resolve() for image in images):
        raise ValueError("Evidence images must come from the frozen images directory")
    manifest = output / "images_manifest.json"
    manifest.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    predictions_path = output / "predictions.jsonl"
    raw_predictions_path = output / "predictions_raw.jsonl"
    state = adapter.read(version)
    checkpoint = adapter.checkpoint_for(version, state, output / "checkpoints")
    evaluation = adapter.evaluate(
        checkpoint, manifest=manifest, limit=len(names),
        save_predictions=predictions_path, save_raw_predictions=raw_predictions_path,
        cache=not force,
    )
    predictions = _read_predictions(predictions_path)
    stage1 = _stage1()
    class_count = len(adapter.class_names)
    cases, image_rows = [], []
    counts = {}
    for name in names:
        if name not in predictions:
            raise ValueError(f"Evaluator did not write predictions for {name}")
        record = predictions[name]
        width, height = int(record["width"]), int(record["height"])
        label_path = adapter.labels_dir() / Path(name).with_suffix(".txt")
        labels = (stage1.read_labels(label_path, class_count) if label_path.is_file()
                  else np.empty((0, 5), dtype=np.float32))
        gt_cls = labels[:, 0].astype(np.int64)
        gt_boxes = _boxes(labels, width, height)
        pred_boxes, conf, pred_cls = _pred_boxes(record["detections"])
        iou = (_iou_matrix(gt_boxes, pred_boxes) if len(gt_boxes) and len(pred_boxes)
               else np.zeros((len(gt_boxes), len(pred_boxes)), dtype=np.float32))
        pairs = _match(gt_cls, pred_cls, iou)
        matched_gt = {pair[0] for pair in pairs}
        matched_pred = {pair[1] for pair in pairs}
        tp_boxes = [pred_boxes[index] for _, index, _ in pairs]
        image_cases = []

        def add(case):
            case.update({"case_id": f"{Path(name).stem}:{case['error_type']}:{len(image_cases)}",
                         "image": name, "version": version})
            image_cases.append(case)
            counts[case["error_type"]] = counts.get(case["error_type"], 0) + 1

        for gt_index, pred_index, value in pairs:
            add({"error_type": "tp", "gt_index": gt_index, "pred_index": pred_index,
                 "gt_class": int(gt_cls[gt_index]), "pred_class": int(pred_cls[pred_index]),
                 "confidence": float(conf[pred_index]), "iou": value,
                 "gt_box": gt_boxes[gt_index].tolist(), "pred_box": pred_boxes[pred_index].tolist()})
        for pred_index in range(len(pred_cls)):
            if pred_index in matched_pred:
                continue
            duplicate = any(
                _iou_matrix(pred_boxes[pred_index:pred_index + 1], tp[None].copy())[0, 0] >= 0.5
                for tp in tp_boxes
            ) if tp_boxes else False
            overlaps = iou[:, pred_index] if len(gt_boxes) else np.zeros(0)
            class_confusion = bool(len(overlaps) and np.any(
                (overlaps >= 0.5) & (gt_cls != pred_cls[pred_index])))
            max_overlap = float(overlaps.max()) if len(overlaps) else 0.0
            best_gt_index = int(np.argmax(overlaps)) if len(overlaps) else None
            if duplicate:
                kind = "duplicate_fp"
            elif class_confusion:
                kind = "class_confusion_fp"
            elif max_overlap >= 0.1:
                kind = "localization_fp"
            else:
                kind = "background_fp"
            add({"error_type": kind, "gt_index": None, "pred_index": pred_index,
                 "gt_class": None, "pred_class": int(pred_cls[pred_index]),
                 "confidence": float(conf[pred_index]), "iou": max_overlap,
                 "gt_box": None, "pred_box": pred_boxes[pred_index].tolist(),
                 "overlap_gt_index": best_gt_index,
                 "overlap_gt_class": (int(gt_cls[best_gt_index])
                                      if best_gt_index is not None else None)})
        for gt_index in range(len(gt_cls)):
            if gt_index in matched_gt:
                continue
            overlaps = iou[gt_index, :] if len(pred_cls) else np.zeros(0)
            class_confusion = bool(len(overlaps) and np.any(
                (overlaps >= 0.5) & (pred_cls != gt_cls[gt_index])))
            max_overlap = float(overlaps.max()) if len(overlaps) else 0.0
            kind = ("class_confusion_fn" if class_confusion
                    else "localization_fn" if max_overlap >= 0.1 else "missed_fn")
            best_pred_index = int(np.argmax(overlaps)) if len(overlaps) else None
            # Record the nearest prediction class even for an FN. It makes
            # class fixes/breaks comparable across versions without guessing.
            add({"error_type": kind, "gt_index": gt_index, "pred_index": None,
                 "gt_class": int(gt_cls[gt_index]),
                 "pred_class": (int(pred_cls[best_pred_index])
                                if best_pred_index is not None else None),
                 "confidence": None, "iou": max_overlap,
                 "gt_box": gt_boxes[gt_index].tolist(), "pred_box": None,
                 "nearest_pred_index": best_pred_index,
                 "nearest_pred_confidence": (float(conf[best_pred_index])
                                              if best_pred_index is not None else None),
                 "nearest_pred_box": (pred_boxes[best_pred_index].tolist()
                                      if best_pred_index is not None else None)})
        cases.extend(image_cases)
        image_rows.append({
            "image": name, "width": width, "height": height,
            "ground_truth": int(len(gt_cls)), "predictions": int(len(pred_cls)),
            "tp": len(pairs), "fp": int(len(pred_cls)) - len(pairs),
            "fn": int(len(gt_cls)) - len(pairs),
            "case_count": len(image_cases),
        })

    with (output / "cases.jsonl").open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")
    (output / "images.json").write_text(
        json.dumps(image_rows, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    summary = {
        "version": version, "state_sha256": state_kernel.state_hash(state),
        "weights_sha256": evaluation["weights_sha256"],
        "report_conf": adapter.report_conf, "images": len(names),
        "cases": len(cases), "by_type": counts,
        "cases_file": str(output / "cases.jsonl"),
        "images_file": str(output / "images.json"),
        "predictions_file": str(predictions_path),
        "raw_predictions_file": str(raw_predictions_path),
        "evaluator": str(Path(__file__).resolve().parents[1] / "evaluate_candidate.py"),
        "note": "Research-set evidence only; not a holdout or an official metric.",
    }
    (output / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    return summary


def cases(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
