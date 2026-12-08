#!/usr/bin/env python
"""Four independent GPU inference shards; one global, reproducible evaluation.

Images/labels/weights are read-only. All generated files stay in stage-1.
Use --prepare-only to audit inputs without starting GPU inference.
"""

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IOU_THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]


def configure_runtime():
    runtime = STAGE / ".runtime"
    (runtime / "Ultralytics").mkdir(parents=True, exist_ok=True)
    (runtime / "matplotlib").mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(runtime)
    os.environ["MPLCONFIGDIR"] = str(runtime / "matplotlib")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")


def timestamp():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_labels(path, class_count, with_duplicate_count=False):
    import numpy as np

    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{path}:{line_number}: expected class cx cy w h (5 columns)")
        row = [float(value) for value in values]
        if not np.isfinite(row).all():
            raise ValueError(f"{path}:{line_number}: non-finite annotation")
        cls, cx, cy, width, height = row
        if cls != int(cls) or not 0 <= cls < class_count:
            raise ValueError(f"{path}:{line_number}: class {cls} is outside model classes")
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{path}:{line_number}: invalid normalized box")
        rows.append(row)
    labels = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
    duplicates = 0
    if len(labels):
        _, indices = np.unique(labels, axis=0, return_index=True)
        duplicates = len(labels) - len(indices)
        if duplicates:
            labels = labels[indices]  # Same exact-row deduplication as YOLO's verify_image_label.
    return (labels, duplicates) if with_duplicate_count else labels


def audit_inputs(images_dir, labels_dir, names, allow_missing):
    from collections import Counter

    images = sorted(path for path in images_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise ValueError(f"No images found: {images_dir}")
    relative = [path.relative_to(images_dir).as_posix() for path in images]
    keys = [str(Path(key).with_suffix("")) for key in relative]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate image stems cannot map uniquely to labels: {duplicates[:10]}")
    counts = [0] * len(names)
    image_counts = [0] * len(names)
    missing, empty = [], 0
    duplicate_rows, duplicate_images, duplicate_examples = 0, 0, []
    digest = hashlib.sha256()
    for image, key in zip(images, relative):
        label = labels_dir / Path(key).with_suffix(".txt")
        digest.update(f"{key}\0{image.stat().st_size}\0".encode())
        if not label.is_file():
            missing.append(key)
            if not allow_missing:
                continue
            digest.update(b"<missing-as-background>\0")
            continue
        digest.update(label.read_bytes())
        digest.update(b"\0")
        labels, duplicates = read_labels(label, len(names), with_duplicate_count=True)
        duplicate_rows += duplicates
        if duplicates:
            duplicate_images += 1
            if len(duplicate_examples) < 20:
                duplicate_examples.append({"image": key, "removed_duplicate_rows": duplicates})
        if not len(labels):
            empty += 1
        classes = [int(row[0]) for row in labels]
        for cls in classes:
            counts[cls] += 1
        for cls in set(classes):
            image_counts[cls] += 1
    if missing and not allow_missing:
        raise ValueError(
            f"{len(missing)} images have no matching label file; do not count unannotated images as negatives. "
            f"Examples: {missing[:10]}. Only pass --allow-missing-labels if they are confirmed background images."
        )
    if not sum(counts):
        raise ValueError("The selected dataset has no ground-truth boxes; detection metrics cannot be reported.")
    return relative, {
        "images": len(images),
        "ground_truth_boxes": sum(counts),
        "empty_label_images": empty,
        "duplicate_rows_removed": duplicate_rows,
        "images_with_duplicate_rows": duplicate_images,
        "duplicate_examples": duplicate_examples,
        "missing_label_images": len(missing),
        "missing_label_examples": missing[:20],
        "allow_missing_labels": allow_missing,
        "instances_per_class": counts,
        "images_per_class": image_counts,
        "dataset_manifest_sha256": digest.hexdigest(),
        "manifest_hash_scope": "sorted relative image names, image byte sizes, and full annotation bytes; not image pixels",
    }


def match_predictions(pred_cls, target_cls, iou):
    """Ultralytics 8.4.48's default greedy one-to-one class-aware IoU matching."""
    import numpy as np

    correct = np.zeros((len(pred_cls), len(IOU_THRESHOLDS)), dtype=bool)
    iou = iou * (target_cls[:, None] == pred_cls[None, :])
    for column, threshold in enumerate(IOU_THRESHOLDS):
        matches = np.asarray(np.nonzero(iou >= threshold)).T
        if len(matches):
            if len(matches) > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1], column] = True
    return correct


def metrics_for_arrays(tp, tp_fixed, conf, pred_cls, target_cls, names, report_conf):
    import numpy as np
    from ultralytics.utils.metrics import ap_per_class

    result = ap_per_class(tp, conf, pred_cls, target_cls, plot=False, names=names)
    _, _, p, r, f1, ap, classes, _, _, _, _, _ = result
    rows = []
    selected = conf >= report_conf
    for cls in range(len(names)):
        positions = np.flatnonzero(classes == cls)
        targets = int((target_cls == cls).sum())
        class_pred = selected & (pred_cls == cls)
        true_positive = int(tp_fixed[class_pred].sum())
        false_positive = int(class_pred.sum()) - true_positive
        false_negative = targets - true_positive
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / targets if targets else None
        fixed_f1 = 2 * true_positive / (2 * true_positive + false_positive + false_negative) if targets or false_positive else None
        row = {
            "class_id": cls, "class_name": names[cls], "instances": targets,
            "ap50": float(ap[positions[0], 0]) if len(positions) else None,
            "ap50_95": float(ap[positions[0]].mean()) if len(positions) else None,
            "precision_best_f1": float(p[positions[0]]) if len(positions) else None,
            "recall_best_f1": float(r[positions[0]]) if len(positions) else None,
            "f1_best_f1": float(f1[positions[0]]) if len(positions) else None,
            "precision_fixed": precision, "recall_fixed": recall, "f1_fixed": fixed_f1,
            "tp_fixed": true_positive, "fp_fixed": false_positive, "fn_fixed": false_negative,
        }
        rows.append(row)
    true_positive = int(tp_fixed[selected].sum())
    false_positive = int(selected.sum()) - true_positive
    false_negative = len(target_cls) - true_positive
    total = 2 * true_positive + false_positive + false_negative
    fixed = {
        "confidence": report_conf, "matching_iou": 0.5,
        "tp": true_positive, "fp": false_positive, "fn": false_negative,
        "precision_micro": true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0,
        "recall_micro": true_positive / len(target_cls) if len(target_cls) else 0.0,
        "f1_micro": 2 * true_positive / total if total else 0.0,
    }
    return {
        "map50": float(ap[:, 0].mean()) if len(ap) else 0.0,
        "map50_95": float(ap.mean()) if len(ap) else 0.0,
        "precision_macro_best_f1": float(p.mean()) if len(p) else 0.0,
        "recall_macro_best_f1": float(r.mean()) if len(r) else 0.0,
        "f1_macro_best_f1": float(f1.mean()) if len(f1) else 0.0,
        "evaluated_class_ids": classes.tolist(), "fixed_confidence": fixed, "per_class": rows,
    }


def worker(run_dir, shard_index, cpu_test=False):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.metrics import box_iou

    config = json.loads((run_dir / "config.json").read_text())
    shard = json.loads((run_dir / "shards" / f"shard_{shard_index}.json").read_text())
    images_dir, labels_dir = Path(config["images_dir"]), Path(config["labels_dir"])
    names = {int(key): value for key, value in config["names"].items()}
    if not cpu_test and not torch.cuda.is_available():
        raise RuntimeError("Worker cannot see its assigned CUDA GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    model = YOLO(config["weights"])
    if model.names != names or model.task != "detect":
        raise RuntimeError("Worker model class mapping/task differs from the audited checkpoint")
    output = run_dir / "shards" / f"gpu_{shard_index}"
    output.mkdir()
    stats = dict(tp=[], tp_fixed=[], conf=[], pred_cls=[], target_cls=[])
    processed = []
    start = time.monotonic()
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as predictions:
        for offset in range(0, len(shard), config["batch"]):
            keys = shard[offset:offset + config["batch"]]
            sources = []
            labels_batch = []
            for key in keys:
                path = images_dir / key
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Unreadable image: {path}; refusing to silently skip it")
                sources.append(image)
                label = labels_dir / Path(key).with_suffix(".txt")
                labels_batch.append(read_labels(label, len(names)) if label.is_file() else np.empty((0, 5), dtype=np.float32))
            results = model.predict(
                source=sources, imgsz=config["imgsz"], rect=True, conf=config["ap_conf"],
                iou=config["nms_iou"], max_det=config["max_det"], batch=config["batch"],
                half=config["half"], device="cpu" if cpu_test else 0, save=False, save_txt=False, verbose=False,
                augment=False, agnostic_nms=False, project=str(output), name="predict", exist_ok=True,
            )
            if len(results) != len(keys):
                raise RuntimeError("Prediction count differs from input batch count")
            for key, image, labels, result in zip(keys, sources, labels_batch, results):
                boxes = result.boxes
                pred_boxes = boxes.xyxy.cpu().numpy().astype(np.float32)
                conf = boxes.conf.cpu().numpy().astype(np.float32)
                pred_cls = boxes.cls.cpu().numpy().astype(np.int64)
                if len(pred_cls) and (pred_cls.min() < 0 or pred_cls.max() >= len(names)):
                    raise ValueError(f"{key}: predicted class outside class map")
                target_cls = labels[:, 0].astype(np.int64)
                height, width = image.shape[:2]
                target_boxes = np.empty((len(labels), 4), dtype=np.float32)
                if len(labels):
                    target_boxes[:, :2] = labels[:, 1:3] - labels[:, 3:5] / 2
                    target_boxes[:, 2:] = labels[:, 1:3] + labels[:, 3:5] / 2
                    target_boxes *= np.asarray([width, height, width, height], dtype=np.float32)
                iou = box_iou(torch.from_numpy(target_boxes), torch.from_numpy(pred_boxes)).numpy()
                correct = match_predictions(pred_cls, target_cls, iou)
                kept = conf >= config["report_conf"]
                fixed_correct = np.zeros(len(conf), dtype=bool)
                fixed_correct[kept] = match_predictions(pred_cls[kept], target_cls, iou[:, kept])[:, 0]
                stats["tp"].append(correct)
                stats["tp_fixed"].append(fixed_correct)
                stats["conf"].append(conf)
                stats["pred_cls"].append(pred_cls)
                stats["target_cls"].append(target_cls)
                xywh = boxes.xywh.cpu().numpy()
                detections = [
                    [*map(float, box), float(score), int(cls)]
                    for box, score, cls in zip(xywh[kept], conf[kept], pred_cls[kept])
                ]
                predictions.write(json.dumps({"image": key, "detections": detections}, ensure_ascii=False) + "\n")
                processed.append(key)
            write_json(output / "progress.json", {"processed": len(processed), "total": len(shard), "updated_at": timestamp()})
            if len(processed) % 100 == 0 or len(processed) == len(shard):
                print(f"GPU shard {shard_index}: {len(processed)}/{len(shard)} images", flush=True)
    arrays = {key: np.concatenate(value, axis=0) for key, value in stats.items()}
    np.savez_compressed(output / "stats.npz", **arrays)
    write_json(output / "done.json", {
        "shard": shard_index, "physical_gpu": config["gpus"][shard_index], "processed": len(processed),
        "image_manifest_sha256": hashlib.sha256("\n".join(processed).encode()).hexdigest(),
        "elapsed_seconds": time.monotonic() - start, "completed_at": timestamp(),
    })


def report_readme(config, state, events, metrics=None, error=None):
    def percent(value):
        return "N/A" if value is None else f"{value * 100:.2f}%"

    audit = config["audit"]
    lines = [
        "# Stage-1 原始权重四卡基线推理与指标报告", "", f"- 状态：**{state}**",
        f"- 更新：{timestamp()}", f"- 本次运行目录：`{config['run_dir']}`", "",
        "## 目标与输入", "",
        "- 只使用原始权重推理，不训练、不微调、不更换权重。",
        f"- 权重：`{config['weights']}`",
        f"- 权重 SHA-256：`{config['weights_sha256']}`",
        f"- 图片：`{config['images_dir']}`",
        f"- 标注：`{config['labels_dir']}`",
        f"- 图片数：{audit['images']}；真值框：{audit['ground_truth_boxes']}；空标注图：{audit['empty_label_images']}。",
        f"- 内存中去掉完全重复的标注行：{audit['duplicate_rows_removed']} 行，涉及 {audit['images_with_duplicate_rows']} 张图；与 YOLO 默认规则一致，原标注文件未修改。",
        f"- 缺失标注：{audit['missing_label_images']}（允许按背景处理：{audit['allow_missing_labels']}）。",
        f"- 数据清单指纹：`{audit['dataset_manifest_sha256']}`（文件名、图片大小及标注内容，不含图片像素哈希）。",
        "", "## 实际配置与评估口径", "",
        f"- Python：`{config['python']}`；Ultralytics {config['versions']['ultralytics']}；Torch {config['versions']['torch']}。",
        f"- 四个独立进程，物理 GPU：{config['gpus']}；每卡 batch={config['batch']}；FP16={config['half']}。",
        f"- imgsz={config['imgsz']}，rect=True，NMS IoU={config['nms_iou']}，max_det={config['max_det']}。",
        f"- AP 预测最低置信度：{config['ap_conf']}；另报告 conf≥{config['report_conf']}、匹配 IoU≥0.5 的微平均 P/R/F1。",
        "- mAP 为本地 Ultralytics AP 实现，IoU=0.50:0.05:0.95、101 点插值；只平均有真值的类别，不等同完整 COCO 官方 AP（不含 crowd/area 等规则）。",
        "- 类别相同且 IoU 达标才能匹配，采用 Ultralytics 默认一对一贪心匹配。合并四卡原始 TP/置信度/类别统计后全局算 AP，不平均四卡 mAP。",
        "- 固定置信度的 P/R/F1 在过滤低分框后重新一对一匹配，避免低分框占用真值导致高分框被错算成误报；标注框按原归一化数值还原，不隐式修正。",
        "- 采用 predict 的单类别/框输出与原脚本相同；不启用 validator 的 multi_label=True。P/R 的 best-F1 口径与固定 conf 口径分开。",
        "- 类别名称采用 checkpoint 的 model.names；17=biaopai、18=solo_biaopai。旧 datasets/readme.txt 的这两类描述可能过时，名称差异不自动重映射类别 ID。",
        "- batch=1 最接近原脚本逐图、rect=True 的预处理；调大 batch 遇到不同图片形状可能改用统一 padding，需记录并谨慎比较。",
        "- 所有配置、预测、日志、统计与报告写到 stage-1；输入数据/标注/权重保持只读。",
        "", "## 做了什么 / 运行记录", "",
    ]
    lines.extend(f"- {event}" for event in events)
    if error:
        lines.extend(["", "## 失败信息", "", "```text", error, "```", "", "本次没有可汇报的完整全量指标，请先修复错误，勿把部分分片当全验证集结果。"])
    lines.extend(["", "## 最终指标", ""])
    if metrics is None:
        lines.append("**尚未完成全量推理，最终指标未生成；以下不能用自检或预检查结果代替。**")
    else:
        fixed = metrics["fixed_confidence"]
        lines += [
            "| 指标 | 结果 |", "|---|---:|",
            f"| mAP@0.5 | {percent(metrics['map50'])} |",
            f"| mAP@0.5:0.95 | {percent(metrics['map50_95'])} |",
            f"| P（类别宏平均，best-F1） | {percent(metrics['precision_macro_best_f1'])} |",
            f"| R（类别宏平均，best-F1） | {percent(metrics['recall_macro_best_f1'])} |",
            f"| F1（类别宏平均，best-F1） | {percent(metrics['f1_macro_best_f1'])} |",
            f"| P（conf≥{config['report_conf']}，微平均） | {percent(fixed['precision_micro'])} |",
            f"| R（conf≥{config['report_conf']}，微平均） | {percent(fixed['recall_micro'])} |",
            f"| F1（conf≥{config['report_conf']}，微平均） | {percent(fixed['f1_micro'])} |",
            f"| TP / FP / FN（固定阈值） | {fixed['tp']} / {fixed['fp']} / {fixed['fn']} |",
            f"| 实际评估图片 | {metrics['images']} |",
            f"| 推理与评估总耗时 | {metrics['wall_seconds']:.1f} 秒 |",
            "", "### 分类别结果", "",
            "| ID | 类别（权重名称） | 真值框 | AP50 | AP50-95 | P@固定阈值 | R@固定阈值 | F1@固定阈值 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in metrics["per_class"]:
            lines.append(
                f"| {row['class_id']} | {row['class_name']} | {row['instances']} | {percent(row['ap50'])} | "
                f"{percent(row['ap50_95'])} | {percent(row['precision_fixed'])} | "
                f"{percent(row['recall_fixed'])} | {percent(row['f1_fixed'])} |"
            )
        lines.extend(["", "无真值类别的 AP/Recall 标为 N/A，其误报仍计入固定阈值的全局 FP。"])
    lines += [
        "", "## 产物与查看方法", "",
        "- `config.json`：输入指纹、参数、软件版本和启动命令。",
        "- `shards/shard_*.json`：四份互不重叠的图片清单。",
        "- `logs/gpu_*.log`、`shards/gpu_*/progress.json`：每卡日志和进度。",
        "- `shards/gpu_*/predictions.jsonl`：原始像素 xywh 检测，conf 达到报告阈值的结果；未四舍五入。",
        "- `shards/gpu_*/stats.npz`：低阈值 AP 匹配统计，不含图片像素。",
        "- `predictions.jsonl`、`metrics.json`、`per_class.csv`：全量合并预测和最终指标，只有成功完成才生成。",
        "- `README.md`：本次过程和指标快照；stage-1/README.md 同时更新为最近一次运行报告。",
        "- `test_baseline.py`：CPU 单图和指标边界自检，不代表正式全量指标。",
        "- 已做 CPU 单图与匹配/去重/空预测/全局误报等测试；具体测试结论见 `SELF_CHECK.md`。",
        "", "## 复现命令", "", "```bash", "cd /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-1",
        "bash run_stage1.sh", "```", "",
        "当前四张卡已有其他高负载任务；本脚本不会终止或清理他人进程。显存不足时减小 batch（默认已为 1）或等待空闲后再执行。",
    ]
    text = "\n".join(lines) + "\n"
    (Path(config["run_dir"]) / "README.md").write_text(text, encoding="utf-8")
    (STAGE / "README.md").write_text(text, encoding="utf-8")


def aggregate(run_dir, config):
    import numpy as np

    parts = {key: [] for key in ("tp", "tp_fixed", "conf", "pred_cls", "target_cls")}
    total = 0
    prediction_paths = []
    for shard_index in range(len(config["gpus"])):
        shard_dir = run_dir / "shards" / f"gpu_{shard_index}"
        done = json.loads((shard_dir / "done.json").read_text())
        expected = json.loads((run_dir / "shards" / f"shard_{shard_index}.json").read_text())
        expected_hash = hashlib.sha256("\n".join(expected).encode()).hexdigest()
        if done["processed"] != len(expected) or done["image_manifest_sha256"] != expected_hash:
            raise RuntimeError(f"Shard {shard_index} did not process exactly its assigned images")
        total += done["processed"]
        with np.load(shard_dir / "stats.npz", allow_pickle=False) as arrays:
            for key in parts:
                parts[key].append(arrays[key])
        prediction_paths.append(shard_dir / "predictions.jsonl")
    if total != config["audit"]["images"]:
        raise RuntimeError(f"Processed {total} images, expected {config['audit']['images']}")
    arrays = {key: np.concatenate(value, axis=0) for key, value in parts.items()}
    if len(arrays["target_cls"]) != config["audit"]["ground_truth_boxes"]:
        raise RuntimeError("Ground-truth box count differs from the audited dataset")
    names = {int(key): value for key, value in config["names"].items()}
    metrics = metrics_for_arrays(**arrays, names=names, report_conf=config["report_conf"])
    metrics["images"] = total
    metrics["weights_sha256"] = config["weights_sha256"]
    metrics["dataset_manifest_sha256"] = config["audit"]["dataset_manifest_sha256"]
    metrics["completed_at"] = timestamp()
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as merged:
        for path in prediction_paths:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    merged.write(line)
    write_json(run_dir / "metrics.json", metrics)
    rows = metrics["per_class"]
    with (run_dir / "per_class.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return metrics


def run(args):
    import torch
    import ultralytics
    from ultralytics import YOLO

    weights = args.weights.resolve()
    images_dir, labels_dir = args.images.resolve(), args.labels.resolve()
    for path in (weights, images_dir, labels_dir):
        if not path.exists() or not path.is_relative_to(ROOT):
            raise ValueError(f"Input must exist inside rsi-yolo: {path}")
    if not 0 < args.ap_conf <= args.report_conf < 1:
        raise ValueError("Require 0 < ap_conf <= report_conf < 1")
    if args.batch < 1 or args.max_det < 1 or not 0 < args.nms_iou <= 1 or min(args.imgsz) < 1:
        raise ValueError("Invalid batch/max_det/NMS threshold")
    gpus = args.gpus.split(",")
    if len(gpus) != 4 or len(set(gpus)) != 4 or not all(value.isdigit() for value in gpus):
        raise ValueError("Use four distinct numeric physical GPU IDs, e.g. --gpus 0,1,2,3")
    model = YOLO(str(weights))
    if model.task != "detect":
        raise ValueError(f"Expected detection checkpoint, got {model.task}")
    names = model.names
    if sorted(names) != list(range(len(names))):
        raise ValueError("Model class IDs must be contiguous from zero")
    relative, audit = audit_inputs(images_dir, labels_dir, names, args.allow_missing_labels)
    if len(relative) < len(gpus):
        raise ValueError("Need at least one image per GPU")
    run_name = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = STAGE / "runs" / run_name
    (run_dir / "shards").mkdir(parents=True)
    (run_dir / "logs").mkdir()
    config = {
        "created_at": timestamp(), "run_dir": str(run_dir), "weights": str(weights),
        "weights_sha256": sha256(weights), "images_dir": str(images_dir), "labels_dir": str(labels_dir),
        "names": names, "audit": audit, "gpus": gpus, "batch": args.batch, "imgsz": args.imgsz,
        "half": args.half, "ap_conf": args.ap_conf, "report_conf": args.report_conf,
        "nms_iou": args.nms_iou, "max_det": args.max_det, "python": sys.executable,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": ultralytics.__version__},
        "command": sys.argv,
    }
    write_json(run_dir / "config.json", config)
    shards = [relative[index::len(gpus)] for index in range(len(gpus))]
    for index, shard in enumerate(shards):
        write_json(run_dir / "shards" / f"shard_{index}.json", shard)
    events = [f"{timestamp()} CPU 加载原权重、核对类别、审计图片/标注并计算指纹；未训练。",
              f"{timestamp()} 按 YOLO 默认规则在内存去掉 {audit['duplicate_rows_removed']} 行完全重复标注，原始标注不变。",
              f"{timestamp()} 分为四份，数量为 {[len(shard) for shard in shards]}，无重复或遗漏。"]
    report_readme(config, "输入检查完成，尚未启动推理", events)
    print(f"Input audit OK: {audit['images']} images, {audit['ground_truth_boxes']} boxes", flush=True)
    print(f"Run directory: {run_dir}", flush=True)
    del model
    if args.prepare_only:
        return
    processes, logs = [], []
    start = time.monotonic()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        (run_dir / "gpu_snapshot.csv").write_text(probe.stdout, encoding="utf-8")
        actual = {line.split(",")[0].strip() for line in probe.stdout.splitlines() if line.strip()}
        if not set(gpus).issubset(actual):
            raise RuntimeError(f"Requested GPU IDs {gpus} not available in nvidia-smi")
        def stop_handler(signum, frame):
            raise KeyboardInterrupt(f"Received signal {signum}")
        old_term = signal.signal(signal.SIGTERM, stop_handler)
        for index, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
                env.pop(key, None)
            log = (run_dir / "logs" / f"gpu_{gpu}.log").open("w", encoding="utf-8")
            logs.append(log)
            process = subprocess.Popen(
                [sys.executable, "-I", "-B", "-u", str(Path(__file__).resolve()), "--worker", str(run_dir), "--shard", str(index)],
                cwd=STAGE, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            processes.append(process)
        events.append(f"{timestamp()} 启动四个 GPU 进程，PID 为 {[process.pid for process in processes]}；未干预其他任务。")
        report_readme(config, "四卡推理运行中", events)
        while True:
            codes = [process.poll() for process in processes]
            failed = [index for index, code in enumerate(codes) if code is not None and code != 0]
            if failed:
                raise RuntimeError(f"GPU workers failed: {[gpus[index] for index in failed]}; see logs/gpu_*.log")
            if all(code == 0 for code in codes):
                break
            time.sleep(2)
        if sha256(weights) != config["weights_sha256"]:
            raise RuntimeError("Checkpoint changed while inference was running")
        _, after_audit = audit_inputs(images_dir, labels_dir, names, args.allow_missing_labels)
        if after_audit["dataset_manifest_sha256"] != audit["dataset_manifest_sha256"]:
            raise RuntimeError("Image manifest or annotations changed while inference was running")
        events.append(f"{timestamp()} 四卡全部成功结束；复核权重/标注指纹和每卡处理清单。")
        metrics = aggregate(run_dir, config)
        metrics["wall_seconds"] = time.monotonic() - start
        metrics["wall_images_per_second"] = audit["images"] / metrics["wall_seconds"]
        write_json(run_dir / "metrics.json", metrics)
        events.append(f"{timestamp()} 合并全量检测统计并计算总体/分类别指标，耗时 {metrics['wall_seconds']:.1f} 秒。")
        report_readme(config, "全量推理与评估成功完成", events, metrics)
        print(json.dumps({key: value for key, value in metrics.items() if key != "per_class"}, ensure_ascii=False, indent=2), flush=True)
        print(f"Final report: {STAGE / 'README.md'}", flush=True)
        signal.signal(signal.SIGTERM, old_term)
    except BaseException as error:
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        events.append(f"{timestamp()} 运行失败/中断，已停止本次启动的进程，保留日志用于排查。")
        report_readme(config, "失败或中断，未产生全量最终指标", events, error=str(error))
        raise
    finally:
        for log in logs:
            log.close()


def main():
    configure_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoint" / "last.pt")
    parser.add_argument("--images", type=Path, default=ROOT / "datasets" / "images" / "val_coco_part_4")
    parser.add_argument("--labels", type=Path, default=ROOT / "datasets" / "labels" / "val_coco_part_4")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--imgsz", type=int, nargs=2, default=[608, 928], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--ap-conf", type=float, default=0.001)
    parser.add_argument("--report-conf", type=float, default=0.2)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--allow-missing-labels", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--shard", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker.resolve(), args.shard)
    else:
        # Prevent accidentally launching two four-GPU runs and racing README updates.
        with (STAGE / ".runtime" / "run.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another Stage-1 run is active; do not launch duplicate GPU jobs")
            run(args)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
