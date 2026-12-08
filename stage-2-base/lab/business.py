"""Small, read-only offline traffic analysis and create-only evidence helpers.

Public entry points: load_profile, analyze_records, analyze_cache, write_evidence.
Records use evaluate_candidate's pixel cx,cy,w,h,confidence,class JSONL format.
No model forward, training, candidate selection algorithm, API or workspace edit
happens here. Scientific matching/AP explicitly call the frozen Stage-1 code.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import tempfile

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
STAGE1_EVALUATOR = PROJECT / "stage-1" / "run_baseline.py"
CLASS_COUNT = 20
RAW_NOTE = (
    "conf>=0.001/max_det=300 raw 仍是 post-topk predict 返回缓存，不是完整内部候选池；"
    "no_returned_candidate_fn 不证明真正完全漏检或候选选择原因，需要内部 forward。"
)
PINNED_INFERENCE = {
    "imgsz": [608, 928], "rect": True, "half": False, "batch": 1,
    "ap_conf": 0.001, "report_conf": 0.2, "nms_iou": 0.7, "max_det": 300,
    "augment": False, "agnostic_nms": False,
}
ERROR_ZH = {
    "tp": "正确检出",
    "low_confidence_fn": "未占用的正确低分返回候选",
    "occupied_candidate_fn": "适用返回候选已匹配其他真值",
    "class_confusion_fn": "阈值后异类框的一对一混淆漏报",
    "class_confusion_fp": "阈值后异类框的一对一混淆误报",
    "wrong_class_returned_candidate_fn": "仅观察到异类返回候选",
    "localization_fn": "返回候选与真值重叠不足",
    "no_returned_candidate_fn": "返回缓存中无适用候选（需内部forward）",
    "duplicate_fp": "同类已检出真值的额外框",
    "localization_fp": "重叠不足的误报",
    "overlap_fp": "与已计数对象重叠的未匹配误报",
    "background_fp": "低重叠误报",
    "unconfigured_class_gt": "无业务阈值类别的真值诊断",
    "unconfigured_class_prediction": "无业务阈值类别的返回框诊断",
}


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def json_sha256(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def read_json(path):
    return decode_json(Path(path).read_text(encoding="utf-8"))


@contextmanager
def new_file(path, *, binary=False):
    """Atomic create, never replace an existing file, including on resume."""
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix=".new-", dir=path.parent)
    try:
        kwargs = {} if binary else {"encoding": "utf-8"}
        with os.fdopen(descriptor, "wb" if binary else "w", **kwargs) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # EEXIST is intentional; no overwrite race.
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json_new(path, value):
    with new_file(path) as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                indent=2, allow_nan=False) + "\n")


def write_jsonl_new(path, records):
    with new_file(path) as stream:
        for record in records:
            stream.write(canonical_json(record).decode("utf-8") + "\n")


def safe_names(names, *, allow_empty=False):
    """Require a pure JSON-list shape and unique, canonical relative names."""
    if type(names) is not list or (not names and not allow_empty):
        raise ValueError("Manifest must be a non-empty pure JSON list of image names")
    seen, stems = set(), set()
    for name in names:
        if (type(name) is not str or not name or "\\" in name
                or any(ord(char) < 32 for char in name)):
            raise ValueError("Invalid image name")
        parts = name.split("/")
        path = PurePosixPath(name)
        if (path.is_absolute() or any(part in {"", ".", ".."} for part in parts)
                or path.as_posix() != name
                or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}):
            raise ValueError(f"Unsafe relative image path: {name}")
        stem = path.with_suffix("").as_posix()
        if name in seen or stem in stems:
            raise ValueError(f"Duplicate image or label identity: {name}")
        seen.add(name)
        stems.add(stem)
    return list(names)


def contained_file(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing file or path escapes input directory: {name}")
    return path


def group_key(name):
    prefix = Path(name).name.partition("ra")[0]
    return prefix or Path(name).stem


def bind_development_manifest(proposal_path, manifest=None, *, expected_count=8381):
    """Verify the proposal, but only return/audit its development image names."""
    proposal = read_json(proposal_path)
    body = {key: value for key, value in proposal.items() if key != "proposal_sha256"}
    if proposal.get("proposal_sha256") != json_sha256(body):
        raise ValueError("Split proposal hash mismatch")
    if proposal.get("group_by") != "filename_prefix_before_ra":
        raise ValueError("Unsupported split grouping")
    splits = proposal.get("splits", {})
    seen, groups = set(), {}
    for split in ("research", "development", "holdout"):
        values = safe_names(splits.get(split))
        if seen.intersection(values):
            raise ValueError("Development/research/holdout intersection or duplicate")
        seen.update(values)
        expected = hashlib.sha256(("\n".join(values) + "\n").encode("utf-8")).hexdigest()
        if proposal.get("sha256", {}).get(split) != expected:
            raise ValueError(f"Split list hash mismatch: {split}")
        declared = proposal.get("group_assignment", {}).get(split)
        if type(declared) is not list or len(declared) != len(set(declared)):
            raise ValueError(f"Invalid group assignment: {split}")
        for group in declared:
            if type(group) is not str or group in groups:
                raise ValueError("A filename group crosses split boundaries")
            groups[group] = split
        if {group_key(name) for name in values} != set(declared):
            raise ValueError(f"Group assignment does not cover {split}")
    for split, values in splits.items():
        if split not in {"research", "development", "holdout"}:
            raise ValueError("Unexpected split")
        if any(groups.get(group_key(name)) != split for name in values):
            raise ValueError("A filename group crosses split boundaries")
    if len(seen) != proposal.get("images"):
        raise ValueError("Proposal image count mismatch")
    development = safe_names(splits["development"])
    if len(development) != expected_count:
        raise ValueError(f"Require full development{expected_count}, got {len(development)}")
    if manifest is not None:
        supplied = safe_names(read_json(manifest))
        if supplied != development:
            raise ValueError("Manifest must exactly equal proposal.splits.development, including order")
    return development, {
        "proposal_path": str(Path(proposal_path).resolve()),
        "proposal_file_sha256": sha256_file(proposal_path),
        "proposal_sha256": proposal["proposal_sha256"],
        "names_sha256": json_sha256(development),
        "split": f"development{len(development)}",
        "excluded_splits": ["holdout", "research"],
        "excluded_counts": {key: len(splits[key]) for key in ("holdout", "research")},
        "holdout_note": "旧 holdout 已历史评价，不是全新盲测；本轮不读取其图像/标注。",
    }


def validate_profile(profile):
    if type(profile) is not dict or profile.get("schema_version") != 1:
        raise ValueError("Unsupported business profile")
    if profile.get("class_count") != CLASS_COUNT:
        raise ValueError("All 20 checkpoint classes must be monitored")
    for key in ("names", "checkpoint_names"):
        names = profile.get(key)
        if (type(names) is not dict or set(names) != {str(i) for i in range(CLASS_COUNT)}
                or any(type(value) is not str or not value for value in names.values())):
            raise ValueError(f"{key} must explicitly name all 20 classes")
    thresholds = profile.get("thresholds")
    if type(thresholds) is not dict or not thresholds:
        raise ValueError("Explicit per-class thresholds are required")
    for key, value in thresholds.items():
        if (key not in {str(i) for i in range(19)} or type(value) not in (float, int)
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("Invalid threshold; class19 has no business threshold")
    weights = profile.get("research_weights")
    if (type(weights) is not dict or set(weights) != {str(i) for i in range(CLASS_COUNT)}
            or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0
                   for v in weights.values())):
        raise ValueError("Explicit positive research ranking weights are required")
    for key in ("name_source", "threshold_source", "research_weight_note"):
        if type(profile.get(key)) is not str or not profile[key].strip():
            raise ValueError(f"Missing provenance: {key}")
    business = profile.get("business", {})
    scientific = profile.get("scientific", {})
    if (business.get("matching_iou") != 0.3
            or business.get("matching") != "confidence_first_greedy"
            or business.get("include_only_threshold_classes") is not True):
        raise ValueError("Business contract is threshold classes only, confidence-first, IoU0.3")
    if (scientific.get("report_conf") != 0.2 or scientific.get("matching_iou") != 0.5
            or scientific.get("matching") != "frozen_run_baseline"):
        raise ValueError("Scientific contract must retain frozen conf0.2/IoU0.5 matching")
    if canonical_json(profile.get("inference")) != canonical_json(PINNED_INFERENCE):
        raise ValueError("Raw runtime must be the fixed batch1/FP32/conf0.001/maxdet300 contract")
    evidence = profile.get("evidence", {})
    for key, upper in (("pixel_pool_limit", 128), ("representative_case_limit", 128),
                       ("render_jpeg_quality", 100)):
        value = evidence.get(key)
        if type(value) is not int or not 1 <= value <= upper:
            raise ValueError(f"Invalid evidence limit: {key}")
    return profile


def load_profile(path):
    """Load explicit names/thresholds/provenance; never invent class19's rule."""
    return validate_profile(read_json(path))


@lru_cache(maxsize=1)
def _stage1():
    spec = importlib.util.spec_from_file_location("_traffic_frozen_stage1", STAGE1_EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _labels(labels_dir, name):
    path = contained_file(labels_dir, str(PurePosixPath(name).with_suffix(".txt")))
    return _stage1().read_labels(path, CLASS_COUNT)


def audit_manifest(names, images_dir, labels_dir):
    """Full streamed file SHA and decoded BGR pixel SHA, for these names ONLY."""
    import cv2

    names = safe_names(names)
    rows, counts, duplicate_rows = [], np.zeros(CLASS_COUNT, dtype=np.int64), 0
    for name in names:
        image_path = contained_file(images_dir, name)
        label_path = contained_file(labels_dir, str(PurePosixPath(name).with_suffix(".txt")))
        before = sha256_file(image_path)
        label_hash = sha256_file(label_path)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.ndim != 3 or min(image.shape[:2]) < 1:
            raise ValueError(f"Unreadable image: {name}")
        labels, duplicates = _stage1().read_labels(label_path, CLASS_COUNT, with_duplicate_count=True)
        if before != sha256_file(image_path) or label_hash != sha256_file(label_path):
            raise ValueError(f"Input changed during audit: {name}")
        pixel_digest = hashlib.sha256(canonical_json({
            "shape": list(image.shape), "dtype": str(image.dtype), "color": "BGR",
        }) + b"\0")
        pixels = memoryview(np.ascontiguousarray(image)).cast("B")
        for offset in range(0, len(pixels), 4 * 1024 * 1024):
            pixel_digest.update(pixels[offset:offset + 4 * 1024 * 1024])
        per_class = np.bincount(labels[:, 0].astype(np.int64), minlength=CLASS_COUNT)
        counts += per_class
        duplicate_rows += duplicates
        rows.append({
            "image": name, "width": int(image.shape[1]), "height": int(image.shape[0]),
            "image_sha256": before, "image_pixels_sha256": pixel_digest.hexdigest(),
            "label_sha256": label_hash, "image_bytes": image_path.stat().st_size,
            "label_bytes": label_path.stat().st_size, "instances_per_class": per_class.tolist(),
            "duplicate_rows_removed": duplicates,
        })
    return {
        "image_count": len(names), "names_sha256": json_sha256(names),
        "data_sha256": json_sha256(rows), "rows": rows,
        "ground_truth": int(counts.sum()), "instances_per_class": counts.tolist(),
        "duplicate_rows_removed": duplicate_rows,
        "hash_scope": "selected ordered names, full image/annotation bytes and decoded BGR uint8 pixels; no excluded-split data",
    }


def iter_records(raw_path):
    with Path(raw_path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if len(line) > 1024 * 1024:
                raise ValueError(f"Oversized raw record: line {line_number}")
            try:
                yield decode_json(line)
            except ValueError as error:
                raise ValueError(f"Invalid raw JSON at line {line_number}: {error}") from error


def validate_record(record, *, audit_row=None, contract=None):
    if type(record) is not dict:
        raise ValueError("Raw record must be an object")
    name = record.get("image")
    safe_names([name])
    for key in ("width", "height"):
        if type(record.get(key)) is not int or record[key] <= 0:
            raise ValueError(f"{name}: {key} must be a positive integer")
        if audit_row is not None and record[key] != audit_row[key]:
            raise ValueError(f"{name}: raw {key} differs from decoded image")
    detections = record.get("detections")
    if type(detections) is not list:
        raise ValueError(f"{name}: detections must be a list")
    if contract is not None and len(detections) > contract["max_det"]:
        raise ValueError(f"{name}: raw exceeds max_det")
    for detection in detections:
        if (type(detection) is not list or len(detection) != 6
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in detection)):
            raise ValueError(f"{name}: detection must contain six finite numbers")
        _, _, width, height, score, cls = detection
        if width < 0 or height < 0 or not 0 <= score <= 1:
            raise ValueError(f"{name}: invalid detection geometry/confidence")
        if int(cls) != cls or not 0 <= cls < CLASS_COUNT:
            raise ValueError(f"{name}: detection class outside 0..19")
        if contract is not None and score < contract["ap_conf"]:
            raise ValueError(f"{name}: prediction is below the recorded raw export threshold")
    return record


def verify_raw_cache(raw_path, names, profile, metadata, identity, audit):
    """Verify completed-cache identity, contents, exact coverage and dimensions.

    The caller supplies a freshly recomputed audit (including pixels). This
    avoids treating an old file-size/label-only fingerprint as verified pixels.
    Both shard and merged caches use the same small metadata contract.
    """
    validate_profile(profile)
    names = safe_names(names)
    if (identity.get("profile_sha256") != json_sha256(profile)
            or canonical_json(identity.get("inference")) != canonical_json(profile["inference"])
            or identity.get("names_sha256") != audit["names_sha256"]):
        raise ValueError("Requested cache identity does not bind the actual profile/runtime/data manifest")
    if (metadata.get("status") != "verified_complete"
            or canonical_json(metadata.get("identity")) != canonical_json(identity)
            or metadata.get("names_sha256") != json_sha256(names)
            or metadata.get("raw_sha256") != sha256_file(raw_path)):
        raise ValueError("Cache checkpoint/profile/runtime/data/manifest hash mismatch or incomplete cache")
    if audit["data_sha256"] != identity["data_sha256"]:
        raise ValueError("Cache audit is not bound to the requested data")
    by_name = {row["image"]: row for row in audit["rows"]}
    seen, expected = set(), set(names)
    for record in iter_records(raw_path):
        validate_record(record, contract=profile["inference"])
        name = record["image"]
        if name not in expected or name in seen:
            raise ValueError(f"Extra/duplicate raw image record: {name}")
        validate_record(record, audit_row=by_name[name], contract=profile["inference"])
        seen.add(name)
    if seen != expected:
        raise ValueError(f"Raw cache coverage mismatch: missing {len(expected - seen)} images")
    return {"status": "verified_complete", "image_count": len(seen),
            "raw_sha256": metadata["raw_sha256"], "names_sha256": json_sha256(names)}


def _pred_arrays(detections):
    values = np.asarray(detections, dtype=np.float32).reshape(-1, 6)
    boxes = np.empty((len(values), 4), dtype=np.float32)
    boxes[:, :2] = values[:, :2] - values[:, 2:4] / 2
    boxes[:, 2:] = values[:, :2] + values[:, 2:4] / 2
    return boxes, values[:, 4], values[:, 5].astype(np.int64)


def _gt_boxes(labels, width, height):
    boxes = np.empty((len(labels), 4), dtype=np.float32)
    boxes[:, :2] = labels[:, 1:3] - labels[:, 3:5] / 2
    boxes[:, 2:] = labels[:, 1:3] + labels[:, 3:5] / 2
    boxes *= np.asarray([width, height, width, height], dtype=np.float32)
    return boxes


def _iou(gt_boxes, pred_boxes, device="cpu"):
    if device != "cpu":
        import torch
        from ultralytics.utils.metrics import box_iou
        return box_iou(torch.as_tensor(gt_boxes, device=device),
                       torch.as_tensor(pred_boxes, device=device)).cpu().numpy()
    # Same float32 intersection/union formula (and epsilon) as box_iou.
    a1, a2 = gt_boxes[:, None, :2], gt_boxes[:, None, 2:]
    b1, b2 = pred_boxes[None, :, :2], pred_boxes[None, :, 2:]
    intersection = np.maximum(np.minimum(a2, b2) - np.maximum(a1, b1), 0).prod(2)
    area_a, area_b = (a2 - a1).prod(2), (b2 - b1).prod(2)
    return intersection / (area_a + area_b - intersection + np.float32(1e-7))


def _frames(records, labels_dir, names=None, device="cpu"):
    expected = set(safe_names(names)) if names is not None else None
    seen, stems = set(), set()
    if isinstance(records, Mapping):
        if "image" in records:
            records = [records]
        else:
            for key, value in records.items():
                if type(value) is not dict or value.get("image") != key:
                    raise ValueError("Record mapping key differs from image name")
            records = records.values()
    for record in records:
        validate_record(record)
        name = record["image"]
        stem = str(PurePosixPath(name).with_suffix(""))
        if name in seen or stem in stems or (expected is not None and name not in expected):
            raise ValueError(f"Duplicate/extra raw image or label identity: {name}")
        seen.add(name)
        stems.add(stem)
        labels = _labels(labels_dir, name)
        gt_cls = labels[:, 0].astype(np.int64)
        gt_boxes = _gt_boxes(labels, record["width"], record["height"])
        pred_boxes, conf, pred_cls = _pred_arrays(record["detections"])
        yield record, gt_cls, gt_boxes, pred_cls, pred_boxes, conf, _iou(gt_boxes, pred_boxes, device)
    if not seen or (expected is not None and seen != expected):
        raise ValueError("Raw records must cover exactly the requested non-empty manifest")


def _image_names_or_verify_class_names(names, profile):
    """Accept the existing workspace's model.names as well as image manifests."""
    if names is None:
        return None
    if isinstance(names, Mapping):
        try:
            class_names = {str(int(key)): value for key, value in names.items()}
        except (ValueError, TypeError) as error:
            raise ValueError("names mapping must be a 20-class checkpoint name map") from error
    elif (type(names) is list and len(names) == CLASS_COUNT
          and all(type(value) is str and not PurePosixPath(value).suffix for value in names)):
        class_names = {str(index): value for index, value in enumerate(names)}
    else:
        return safe_names(names)
    if class_names != profile["checkpoint_names"]:
        raise ValueError("names differs from the frozen 20-class checkpoint map; do not remap IDs")
    return None


def _kept(conf, pred_cls, thresholds):
    limits = np.full(CLASS_COUNT, np.inf, dtype=np.float32)
    for key, value in thresholds.items():
        limits[int(key)] = value
    return np.flatnonzero(conf >= limits[pred_cls])


def _greedy(gt_indices, pred_indices, gt_cls, pred_cls, conf, iou,
            threshold, *, class_mode="same"):
    """Score descending, then maximum available IoU; deterministic index ties."""
    available = set(map(int, gt_indices))
    pairs = []
    order = sorted(map(int, pred_indices), key=lambda p: (-float(conf[p]), p))
    for pred_index in order:
        eligible = [g for g in sorted(available) if iou[g, pred_index] >= threshold
                    and (class_mode == "any"
                         or (class_mode == "same" and gt_cls[g] == pred_cls[pred_index])
                         or (class_mode == "different" and gt_cls[g] != pred_cls[pred_index]))]
        if not eligible:
            continue
        gt_index = max(eligible, key=lambda g: (float(iou[g, pred_index]), -g))
        available.remove(gt_index)
        pairs.append((gt_index, pred_index, float(iou[gt_index, pred_index])))
    return pairs


def _empty_tally():
    return {key: np.zeros(CLASS_COUNT, dtype=np.int64) for key in ("gt", "tp", "fp")}


def _add_tally(tally, gt_cls, pred_cls, pred_indices, correct_indices):
    tally["gt"] += np.bincount(gt_cls, minlength=CLASS_COUNT)
    tally["tp"] += np.bincount(pred_cls[list(correct_indices)], minlength=CLASS_COUNT)
    tally["fp"] += (np.bincount(pred_cls[list(pred_indices)], minlength=CLASS_COUNT)
                    - np.bincount(pred_cls[list(correct_indices)], minlength=CLASS_COUNT))


def _fixed_tally(tally, gt_cls, pred_cls, conf, iou, thresholds, *, frozen=True):
    classes = {int(key) for key in thresholds}
    g = np.flatnonzero(np.isin(gt_cls, list(classes)))
    p = _kept(conf, pred_cls, thresholds)
    if frozen:
        flags = _stage1().match_predictions(pred_cls[p], gt_cls[g], iou[np.ix_(g, p)])[:, 0]
        correct = p[flags]
    else:
        correct = [pair[1] for pair in _greedy(g, p, gt_cls, pred_cls, conf, iou, 0.5)]
    _add_tally(tally, gt_cls, pred_cls, p, correct)


def _rates(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / denominator if denominator else 0.0,
    }


def _summary(tally, profile, thresholds, scope, matching, matching_iou):
    classes = sorted(map(int, thresholds))
    rows = []
    for cls in range(CLASS_COUNT):
        included = cls in classes
        gt, tp, fp = (int(tally[key][cls]) for key in ("gt", "tp", "fp"))
        row = {
            "class_id": cls, "class_name": profile["names"][str(cls)],
            "checkpoint_name": profile["checkpoint_names"][str(cls)],
            "instances": gt, "business_included": included,
            "threshold": thresholds.get(str(cls)),
        }
        row.update(_rates(tp, fp, gt - tp) if included else
                   {key: None for key in ("tp", "fp", "fn", "precision", "recall", "f1")})
        if included and not gt:
            row["recall"] = None
            if not fp:
                row["f1"] = None
        rows.append(row)
    tp, fp, gt = (int(tally[key][classes].sum()) for key in ("tp", "fp", "gt"))
    return {
        **_rates(tp, fp, gt - tp), "per_class": rows, "class_ids": classes,
        "metric_scope": scope, "matching": matching, "matching_iou": matching_iou,
        "metrics_weighted": False,
    }


def _distribution(parts):
    values = np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
    edges = np.unique(np.r_[0.0, 0.001, np.linspace(0.05, 1.0, 20)])
    counts, _ = np.histogram(values, bins=edges)
    return {
        "count": int(len(values)), "min": float(values.min()) if len(values) else None,
        "max": float(values.max()) if len(values) else None,
        "mean": float(values.astype(np.float64).mean()) if len(values) else None,
        "quantiles": ({str(q): float(np.quantile(values, q)) for q in (0.1, 0.5, 0.9, 0.99)}
                      if len(values) else {}),
        "bin_edges": edges.tolist(), "bin_counts": counts.tolist(),
        "bin_rule": "[left,right), final bin includes 1",
    }


def analyze_records(records, labels_dir, profile, names=None, device="cpu", include_cases=True):
    """Return unweighted business aggregate, cases/image_rows and metric bridges.

    ``names`` accepts the existing workspace's 20-class checkpoint name map, or
    a JSON-list image manifest for exact coverage (not a silent subset filter).
    Use write_evidence/selected_records for a subset. Input records alone do not
    authenticate checkpoint, export cutoff, image pixels or runtime provenance.
    Low-confidence FN diagnostics extend the already accepted TP allocation
    with unused low-score candidates one-to-one; a candidate cannot explain two
    FNs. Confusion is a separate, class-agnostic one-to-one diagnostic matrix,
    not the source of the class-aware TP/FP/FN.
    """
    validate_profile(profile)
    names = _image_names_or_verify_class_names(names, profile)
    thresholds = profile["thresholds"]
    classes = sorted(map(int, thresholds))
    business, scientific, scoped_scientific = _empty_tally(), _empty_tally(), _empty_tally()
    user_frozen, user_score = _empty_tally(), _empty_tally()
    confusion = np.zeros((CLASS_COUNT + 1, CLASS_COUNT + 1), dtype=np.int64)
    errors, diagnostic_counts, cases, image_rows = Counter(), Counter(), [], []
    distributions = defaultdict(list)
    by_class_conf = {str(cls): defaultdict(list) for cls in range(CLASS_COUNT)}
    raw_counts = np.zeros(CLASS_COUNT, dtype=np.int64)
    confusion_incidents = 0
    for record, gt_cls, gt_boxes, pred_cls, pred_boxes, conf, iou in _frames(
            records, labels_dir, names, device):
        name = record["image"]
        g = np.flatnonzero(np.isin(gt_cls, classes))
        p = _kept(conf, pred_cls, thresholds)
        pairs = _greedy(g, p, gt_cls, pred_cls, conf, iou, 0.3)
        matched_g, matched_p = {pair[0] for pair in pairs}, {pair[1] for pair in pairs}
        remaining_g, remaining_p = sorted(set(g) - matched_g), sorted(set(p) - matched_p)
        _add_tally(business, gt_cls, pred_cls, p, sorted(matched_p))
        _fixed_tally(scientific, gt_cls, pred_cls, conf, iou, {str(c): 0.2 for c in range(CLASS_COUNT)})
        _fixed_tally(scoped_scientific, gt_cls, pred_cls, conf, iou, {str(c): 0.2 for c in classes})
        _fixed_tally(user_frozen, gt_cls, pred_cls, conf, iou, thresholds)
        _fixed_tally(user_score, gt_cls, pred_cls, conf, iou, thresholds, frozen=False)
        # Independent matrix: every participating GT and prediction occurs once.
        diagnostic_pairs = _greedy(g, p, gt_cls, pred_cls, conf, iou, 0.3, class_mode="any")
        dg, dp = {pair[0] for pair in diagnostic_pairs}, {pair[1] for pair in diagnostic_pairs}
        for gt_index, pred_index, _ in diagnostic_pairs:
            confusion[gt_cls[gt_index], pred_cls[pred_index]] += 1
        for gt_index in set(g) - dg:
            confusion[gt_cls[gt_index], CLASS_COUNT] += 1
        for pred_index in set(p) - dp:
            confusion[CLASS_COUNT, pred_cls[pred_index]] += 1
        # Residual wrong-class associations are also one-to-one, never a
        # repeated "nearest wrong-class box" counted against multiple objects.
        wrong = _greedy(remaining_g, remaining_p, gt_cls, pred_cls, conf, iou,
                        0.3, class_mode="different")
        wrong_g = {a: b for a, b, _ in wrong}
        wrong_p = {b: a for a, b, _ in wrong}
        confusion_incidents += len(wrong)
        low = [idx for idx in range(len(conf)) if pred_cls[idx] in classes and idx not in set(p)]
        low_pairs = _greedy(remaining_g, low, gt_cls, pred_cls, conf, iou, 0.3)
        low_g = {a: b for a, b, _ in low_pairs}
        candidate_owner = {b: a for a, b, _ in pairs + low_pairs}
        kept_position = {int(raw_index): index for index, raw_index in enumerate(p)}
        image_cases = []

        def candidate(gt_index, pred_index):
            if pred_index is None:
                return None
            cls = int(pred_cls[pred_index])
            return {
                "raw_pred_index": int(pred_index),
                "pred_index": kept_position.get(pred_index),
                "class_id": cls, "class_name": profile["names"][str(cls)],
                "confidence": float(conf[pred_index]), "iou": float(iou[gt_index, pred_index]),
                "box": pred_boxes[pred_index].tolist(), "threshold": thresholds.get(str(cls)),
                "correct_class": cls == int(gt_cls[gt_index]),
                "meets_matching_iou": bool(iou[gt_index, pred_index] >= 0.3),
                "counterfactual_owner_gt_index": candidate_owner.get(pred_index),
                "scope": "post_topk_returned_candidate_not_internal_anchor",
            }

        def add(kind, gt_index=None, pred_index=None, *, value=None, overlap_gt=None,
                metric="diagnostic"):
            gt_index = int(gt_index) if gt_index is not None else None
            pred_index = int(pred_index) if pred_index is not None else None
            gt_class = int(gt_cls[gt_index]) if gt_index is not None else None
            pred_class = int(pred_cls[pred_index]) if pred_index is not None else None
            nearest = same = None
            if gt_index is not None and len(pred_cls):
                nearest = int(np.argmax(iou[gt_index]))
                same_indices = np.flatnonzero(pred_cls == gt_cls[gt_index])
                if len(same_indices):
                    same = int(same_indices[np.argmax(iou[gt_index, same_indices])])
            nearest_info, same_info = candidate(gt_index, nearest), candidate(gt_index, same)
            key_class = gt_class if gt_class is not None else pred_class
            if value is None:
                value = float(nearest_info["iou"]) if nearest_info is not None else 0.0
            token = f"{kind}:g{gt_index}:p{pred_index}"
            row = {
                "case_id": f"{name}:{token}", "image": name, "version": "W000",
                "error_type": kind, "error_type_zh": ERROR_ZH[kind],
                "gt_index": gt_index, "pred_index": kept_position.get(pred_index),
                "raw_pred_index": pred_index,
                "gt_class": gt_class, "pred_class": pred_class,
                "gt_class_name": profile["names"].get(str(gt_class)),
                "pred_class_name": profile["names"].get(str(pred_class)),
                "confidence": float(conf[pred_index]) if pred_index is not None else None,
                "iou": value, "gt_box": gt_boxes[gt_index].tolist() if gt_index is not None else None,
                "pred_box": pred_boxes[pred_index].tolist() if pred_index is not None else None,
                "threshold": thresholds.get(str(key_class)),
                "gt_threshold": thresholds.get(str(gt_class)),
                "pred_threshold": thresholds.get(str(pred_class)),
                "threshold_source": profile["threshold_source"],
                "metric_scope": ("business/user_thresholds@IoU.3" if metric != "diagnostic"
                                 else "unconfigured_class_diagnostic_only"),
                "metric_contribution": {key: int(metric == key) for key in ("tp", "fp", "fn")},
                "prediction_index_scope": "business_filtered_detections",
                "nearest_raw_candidate": nearest_info, "nearest_correct_class_raw_candidate": same_info,
                "raw_candidate_note": RAW_NOTE,
                "research_weight": profile["research_weights"].get(str(key_class), 1.0),
            }
            if metric == "fn" and nearest_info is not None:
                row.update(pred_class=nearest_info["class_id"],
                           pred_class_name=nearest_info["class_name"],
                           pred_class_source="nearest_raw_diagnostic_only",
                           nearest_pred_index=nearest_info["pred_index"],
                           nearest_pred_confidence=nearest_info["confidence"],
                           nearest_pred_box=nearest_info["box"])
            if gt_index is not None and gt_index in low_g:
                row["counterfactual_low_candidate"] = candidate(gt_index, low_g[gt_index])
                row["counterfactual_note"] = "仅在返回缓存内降低阈值，保留已接受TP，再一对一分配未占用的低分正确框；非机制证明。"
            if overlap_gt is not None:
                row.update(overlap_gt_index=int(overlap_gt),
                           overlap_gt_class=int(gt_cls[overlap_gt]),
                           overlap_gt_box=gt_boxes[overlap_gt].tolist())
            paired_g = gt_index if gt_index in wrong_g else wrong_p.get(pred_index)
            if paired_g is not None:
                row["confusion_pair_id"] = f"{name}:confusion:g{paired_g}:p{wrong_g[paired_g]}"
            image_cases.append(row)
            (diagnostic_counts if metric == "diagnostic" else errors)[kind] += 1

        for gt_index, pred_index, value in pairs:
            add("tp", gt_index, pred_index, value=value, metric="tp")
        for pred_index in remaining_p:
            overlaps = iou[g, pred_index]
            overlap_gt = int(g[np.argmax(overlaps)]) if len(g) else None
            max_overlap = float(overlaps.max()) if len(overlaps) else 0.0
            duplicate = any(gt_cls[a] == pred_cls[pred_index] and iou[a, pred_index] >= 0.3
                            for a in matched_g)
            kind = ("class_confusion_fp" if pred_index in wrong_p else
                    "duplicate_fp" if duplicate else
                    "overlap_fp" if max_overlap >= 0.3 else
                    "localization_fp" if max_overlap >= 0.1 else "background_fp")
            add(kind, pred_index=pred_index, value=max_overlap,
                overlap_gt=wrong_p.get(pred_index, overlap_gt), metric="fp")
        for gt_index in remaining_g:
            same_indices = np.flatnonzero(pred_cls == gt_cls[gt_index])
            suitable_same = same_indices[iou[gt_index, same_indices] >= 0.3]
            wrong_indices = np.flatnonzero(pred_cls != gt_cls[gt_index])
            suitable_wrong = wrong_indices[iou[gt_index, wrong_indices] >= 0.3]
            max_overlap = float(iou[gt_index].max()) if len(pred_cls) else 0.0
            kind = ("low_confidence_fn" if gt_index in low_g else
                    "class_confusion_fn" if gt_index in wrong_g else
                    "occupied_candidate_fn" if len(suitable_same) else
                    "wrong_class_returned_candidate_fn" if len(suitable_wrong) else
                    "localization_fn" if max_overlap >= 0.1 else "no_returned_candidate_fn")
            add(kind, gt_index=gt_index, metric="fn")
        for gt_index in np.flatnonzero(~np.isin(gt_cls, classes)):
            add("unconfigured_class_gt", int(gt_index))
        for pred_index in np.flatnonzero(~np.isin(pred_cls, classes)):
            add("unconfigured_class_prediction", pred_index=int(pred_index))
        if include_cases:
            cases.extend(image_cases)
        image_rows.append({
            "image": name, "width": record["width"], "height": record["height"],
            "all_ground_truth": int(len(gt_cls)), "ground_truth": int(len(g)),
            "raw_predictions": int(len(pred_cls)), "predictions": int(len(p)),
            "tp": len(pairs), "fp": len(remaining_p), "fn": len(remaining_g),
            "class19_gt": int((gt_cls == 19).sum()), "class19_raw_predictions": int((pred_cls == 19).sum()),
            "case_count": len(image_cases), "metric_scope": "business/user_thresholds@IoU.3",
        })
        raw_counts += np.bincount(pred_cls, minlength=CLASS_COUNT)
        for key, indices in (("raw", np.arange(len(conf))), ("retained", p),
                             ("tp", sorted(matched_p)), ("fp", remaining_p),
                             ("counterfactual_low_fn_candidate", list(low_g.values()))):
            distributions[key].append(conf[indices])
        for cls in range(CLASS_COUNT):
            by_class_conf[str(cls)]["raw"].append(conf[pred_cls == cls])
            by_class_conf[str(cls)]["retained"].append(conf[p[pred_cls[p] == cls]])
    result = _summary(business, profile, thresholds, "business/user_thresholds@IoU.3",
                      "confidence_first_greedy", 0.3)
    result.update(
        image_count=len(image_rows), cases=cases, image_rows=image_rows,
        error_counts=dict(sorted(errors.items())), confidence={key: _distribution(value)
                                                              for key, value in distributions.items()},
        confusion={
            "matrix": confusion.tolist(), "row": "GT class", "column": "prediction class",
            "background_index": CLASS_COUNT, "class_ids": classes,
            "matching": "independent_class_agnostic_confidence_first_one_to_one@IoU.3",
            "residual_class_confusion_incidents": confusion_incidents,
            "note": "与class-aware指标独立；每个参与GT/预测在矩阵各计一次。异类配对是一次事件，指标分别有一个FP和一个FN，不能重复加到总数。",
        },
        confidence_per_class={key: {kind: _distribution(parts) for kind, parts in value.items()}
                              for key, value in by_class_conf.items()},
        diagnostic_error_counts=dict(diagnostic_counts),
        raw_candidate_note=RAW_NOTE, profile_sha256=json_sha256(profile),
        threshold_source=profile["threshold_source"], name_warning=profile.get("name_warning"),
        input_provenance="records_and_labels_only; checkpoint/runtime/pixels not authenticated here",
    )
    result["scientific_conf0.2@IoU.5"] = _summary(
        scientific, profile, {str(c): 0.2 for c in range(CLASS_COUNT)},
        "scientific_conf0.2@IoU.5/all20", "frozen_run_baseline.match_predictions", 0.5)
    result["scientific_conf0.2_business_classes@IoU.5"] = _summary(
        scoped_scientific, profile, {str(c): 0.2 for c in classes},
        "scientific_conf0.2@IoU.5/business_classes_only", "frozen_run_baseline.match_predictions", 0.5)
    result["user_thresholds@IoU.5"] = _summary(
        user_frozen, profile, thresholds, "user_thresholds@IoU.5",
        "frozen_run_baseline.match_predictions", 0.5)
    result["user_thresholds@IoU.5_confidence_first"] = _summary(
        user_score, profile, thresholds, "user_thresholds@IoU.5_confidence_first",
        "confidence_first_greedy", 0.5)
    result["class19_diagnostic"] = {
        "class_id": 19, "class_name": profile["names"]["19"], "business_threshold": None,
        "business_included": False, "instances": int(business["gt"][19]),
        "raw_predictions": int(raw_counts[19]),
        "confidence": result["confidence_per_class"]["19"]["raw"],
        "scientific_conf0.2@IoU.5": result["scientific_conf0.2@IoU.5"]["per_class"][19],
        "note": "仅单列诊断；未补业务阈值，未进入业务TP/FP/FN或阈值后的混淆矩阵。",
    }
    result["research_ranking"] = sorted([
        {"class_id": cls, "class_name": profile["names"][str(cls)],
         "errors": int(business["fp"][cls] + business["gt"][cls] - business["tp"][cls]),
         "research_weight": profile["research_weights"][str(cls)],
         "weighted_error_count": float(profile["research_weights"][str(cls)] *
                                       (business["fp"][cls] + business["gt"][cls] - business["tp"][cls]))}
        for cls in classes
    ], key=lambda row: (-row["weighted_error_count"], row["class_id"]))
    result["research_weight_note"] = profile["research_weight_note"]
    result["business"] = {key: result[key] for key in (
        "precision", "recall", "f1", "tp", "fp", "fn", "per_class", "confusion",
        "error_counts", "confidence", "image_count", "metric_scope", "class_ids",
        "matching", "matching_iou", "metrics_weighted", "raw_candidate_note",
        "profile_sha256", "threshold_source",
    )}
    return result


def analyze_cache(raw_path, labels_dir, profile, names=None, device="cpu"):
    """Structural/label analysis, not an implicit authentication of old caches."""
    before = sha256_file(raw_path)
    result = analyze_records(iter_records(raw_path), labels_dir, profile, names, device)
    if before != sha256_file(raw_path):
        raise ValueError("Raw cache changed during analysis")
    result["source"] = {"raw_path": str(Path(raw_path).resolve()), "raw_sha256": before,
                        "export_provenance": "unverified_without_verified_cache_metadata",
                        "note": "若输入是旧conf>=0.2缓存，这是partial诊断，不能替代最终conf0.001全dev结果。"}
    return result


def selected_records(raw_path, names):
    names = safe_names(names)
    wanted, seen, records = set(names), set(), {}
    for record in iter_records(raw_path):
        validate_record(record)
        name = record["image"]
        if name in seen:
            raise ValueError(f"Duplicate raw record: {name}")
        seen.add(name)
        if name in wanted:
            records[name] = record
    if set(records) != wanted:
        raise ValueError("Selected names are not covered by the raw cache")
    return [records[name] for name in names]


def scientific_metrics(records, labels_dir, profile, names=None, device="cpu"):
    """Re-match each image at AP0.5..0.95 and concatenate before AP computation.

    This calls the original metrics_for_arrays ONCE, never averages shard AP.
    AP is the frozen local Ultralytics contract, not full COCO official AP.
    """
    validate_profile(profile)
    names = _image_names_or_verify_class_names(names, profile)
    stats = {key: [] for key in ("tp", "tp_fixed", "conf", "pred_cls", "target_cls")}
    image_count = 0
    for _, gt_cls, _, pred_cls, _, conf, iou in _frames(records, labels_dir, names, device):
        correct = _stage1().match_predictions(pred_cls, gt_cls, iou)
        kept = conf >= 0.2
        fixed = np.zeros(len(conf), dtype=bool)
        fixed[kept] = _stage1().match_predictions(pred_cls[kept], gt_cls, iou[:, kept])[:, 0]
        for key, value in (("tp", correct), ("tp_fixed", fixed), ("conf", conf),
                           ("pred_cls", pred_cls), ("target_cls", gt_cls)):
            stats[key].append(value)
        image_count += 1
    arrays = {key: np.concatenate(parts, axis=0) for key, parts in stats.items()}
    names_map = {int(key): value for key, value in profile["checkpoint_names"].items()}
    metrics = _stage1().metrics_for_arrays(**arrays, names=names_map, report_conf=0.2)
    metrics.update(
        image_count=image_count, matching="frozen_run_baseline.match_predictions",
        source="recomputed_from_per_image_raw; one_global_metrics_for_arrays_call; no_shard_AP_average",
        iou_device=device,
        computation_note="仅帧IoU按device执行；冻结匹配与科研AP为CPU/NumPy，不宣称AP已GPU加速。",
        raw_candidate_note=RAW_NOTE,
    )
    return metrics


def _reference(case):
    cls, box = case.get("gt_class"), case.get("gt_box")
    if box is None:
        cls, box = case.get("overlap_gt_class"), case.get("overlap_gt_box")
    return cls, box


def _area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def select_research_subset(analysis, profile, *, limit=128, case_limit=64, offset=0):
    """Actual-error distribution, ranking-only weights, objective TP controls.

    Pages expose more cases without increasing the per-page pixel pool. There
    is no class whitelist, class11 preference, network interpretation or edit.
    """
    if type(limit) is not int or not 2 <= limit <= 128 or type(offset) is not int or offset < 0:
        raise ValueError("Research page requires 2..128 images and a non-negative offset")
    if type(case_limit) is not int or case_limit < 1:
        raise ValueError("case_limit must be positive")
    errors = [case for case in analysis["cases"] if case["metric_contribution"]["fp"]
              or case["metric_contribution"]["fn"]]
    strata = defaultdict(list)
    for case in errors:
        cls, _ = _reference(case)
        if cls is None:
            cls = case["pred_class"]
        strata[(cls, case["error_type"])].append(case)
    # Weighted fair ordering: strata's next ticket = index / actual weighted
    # mass. This samples the observed distribution, rather than preselecting
    # a class or taking only the largest error type. Group diversity breaks ties.
    tickets = []
    for (cls, kind), values in sorted(strata.items()):
        ordered = sorted(values, key=lambda c: json_sha256(["traffic-research-v1", c["case_id"]]))
        groups, diverse, repeated = set(), [], []
        for case in ordered:
            key = group_key(case["image"])
            (repeated if key in groups else diverse).append(case)
            groups.add(key)
        mass = len(values) * profile["research_weights"][str(cls)]
        for index, case in enumerate(diverse + repeated):
            tickets.append(((index + 0.5) / mass, json_sha256(case["case_id"]), case))
    ordered_errors = [row[2] for row in sorted(tickets, key=lambda row: row[:2])]
    selected, seen_images = [], set()
    for case in ordered_errors[offset:]:
        if case["image"] in seen_images:
            continue
        selected.append(case)
        seen_images.add(case["image"])
        if len(selected) >= min(case_limit, limit // 2):
            break
    correct = [case for case in analysis["cases"] if case["error_type"] == "tp"
               and case["metric_scope"] == "business/user_thresholds@IoU.3"]
    controls, images = [], [case["image"] for case in selected]
    for error in selected:
        cls, box = _reference(error)
        if cls is None or box is None or not _area(box):
            controls.append({"error_case_id": error["case_id"], "control_case_id": None,
                             "status": "no_gt_reference; no fabricated same-GT-class control"})
            continue
        candidates = [case for case in correct if case["gt_class"] == cls
                      and case["image"] != error["image"] and _area(case["gt_box"]) > 0]
        if not candidates:
            controls.append({"error_case_id": error["case_id"], "control_case_id": None,
                             "status": "no_same_GT_class_TP_on_a_different_filename"})
            continue
        control = min(candidates, key=lambda c: (
            group_key(c["image"]) == group_key(error["image"]),
            abs(math.log(_area(c["gt_box"]) / _area(box))), c["case_id"]))
        if control["image"] not in images:
            images.append(control["image"])
        controls.append({
            "error_case_id": error["case_id"], "control_case_id": control["case_id"],
            "error_image": error["image"], "control_image": control["image"],
            "gt_class": cls, "area_ratio": _area(control["gt_box"]) / _area(box),
            "cross_filename_group": group_key(control["image"]) != group_key(error["image"]),
            "status": "same_GT_class_area_nearest_cross_group_preferred",
            "note": "客观正确对照关联，不是网络机制或因果解释。",
        })
    if not images:  # A perfect fixture/dev set still gets an honest TP-only page.
        images = sorted({case["image"] for case in correct},
                        key=lambda name: json_sha256(["traffic-tp-v1", name]))[offset:offset + limit]
    return {
        "images": safe_names(images), "selected_case_ids": [case["case_id"] for case in selected],
        "control_pairs": controls, "offset": offset, "pixel_pool_limit": limit,
        "source_error_count": len(errors), "source_error_distribution": {
            f"{cls}:{kind}": len(values) for (cls, kind), values in sorted(strata.items())},
        "selected_error_distribution": dict(Counter(
            f"{_reference(case)[0] if _reference(case)[0] is not None else case['pred_class']}:{case['error_type']}"
            for case in selected)),
        "note": "development实际错误分布的研究页，非holdout；权重只影响排序，默认最多128图；固定eval subset另行确定。",
    }


def verify_artifact_files(files, root):
    root = Path(root).resolve()
    for name, expected in files.items():
        path = Path(name)
        if not path.is_absolute() or not path.resolve().is_relative_to(root):
            raise ValueError("Artifact path escapes its output directory")
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Completed artifact missing or hash mismatch: {path}")
    return True


def _render_images(records, labels_dir, images_dir, output, profile, cases, case_ids):
    import cv2

    image_dir, annotated_dir = output / "images", output / "annotated"
    image_dir.mkdir()
    annotated_dir.mkdir()
    by_name = defaultdict(list)
    for case in cases:
        if not case_ids or case["case_id"] in case_ids:
            by_name[case["image"]].append(case)
    exports = []
    quality = profile["evidence"]["render_jpeg_quality"]
    for record in records:
        name = record["image"]
        source = contained_file(images_dir, name)
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None or list(image.shape[:2]) != [record["height"], record["width"]]:
            raise ValueError(f"Render dimensions differ from raw: {name}")
        annotated = image.copy()
        labels = _labels(labels_dir, name)
        boxes = _gt_boxes(labels, record["width"], record["height"])

        def draw(box, text, color, thickness=2):
            a, b, c, d = [int(round(value)) for value in box]
            cv2.rectangle(annotated, (a, b), (c, d), color, thickness)
            cv2.putText(annotated, text, (max(0, a), max(12, b - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

        for index, (label, box) in enumerate(zip(labels, boxes)):
            draw(box, f"GT{index} cls={int(label[0])}", (0, 180, 0), 1)
        for case in by_name[name]:
            if case["pred_box"] is not None:
                color = (255, 220, 0) if case["error_type"] == "tp" else (0, 0, 240)
                draw(case["pred_box"], f"{case['error_type']} cls={case['pred_class']} "
                     f"c={case['confidence']:.3f} t={case['threshold']}", color)
            candidate = case.get("counterfactual_low_candidate")
            if candidate:
                draw(candidate["box"], f"returned low c={candidate['confidence']:.3f}", (0, 210, 255))
        filename = json_sha256(name)[:20] + ".jpg"
        paths = []
        for directory, pixels in ((image_dir, image), (annotated_dir, annotated)):
            path = directory / filename
            ok, encoded = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise ValueError(f"JPEG encoding failed: {name}")
            with new_file(path, binary=True) as stream:
                stream.write(memoryview(encoded))
            paths.append(str(path))
        exports.append({"image": name, "source_image": str(source),
                        "jpeg": paths[0], "annotated_jpeg": paths[1]})
    return exports


def write_evidence(raw_path, selected_names, labels_dir, output, profile, state_sha256,
                   device="cpu", *, images_dir=None, selection=None, version="W000"):
    """Create workspace-shaped evidence plus representative/control host JPEGs.

    Existing completed, identical evidence is hash-verified and returned without
    overwrite. An incomplete/unowned output is rejected. The helper does not
    construct or modify a ResearchWorkspace. Cases' pred_index indexes the
    business-filtered predictions.jsonl; raw_pred_index indexes predictions_raw.
    """
    import fcntl

    validate_profile(profile)
    if (type(state_sha256) is not str or len(state_sha256) != 64
            or any(char not in "0123456789abcdef" for char in state_sha256)):
        raise ValueError("state_sha256 must be a full canonical-state SHA256")
    selected_names = safe_names(selected_names)
    if len(selected_names) > profile["evidence"]["pixel_pool_limit"]:
        raise ValueError("Evidence pixel pool exceeds the profile limit; use another page")
    labels_dir, output = Path(labels_dir).resolve(), Path(output).resolve()
    if images_dir is None:
        images_dir = labels_dir.parent.parent / "images" / labels_dir.name
    images_dir = Path(images_dir).resolve()
    raw_hash = sha256_file(raw_path)
    audit = audit_manifest(selected_names, images_dir, labels_dir)
    identity = {
        "raw_sha256": raw_hash, "names_sha256": json_sha256(selected_names),
        "profile_sha256": json_sha256(profile), "state_sha256": state_sha256,
        "data_sha256": audit["data_sha256"], "version": version,
        "selection_sha256": json_sha256(selection),
    }
    if output.exists() and any(output.iterdir()) and not (output / "manifest.json").is_file():
        raise FileExistsError("Incomplete/unowned evidence output; use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (output / ".evidence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            previous = read_json(manifest_path)
            if previous.get("status") != "complete" or previous.get("identity") != identity:
                raise ValueError("Completed evidence identity differs; refusing overwrite")
            verify_artifact_files(previous["files"], output)
            return previous
        records = selected_records(raw_path, selected_names)
        analysis = analyze_records(records, labels_dir, profile, selected_names, device)
        for case in analysis["cases"]:
            case["version"] = version
        selected_ids = set((selection or {}).get("selected_case_ids", []))
        control_pairs = (selection or {}).get("control_pairs", [])
        selected_ids.update(pair["control_case_id"] for pair in control_pairs if pair.get("control_case_id"))
        available = {case["case_id"] for case in analysis["cases"]}
        if not selected_ids.issubset(available):
            raise ValueError("Representative/control case is not in the selected evidence")
        representatives = [case for case in analysis["cases"] if case["case_id"] in selected_ids]
        filtered = []
        for record in records:
            _, scores, classes = _pred_arrays(record["detections"])
            kept = _kept(scores, classes, profile["thresholds"])
            filtered.append({**record, "detections": [record["detections"][int(index)] for index in kept]})
        paths = {
            "cases_file": output / "cases.jsonl", "images_file": output / "images.json",
            "images_manifest": output / "images_manifest.json",
            "predictions_file": output / "predictions.jsonl",
            "raw_predictions_file": output / "predictions_raw.jsonl",
            "representative_cases_file": output / "representative_cases.jsonl",
            "controls_file": output / "correct_controls.json", "audit_file": output / "audit.json",
        }
        write_jsonl_new(paths["cases_file"], analysis["cases"])
        write_json_new(paths["images_file"], analysis["image_rows"])
        write_json_new(paths["images_manifest"], selected_names)
        write_jsonl_new(paths["predictions_file"], filtered)
        write_jsonl_new(paths["raw_predictions_file"], records)
        write_jsonl_new(paths["representative_cases_file"], representatives)
        write_json_new(paths["controls_file"], control_pairs)
        write_json_new(paths["audit_file"], audit)
        exports = _render_images(records, labels_dir, images_dir, output, profile,
                                 analysis["cases"], selected_ids)
        if audit_manifest(selected_names, images_dir, labels_dir)["data_sha256"] != audit["data_sha256"]:
            raise ValueError("Evidence inputs changed during rendering")
        if sha256_file(raw_path) != raw_hash:
            raise ValueError("Raw cache changed during evidence export")
        files = {str(path): sha256_file(path) for path in paths.values()}
        for row in exports:
            for key in ("jpeg", "annotated_jpeg"):
                files[row[key]] = sha256_file(row[key])
        manifest = {
            "schema_version": 1, "status": "complete", "identity": identity,
            "version": version, "state_sha256": state_sha256,
            "images": len(selected_names), "cases": len(analysis["cases"]),
            "by_type": dict(Counter(case["error_type"] for case in analysis["cases"])),
            **{key: str(path) for key, path in paths.items()}, "files": files,
            "profile": profile, "metric_scope": "business/user_thresholds@IoU.3",
            "image_exports": exports, "control_pairs": control_pairs,
            "evaluator": str(PROJECT / "stage-2-base" / "evaluate_candidate.py"),
            "report_conf": None,
            "note": "Development-derived research evidence only, not holdout or an independent official metric. JPEGs are host render only.",
            "raw_candidate_note": RAW_NOTE,
        }
        write_json_new(manifest_path, manifest)
        return manifest
