"""Deterministic feedback from existing captures; no API or new model forward."""

from pathlib import Path

import numpy as np

from kernel.common import Journal, atomic_json, read_json, sha256_file


def close_existing_r3(asset_root, setup_path, *, device="cuda:3"):
    from adapters.yolo26 import map_raw_predictions
    from lab import business
    from lab.captures import CaptureStore

    asset_root = Path(asset_root).resolve()
    target = asset_root / "r3-feedback.json"
    setup = read_json(setup_path)
    names = business.read_json(setup["development_manifest"])
    project = Path(setup_path).resolve().parents[2]
    images_dir = project / "datasets/images/val_coco_part_4"
    labels_dir = project / "datasets/labels/val_coco_part_4"
    profile = business.load_profile(setup["profile"])
    store = CaptureStore(asset_root / "captures", [images_dir / name for name in names])
    programs = asset_root / "workspace/sandbox/jobs"
    output = programs / "p-e980084cfac4e095/out"
    manifest = read_json(output / "detect_manifest.json")
    archive_path = output / "detect_outputs.npz"
    archive_sha = sha256_file(archive_path)
    if target.exists():
        result = read_json(target)
        if result["archive_sha256"] != archive_sha:
            raise ValueError("R3 archive changed after feedback")
        return result
    captures = {
        row["capture_id"]: store.select([row["capture_id"]])[0] for row in manifest
    }
    # These are the original live raw-forward observations, not inferred boxes.
    live = {}
    for entry in Journal(asset_root / "workspace/journal.jsonl").verify():
        event = entry["event"]
        obs = event.get("observation", {})
        cid = obs.get("capture_artifacts", {}).get("capture_id")
        if event.get("kind") == "forward_capture" and cid in captures:
            live[cid] = {row["image"]: row for row in obs["images"]}
    if set(live) != set(captures):
        raise ValueError("Missing live-forward reference for archived R3 arrays")
    records = {}
    with np.load(archive_path, allow_pickle=False) as archive:
        if len(archive.files) != len(manifest) or len(manifest) != 12:
            raise ValueError("R3 must contain exactly twelve unique arrays")
        for row in manifest:
            capture = captures[row["capture_id"]]
            info = next(item for item in capture["images"] if item["image"] == row["image"])
            artifact = next(item for item in capture["files"]
                            if item["image"] == row["image"] and item["module_slot"] == "model.23")
            raw = archive[row["key"]]
            source = np.load(Path(capture["root"]) / artifact["name"], allow_pickle=False)
            if not np.array_equal(raw, source) or raw.shape != (1, 300, 6):
                raise ValueError("R3 extraction does not match the original capture")
            if raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise ValueError("Invalid R3 numeric output")
            mapped = map_raw_predictions(raw, info["input_shape"], info["height"], info["width"])
            reference = live[row["capture_id"]][row["image"]]
            top = sorted(mapped.tolist(), key=lambda box: box[4], reverse=True)[:5]
            if (len(mapped) != reference["prediction_count"]
                    or not np.allclose(top, reference["top_predictions"], rtol=0, atol=0.0001)):
                raise ValueError("Archived coordinate mapping differs from live adapter")
            keep = mapped[:, 4] >= profile["inference"]["ap_conf"]
            detections = []
            for box in mapped[keep]:
                x1, y1, x2, y2, confidence, cls = box
                detections.append([
                    float((x1 + x2) / 2), float((y1 + y2) / 2),
                    float(x2 - x1), float(y2 - y1), float(confidence), int(cls),
                ])
            records.setdefault(row["version"], []).append({
                "image": row["image"], "width": info["width"], "height": info["height"],
                "detections": detections,
            })
    image_names = [row["image"] for row in records["W000"]]
    analyses = {
        version: business.analyze_records(rows, labels_dir, profile, image_names, device=device)
        for version, rows in records.items()
    }
    # All GTs are matched by the existing business evaluator, including competition.
    gt_states = {}
    for version, analysis in analyses.items():
        gt_states[version] = {
            (case["image"], case["gt_index"]): case["error_type"] == "tp"
            for case in analysis["cases"] if case.get("gt_index") is not None
        }
    base = gt_states["W000"]
    comparisons = {}
    for version in ("W007", "W009"):
        now = gt_states[version]
        if set(now) != set(base):
            raise ValueError("R3 versions differ in GT identity")
        repaired = [{"image": key[0], "gt_index": key[1]}
                    for key in base if not base[key] and now[key]]
        broken = [{"image": key[0], "gt_index": key[1]}
                  for key in base if base[key] and not now[key]]
        comparisons[version] = {"repaired": repaired, "broken": broken,
                                "repair_count": len(repaired), "breakage_count": len(broken)}
    # The original two new FN images; there may be multiple class16 GTs.
    predicted = {}
    for version in ("W007", "W009"):
        rows = []
        for image in image_names[:2]:
            baseline_fns = [case for case in analyses["W000"]["cases"]
                            if case["image"] == image and case.get("gt_class") == 16
                            and case.get("gt_index") is not None and case["error_type"] != "tp"]
            rows.extend({"image": image, "gt_index": case["gt_index"],
                         "actual_tp": gt_states[version][(image, case["gt_index"])],
                         "predicted_tp": version == "W009" and image == image_names[0]}
                        for case in baseline_fns)
        predicted[version] = rows
    # Raw/unfused versus Stage1 fused is a separate comparison, not silent equality.
    stage1_rows = business.selected_records(setup["raw_predictions"], image_names)
    reference_analysis = business.analyze_records(
        stage1_rows, labels_dir, profile, image_names, device=device)
    result = {
        "status": "complete", "scope": "four development images, exploratory R3",
        "api_calls": 0, "new_model_forwards": 0, "iou_device": device,
        "archive_sha256": archive_sha, "images": image_names,
        "coordinate_validation": "exact archived arrays + shared live mapper + live top-five references",
        "matching": "existing business confidence-first one-to-one, user thresholds, IoU0.3",
        "metrics": {version: {k: value["business"][k] for k in
                             ("tp", "fp", "fn", "precision", "recall", "f1")}
                    for version, value in analyses.items()},
        "stage1_fused_reference": {k: reference_analysis["business"][k]
                                  for k in ("tp", "fp", "fn")},
        "comparisons": comparisons, "predeclared_new_fn_predictions": predicted,
        "limitations": [
            "Same-session reuse, not independent with/without-knowledge comparison.",
            "Raw/unfused capture is not silently treated as Stage1 fused inference.",
            "Net TP changes are separate from individually repaired/broken GTs.",
        ],
    }
    atomic_json(target, result, create=True)
    return result
