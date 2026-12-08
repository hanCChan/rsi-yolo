"""Deterministic per-object comparison of existing caches; no model/API calls."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import business
from kernel.common import read_json, sha256_file


def compare_cases(before, after, *, parent, version, device="cpu"):
    def index(cases):
        ground_truth, false_positives = {}, defaultdict(list)
        for case in cases:
            contribution = case.get("metric_contribution", {})
            if contribution.get("tp") or contribution.get("fn"):
                key = (case["image"], case["gt_index"])
                if key in ground_truth:
                    raise ValueError("Duplicate GT identity in paired evidence")
                ground_truth[key] = case
            elif contribution.get("fp"):
                false_positives[(case["image"], case["pred_class"])].append(case)
        return ground_truth, false_positives

    old, old_fp = index(before)
    new, new_fp = index(after)
    if set(old) != set(new):
        raise ValueError("Paired caches must have exactly the same GT identities")
    rows, repaired, broken = [], 0, 0
    for key in sorted(old):
        left, right = old[key], new[key]
        if (left["gt_class"] != right["gt_class"] or left["gt_box"] != right["gt_box"]):
            raise ValueError("GT geometry/class changed between caches")
        was_tp, is_tp = left["error_type"] == "tp", right["error_type"] == "tp"
        change = ("repaired_fn" if not was_tp and is_tp else
                  "broken_tp" if was_tp and not is_tp else
                  "preserved_tp" if is_tp else "persistent_fn")
        repaired += change == "repaired_fn"
        broken += change == "broken_tp"
        rows.append({"change": change, "image": key[0], "gt_index": key[1],
                     "gt_class": left["gt_class"], "gt_box": left["gt_box"],
                     "parent": parent, "version": version,
                     "before": {**left, "version": parent}, "after": {**right, "version": version}})
    added, removed, retained, ambiguous = 0, 0, 0, 0
    for key in sorted(set(old_fp) | set(new_fp)):
        left, right = old_fp[key], new_fp[key]
        # Preserve duplicate multiplicity. Geometry jitter is not itself an
        # added/removed FP. This is an operational cross-version association,
        # not a claim that internal anchor identity survived Top-K.
        iou = business._iou(
            np.asarray([row["pred_box"] for row in left], dtype=np.float32).reshape(-1, 4),
            np.asarray([row["pred_box"] for row in right], dtype=np.float32).reshape(-1, 4),
            device=device)
        edges = sorted((-float(iou[i, j]), i, j)
                       for i in range(len(left)) for j in range(len(right)) if iou[i, j] >= 0.5)
        ambiguous += sum(int((iou[i] >= 0.5).sum() > 1) for i in range(len(left)))
        used_left, used_right = set(), set()
        for negative_overlap, i, j in edges:
            if i in used_left or j in used_right:
                continue
            used_left.add(i)
            used_right.add(j)
            retained += 1
            rows.append({"change": "persistent_fp", "image": key[0],
                         "parent": parent, "version": version,
                         "identity_iou": -negative_overlap,
                         "before": {**left[i], "version": parent},
                         "after": {**right[j], "version": version}})
        for index, case in enumerate(left):
            if index not in used_left:
                removed += 1
                rows.append({"change": "removed_fp", "image": key[0], "parent": parent,
                             "version": version, "before": {**case, "version": parent}, "after": None})
        for index, case in enumerate(right):
            if index not in used_right:
                added += 1
                rows.append({"change": "new_fp", "image": key[0], "parent": parent,
                             "version": version, "before": None, "after": {**case, "version": version}})
    return {"parent": parent, "version": version, "ground_truth": len(old),
            "repaired_fn": repaired, "broken_tp": broken, "new_fp": added,
            "removed_fp": removed, "persistent_fp": retained,
            "ambiguous_fp_associations": ambiguous, "rows": rows,
            "fp_identity_rule": "same image/class, descending IoU>=0.5, one-to-one; duplicates retained",
            "note": "FP identity is geometric association, not internal candidate identity; net TP is repaired minus broken."}


def from_caches(parent_raw, candidate_raw, *, names, labels_dir, profile,
                parent="W000", version="W037", device="cpu"):
    left = business.analyze_cache(parent_raw, labels_dir, profile, names, device)
    right = business.analyze_cache(candidate_raw, labels_dir, profile, names, device)
    result = compare_cases(left["cases"], right["cases"], parent=parent, version=version, device=device)
    result.update(
        images=len(names), profile_sha256=business.json_sha256(profile),
        parent_raw_sha256=sha256_file(parent_raw), candidate_raw_sha256=sha256_file(candidate_raw),
        business_before={key: left["business"][key] for key in ("precision", "recall", "f1", "tp", "fp", "fn")},
        business_after={key: right["business"][key] for key in ("precision", "recall", "f1", "tp", "fp", "fn")},
        api_calls=0, inference_calls=0, iou_device=device,
        source_note="Existing low-threshold post-TopK caches; weights/runtime provenance comes from the host evaluation.")
    if (result["repaired_fn"] - result["broken_tp"] != right["tp"] - left["tp"]
            or result["new_fp"] - result["removed_fp"] != right["fp"] - left["fp"]):
        raise ValueError("Per-object deltas do not reconcile with the aggregate")
    return result


def prepare_existing_feedback(asset_root, dataset_path, *, device):
    """Create once, and never modify existing W000..W037/session artifacts."""
    prior = Path(asset_root).parent / "traffic-research-04"
    validation = prior / "host-method-validation.json"
    if not validation.is_file():
        return None
    observed = read_json(validation)
    if observed.get("version") != "W037" or "research1024" not in observed.get("sets", {}):
        return None
    dataset = read_json(dataset_path, max_bytes=32 * 1024**2)
    integration = dataset["integration"]
    names = read_json(integration["research_manifest"])
    manifest_hash = sha256_file(integration["research_manifest"])
    if observed["sets"]["research1024"]["manifest_sha256"] != manifest_hash:
        raise ValueError("W037 evaluation belongs to a different research manifest")
    parent_raw = Path(integration["evidence_dir"]) / "predictions_raw.jsonl"
    candidate_raw = prior / "host-method-validation/research1024-raw.jsonl"
    directory = prior / "paired-research1024-v1"
    target = directory / "summary.json"
    inputs = {"parent_raw_sha256": sha256_file(parent_raw),
              "candidate_raw_sha256": sha256_file(candidate_raw),
              "manifest_sha256": manifest_hash,
              "profile_sha256": business.json_sha256(read_json(integration["profile"]))}
    if target.exists():
        saved = read_json(target)
        if any(saved.get(key) != value for key, value in inputs.items()):
            raise ValueError("Paired feedback input changed; do not reuse the old report")
        if sha256_file(directory / "changes.jsonl") != saved["changes_sha256"]:
            raise ValueError("Paired feedback artifact changed")
        return {**saved, "directory": str(directory)}
    if directory.exists():
        raise ValueError("Incomplete paired feedback directory; inspect it, do not overwrite")
    result = from_caches(
        parent_raw, candidate_raw, names=names,
        labels_dir=Path(asset_root).parents[2] / "datasets/labels/val_coco_part_4",
        profile=read_json(integration["profile"]), device=device)
    baseline = read_json(integration["research_baseline"])["business"]
    for key in ("tp", "fp", "fn"):
        if (result["business_before"][key] != baseline[key]
                or result["business_after"][key] != observed["sets"]["research1024"]["metrics"][key]):
            raise ValueError("Cached paired statistics disagree with the recorded GPU evaluations")
    directory.mkdir(mode=0o700)
    changes = result.pop("rows")
    business.write_jsonl_new(directory / "changes.jsonl", changes)
    result.update(inputs, changes_sha256=sha256_file(directory / "changes.jsonl"))
    business.write_json_new(target, result)
    return {**result, "directory": str(directory)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    args = parser.parse_args()
    import json
    print(json.dumps(prepare_existing_feedback(args.asset_root, args.dataset, device=args.device),
                     ensure_ascii=False, indent=2))
