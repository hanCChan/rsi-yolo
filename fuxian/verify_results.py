"""Read-only audit of completed local results, with evidence written only here."""
from pathlib import Path
import json
import sys
import zipfile
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import run_wsp as r


def main():
    suite = BASE / "runs/fixed_default_suite"
    summary = json.loads((suite / "summary.json").read_text())
    if summary["status"] != "completed":
        raise RuntimeError("The fixed experiment is not fully complete")
    original = r.checked_model(device="cpu")
    sd = original.model.state_dict()
    findings = {"status": "passed", "weights_sha256": r.stage1.sha256(r.WEIGHTS),
                "evaluator_sha256": r.stage1.sha256(r.ROOT / "stage-1/run_baseline.py"),
                "native_exports": {}, "archive_entries_verified": 0, "evaluations": {}}
    # Check the extracted distribution stayed byte-for-byte unchanged.
    with zipfile.ZipFile(BASE / "ODWSP-main.zip") as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            if archive.read(entry) != (BASE / entry.filename).read_bytes():
                raise RuntimeError(f"Upstream source modified: {entry.filename}")
            findings["archive_entries_verified"] += 1
    overlay_paths = []
    for directory in ("overlays_research2250", "overlays_paper_conservative", "overlays_native_control"):
        overlay_paths.extend(path for path in (BASE / "runs" / directory).glob("*.pt")
                             if not path.name.endswith("_yolo.pt"))
    for path in overlay_paths:
        overlay = r.torch.load(path, map_location="cpu", weights_only=True)
        native = r.YOLO(str(path.with_name(path.stem + "_yolo.pt")))
        new = native.model.state_dict()
        if set(sd) != set(new):
            raise RuntimeError("Native export changed architecture")
        for key in sd:
            expected = overlay["edits"].get(key, sd[key])
            if not r.torch.equal(new[key], expected):
                raise RuntimeError(f"Native export differs from overlay: {path.name} {key}")
        findings["native_exports"][str(path.relative_to(BASE))] = {
            "sha256": r.stage1.sha256(path.with_name(path.stem + "_yolo.pt")),
            "overlay_tensors": len(overlay["edits"]),
            "changed_tensors": sum(not r.torch.equal(sd[k], new[k]) for k in sd),
            "parameter_count": sum(p.numel() for p in native.model.parameters()),
        }
    evaluations = dict(summary["results"])
    for path in (BASE / "runs/paper_conservative").glob("*/metrics.json"):
        if (path.parent / "run.json").is_file():
            config = json.loads((path.parent / "run.json").read_text())
            command = config["command"]
            scope = command[command.index("--scope") + 1]
            evaluations[f"{scope}/extra:{path.parent.name}"] = json.loads(path.read_text())
    for run_name, results in evaluations.items():
        scope, variant = run_name.split("/")
        out = (BASE / "runs/paper_conservative" / variant.removeprefix("extra:")
               if variant.startswith("extra:") else suite / scope / variant)
        parts = []
        for shard in range(4):
            with r.np.load(out / f"stats_{shard}.npz", allow_pickle=False) as z:
                part = {k: z[k] for k in z.files}
            if sum(part["pred_counts"]) != len(part["conf"]):
                raise RuntimeError("Prediction offsets do not cover statistics")
            if sum(part["target_counts"]) != len(part["target_cls"]):
                raise RuntimeError("Ground-truth offsets do not cover statistics")
            if part["tp_fixed"].sum() > len(part["target_cls"]):
                raise RuntimeError("More true positives than GT")
            parts.append(part)
        names = r.np.concatenate([p["image_names"] for p in parts])
        expected = sorted(p.name for p in (r.ROOT / "datasets/images" / scope).iterdir()
                          if p.suffix.lower() in r.stage1.IMAGE_EXTS)
        if len(set(names)) != len(names) or set(names) != set(expected):
            raise RuntimeError("Coverage differs from the declared dataset")
        gt_count = sum(len(p["target_cls"]) for p in parts)
        if gt_count != results["evaluated"]["ground_truth_boxes"]:
            raise RuntimeError("Reported ground-truth count differs")
        # Recompute full metrics from low-threshold raw stats using frozen code.
        arrays = {k: r.np.concatenate([p[k] for p in parts])
                  for k in ("tp", "tp_fixed", "conf", "pred_cls", "target_cls")}
        recomputed = r.stage1.metrics_for_arrays(**arrays, names=original.names, report_conf=.2)
        for key in ("map50", "map50_95", "fixed_confidence", "per_class"):
            if recomputed[key] != results["evaluated"][key]:
                raise RuntimeError(f"Metric recomputation differs: {run_name} {key}")
        if scope == "val_coco_part_4":
            if gt_count != 43374:
                raise RuntimeError("Full set GT count differs from stage-1")
            if sum(results[k]["images"] for k in ("research", "development", "holdout")) != 13356:
                raise RuntimeError("Partition image counts do not sum to full")
        findings["evaluations"][run_name] = {"images": len(names), "gt_boxes": gt_count,
                                            "metrics_exactly_recomputed": True}
    r.dump(suite / "verification.json", findings)
    print(json.dumps(findings, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
