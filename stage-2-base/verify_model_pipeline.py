#!/usr/bin/env python
"""Real-model acceptance: W000 registration, capture, no-op reload, evaluation.

This uses the real checkpoint, real images and the frozen Stage-1 P/R contract.
It never starts a research loop and never edits the source weights or labels.
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from adapters.yolo26 import Yolo26Adapter  # noqa: E402
from kernel import state as state_kernel  # noqa: E402

SOURCE = ROOT.parent / "checkpoint" / "last.pt"
SOURCE_SHA = "7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2"
IMAGES = ROOT.parent / "datasets" / "images" / "val_coco_part_4"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--skip-evaluate", action="store_true")
    args = parser.parse_args()
    report = {"source_sha256": SOURCE_SHA, "steps": {}}
    started = time.monotonic()

    adapter = Yolo26Adapter(SOURCE, expected_sha256=SOURCE_SHA,
                            registry_root=ROOT / ".runtime" / "model" / "registry")
    report["inspect"] = {key: adapter.inspect()[key] for key in
                         ("adapter", "task", "end2end", "fused", "counts", "head",
                          "architecture_sha256", "state_sha256")}

    t = time.monotonic()
    version = adapter.ensure_baseline()
    resolved = adapter.read(version)
    report["steps"]["register"] = {
        "version": version, "seconds": round(time.monotonic() - t, 3),
        "read_hash_matches": state_kernel.state_hash(resolved) == adapter.inspect()["state_sha256"],
        "tensor_count": len(resolved),
    }

    names = sorted(path.name for path in IMAGES.iterdir()
                   if path.suffix.lower() in {".jpg", ".jpeg", ".png"})[:max(1, args.limit)]
    images = [IMAGES / name for name in names]
    capture = ["model.10", "model.23"]

    t = time.monotonic()
    baseline = adapter.forward(resolved, images[:1], capture=capture)
    report["steps"]["forward_capture"] = {
        "seconds": round(time.monotonic() - t, 3), "images": names[:1],
        "input_shape": baseline["images"][0]["input_shape"],
        "prediction_shape": [len(baseline["images"][0]["predictions"]),
                             len(baseline["images"][0]["predictions"][0])
                             if baseline["images"][0]["predictions"] else 0],
        "captures": {key: {k: value[k] for k in ("shape", "dtype", "mean", "abs_mean")}
                     for key, value in baseline["captures"].items()},
    }
    identity = adapter.forward(
        resolved, images[:1], capture=capture,
        interventions={"model.10": {"op": "scale", "factor": 1.0}},
    )
    report["steps"]["noop_intervention"] = {
        "predictions_bit_equal": identity["images"][0]["predictions"]
        == baseline["images"][0]["predictions"],
    }
    ablated = adapter.forward(
        resolved, images[:1], interventions={"model.10": {"op": "zero"}},
    )
    report["steps"]["real_intervention"] = {
        "zero_layer10_changed_predictions": ablated["images"][0]["predictions"]
        != baseline["images"][0]["predictions"],
        "prediction_rows": len(ablated["images"][0]["predictions"]),
    }

    export_path = ROOT / ".runtime" / "model" / "exports" / (
        "W000-" + adapter.inspect()["state_sha256"][:16] + ".pt")
    t = time.monotonic()
    if export_path.exists():
        from kernel.common import sha256_file
        export = {"path": str(export_path), "sha256": sha256_file(export_path),
                  "bytes": export_path.stat().st_size, "reused": True}
    else:
        export = adapter.export(resolved, export_path)
    report["steps"]["export"] = {"seconds": round(time.monotonic() - t, 3), **export}

    if not args.skip_evaluate:
        t = time.monotonic()
        original_eval = adapter.evaluate(SOURCE, limit=args.limit)
        export_eval = adapter.evaluate(export_path, limit=args.limit)
        report["steps"]["evaluate"] = {
            "seconds": round(time.monotonic() - t, 3),
            "original": {
                "images": original_eval["image_count"],
                "weights_sha256": original_eval["weights_sha256"],
                "detections_sha256": original_eval["detections_sha256"],
                "fixed": original_eval["metrics"]["fixed_confidence"],
                "map50": original_eval["metrics"]["map50"],
            },
            "export": {
                "images": export_eval["image_count"],
                "weights_sha256": export_eval["weights_sha256"],
                "detections_sha256": export_eval["detections_sha256"],
                "fixed": export_eval["metrics"]["fixed_confidence"],
                "map50": export_eval["metrics"]["map50"],
            },
            "predictions_identical": (original_eval["detections_sha256"]
                                      == export_eval["detections_sha256"]),
            "metrics_identical": original_eval["metrics"] == export_eval["metrics"],
            "image_lists_identical": original_eval["images"] == export_eval["images"],
        }

    report["seconds"] = round(time.monotonic() - started, 3)
    report["passed"] = (
        report["steps"]["register"]["read_hash_matches"]
        and report["steps"]["noop_intervention"]["predictions_bit_equal"]
        and report["steps"]["export"].get("bit_exact", True)
        and (args.skip_evaluate or (
            report["steps"]["evaluate"]["predictions_identical"]
            and report["steps"]["evaluate"]["metrics_identical"]))
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
