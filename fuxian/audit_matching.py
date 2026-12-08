"""Compare GPU matching against historical CPU matching on saved predictions."""
from pathlib import Path
import json
import sys
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import run_wsp as r
import numpy as np
import torch
from PIL import Image


def main():
    reports = {}
    paths = [
        BASE / "runs/paper_conservative/global_full13356",
        BASE / "runs/paper_conservative/global_paper_gate_full13356",
        BASE / "runs/paper_conservative/native_control_full13356",
        BASE / "runs/fixed_default_suite/val_coco_part_4/shipped_gate_only",
        BASE / "runs/fixed_default_suite/val_coco_part_4/paper_gate_only",
    ]
    for path in paths:
        if not (path / "run.json").is_file():
            continue
        report = {"images": 0, "ap_match_differences": 0, "fixed_match_differences": 0,
                  "comparison": "historical CPU IoU/matching vs saved actual GPU matching",
                  "examples": []}
        for shard in range(4):
            with np.load(path / f"stats_{shard}.npz", allow_pickle=False) as z:
                pred_offsets = np.concatenate(([0], np.cumsum(z["pred_counts"])))
                actual_tp = z["tp"]
                actual_fixed = z["tp_fixed"]
                actual_names = z["image_names"]
            with (path / f"predictions_{shard}.jsonl").open() as stream:
                for index, line in enumerate(stream):
                    item = json.loads(line)
                    name = item["image"]
                    if name != actual_names[index]:
                        raise RuntimeError("Saved predictions do not align with actual GPU statistics")
                    labels = r.stage1.read_labels(r.ROOT / "datasets/labels/val_coco_part_4" /
                                                  Path(name).with_suffix(".txt"), 20)
                    # Header only: no image inference or decoding is repeated.
                    with Image.open(r.ROOT / "datasets/images/val_coco_part_4" / name) as image:
                        w, h = image.size
                    targets = np.concatenate((labels[:, 1:3] - labels[:, 3:5] / 2,
                                              labels[:, 1:3] + labels[:, 3:5] / 2), 1)
                    targets *= np.array([w, h, w, h], dtype=np.float32)
                    pred = np.asarray(item["boxes_xyxy"], dtype=np.float32).reshape(-1, 4)
                    cls = np.array(item["classes"], dtype=np.int64)
                    tc = labels[:, 0].astype(np.int64)
                    cpu_iou = r.box_iou(torch.from_numpy(targets), torch.from_numpy(pred)).numpy()
                    loc = slice(pred_offsets[index], pred_offsets[index + 1])
                    diff = int((r.stage1.match_predictions(cls, tc, cpu_iou) !=
                                actual_tp[loc]).sum())
                    kept = np.asarray(item["scores"]) >= .2
                    cpu_fixed = r.stage1.match_predictions(cls[kept], tc, cpu_iou[:, kept])[:, 0]
                    fdiff = int((cpu_fixed != actual_fixed[loc][kept]).sum())
                    report["ap_match_differences"] += diff
                    report["fixed_match_differences"] += fdiff
                    report["images"] += 1
                    if diff or fdiff:
                        report["examples"].append({"image": name, "ap": diff, "fixed": fdiff})
                    if report["images"] % 2000 == 0:
                        print(f"{path.name}: {report['images']} checked", flush=True)
        reports[str(path.relative_to(BASE))] = report
        r.dump(BASE / "runs/matching_device_audit.json", reports)
        if report["images"] != 13356:
            raise RuntimeError("Audit coverage incomplete")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
