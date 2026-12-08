"""GPU paired filename-group bootstrap of fixed-threshold F1, not AP."""
from pathlib import Path
import json
import sys
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import run_wsp as r
import numpy as np
import torch


def counts_from_candidate(out):
    records = {}
    for shard in range(4):
        with np.load(out / f"stats_{shard}.npz", allow_pickle=False) as z:
            p_off = np.concatenate(([0], np.cumsum(z["pred_counts"])))
            for i, name in enumerate(z["image_names"]):
                idx = slice(p_off[i], p_off[i + 1])
                keep = z["conf"][idx] >= .2
                records[str(name)] = (int(z["tp_fixed"][idx][keep].sum()), int(keep.sum()),
                                      int(z["target_counts"][i]))
    return records


def baseline_counts(run, gt):
    records = {}
    for shard in range(4):
        directory = run / "shards" / f"gpu_{shard}"
        with np.load(directory / "stats.npz", allow_pickle=False) as z:
            selected_tp = z["tp_fixed"][z["conf"] >= .2]
        offset = 0
        with (directory / "predictions.jsonl").open() as stream:
            for line in stream:
                item = json.loads(line)
                name, count = item["image"], len(item["detections"])
                records[name] = (int(selected_tp[offset:offset + count].sum()), count, gt[name][2])
                offset += count
        if offset != len(selected_tp):
            raise RuntimeError("Historical baseline fixed prediction counts do not match cached statistics")
    return records


def main():
    paths = {
        "IR_conservative": BASE / "runs/paper_conservative/global_full13356",
        "IR_conservative_paper_gate": BASE / "runs/paper_conservative/global_paper_gate_full13356",
        "native_control": BASE / "runs/paper_conservative/native_control_full13356",
        "shipped_gate_only": BASE / "runs/fixed_default_suite/val_coco_part_4/shipped_gate_only",
        "paper_gate_only": BASE / "runs/fixed_default_suite/val_coco_part_4/paper_gate_only",
    }
    candidates = {}
    for name, path in paths.items():
        if (path / "run.json").is_file():
            candidates[name] = counts_from_candidate(path)
    if not candidates:
        raise RuntimeError("No complete candidate")
    gt = next(iter(candidates.values()))
    baseline = baseline_counts(r.ROOT / "stage-1/runs/20261202_190950_670359", gt)
    if set(baseline) != set(gt):
        raise RuntimeError("Candidate and baseline image sets differ")
    expected_fixed = json.loads((r.ROOT / "stage-1/runs/20261202_190950_670359/metrics.json").read_text())["fixed_confidence"]
    totals = np.array(list(baseline.values())).sum(0)
    if (int(totals[0]), int(totals[1] - totals[0]), int(totals[2] - totals[0])) != (
            expected_fixed["tp"], expected_fixed["fp"], expected_fixed["fn"]):
        raise RuntimeError("Reconstructed baseline TP/FP/FN differs from historical full metrics")
    for name in candidates:
        for image in baseline:
            if baseline[image][2] != candidates[name][image][2]:
                raise RuntimeError("Paired images have different GT counts")
    torch.manual_seed(20261207)
    reports = {"method": "paired filename-prefix-before-ra cluster bootstrap; fixed conf .2 F1 only",
               "replicates": 10000, "device": "cuda:0",
               "limitations": "CI is conditional on this checkpoint/configuration and historical grouping; "
               "not a bootstrap CI for AP, not independent reseeding/training, not proof of semantic independence.",
               "scopes": {}}
    for scope in ("development", "holdout"):
        membership = r.splits()[scope]
        groups = sorted(set(n.split("ra", 1)[0] for n in membership))
        lookup = {g: i for i, g in enumerate(groups)}

        def group_sum(records):
            totals = np.zeros((len(groups), 3), dtype=np.int64)
            for n in membership:
                totals[lookup[n.split("ra", 1)[0]]] += records[n]
            return torch.as_tensor(totals, device="cuda:0", dtype=torch.float64)

        base = group_sum(baseline)
        idx = torch.randint(len(groups), (10000, len(groups)), device="cuda:0")
        bsum = base[idx].sum(1)
        bf = 2 * bsum[:, 0] / (bsum[:, 1] + bsum[:, 2]).clamp(min=1)
        scope_report = {"images": len(membership), "groups": len(groups), "candidates": {}}
        total_base = base.sum(0)
        base_point = 2 * total_base[0] / (total_base[1] + total_base[2])
        for name, records in candidates.items():
            grouped = group_sum(records)
            csum = grouped[idx].sum(1)
            cf = 2 * csum[:, 0] / (csum[:, 1] + csum[:, 2]).clamp(min=1)
            delta = (cf - bf) * 100
            ci = torch.quantile(delta, torch.tensor([.025, .975], device="cuda", dtype=torch.float64))
            total = grouped.sum(0)
            point = (2 * total[0] / (total[1] + total[2]) - base_point) * 100
            scope_report["candidates"][name] = {
                "delta_f1_percentage_points": float(point),
                "paired_group_bootstrap_95pct_ci_pp": ci.tolist(),
                "fraction_bootstrap_delta_positive": float((delta > 0).double().mean())}
        reports["scopes"][scope] = scope_report
    r.dump(BASE / "runs/f1_bootstrap.json", reports)
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
