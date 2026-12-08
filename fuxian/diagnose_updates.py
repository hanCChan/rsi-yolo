"""Measure the actual winner-confidence/logit mechanism on research images."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import run_wsp as r
import torch


def quantiles(values):
    if not values:
        return None
    t = torch.cat(values).float()
    return dict(zip(("min", "p10", "p50", "p90", "max"),
                    torch.quantile(t, t.new_tensor([0, .1, .5, .9, 1])).tolist()))


def main():
    yolo = r.checked_model()
    model, det = yolo.model, yolo.model.model[-1]
    overlays = {mode: torch.load(BASE / "runs/overlays_research2250" / f"{mode}_eta0.2_ridge2800.pt",
                                map_location="cuda:0", weights_only=True)["edits"]
                for mode in ("upstream", "global")}
    captured = {}
    handles = [tower[-1].register_forward_pre_hook(
        lambda _m, inp, l=l: captured.__setitem__(l, inp[0].detach()))
        for l, tower in enumerate(det.one2one_cv3)]
    data = []
    for level in range(det.nl):
        data.append({k: [] for k in ("local_winner_p", "global_winner_p", "local_winner_iou",
                                    "upstream_winner_logit_shift", "global_winner_logit_shift",
                                    "upstream_all_maxprob", "global_all_maxprob", "original_all_maxprob")})
    names = sorted(r.splits()["research"])[::35][:64]
    counts = {"gt": 0, "local_winners": [0] * det.nl, "global_winners": [0] * det.nl,
              "local_winners_p_below_001": [0] * det.nl}
    for name in names:
        image, cls, boxes = r.image_and_labels(name)
        x, gt = r.calibration_tensor(image, boxes, int(model.stride.max()), "cuda:0")
        classes = torch.as_tensor(cls, device="cuda:0")
        _, raw = model(x)
        po = raw["one2one"]
        b, z = det._get_decode_boxes(po)[0].T, po["scores"][0].T
        _, _, global_pairs = r.global_targets(z, b, gt, classes)
        counts["gt"] += len(cls)
        offset = 0
        for level, tower in enumerate(det.one2one_cv3):
            h = captured[level][0].permute(1, 2, 0).reshape(-1, captured[level].shape[1])
            end = offset + len(h)
            logits = z[offset:end]
            _, _, pairs = r.assign_winner_exclusive_targets(logits, b[offset:end], gt, classes)
            gpairs = [(i - offset, g, iou) for i, g, iou in global_pairs if offset <= i < end]
            for key, selected in (("local_winner_p", pairs), ("global_winner_p", gpairs)):
                if selected:
                    ids = torch.tensor([i for i, _, _ in selected], device="cuda:0")
                    cs = torch.tensor([int(classes[g]) for _, g, _ in selected], device="cuda:0")
                    ps = logits[ids, cs].sigmoid()
                    data[level][key].append(ps)
                    if key == "local_winner_p":
                        counts["local_winners_p_below_001"][level] += int((ps < .001).sum())
            counts["local_winners"][level] += len(pairs)
            counts["global_winners"][level] += len(gpairs)
            if pairs:
                data[level]["local_winner_iou"].append(torch.tensor([iou for _, _, iou in pairs], device="cuda:0"))
                ids = torch.tensor([i for i, _, _ in pairs], device="cuda:0")
                cs = torch.tensor([int(classes[g]) for _, g, _ in pairs], device="cuda:0")
            data[level]["original_all_maxprob"].append(logits.sigmoid().amax(1))
            prefix = f"model.23.one2one_cv3.{level}.2"
            for mode in overlays:
                edits = overlays[mode]
                updated = torch.nn.functional.linear(h, edits[prefix + ".weight"].flatten(1), edits[prefix + ".bias"])
                data[level][mode + "_all_maxprob"].append(updated.sigmoid().amax(1))
                if pairs:
                    data[level][mode + "_winner_logit_shift"].append(updated[ids, cs] - logits[ids, cs])
            offset = end
    for handle in handles:
        handle.remove()
    report = {"research_images": len(names), "names": names, "counts": counts,
              "per_level_quantiles": [{k: quantiles(v) for k, v in item.items()} for item in data],
              "interpretation": "Local per-scale assignment can promote very-low-probability winners. "
              "Frozen focal residual is large but curvature tiny, permitting large positive logit updates. "
              "Global assignment avoids redundant per-scale positives; diagnostics are observational, not an AP guarantee."}
    r.dump(BASE / "runs/fixed_default_suite/update_diagnostics.json", report)
    print(r.json.dumps({k: v for k, v in report.items() if k != "names"}, indent=2))


if __name__ == "__main__":
    main()
