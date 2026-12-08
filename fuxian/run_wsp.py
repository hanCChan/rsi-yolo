#!/usr/bin/env python3
"""Local, forward-only ODWSP reproduction; all generated artifacts stay in fuxian."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
UPSTREAM = BASE / "ODWSP-main"
WEIGHTS = ROOT / "checkpoint/last.pt"
WEIGHTS_SHA = "7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2"
EVALUATOR_SHA = "1a5834232c08221dc4e73af1308c66f4d8d1a038efe4cf2ead563b5416635432"
RUNTIME = BASE / ".runtime"
RUNTIME.mkdir(exist_ok=True)
os.environ.update(YOLO_CONFIG_DIR=str(RUNTIME), MPLCONFIGDIR=str(RUNTIME / "matplotlib"),
                  YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", TMPDIR=str(RUNTIME))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
sys.path.insert(0, str(UPSTREAM))

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.metrics import box_iou
from odwsp import enforce_no_gradients
from odwsp.solver import SufficientStatsAccumulator, assign_winner_exclusive_targets, pairwise_box_iou
from calibrate import calibrate_readout_subspace
from odwsp.solver import IRODWSPConfig
from odwsp.ir_operators import ExpandedPCAProcrustesLinear
from odwsp.solver import solve_lifted_ir_odwsp_readout

spec = importlib.util.spec_from_file_location("frozen_stage1", ROOT / "stage-1/run_baseline.py")
stage1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage1)  # Definitions only: never call its write-producing main/run.
torch.set_num_threads(2)
cv2.setNumThreads(0)
enforce_no_gradients()


def dump(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(BASE):
        raise ValueError(f"Refusing output outside fuxian: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    stage1.write_json(path, value)


def checked_model(path=WEIGHTS, device="cuda:0"):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU fallback")
    if stage1.sha256(WEIGHTS) != WEIGHTS_SHA:
        raise RuntimeError("Original W000 checkpoint fingerprint changed")
    if stage1.sha256(ROOT / "stage-1/run_baseline.py") != EVALUATOR_SHA:
        raise RuntimeError("Frozen stage-1 evaluator changed")
    torch.manual_seed(20261207)
    yolo = YOLO(str(path))
    yolo.model.float().eval().requires_grad_(False).to(device)
    if len(yolo.names) != 20 or not yolo.model.model[-1].end2end:
        raise RuntimeError("Expected the local 20-class end-to-end checkpoint")
    return yolo


def splits():
    data = json.loads((ROOT / "stage-2-base/splits/proposal.json").read_text())["splits"]
    sets = [set(data[k]) for k in ("research", "development", "holdout")]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Calibration/development/holdout overlap")
    return data


def image_and_labels(name, scope="val_coco_part_4"):
    image = cv2.imread(str(ROOT / "datasets/images" / scope / name))
    if image is None:
        raise ValueError(f"Unreadable image: {name}")
    labels = stage1.read_labels(ROOT / "datasets/labels" / scope / Path(name).with_suffix(".txt"), 20)
    h, w = image.shape[:2]
    boxes = np.concatenate((labels[:, 1:3] - labels[:, 3:5] / 2,
                            labels[:, 1:3] + labels[:, 3:5] / 2), axis=1)
    boxes *= np.array([w, h, w, h], dtype=np.float32)
    return image, labels[:, 0].astype(np.int64), boxes


def calibration_tensor(image, boxes, stride, device):
    """Same batch-one LetterBox envelope/auto-padding as stage-1 predict."""
    h, w = image.shape[:2]
    gain = min(608 / h, 928 / w)
    unpad_w, unpad_h = round(w * gain), round(h * gain)
    pad_w = (928 - unpad_w) % stride
    pad_h = (608 - unpad_h) % stride
    left, top = round(pad_w / 2 - 0.1), round(pad_h / 2 - 0.1)
    padded = LetterBox(new_shape=(608, 928), auto=True, stride=stride)(image=image)
    x = torch.from_numpy(np.ascontiguousarray(padded[..., ::-1].transpose(2, 0, 1)))
    x = x.to(device=device, dtype=torch.float32).unsqueeze(0) / 255
    gt = torch.as_tensor(boxes, device=device) * gain
    gt += gt.new_tensor([left, top, left, top])
    return x, gt


def accumulate_assigned(acc, features, logits, q, mask):
    """Upstream normal equations, with externally assigned image-wide targets."""
    h = features.double()
    hb = torch.cat((h, torch.ones((len(h), 1), device=h.device, dtype=torch.float64)), 1)
    p = logits.double().sigmoid()
    diff = q.double() - p
    mod = diff.abs().pow(acc.focal_gamma) * mask.double()
    curv = mod * (p * (1 - p)).clamp(min=1e-4)
    acc.cov_h += h.T @ h
    acc.n_tokens += len(h)
    acc.g_vec += (mod * diff).T @ hb
    for c in range(acc.num_classes):
        acc.h_mat[c] += (hb * curv[:, c:c + 1]).T @ hb


def global_targets(logits, boxes, gt, classes):
    q, mask, pairs = assign_winner_exclusive_targets(logits, boxes, gt, classes)
    # Restore ALL winners after all sibling masks: overlapping same-class GT can
    # otherwise erase the positive curvature of an earlier winner.
    for query, target, _ in pairs:
        mask[query, classes[target]] = 1
    return q, mask, pairs


def collect(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    yolo = checked_model()
    model, det = yolo.model, yolo.model.model[-1]
    captured = {}
    handles = []
    for level, tower in enumerate(det.one2one_cv3):
        handles.append(tower[-1].register_forward_pre_hook(
            lambda _m, inp, level=level: captured.__setitem__(level, inp[0].detach())))
    modes = ("upstream", "global")
    accs = {mode: [SufficientStatsAccumulator(t[-1].in_channels, det.nc, torch.device("cuda:0"))
                   for t in det.one2one_cv3] for mode in modes}
    names = sorted(splits()["research"], key=lambda n: hashlib.sha256(("odwsp-local-20261207|" + n).encode()).hexdigest())
    if args.limit:
        names = names[:args.limit]
    names = names[args.shard::4]
    counts = torch.zeros(det.nc, device="cuda:0", dtype=torch.float64)
    diagnostics = {"gt": 0, "global_winners": 0, "per_scale_winners": [0] * det.nl}
    start = time.monotonic()
    for i, name in enumerate(names):
        im, cls, boxes = image_and_labels(name)
        x, gt = calibration_tensor(im, boxes, int(model.stride.max()), "cuda:0")
        classes = torch.as_tensor(cls, device="cuda:0")
        counts += torch.bincount(classes, minlength=det.nc)
        _, raw = model(x)
        po = raw["one2one"]
        decoded = det._get_decode_boxes(po)[0].T
        logits = po["scores"][0].T
        features = [captured[l][0].permute(1, 2, 0).reshape(-1, captured[l].shape[1]) for l in range(det.nl)]
        q, mask, pairs = global_targets(logits, decoded, gt, classes)
        diagnostics["gt"] += len(classes)
        diagnostics["global_winners"] += len(pairs)
        offset = 0
        for l, h in enumerate(features):
            end = offset + len(h)
            z, b = logits[offset:end], decoded[offset:end]
            accs["upstream"][l].update(h, z, b, gt, classes)
            _, _, local_pairs = assign_winner_exclusive_targets(z, b, gt, classes)
            diagnostics["per_scale_winners"][l] += len(local_pairs)
            accumulate_assigned(accs["global"][l], h, z, q[offset:end], mask[offset:end])
            offset = end
        if (i + 1) % 25 == 0 or i + 1 == len(names):
            dump(out / f"progress_{args.shard}.json", {"processed": i + 1, "total": len(names),
                 "seconds": time.monotonic() - start})
            print(f"calibration shard {args.shard}: {i + 1}/{len(names)}", flush=True)
    for handle in handles:
        handle.remove()
    package = {"names": names, "class_counts": counts.cpu(), "diagnostics": diagnostics, "stats": {}}
    for mode in modes:
        package["stats"][mode] = [{k: getattr(acc, k).cpu() for k in ("h_mat", "g_vec", "cov_h")}
                                 | {"n_tokens": acc.n_tokens} for acc in accs[mode]]
    torch.save(package, out / f"stats_{args.shard}.pt")
    dump(out / f"done_{args.shard}.json", {"images": len(names), "elapsed_seconds": time.monotonic() - start,
         "diagnostics": diagnostics})


def solve(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    yolo = checked_model()
    det = yolo.model.model[-1]
    packages = [torch.load(args.stats / f"stats_{s}.pt", map_location="cpu", weights_only=True) for s in range(4)]
    names = sum([p["names"] for p in packages], [])
    if len(set(names)) != len(names) or not set(names) <= set(splits()["research"]):
        raise RuntimeError("Invalid calibration membership")
    counts = sum(p["class_counts"] for p in packages).cuda()
    for mode in ("upstream", "global"):
        edits, reports = {}, []
        for level, tower in enumerate(det.one2one_cv3):
            last = tower[-1]
            w0, b0 = last.weight.flatten(1), last.bias
            acc = SufficientStatsAccumulator(w0.shape[1], det.nc, torch.device("cuda:0"))
            for p in packages:
                stat = p["stats"][mode][level]
                for key in ("h_mat", "g_vec", "cov_h"):
                    getattr(acc, key).add_(stat[key].cuda())
                acc.n_tokens += stat["n_tokens"]
            cfg = IRODWSPConfig(eta_head=args.eta, lam_reg=args.ridge)
            aux = [det.cv3[level][-1].weight.flatten(1)]
            if args.native_readout:
                lift = ExpandedPCAProcrustesLinear(w0, b0, w0.new_zeros((0, w0.shape[1])))
                wn, bn = solve_lifted_ir_odwsp_readout(lift, acc.h_mat, acc.g_vec,
                                                     eta_head=args.eta, lam_reg=args.ridge)
                result = {"w_star": wn, "b_star": bn, "pre_collapse_max_diff": 0.0,
                          "post_collapse_max_diff": 0.0, "delta_params": 0, "delta_flops": 0}
            else:
                result = calibrate_readout_subspace(w0, b0, acc, aux_heads=aux, cfg=cfg,
                                                   pca_rank=64, class_counts=counts)
            w1, b1 = result.pop("w_star"), result.pop("b_star")
            if not torch.isfinite(w1).all() or not torch.isfinite(b1).all():
                raise RuntimeError("Nonfinite WSP weights")
            prefix = f"model.{len(yolo.model.model) - 1}.one2one_cv3.{level}.{len(tower) - 1}"
            edits[prefix + ".weight"] = w1.reshape_as(last.weight).cpu()
            edits[prefix + ".bias"] = b1.cpu()
            result.update(level=level, weight_l2=float((w1 - w0).norm()),
                          bias_l2=float((b1 - b0).norm()), n_tokens=acc.n_tokens)
            reports.append(result)
        # Store only six edited native tensors. Each evaluator loads original W000
        # then applies this exact overlay; no pickled foreign architecture.
        path = out / f"{mode}_eta{args.eta:g}_ridge{args.ridge:g}.pt"
        torch.save({"edits": edits, "base_sha256": WEIGHTS_SHA}, path)
        native = copy.deepcopy(yolo.model).cpu().float()
        native_state = native.state_dict()
        for key, value in edits.items():
            native_state[key].copy_(value)
        changed = [key for key, value in native_state.items()
                   if not torch.equal(value, yolo.model.state_dict()[key].cpu())]
        if not set(changed) <= set(edits):
            raise RuntimeError("Native export changed tensors outside the declared readout")
        native_path = path.with_name(path.stem + "_yolo.pt")
        torch.save({"model": native, "ema": None, "optimizer": None,
                    "train_args": getattr(yolo.model, "args", {}),
                    "wsp": {"base_sha256": WEIGHTS_SHA, "mode": mode, "eta": args.eta, "ridge": args.ridge}},
                   native_path)
        dump(path.with_suffix(".json"), {"mode": mode, "calibration_images": len(names), "names": names,
             "eta": args.eta, "ridge": args.ridge, "pca_rank": 0 if args.native_readout else 64, "iou_gamma": 0.85,
             "js_active": False, "box_edit_active": False, "norm_dct_active": False,
             "external_prior": False, "uses_dormant_o2m_basis": not args.native_readout, "layers": reports,
             "lift": "native_euclidean" if args.native_readout else "pca_procrustes",
             "edited_tensors": list(edits), "native_checkpoint": str(native_path),
             "actually_changed_tensors": changed, "zero_autograd": not torch.is_grad_enabled()})
        print(f"saved {path}", flush=True)


def gate_shipped(det, po, pm, image_shape):
    """Exact formula from upstream YOLOGated1xModule defaults, including box blend."""
    bo, bm = det._get_decode_boxes(po), det._get_decode_boxes(pm)
    so, sm = po["scores"].sigmoid(), pm["scores"].sigmoid()
    inv = 1 / max(image_shape)
    a, b = bo * inv, bm * inv
    inter = (torch.minimum(a[:, 2:3], b[:, 2:3]) - torch.maximum(a[:, 0:1], b[:, 0:1])).clamp(min=0)
    inter *= (torch.minimum(a[:, 3:4], b[:, 3:4]) - torch.maximum(a[:, 1:2], b[:, 1:2])).clamp(min=0)
    aa = (a[:, 2:3] - a[:, 0:1]).clamp(min=0) * (a[:, 3:4] - a[:, 1:2]).clamp(min=1e-6)
    ab = (b[:, 2:3] - b[:, 0:1]).clamp(min=0) * (b[:, 3:4] - b[:, 1:2]).clamp(min=1e-6)
    agree = ((inter / (aa + ab - inter + 1e-6) - 0.55) / 0.45).clamp(0, 1)
    boxes = bo + 0.30 * agree.square() * (bm - bo)
    dom = torch.sigmoid((so.amax(1, keepdim=True) - 0.35) / 0.025)
    g = torch.where(sm < so, torch.full_like(sm, 0.08), (0.20 * agree * dom).expand_as(sm))
    scores = torch.exp((1 - g) * so.clamp(min=1e-5).log() + g * sm.clamp(min=1e-5).log())
    return det.postprocess(torch.cat((boxes, scores), 1).permute(0, 2, 1))


def gate_paper(det, po, pm):
    """Eq.(10): all higher-score candidates; exact peak-only IoU acceleration."""
    boxes = det._get_decode_boxes(po)
    logits, aux = po["scores"], pm["scores"]
    peak_parts = []
    offset = 0
    scores = logits.sigmoid().amax(1)
    for feat in po["feats"]:
        h, w = feat.shape[-2:]
        s = scores[:, offset:offset + h * w].reshape(-1, 1, h, w)
        peak_parts.append((s == torch.nn.functional.max_pool2d(s, 3, 1, 1)).flatten(1))
        offset += h * w
    peaks = torch.cat(peak_parts, 1)
    isolated = torch.zeros_like(peaks)
    for batch in range(len(boxes)):
        ids = torch.where(peaks[batch])[0]
        b = boxes[batch].T
        for ids_chunk in ids.split(128):
            iou = pairwise_box_iou(b[ids_chunk], b)
            higher = scores[batch][None, :] > scores[batch][ids_chunk, None]
            isolated[batch, ids_chunk] = (iou * higher).amax(1) < 0.55
    delta = aux - logits
    gated = logits + 0.22 * delta.clamp(max=0) + 0.16 * isolated[:, None, :] * delta.clamp(min=0)
    return det.postprocess(torch.cat((boxes, gated.sigmoid()), 1).permute(0, 2, 1))


def prediction_kwargs():
    return dict(imgsz=[608, 928], rect=True, conf=0.001, iou=0.7, max_det=300,
                batch=1, half=False, device=0, save=False, save_txt=False, verbose=False,
                augment=False, agnostic_nms=False, project=str(BASE / "runs"), exist_ok=True)


def attach_gate(yolo, gate, first_image):
    """Preserve dormant towers before predictor's normal fusion prunes them."""
    if gate == "none":
        return
    from ultralytics.nn.modules import Conv, DWConv
    from ultralytics.utils.torch_utils import fuse_conv_and_bn
    det = yolo.model.model[-1]
    aux_box, aux_cls = copy.deepcopy(det.cv2), copy.deepcopy(det.cv3)
    for container in (aux_box, aux_cls):
        for module in container.modules():
            if isinstance(module, (Conv, DWConv)) and hasattr(module, "bn"):
                module.conv = fuse_conv_and_bn(module.conv, module.bn)
                delattr(module, "bn")
                module.forward = module.forward_fuse
    # Backend initialization/fusion is identical to stage-1. This warmup result
    # is not counted; real evaluated images are processed again with the gate.
    yolo.predict(source=[first_image], **prediction_kwargs())
    det = yolo.model.model[-1]
    aux_box.to("cuda:0").eval().requires_grad_(False)
    aux_cls.to("cuda:0").eval().requires_grad_(False)
    image_shape = [0, 0]
    yolo.model.register_forward_pre_hook(lambda _m, inp: image_shape.__setitem__(slice(None), inp[0].shape[-2:]))

    def hook(head, _inp, output):
        _, raw = output
        po = raw["one2one"]
        pm = head.forward_head(po["feats"], box_head=aux_box, cls_head=aux_cls)
        pred = gate_shipped(head, po, pm, image_shape) if gate == "shipped" else gate_paper(head, po, pm)
        return pred, raw
    det.register_forward_hook(hook)


def evaluate_worker(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Stage-1 fuses the loaded CPU model before moving it to CUDA. Fusing
    # on CUDA instead gives small numeric/AP drift even with identical weights.
    yolo = checked_model(device="cpu")
    if args.overlay:
        package = torch.load(args.overlay, map_location="cpu", weights_only=True)
        if package["base_sha256"] != WEIGHTS_SHA:
            raise RuntimeError("Overlay base mismatch")
        sd = yolo.model.state_dict()
        for key, value in package["edits"].items():
            sd[key].copy_(value.to(sd[key]))
    names = sorted(p.name for p in (ROOT / "datasets/images" / args.scope).iterdir()
                   if p.suffix.lower() in stage1.IMAGE_EXTS)
    if args.limit:
        names = names[:args.limit]
    names = names[args.shard::4]
    if not names:
        raise ValueError("Empty evaluation shard")
    first, _, _ = image_and_labels(names[0], args.scope)
    attach_gate(yolo, args.gate, first)
    stats = {k: [] for k in ("tp", "tp_fixed", "conf", "pred_cls", "target_cls")}
    pred_counts, target_counts = [], []
    start = time.monotonic()
    with (out / f"predictions_{args.shard}.jsonl").open("w") as stream:
        for i, name in enumerate(names):
            image, target_cls, target_boxes = image_and_labels(name, args.scope)
            result = yolo.predict(source=[image], **prediction_kwargs())[0]
            boxes = result.boxes
            pred_boxes = boxes.xyxy.float()
            conf = boxes.conf.cpu().numpy().astype(np.float32)
            pred_cls = boxes.cls.cpu().numpy().astype(np.int64)
            # GPU IoU; exact same matching and AP functions as frozen stage-1.
            iou = box_iou(torch.as_tensor(target_boxes, device=pred_boxes.device), pred_boxes).cpu().numpy()
            tp = stage1.match_predictions(pred_cls, target_cls, iou)
            kept = conf >= 0.2
            fixed = np.zeros(len(conf), dtype=bool)
            fixed[kept] = stage1.match_predictions(pred_cls[kept], target_cls, iou[:, kept])[:, 0]
            for key, value in dict(tp=tp, tp_fixed=fixed, conf=conf,
                                   pred_cls=pred_cls, target_cls=target_cls).items():
                stats[key].append(value)
            pred_counts.append(len(conf))
            target_counts.append(len(target_cls))
            stream.write(json.dumps({"image": name, "boxes_xyxy": pred_boxes.cpu().tolist(),
                                     "scores": conf.tolist(), "classes": pred_cls.tolist()}) + "\n")
            if (i + 1) % 100 == 0 or i + 1 == len(names):
                dump(out / f"progress_{args.shard}.json", {"processed": i + 1, "total": len(names),
                     "seconds": time.monotonic() - start})
                print(f"evaluation shard {args.shard}: {i + 1}/{len(names)}", flush=True)
    np.savez_compressed(out / f"stats_{args.shard}.npz",
                        **{k: np.concatenate(v) for k, v in stats.items()},
                        image_names=np.array(names), pred_counts=pred_counts, target_counts=target_counts)
    dump(out / f"done_{args.shard}.json", {"images": len(names), "seconds": time.monotonic() - start})


def parallel_jobs(command, out, extra, gpus):
    out.mkdir(parents=True, exist_ok=True)
    jobs, logs = [], []
    start = time.monotonic()
    try:
        for shard, gpu in enumerate(gpus):
            if command == "eval-worker":
                done_path = out / f"done_{shard}.json"
                stats_path = out / f"stats_{shard}.npz"
                if done_path.is_file() and stats_path.is_file():
                    scope = extra[extra.index("--scope") + 1]
                    limit = int(extra[extra.index("--limit") + 1])
                    expected = sorted(p.name for p in (ROOT / "datasets/images" / scope).iterdir()
                                      if p.suffix.lower() in stage1.IMAGE_EXTS)
                    if limit:
                        expected = expected[:limit]
                    expected = expected[shard::4]
                    with np.load(stats_path, allow_pickle=False) as cached:
                        if list(cached["image_names"]) != expected:
                            raise RuntimeError("Completed shard has a different image manifest")
                    print(f"REUSE completed shard {shard} ({len(expected)} images)", flush=True)
                    continue
                partial = out / f"predictions_{shard}.jsonl"
                if partial.is_file():
                    suffix = time.time_ns()
                    partial.rename(out / f"predictions_{shard}.interrupted_{suffix}.jsonl")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
                env.pop(key, None)
            log = (out / f"worker_{shard}.log").open("a")
            logs.append(log)
            cmd = [sys.executable, "-I", "-B", "-u", str(Path(__file__).resolve()), command,
                   "--out", str(out), "--shard", str(shard)] + extra
            jobs.append(subprocess.Popen(cmd, env=env, cwd=BASE, stdout=log, stderr=subprocess.STDOUT))
        while True:
            codes = [j.poll() for j in jobs]
            if any(c is not None and c != 0 for c in codes):
                raise RuntimeError(f"{command} worker failure: {codes}; logs in {out}")
            if all(c == 0 for c in codes):
                break
            time.sleep(2)
    finally:
        for j in jobs:
            if j.poll() is None:
                j.terminate()
        for j in jobs:
            try:
                j.wait(timeout=10)
            except subprocess.TimeoutExpired:
                j.kill()
                j.wait()
        for log in logs:
            log.close()
    return time.monotonic() - start


def aggregate(out, scope):
    yolo = checked_model(device="cpu")
    names = yolo.names
    del yolo
    parts = []
    for shard in range(4):
        with np.load(out / f"stats_{shard}.npz", allow_pickle=False) as data:
            parts.append({k: data[k] for k in data.files})
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    image_names = arrays.pop("image_names")
    pc, tc = arrays.pop("pred_counts"), arrays.pop("target_counts")
    if len(set(image_names)) != len(image_names):
        raise RuntimeError("Duplicate evaluated images")
    scopes = {"evaluated": set(image_names)}
    if scope == "val_coco_part_4":
        scopes.update({k: set(v) for k, v in splits().items()})
        expected = set(p.name for p in (ROOT / "datasets/images" / scope).iterdir()
                       if p.suffix.lower() in stage1.IMAGE_EXTS)
        if set(image_names) != expected:
            raise RuntimeError("Full evaluation has missing images")
    results = {}
    locations = {name: i for i, name in enumerate(image_names)}
    pred_offsets = np.concatenate(([0], np.cumsum(pc)))
    target_offsets = np.concatenate(([0], np.cumsum(tc)))
    for key, membership in scopes.items():
        image_mask = np.array([n in membership for n in image_names])
        if key == "evaluated":
            selected = arrays
        else:
            # Preserve the historical standalone scope's four-shard ordering.
            # Unstable sorting of exactly tied confidences can otherwise create
            # tiny AP drift merely from filtering a differently sharded full set.
            ordered = sorted(n for n in membership if n in locations)
            order = sum([ordered[s::4] for s in range(4)], [])
            selected = {}
            for array_key, values in arrays.items():
                offsets = target_offsets if array_key == "target_cls" else pred_offsets
                selected[array_key] = np.concatenate(
                    [values[offsets[locations[n]]:offsets[locations[n] + 1]] for n in order])
        metric = stage1.metrics_for_arrays(**selected, names=names, report_conf=0.2)
        metric.update(images=int(image_mask.sum()), ground_truth_boxes=len(selected["target_cls"]))
        results[key] = metric
    dump(out / "metrics.json", results)
    print(json.dumps({k: {m: v[m] for m in ("images", "map50", "map50_95", "fixed_confidence")}
                      for k, v in results.items()}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect-worker", "collect", "solve", "eval-worker", "eval"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--scope", default="dev_128")
    parser.add_argument("--gate", choices=["none", "shipped", "paper"], default="none")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--eta", type=float, default=0.20)
    parser.add_argument("--ridge", type=float, default=2800)
    parser.add_argument("--native-readout", action="store_true",
                        help="OD-WSP ablation: same targets/stats, no PCA/auxiliary lift")
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.stats:
        args.stats = args.stats.resolve()
    if not args.out.resolve().is_relative_to(BASE):
        raise ValueError("All output must stay under fuxian")
    if args.overlay and not args.overlay.resolve().is_relative_to(BASE):
        raise ValueError("Candidate overlay must stay under fuxian")
    if args.command == "eval" and args.scope == "val_coco_part_4" and args.limit:
        raise ValueError("Full scope must be complete; use dev_128 for smoke tests")
    if args.command == "collect-worker":
        collect(args)
    elif args.command == "solve":
        solve(args)
    elif args.command == "eval-worker":
        evaluate_worker(args)
    else:
        gpus = args.gpus.split(",")
        if len(gpus) != 4 or len(set(gpus)) != 4:
            raise ValueError("Use four distinct GPUs")
        extra = ["--limit", str(args.limit)]
        if args.command == "collect":
            elapsed = parallel_jobs("collect-worker", args.out, extra, gpus)
        else:
            extra += ["--scope", args.scope, "--gate", args.gate]
            if args.overlay:
                extra += ["--overlay", str(args.overlay.resolve())]
            binding = {"scope": args.scope, "gate": args.gate, "limit": args.limit,
                       "base_sha256": WEIGHTS_SHA,
                       "overlay_sha256": stage1.sha256(args.overlay) if args.overlay else None,
                       "imgsz": [608, 928], "rect": True, "batch": 1, "half": False,
                       "ap_conf": .001, "report_conf": .2, "max_det": 300}
            binding_path = args.out / "binding.json"
            if binding_path.is_file():
                if json.loads(binding_path.read_text()) != binding:
                    raise RuntimeError("Output directory belongs to a different overlay/gate/configuration")
            else:
                dump(binding_path, binding)
            elapsed = parallel_jobs("eval-worker", args.out, extra, gpus)
            aggregate(args.out, args.scope)
        dump(args.out / "run.json", {"command": sys.argv, "elapsed_seconds": elapsed,
             "gpus": gpus, "torch": torch.__version__, "weights_sha256": WEIGHTS_SHA,
             "evaluator_sha256": EVALUATOR_SHA, "precision": "FP32 inference; FP64 sufficient statistics/solve",
             "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
             "tf32_cudnn": torch.backends.cudnn.allow_tf32})


if __name__ == "__main__":
    main()
