"""Deterministic same-image feature views from verified captures; no inference."""
from pathlib import Path
import cv2
import numpy as np
from kernel.common import atomic_json, sha256_file


def paired_feature_view(store, ids, image_path, case, modules, output, channels=None):
    if not 1 <= len(ids) <= 2 or not 1 <= len(modules) <= 3:
        raise ValueError("Select 1-2 captures and 1-3 same module slots")
    selected = store.select(ids)  # verifies source/state/file hashes before loading
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Cannot decode approved image")
    height, width = image.shape[:2]
    maps, records = {}, []
    for capture in selected:
        for slot in modules:
            rows = [row for row in capture["files"]
                    if row["image"] == image_path.name and row["module_slot"] == slot]
            if len(rows) != 1:
                raise ValueError("Requested image/module slot not uniquely captured")
            row = rows[0]
            array = np.load(Path(capture["root"]) / row["name"], allow_pickle=False, mmap_mode="r")
            if array.ndim != 4 or array.shape[0] != 1:
                raise ValueError("Feature view needs [1,C,H,W]; use program for logits/detections")
            indices = list(channels) if channels is not None else list(range(array.shape[1]))
            if not indices or min(indices) < 0 or max(indices) >= array.shape[1]:
                raise ValueError("Channel selection outside actual feature shape")
            energy = np.zeros(array.shape[-2:], dtype=np.float64)
            for index in indices:
                plane = np.asarray(array[0, index], dtype=np.float64)
                energy += plane * plane
            energy = np.sqrt(energy / len(indices)).astype(np.float32)
            key = (capture["capture_id"], slot)
            maps[key] = energy
            records.append({"capture_id": capture["capture_id"], "version": capture["version"],
                            "state_sha256": capture["state_sha256"], "mode": capture["mode"],
                            "module_slot": slot, "input_shape": row["input_shape"],
                            "shape": row["shape"], "source_image_sha256": row["source_image_sha256"],
                            "activation_sha256": row["sha256"], "channels": channels,
                            "energy_min": float(energy.min()), "energy_max": float(energy.max()),
                            "energy_mean": float(energy.mean())})
    for slot in modules:
        same = [row for row in records if row["module_slot"] == slot]
        if len({(row["mode"], tuple(row["shape"]), tuple(row["input_shape"]),
                 row["source_image_sha256"]) for row in same}) != 1:
            raise ValueError("Paired feature color scale requires same mode/shape/input/source")
    output.mkdir(parents=True, exist_ok=False)
    tiles = []
    for capture in selected:
        row_tiles = []
        for slot in modules:
            key = (capture["capture_id"], slot)
            energy = maps[key]
            item = next(row for row in records
                        if row["capture_id"] == capture["capture_id"] and row["module_slot"] == slot)
            vmax = max(row["energy_max"] for row in records if row["module_slot"] == slot)
            item["color_scale"] = [0.0, vmax]
            inp_h, inp_w = item["input_shape"][-2:]
            ratio = min(inp_w / width, inp_h / height)
            new_w, new_h = round(width * ratio), round(height * ratio)
            left, top = round((inp_w - new_w) / 2 - .1), round((inp_h - new_h) / 2 - .1)
            raw_map = cv2.resize(energy, (inp_w, inp_h), interpolation=cv2.INTER_LINEAR)
            mapped = cv2.resize(raw_map[top:top + new_h, left:left + new_w], (width, height))
            np.save(output / f"{len(tiles)}-{len(row_tiles)}-energy.npy", energy, allow_pickle=False)
            normalized = np.clip(mapped / max(vmax, 1e-12) * 255, 0, 255).astype(np.uint8)
            colors = cv2.applyColorMap(normalized, cv2.COLORMAP_VIRIDIS)
            tile = cv2.addWeighted(image, .45, colors, .55, 0)
            box = case.get("gt_box") or case.get("pred_box")
            if box:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 0, 255), 2)
                mask = np.zeros((height, width), dtype=bool)
                mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = True
                item["target_energy_mean"] = float(mapped[mask].mean()) if mask.any() else None
                item["outside_target_energy_mean"] = float(mapped[~mask].mean()) if (~mask).any() else None
            tile = cv2.resize(tile, (320, 200))
            cv2.putText(tile, f"{capture['version']} {slot}", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1)
            row_tiles.append(tile)
        tiles.append(np.concatenate(row_tiles, axis=1))
    sheet = np.concatenate(tiles, axis=0)
    path = output / "features.jpg"
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 60])
    report = {"image": image_path.name, "case_id": case["case_id"], "panels": records,
              "view_file": str(path), "view_sha256": sha256_file(path),
              "inference_calls": 0,
              "note": "RMS channel energy is not class evidence or causality. Outside-target is not verified background. Shared color only within the same module."}
    atomic_json(output / "view.json", report, create=True)
    return sheet, report
