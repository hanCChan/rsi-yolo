"""Real YOLO26 adapter.

Canonical editing state is the *unfused* DetectionModel with the complete
one2many + one2one structure, converted to FP32 exactly as Ultralytics does on
load. Formal inference builds a fresh fused copy, so research hooks and temporary
interventions can never contaminate an exported or evaluated checkpoint.
"""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime" / "model"
(PUBLIC_RUNTIME := RUNTIME).mkdir(parents=True, exist_ok=True, mode=0o700)
os.environ.setdefault("YOLO_CONFIG_DIR", str(RUNTIME))
os.environ.setdefault("MPLCONFIGDIR", str(RUNTIME))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from ultralytics import YOLO  # noqa: E402
from ultralytics.data.augment import LetterBox  # noqa: E402

from kernel import state as state_kernel  # noqa: E402
from kernel.common import canonical_json, sha256, sha256_file  # noqa: E402
from kernel.registry import Registry  # noqa: E402

from .tensors import (  # noqa: E402
    BUFFER, PARAM, apply_tensors, inference_precision, module_target, model_tensors,
    numeric_intervention, summary,
    tensor_bits_equal,
)

MAX_CAPTURE_BYTES = 268435456


def map_raw_predictions(raw, input_shape, height, width):
    """Same raw-forward coordinate mapping for live and archived feedback."""
    input_h, input_w = input_shape[-2:]
    ratio = min(input_w / width, input_h / height)
    new_w, new_h = round(width * ratio), round(height * ratio)
    pad_x, pad_y = (input_w - new_w) / 2.0, (input_h - new_h) / 2.0
    mapped = np.asarray(raw, dtype=np.float32).reshape(-1, 6).copy()
    mapped[:, [0, 2]] = (mapped[:, [0, 2]] - pad_x) / ratio
    mapped[:, [1, 3]] = (mapped[:, [1, 3]] - pad_y) / ratio
    mapped[:, [0, 2]] = mapped[:, [0, 2]].clip(0, width)
    mapped[:, [1, 3]] = mapped[:, [1, 3]].clip(0, height)
    return mapped


class Yolo26Adapter:
    name = "yolo26"

    def __init__(self, weights, *, imgsz=(608, 928), max_det=300, report_conf=0.2,
                 ap_conf=0.001, nms_iou=0.7, expected_sha256=None, registry_root=None):
        self.weights = Path(weights).resolve()
        if expected_sha256 is not None and sha256_file(self.weights) != expected_sha256:
            raise ValueError("Source weights SHA-256 differs from the frozen value")
        self.weights_sha256 = sha256_file(self.weights)
        self.imgsz = tuple(int(v) for v in imgsz)
        self.max_det = int(max_det)
        self.report_conf = float(report_conf)
        self.ap_conf = float(ap_conf)
        self.nms_iou = float(nms_iou)
        requested = os.environ.get("RSI_DEVICE")
        if requested is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif requested.isdigit():
            self.device = f"cuda:{requested}"
        else:
            self.device = requested
        self.use_gpu = str(self.device).startswith("cuda")
        torch.set_num_threads(2)
        self._yolo = YOLO(str(self.weights))
        self._model = self._yolo.model
        if self._model.task != "detect":
            raise ValueError("Adapter requires a detection model")
        if getattr(self._model, "end2end", False) is not True:
            raise ValueError("Expected the end2end YOLO26 inference branch")
        if self._model.is_fused():
            raise ValueError("Canonical model must be unfused; refusing a fused checkpoint")
        self._tensors = model_tensors(self._model)
        self._architecture = state_kernel.architecture(self._tensors)
        self._state_sha256 = state_kernel.state_hash(self._tensors)
        self._registry = None
        self.registry_root = (Path(registry_root).resolve() if registry_root
                              else RUNTIME / "registry")
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)

    # ---------- inspection ----------

    def module_names(self):
        """Full host-authoritative names, including containers and shared aliases."""
        return {name for name, _ in self._model.named_modules(remove_duplicate=False) if name}

    def inspect(self):
        modules = []
        for name, module in self._model.named_modules():
            direct = sum(p.numel() for p in module.parameters(recurse=False))
            direct_buffers = sum(b.numel() for b in module.buffers(recurse=False))
            if direct or direct_buffers or name.count(".") <= 1:
                modules.append({
                    "name": name or "<root>", "type": type(module).__name__,
                    "direct_parameters": int(direct), "direct_buffers": int(direct_buffers),
                    "from": getattr(module, "f", None) if name.startswith("model.") else None,
                })
        head = self._model.model[-1]
        state = []
        for key in sorted(self._tensors):
            tensor = self._tensors[key]
            one2many = key.startswith(PARAM + "model.23.cv2.") or key.startswith(PARAM + "model.23.cv3.")
            state.append({
                "name": key, "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "elements": int(tensor.numel()),
                "bytes": int(tensor.numel() * tensor.element_size()),
                "inference_relevant": not one2many,
                "reason": ("one2many branch; end2end inference uses one2one"
                           if one2many else "inference path"),
            })
        parameter_tensors = len(dict(self._model.named_parameters()))
        buffer_tensors = len(dict(self._model.named_buffers()))
        graph = []
        for index, block in enumerate(self._model.model):
            sources = getattr(block, "f", -1)
            sources = sources if isinstance(sources, list) else [sources]
            resolved = [index + source if source < 0 else source for source in sources]
            graph.append({"module": f"model.{index}", "sources": resolved,
                          "type": type(block).__name__})
        head_sources = graph[-1]["sources"]
        backbone_sources = sorted({source for node in graph[11:]
                                   for source in node["sources"] if 0 <= source <= 10})
        return {
            "adapter": self.name, "task": self._model.task,
            "model_class": type(self._model).__name__,
            "end2end": bool(self._model.end2end), "fused": bool(self._model.is_fused()),
            "training": bool(self._model.training),
            "source": {"path": str(self.weights), "sha256": self.weights_sha256,
                       "bytes": self.weights.stat().st_size},
            "counts": {"parameters": int(sum(p.numel() for p in self._model.parameters())),
                       "buffers": int(sum(b.numel() for b in self._model.buffers())),
                       "parameter_tensors": parameter_tensors,
                       "buffer_tensors": buffer_tensors},
            "input": {"imgsz": list(self.imgsz), "color": "BGR ndarray -> RGB, /255",
                      "letterbox": "auto, stride 32, pad 114"},
            "head": {"module": "model.23", "class": type(head).__name__, "nc": int(head.nc),
                     "reg_max": int(head.reg_max),
                     "stride": [float(value) for value in head.stride.tolist()],
                     "one2one_present": hasattr(head, "one2one_cv2"),
                     "one2many_present": head.cv2 is not None,
                     "max_det": self.max_det,
                     "saved_max_det": int(head.max_det)},
            "modules": modules, "state": state,
            "research_graph": {
                "nodes": graph, "backbone_feeding_neck": [f"model.{n}" for n in backbone_sources],
                "head_inputs": [{"source_module": f"model.{source}",
                                 "capture_input_slot": f"model.{len(graph)-1}[input][{slot}]"}
                                for slot, source in enumerate(head_sources)],
                "note": "Derived from current model.f dependencies, not inferred semantic layer roles.",
            },
            "architecture_sha256": sha256(canonical_json(self._architecture)),
            "state_sha256": self._state_sha256,
        }

    # ---------- exact state and versions ----------

    def state(self):
        return dict(self._tensors)

    def adopt_state(self, tensors):
        """Use an already verified state as this adapter's canonical state.

        This exists for isolated capability runs whose run-local W000 is a
        rebased historical version (for example W003) rather than the source
        checkpoint. The registry and every candidate still bind to the exact
        state hash, so this does not skip validation.
        """
        if not isinstance(tensors, dict) or not tensors:
            raise ValueError("adopt_state requires a nonempty state mapping")
        self._tensors = dict(tensors)
        self._architecture = state_kernel.architecture(self._tensors)
        self._state_sha256 = state_kernel.state_hash(self._tensors)

    def roles(self):
        parameters = [key for key in self._tensors if key.startswith(PARAM)]
        buffers = [key for key in self._tensors if key.startswith(BUFFER)]
        return sorted(parameters), sorted(buffers)

    def registry(self):
        if self._registry is None:
            self._registry = Registry(self.registry_root)
        return self._registry

    def initialize(self):
        registry = self.registry()
        version = registry.initialize(
            self._tensors, parameter_keys=self.roles()[0], buffer_keys=self.roles()[1],
            metadata={"adapter": self.name, "source_weights": str(self.weights),
                      "source_sha256": self.weights_sha256},
        )
        return version

    def read(self, version):
        return self.registry().resolve(version)

    def ensure_baseline(self):
        """Reuse an existing W000 only if it is bit-identical to this source."""
        registry = self.registry()
        # Registry.record() wraps a missing record as IntegrityError; inspect the
        # version directory first so an absent baseline can be initialized while
        # a present-but-corrupt baseline still fails closed.
        if not (registry.versions / "W000" / "record.json").exists():
            if (registry.versions / "W000").exists():
                raise ValueError("W000 directory exists without a version record")
            return self.initialize()
        record = registry.record("W000")
        if record["state_sha256"] != self._state_sha256:
            raise ValueError("Registered W000 differs from the current source state")
        return "W000"

    # ---------- inference on an isolated copy ----------

    def _inference_model(self, tensors, *, fused=True):
        if not self.use_gpu or not torch.cuda.is_available():
            raise ValueError("Real YOLO inference requires an available CUDA device")
        model = deepcopy(self._model)
        apply_tensors(model, tensors)
        model.float()
        model.set_head_attr(max_det=self.max_det, agnostic_nms=False)
        if fused:
            model.fuse()
        model.eval()
        model.to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model

    def _preprocess(self, image):
        letterbox = LetterBox(self.imgsz, auto=True, stride=32)
        array = letterbox(image=image)
        array = np.ascontiguousarray(array[..., ::-1].transpose((2, 0, 1))[None])
        tensor = torch.from_numpy(array).float()
        return tensor / 255.0

    def input_tensor(self, image_path):
        """Exact Stage-1-compatible preprocessed input, CPU float32 [1,3,H,W]."""
        import cv2
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unreadable image: {image_path}")
        return self._preprocess(image)

    def _candidate_identities(self, model, preds, index=None):
        """Map each final detection row back to its pre-decode anchor/level/cell.

        The end2end head returns the top-k final rows but not their source anchor.
        The live forward supplies the actual postprocess indices. The fallback
        uses probabilities, never logits, to preserve sigmoid ties.
        """
        if not isinstance(preds, dict) or "one2one" not in preds:
            return []
        head = model.model[-1] if hasattr(model, "model") else None
        if head is None or not hasattr(head, "get_topk_index"):
            return []
        one2one = preds["one2one"]
        scores, feats = one2one.get("scores"), one2one.get("feats")
        if scores is None or not feats:
            return []
        if index is None:
            try:
                # The real postprocess selects probabilities, not logits. In
                # particular sigmoid saturation creates ties absent in logits.
                _, _, index = head.get_topk_index(scores.sigmoid().permute(0, 2, 1), head.max_det)
            except Exception:
                return []
        index = index.detach().cpu()
        shapes = [(int(feature.shape[2]), int(feature.shape[3])) for feature in feats]
        counts = [height * width for height, width in shapes]
        strides = [float(value) for value in head.stride.detach().cpu().tolist()]
        identities = []
        for row, value in enumerate(index[0].reshape(-1).tolist()):
            remaining, level = int(value), 0
            while level < len(counts) and remaining >= counts[level]:
                remaining -= counts[level]
                level += 1
            if level >= len(counts):
                identities.append({"row": row, "anchor_index": int(value)})
                continue
            height, width = shapes[level]
            cell_y, cell_x = divmod(remaining, width)
            identities.append({
                "row": row, "anchor_index": int(value), "level": level,
                "stride": strides[level], "cell": [int(cell_x), int(cell_y)],
                "feature_shape": [height, width],
            })
        return identities

    def forward(self, tensors, images, *, capture=(), capture_inputs=(), interventions=None,
                save_dir=None, max_capture_bytes=MAX_CAPTURE_BYTES, fused=True,
                math_mode="runtime"):
        if not images or len(images) > 8:
            raise ValueError("forward accepts 1 to 8 images per call")
        if math_mode not in {"runtime", "fp32"}:
            raise ValueError("math_mode must be runtime or fp32")
        model = self._inference_model(tensors, fused=fused)
        # PyTorch normally deduplicates shared SiLU modules. Keep all aliases,
        # but install one hook per object and route it by the active parent.
        modules = dict(model.named_modules(remove_duplicate=False))
        capture = list(capture)
        capture_inputs = list(capture_inputs)
        interventions = {} if interventions is None else dict(interventions)
        targets = {name: module_target(name)
                   for name in capture + capture_inputs + list(interventions)}
        unknown = [name for name, (base, _) in targets.items() if base not in modules]
        if unknown:
            raise ValueError(f"Unknown module names: {sorted(set(unknown))}")
        operations = {name: numeric_intervention(spec) if not callable(spec) else spec
                      for name, spec in interventions.items()}
        for requests in (capture, capture_inputs, list(operations)):
            for name in set(requests):
                base, occurrence = targets[name]
                if occurrence is not None and base in requests:
                    raise ValueError("Do not mix unqualified and invocation-qualified targets")
        handles = []
        current, current_bytes, image_index = {}, 0, 0
        frames, calls, seen = [], {}, set()
        aliases = {}
        for name, module in modules.items():
            aliases.setdefault(id(module), []).append(name)
        watched = {base for base, _ in targets.values()}

        def enter(module, inputs):
            names = aliases[id(module)]
            ranks = {name: max((len(parent) + 1 for parent, _ in frames
                               if name.startswith(parent + ".")), default=0)
                     for name in names}
            best = max(ranks.values())
            matches = [name for name in names if ranks[name] == best]
            if len(matches) != 1 and watched.intersection(names):
                raise ValueError("Shared module alias is ambiguous under the active parent")
            name = matches[0]
            invocation = calls.get(name, 0)
            calls[name] = invocation + 1
            frames.append((name, invocation))

        def leave(module, inputs, output):
            frames.pop()

        def selected(request, name, invocation):
            base, occurrence = targets[request]
            return base == name and (occurrence is None or occurrence == invocation)

        def slot(request, invocation):
            return (request if targets[request][1] is not None or invocation == 0
                    else f"{request}[call={invocation}]")

        def store(name, value):
            nonlocal current_bytes
            if name in current:
                raise ValueError(f"Duplicate capture slot: {name}")
            diagnostic.update(module=name.split("[", 1)[0], capture_slot=name,
                              capture_position="input" if "[input]" in name else "output",
                              shape=list(value.shape), dtype=str(value.dtype))
            current_bytes += int(value.numel() * value.element_size())
            if current_bytes > max_capture_bytes:
                raise MemoryError("Capture byte budget exceeded")
            # Snapshot now: downstream in-place SiLU must not mutate captures.
            value = value.detach().clone()
            current[name] = summary(value)
            current[name].update(module=frames[-1][0], invocation=frames[-1][1])
            if save_dir is not None:
                directory = Path(save_dir).resolve()
                directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                target = directory / f"{name.replace('.', '_')}-{image_index:03d}.npy"
                np.save(target, value.detach().cpu().numpy(), allow_pickle=False)
                current[name]["artifact"] = str(target)

        def output_hook(module, inputs, output):
                name, invocation = frames[-1]
                requested = [key for key in sorted(set(capture) | set(operations))
                             if selected(key, name, invocation)]
                if not requested:
                    return output
                seen.update(requested)
                original_tuple = isinstance(output, tuple)
                value = (output[0] if original_tuple and output and torch.is_tensor(output[0])
                         else output)
                if not torch.is_tensor(value):
                    if any(key in operations for key in requested):
                        raise TypeError(f"{name}: structured intervention requires a tensor-valued module")
                    def collect(item, slot):
                        if torch.is_tensor(item):
                            store(slot, item)
                        elif isinstance(item, dict):
                            for key, child in item.items():
                                collect(child, slot + "[" + str(key) + "]")
                        elif isinstance(item, (tuple, list)):
                            for index, child in enumerate(item):
                                collect(child, slot + "[" + str(index) + "]")
                    for key in requested:
                        collect(output, slot(key, invocation) + "[output]")
                    return output
                for key in requested:
                    if key not in operations:
                        continue
                    if targets[key][1] is None and invocation > 0:
                        raise ValueError(f"{name}: repeated intervention needs [call=N]")
                    original = value
                    value = operations[key](value)
                    if not torch.is_tensor(value):
                        raise TypeError(f"{name}: intervention must return a tensor")
                    if value.shape != original.shape or value.dtype != original.dtype:
                        raise ValueError(f"{name}: intervention changed shape/dtype")
                    if value.device != original.device or not torch.isfinite(value).all():
                        raise ValueError(f"{name}: intervention changed device or is nonfinite")
                    output = ((value,) + tuple(output[1:])) if original_tuple else value
                for key in requested:
                    if key in capture:
                        store(slot(key, invocation), value)
                return output

        def input_hook(module, inputs):
                name, invocation = frames[-1]
                if not inputs:
                    return
                first = inputs[0]
                for key in capture_inputs:
                    if not selected(key, name, invocation):
                        continue
                    seen.add(key)
                    if torch.is_tensor(first):
                        store(slot(key, invocation) + "[input]", first)
                    elif isinstance(first, (list, tuple)):
                        for index, value in enumerate(first):
                            if torch.is_tensor(value):
                                store(f"{slot(key, invocation)}[input][{index}]", value)
        results = []
        diagnostic = {"module": None, "shape": None, "dtype": None,
                      "device": str(self.device), "capture": capture, "capture_inputs": capture_inputs}
        def locate(name):
            def pre(module, inputs):
                first = inputs[0] if inputs else None
                diagnostic.update(module=name,
                                  shape=list(first.shape) if torch.is_tensor(first) else None,
                                  dtype=str(first.dtype) if torch.is_tensor(first) else type(first).__name__)
            return pre
        head = model.model[-1]
        topk, chosen_index = head.get_topk_index, None
        def select_topk(scores, max_det):
            nonlocal chosen_index
            result = topk(scores, max_det)
            chosen_index = result[2].detach().clone()
            return result
        try:
            head.get_topk_index = select_topk
            if targets:
                for module_id, names in aliases.items():
                    module = modules[names[0]]
                    handles.append(module.register_forward_pre_hook(enter))
                    if watched.intersection(names):
                        handles.append(module.register_forward_pre_hook(input_hook))
                        handles.append(module.register_forward_hook(output_hook))
                    handles.append(module.register_forward_pre_hook(locate(names[0])))
                    handles.append(module.register_forward_hook(leave))
            import cv2
            with torch.inference_mode(), inference_precision(
                    "native" if math_mode == "runtime" else "fp32") as precision:
                precision = {**precision, "math_mode": math_mode}
                for index, path in enumerate(images):
                    image = cv2.imread(str(path))
                    if image is None:
                        raise ValueError(f"Unreadable image: {path}")
                    image_index = index
                    current, current_bytes = {}, 0
                    frames.clear()
                    calls.clear()
                    seen.clear()
                    chosen_index = None
                    tensor = self._preprocess(image)
                    if self.use_gpu:
                        tensor = tensor.to(self.device)
                    output = model(tensor)
                    missing = set(targets) - seen
                    if missing:
                        raise ValueError(f"Requested module/invocation did not execute: {sorted(missing)}")
                    prediction = output[0] if isinstance(output, tuple) else output
                    preds = (output[1] if isinstance(output, tuple) and len(output) > 1
                             and isinstance(output[1], dict) else None)
                    identities = self._candidate_identities(model, preds, chosen_index)
                    if any(base in {"", f"model.{len(model.model)-1}"}
                           for key, (base, _) in targets.items() if key in operations):
                        identities = []
                    raw = prediction.detach().cpu().numpy().astype(np.float32).reshape(-1, 6)
                    # Raw end2end output is xyxy in letterboxed input coordinates.
                    # Map it back to original image pixels before exposing it.
                    height, width = image.shape[:2]
                    mapped = map_raw_predictions(raw, tensor.shape, height, width)
                    results.append({
                        "path": str(path), "height": height,
                        "width": width, "input_shape": list(tensor.shape),
                        "prediction_format": "xyxy_original_pixels",
                        "predictions": mapped.tolist(),
                        "candidate_identities": identities,
                        "precision": precision,
                        "captures": current,
                    })
        except Exception as error:
            import traceback
            from astra_api.errors import APIError
            details = {**diagnostic, "exception_type": type(error).__name__,
                       "exception_message": str(error)[:1200],
                       "traceback": traceback.format_exc()[-10000:]}
            if self.use_gpu:
                free, total = torch.cuda.mem_get_info(self.device)
                details["gpu_memory"] = {"free": free, "total": total,
                                         "allocated": torch.cuda.memory_allocated(self.device)}
            if save_dir is not None:
                from kernel.common import atomic_json
                try:
                    Path(save_dir).mkdir(parents=True, exist_ok=True)
                    atomic_json(Path(save_dir) / "failure.json", details)
                except OSError as diagnostic_error:
                    details["diagnostic_write_error"] = type(diagnostic_error).__name__
            raise APIError("capture_execution_failed", "真实模型内部捕获失败；详见结构化诊断。",
                           details=details) from error
        finally:
            head.get_topk_index = topk
            for handle in handles:
                handle.remove()
        if len(results) == 1:
            captures = results[0]["captures"]
            artifacts = {name: value["artifact"] for name, value in captures.items()
                         if "artifact" in value}
        else:
            captures = {f"image_{i}": result["captures"] for i, result in enumerate(results)}
            artifacts = {f"image_{i}": {name: value["artifact"]
                                        for name, value in result["captures"].items()
                                        if "artifact" in value}
                         for i, result in enumerate(results)}
        return {
            "images": results, "captures": captures, "capture_artifacts": artifacts,
            "precision": precision,
            "inference_mode": ("fused copy, matching the Stage-1 predict setup" if fused
                               else "unfused copy; BN and one2many are observable"),
        }

    # ---------- exact native export ----------

    def export(self, tensors, path, *, verify=True):
        path = Path(path).resolve()
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing checkpoint: {path}")
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        model = deepcopy(self._model)
        apply_tensors(model, tensors)
        model.float().cpu().eval()
        for module in model.modules():
            if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks:
                raise RuntimeError("Refusing to export a model with temporary hooks")
        payload = {
            **self._yolo.ckpt,
            "model": model, "ema": None,
            "optimizer": None, "scaler": None, "updates": None,
            "best_fitness": None, "epoch": -1,
            "stage2": {"adapter": self.name, "imgsz": list(self.imgsz), "max_det": self.max_det,
                       "report_conf": self.report_conf, "ap_conf": self.ap_conf, "nms_iou": self.nms_iou},
        }
        descriptor, temporary = tempfile.mkstemp(prefix=".export-", suffix=".pt", dir=path.parent)
        os.close(descriptor)
        try:
            torch.save(payload, temporary)
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        result = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        if verify:
            reloaded = YOLO(str(path))
            loaded = model_tensors(reloaded.model)
            if set(loaded) != set(tensors):
                raise RuntimeError("Export changed the tensor keyset")
            changed = [key for key in tensors if not tensor_bits_equal(tensors[key], loaded[key])]
            if changed:
                raise RuntimeError(f"Export is not bit-exact for: {changed[:5]}")
            if reloaded.model.is_fused() or not reloaded.model.end2end:
                raise RuntimeError("Export lost the full end2end structure or was fused")
            result.update(reloaded_tensors=len(loaded), bit_exact=True)
        return result

    # ---------- real Stage-1-compatible evaluation ----------

    def evaluate(self, weights_path, *, limit=3, manifest=None, timeout=900, cache=True,
                 save_predictions=None, save_raw_predictions=None):
        if not self.use_gpu or not torch.cuda.is_available():
            raise ValueError("Real YOLO evaluation requires an available CUDA device")
        command = [sys.executable, "-I", "-B", str(ROOT / "evaluate_candidate.py"),
                   "--weights", str(Path(weights_path).resolve()),
                   "--images", str(self._images_dir()), "--labels", str(self._labels_dir()),
                   "--imgsz", str(self.imgsz[0]), str(self.imgsz[1]),
                   "--report-conf", str(self.report_conf), "--ap-conf", str(self.ap_conf),
                   "--nms-iou", str(self.nms_iou), "--max-det", str(self.max_det),
                   "--stage1-evaluator", str(ROOT.parent / "stage-1" / "run_baseline.py"),
                   "--device", str(self.device),
                   "--limit", str(int(limit))]
        if manifest is not None:
            command += ["--manifest", str(Path(manifest).resolve())]
        if save_predictions is not None:
            command += ["--save-predictions", str(Path(save_predictions).resolve())]
        if save_raw_predictions is not None:
            command += ["--save-raw-predictions", str(Path(save_raw_predictions).resolve())]
        digest = sha256(canonical_json({"command": command,
                                        "weights": sha256_file(weights_path),
                                        "manifest": (sha256_file(manifest)
                                                     if manifest is not None else None),
                                        "evaluator": sha256_file(ROOT / "evaluate_candidate.py")}))
        cache_file = RUNTIME / "eval-cache" / (digest + ".json")
        if cache and cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if ((save_predictions is None or Path(save_predictions).is_file())
                    and (save_raw_predictions is None
                         or Path(save_raw_predictions).is_file())):
                return cached
        environment = {name: os.environ[name] for name in
                       ("PATH", "HOME", "LANG", "LC_ALL", "YOLO_CONFIG_DIR", "MPLCONFIGDIR",
                        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES")
                       if name in os.environ}
        environment.update({"YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true"})
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                   env=environment, cwd=str(ROOT))
        if completed.returncode != 0:
            raise RuntimeError("Evaluator failed: " + (completed.stderr or completed.stdout)[-2000:])
        result = json.loads(completed.stdout)
        if cache:
            cache_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            temporary = cache_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            os.replace(temporary, cache_file)
        return result

    def _images_dir(self):
        return ROOT.parent / "datasets" / "images" / "val_coco_part_4"

    def images_dir(self):
        return self._images_dir()

    def labels_dir(self):
        return self._labels_dir()

    @property
    def class_names(self):
        names = self._model.names
        return dict(names) if isinstance(names, dict) else {index: name for index, name in enumerate(names)}

    def _labels_dir(self):
        return ROOT.parent / "datasets" / "labels" / "val_coco_part_4"

    def checkpoint_for(self, version, state, directory):
        """Export a version once; return its checkpoint path."""
        from kernel import state as state_kernel
        digest = state_kernel.state_hash(state)[:16]
        path = Path(directory) / f"{version}-{digest}.pt"
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not path.exists():
            self.export(state, path)
        return path
