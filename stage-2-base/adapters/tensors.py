"""Exact tensor naming and isolated activation helpers for PyTorch adapters."""

from contextlib import contextmanager
import re
import threading

import numpy as np
import torch

from kernel import state as state_kernel

PARAM = "param:"
BUFFER = "buffer:"
_MATH_LOCK = threading.RLock()


@contextmanager
def inference_precision(mode="native"):
    """Opt-in full FP32 research math; never change the historical native policy."""
    if mode not in {"native", "fp32"}:
        raise ValueError("precision must be native or fp32")
    # These PyTorch flags are process-global. Serialize adapter forwards, and
    # restore even when a hook or CUDA operation raises.
    with _MATH_LOCK:
        cudnn, matmul = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        try:
            if mode == "fp32":
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
            yield {"precision": mode, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                   "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32}
        finally:
            torch.backends.cudnn.allow_tf32 = cudnn
            torch.backends.cuda.matmul.allow_tf32 = matmul


def module_target(name):
    """An exact module path, optionally qualified by a zero-based invocation."""
    if not isinstance(name, str) or not name:
        raise ValueError("Missing module name")
    match = re.fullmatch(r"([^\[\]]+)(?:\[call=(0|[1-9][0-9]*)\])?", name)
    if match is None:
        raise ValueError("Use an exact module name or module[call=N]")
    return match[1], int(match[2]) if match[2] is not None else None


def activation_replacement(replacement, spec):
    """Exact output replacement/restoration, optionally restricted to a CHW ROI."""
    if not torch.is_tensor(replacement) or not torch.isfinite(replacement).all():
        raise ValueError("Replacement must be a finite numeric tensor")
    replacement = replacement.detach().cpu().clone()

    def apply(value):
        if value.shape != replacement.shape or value.dtype != replacement.dtype:
            raise ValueError("Activation replacement shape/dtype must match exactly")
        selected = _activation_slice(value, spec)
        result = value.clone()
        source = replacement.to(device=value.device)
        result[selected] = source[selected]
        return result
    return apply


def _activation_slice(value, spec):
    channels, region = spec.get("channels"), spec.get("region")
    if channels is None and region is None:
        return (...,)
    if value.ndim != 4:
        raise ValueError("channels/region require a BCHW activation")
    if channels is not None and (
            not isinstance(channels, list) or not channels
            or any(type(c) is not int or not 0 <= c < value.shape[1] for c in channels)
            or len(channels) != len(set(channels))):
        raise ValueError("channels must be distinct valid channel indices")
    y1, x1, y2, x2 = (0, 0, value.shape[2], value.shape[3])
    if region is not None:
        if (not isinstance(region, list) or len(region) != 4
                or any(type(v) is not int for v in region)):
            raise ValueError("region must be [y1,x1,y2,x2] integer feature coordinates")
        y1, x1, y2, x2 = region
        if not (0 <= y1 < y2 <= value.shape[2] and 0 <= x1 < x2 <= value.shape[3]):
            raise ValueError("region is outside the activation")
    return (slice(None), channels if channels is not None else slice(None),
            slice(y1, y2), slice(x1, x2))


def tensor_bits_equal(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False

    def raw(value):
        return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)

    return bool(torch.equal(raw(left), raw(right)))


def model_tensors(model):
    """Exact CPU state with explicit roles; derived caches are not persisted."""
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    if set(parameters) & set(buffers):
        raise RuntimeError("A tensor name is both a parameter and a buffer")
    tensors = {}
    for name, value in parameters.items():
        tensors[PARAM + name] = value.detach().cpu().contiguous()
    for name, value in buffers.items():
        tensors[BUFFER + name] = value.detach().cpu().contiguous()
    return tensors


def apply_tensors(model, tensors, *, strict=True):
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    expected = {PARAM + name for name in parameters} | {BUFFER + name for name in buffers}
    if strict and set(tensors) != expected:
        missing = sorted(expected - set(tensors))[:5]
        extra = sorted(set(tensors) - expected)[:5]
        fused = getattr(model, "is_fused", lambda: None)()
        raise ValueError(
            f"State keyset mismatch; model_fused={fused} expected={len(expected)} "
            f"supplied={len(tensors)} missing={missing} extra={extra}"
        )
    with torch.no_grad():
        for key, source in tensors.items():
            prefix, name = key.split(":", 1)
            target = parameters[name] if prefix == "param" else buffers[name]
            if target.shape != source.shape or target.dtype != source.dtype:
                raise ValueError(f"{key}: shape/dtype does not match the model")
            target.copy_(source)


def state_digest(tensors):
    return state_kernel.state_hash(tensors)


def summary(value):
    tensor = value.detach()
    if tensor.is_complex():
        tensor = tensor.abs()
    flat = tensor.float().reshape(-1)
    finite = torch.isfinite(flat)
    bad = int((~finite).sum())
    clean = flat[finite]
    return {
        "shape": list(tensor.shape), "dtype": str(tensor.dtype).replace("torch.", ""),
        "elements": int(tensor.numel()), "nonfinite": bad,
        "mean": float(clean.mean()) if clean.numel() else None,
        "std": float(clean.std(unbiased=False)) if clean.numel() else None,
        "min": float(clean.min()) if clean.numel() else None,
        "max": float(clean.max()) if clean.numel() else None,
        "abs_mean": float(clean.abs().mean()) if clean.numel() else None,
        "l2": float(torch.linalg.vector_norm(clean)) if clean.numel() else 0.0,
    }


def numeric_intervention(spec):
    """Bounded numeric operations only; this is not arbitrary code execution."""
    if not isinstance(spec, dict) or not isinstance(spec.get("op"), str):
        raise ValueError("Intervention must be an object with an op name")
    op = spec["op"]
    def scoped(transform):
        def apply(value):
            selected = _activation_slice(value, spec)
            result = value.clone()
            result[selected] = transform(value[selected])
            return result
        return apply
    if op == "scale":
        factor = spec.get("factor")
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not np.isfinite(factor):
            raise ValueError("scale needs a finite factor")
        return scoped(lambda value: value * float(factor))
    if op == "add":
        amount = spec.get("value")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not np.isfinite(amount):
            raise ValueError("add needs a finite value")
        return scoped(lambda value: value + float(amount))
    if op in {"zero", "suppress"}:
        def suppress(value):
            selected = _activation_slice(value, spec)
            result = value.clone()
            result[selected] = 0
            return result
        return suppress
    if op == "clamp":
        low, high = spec.get("min"), spec.get("max")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v)
               for v in (low, high)) or low > high:
            raise ValueError("clamp needs finite min <= max")
        return scoped(lambda value: value.clamp(float(low), float(high)))
    if op == "replace":
        from pathlib import Path
        path = Path(spec.get("path", "")).resolve()
        if not path.is_file() or path.suffix != ".npy":
            raise ValueError("replace needs an existing .npy path")
        array = np.load(path, allow_pickle=False)
        if array.dtype.kind not in "biufc":
            raise ValueError("replace needs a numeric .npy array")
        return activation_replacement(torch.from_numpy(array), spec)
    raise ValueError(f"Unsupported intervention op: {op}")
