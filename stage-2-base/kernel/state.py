"""Exact CPU tensor archives: uint8 NPY payloads in NPZ, never pickle/deltas."""

import ast
from collections.abc import Mapping
from dataclasses import dataclass, fields
import io
import math
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import torch

from .common import (
    IntegrityError, atomic_bytes, canonical_json, decode_json, is_sha256, sha256,
)


_DTYPES = {
    name: getattr(torch, name) for name in (
        "float16", "bfloat16", "float32", "float64", "complex64", "complex128",
        "uint8", "int8", "int16", "int32", "int64", "bool",
    )
}
_SIZES = {
    name: torch.empty((), dtype=dtype, device="cpu").element_size()
    for name, dtype in _DTYPES.items()
}


@dataclass(frozen=True)
class ArchiveLimits:
    max_uncompressed_bytes: int = 512 * 1024 * 1024
    max_entry_bytes: int = 256 * 1024 * 1024
    max_metadata_bytes: int = 2 * 1024 * 1024
    max_entries: int = 16384
    max_header_bytes: int = 4096

    def __post_init__(self):
        if any(type(getattr(self, field.name)) is not int or getattr(self, field.name) <= 0
               for field in fields(self)):
            raise ValueError("Archive limits must be positive integers")


def _key(key):
    if type(key) is not str or not key or len(key.encode("utf-8")) > 4096:
        raise ValueError("Tensor keys must be nonempty, bounded strings")


def _spec(spec):
    if type(spec) is not dict or set(spec) != {"dtype", "shape"}:
        raise ValueError("Invalid tensor specification")
    shape = spec["shape"]
    if (
        type(spec["dtype"]) is not str or spec["dtype"] not in _DTYPES
        or type(shape) is not list or len(shape) > 64
        or any(type(size) is not int or size < 0 or size > 2**63 - 1 for size in shape)
    ):
        raise ValueError("Unsupported dtype or shape")


def _tensor(tensor):
    if (
        not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
        or tensor.device.type != "cpu" or str(tensor.dtype).removeprefix("torch.") not in _DTYPES
    ):
        raise ValueError("Only supported dense CPU tensors are accepted")
    _spec({"dtype": str(tensor.dtype).removeprefix("torch."), "shape": list(tensor.shape)})
    if tensor.is_floating_point() or tensor.is_complex():
        if not bool(torch.isfinite(tensor.detach()).all()):
            raise ValueError("Tensor contains non-finite values")


def tensor_bytes(tensor):
    """Logical contiguous bytes, including scalar, empty and bfloat16 tensors."""
    _tensor(tensor)
    flat = tensor.detach().resolve_conj().resolve_neg().contiguous().reshape(-1)
    return flat.view(torch.uint8).numpy().tobytes()


def snapshot(tensors):
    if not isinstance(tensors, Mapping):
        raise ValueError("State must be a tensor mapping")
    for key in tensors:
        _key(key)
    result = {}
    for key in sorted(tensors):
        _tensor(tensors[key])
        result[key] = tensors[key].detach().resolve_conj().resolve_neg().contiguous().clone()
    return result


def architecture(tensors):
    result = {}
    if not isinstance(tensors, Mapping):
        raise ValueError("State must be a tensor mapping")
    for key, tensor in tensors.items():
        _key(key)
        _tensor(tensor)
        result[key] = {
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape),
        }
    return result


def validate(tensors, expected):
    """Require exact keys/shapes/dtypes and finite floating/complex values."""
    if not isinstance(tensors, Mapping) or type(expected) is not dict:
        raise ValueError("Invalid state or architecture")
    if set(tensors) != set(expected):
        raise ValueError("State keyset does not match architecture")
    for key, spec in expected.items():
        _key(key)
        _spec(spec)
        _tensor(tensors[key])
        if list(tensors[key].shape) != spec["shape"] or tensors[key].dtype != _DTYPES[spec["dtype"]]:
            raise ValueError("State shape/dtype does not match architecture: " + key)


def restore_layouts(tensors, expected, conversions):
    """Explicitly restore a trailing 1x1 layout; never guess a reshape.

    A research program may compute a 1x1 convolution weight as a matrix
    [out, in] and then need the architecture layout [out, in, 1, 1].  Only that
    exact, element-count-preserving restoration is accepted, only when named by
    the caller, and only for tensors whose target shape ends in [1, 1].  Any
    other mismatch remains an error; this helper never designs a new edit.
    """
    if not isinstance(conversions, Mapping):
        raise ValueError("layout_conversions must be a mapping")
    if not conversions:
        return dict(tensors), {}
    if not isinstance(tensors, Mapping) or type(expected) is not dict:
        raise ValueError("Invalid state or architecture")
    result = dict(tensors)
    report = {}
    for key, mode in conversions.items():
        _key(key)
        if mode != "restore_1x1":
            raise ValueError(f"Unsupported layout conversion for {key}: {mode!r}")
        if key not in result or key not in expected:
            raise ValueError(f"Layout conversion references unknown tensor: {key}")
        _spec(expected[key])
        _tensor(result[key])
        target = expected[key]["shape"]
        current = result[key]
        if current.dtype != _DTYPES[expected[key]["dtype"]]:
            raise ValueError(f"Layout conversion dtype mismatch: {key}")
        if (len(target) < 2 or target[-2:] != [1, 1]
                or list(current.shape) != target[:-2]):
            raise ValueError(
                "Layout conversion is only allowed from [..., out, in] to "
                f"[..., out, in, 1, 1]; got {list(current.shape)} -> {target} for {key}")
        if current.numel() != math.prod(target):
            raise ValueError(f"Layout conversion element-count mismatch: {key}")
        result[key] = current.reshape(tuple(target)).clone()
        report[key] = {"from": list(current.shape), "to": list(target),
                       "mode": mode}
    return result, report


def state_hash(tensors):
    spec = architecture(tensors)
    descriptors = {
        key: dict(spec[key], sha256=sha256(tensor_bytes(tensors[key])))
        for key in sorted(tensors)
    }
    return sha256(canonical_json(descriptors))


def _members(archive, limits):
    infos = archive.infolist()
    if len(infos) > limits.max_entries:
        raise IntegrityError("Archive entry count limit exceeded")
    names = [info.filename for info in infos]
    if len(set(names)) != len(names) or "__metadata__.npy" not in names:
        raise IntegrityError("Duplicate entries or missing metadata")
    if sum(info.file_size for info in infos) > limits.max_uncompressed_bytes:
        raise IntegrityError("ZIP uncompressed size limit exceeded")
    for info in infos:
        if (
            info.file_size > limits.max_entry_bytes or info.flag_bits & 1
            or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            or (info.filename != "__metadata__.npy"
                and re.fullmatch(r"t[0-9]{6,}\.npy", info.filename) is None)
        ):
            raise IntegrityError("Invalid or oversized ZIP entry")
    return {info.filename: info for info in infos}


def _npy_header(stream, info, data_limit, header_limit):
    """Check declared size before NumPy can allocate from an untrusted header."""
    magic = stream.read(8)
    if magic[:6] != b"\x93NUMPY" or magic[6:] not in (b"\x01\x00", b"\x02\x00"):
        raise IntegrityError("Unsupported NPY header")
    width = 2 if magic[6:] == b"\x01\x00" else 4
    length_bytes = stream.read(width)
    if len(length_bytes) != width:
        raise IntegrityError("Incomplete NPY header")
    length = int.from_bytes(length_bytes, "little")
    if length > header_limit:
        raise IntegrityError("NPY header limit exceeded")
    header = stream.read(length)
    if len(header) != length:
        raise IntegrityError("Incomplete NPY header")
    try:
        description = ast.literal_eval(header.decode("latin1"))
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise IntegrityError("Invalid NPY header") from exc
    if (
        type(description) is not dict or set(description) != {"descr", "fortran_order", "shape"}
        or description["descr"] != "|u1" or description["fortran_order"] is not False
        or type(description["shape"]) is not tuple or len(description["shape"]) != 1
        or type(description["shape"][0]) is not int or description["shape"][0] < 0
    ):
        raise IntegrityError("Archive arrays must be flat raw uint8")
    count = description["shape"][0]
    if count > data_limit or 8 + width + length + count != info.file_size:
        raise IntegrityError("NPY declared shape/bytes mismatch or size limit")
    return magic + length_bytes + header, count


def _uint8_member(archive, info, data_limit, header_limit):
    with archive.open(info) as stream:
        header, count = _npy_header(stream, info, data_limit, header_limit)
        raw = stream.read(count + 1)
        if len(raw) != count:
            raise IntegrityError("Truncated or trailing NPY data")
    array = np.load(
        io.BytesIO(header + raw),
        allow_pickle=False, max_header_size=header_limit,
    )
    if array.dtype != np.uint8 or array.shape != (count,):
        raise IntegrityError("Invalid raw byte array")
    return array


def save_archive(path, tensors, *, limits=ArchiveLimits()):
    """Atomically create an immutable archive; return its physical SHA256."""
    tensors = snapshot(tensors)
    if len(tensors) + 1 > limits.max_entries:
        raise ValueError("Archive entry count limit exceeded")
    items, arrays = [], {}
    raw_total = 0
    for index, (key, tensor) in enumerate(tensors.items()):
        raw = tensor_bytes(tensor)
        raw_total += len(raw)
        if len(raw) > limits.max_entry_bytes or raw_total > limits.max_uncompressed_bytes:
            raise ValueError("Archive tensor byte limit exceeded")
        name = f"t{index:06d}"
        arrays[name] = np.frombuffer(raw, dtype=np.uint8)
        items.append({
            "key": key, "array": name,
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape), "nbytes": len(raw), "sha256": sha256(raw),
        })
    metadata = canonical_json({"schema": 1, "byteorder": sys.byteorder, "tensors": items})
    if len(metadata) > limits.max_metadata_bytes:
        raise ValueError("Archive metadata limit exceeded")
    arrays["__metadata__"] = np.frombuffer(metadata, dtype=np.uint8)
    output = io.BytesIO()
    np.savez(output, **arrays)
    data = output.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = _members(archive, limits)
        for name, info in members.items():
            data_limit = limits.max_metadata_bytes if name == "__metadata__.npy" else limits.max_entry_bytes
            with archive.open(info) as stream:
                _npy_header(stream, info, data_limit, limits.max_header_bytes)
    atomic_bytes(path, data, create=True)
    return sha256(data)


def load_archive(path, *, limits=ArchiveLimits(), expected_sha256=None):
    """Bounded, schema-checked loading; no object arrays or executable payloads."""
    if expected_sha256 is not None and not is_sha256(expected_sha256):
        raise ValueError("Invalid expected archive hash")
    # Also bound the physical input/central directory, not just decompression.
    physical_limit = limits.max_uncompressed_bytes + limits.max_entries * 512 + 4096
    with Path(path).open("rb") as stream:
        data = stream.read(physical_limit + 1)
    if len(data) > physical_limit:
        raise IntegrityError("Archive physical size limit exceeded")
    if expected_sha256 is not None and sha256(data) != expected_sha256:
        raise IntegrityError("Archive SHA256 mismatch")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = _members(archive, limits)
            metadata = _uint8_member(
                archive, members["__metadata__.npy"],
                limits.max_metadata_bytes, limits.max_header_bytes,
            ).tobytes()
            meta = decode_json(metadata)
            if (
                type(meta) is not dict or set(meta) != {"schema", "byteorder", "tensors"}
                or type(meta["schema"]) is not int or meta["schema"] != 1
                or meta["byteorder"] != sys.byteorder or type(meta["tensors"]) is not list
                or len(meta["tensors"]) + 1 != len(members)
                or canonical_json(meta) != metadata
            ):
                raise IntegrityError("Invalid archive metadata schema/byteorder")
            result = {}
            previous = None
            for index, item in enumerate(meta["tensors"]):
                if type(item) is not dict or set(item) != {
                    "key", "array", "dtype", "shape", "nbytes", "sha256",
                }:
                    raise IntegrityError("Invalid tensor metadata")
                key = item["key"]
                _key(key)
                _spec({"dtype": item["dtype"], "shape": item["shape"]})
                if (
                    (previous is not None and key <= previous)
                    or item["array"] != f"t{index:06d}" or not is_sha256(item["sha256"])
                    or type(item["nbytes"]) is not int
                    or item["nbytes"] != math.prod(item["shape"]) * _SIZES[item["dtype"]]
                    or item["nbytes"] > limits.max_entry_bytes
                ):
                    raise IntegrityError("Tensor keys, shape, dtype or bytes mismatch")
                name = item["array"] + ".npy"
                if name not in members:
                    raise IntegrityError("Missing tensor payload")
                raw = _uint8_member(
                    archive, members[name], limits.max_entry_bytes, limits.max_header_bytes,
                )
                if raw.size != item["nbytes"] or sha256(raw.tobytes()) != item["sha256"]:
                    raise IntegrityError("Tensor raw-byte hash/length mismatch")
                # Own the writable storage; views preserve every bit, including bf16.
                if raw.size:
                    tensor = torch.from_numpy(raw.copy()).view(_DTYPES[item["dtype"]])
                    tensor = tensor.reshape(tuple(item["shape"]))
                else:
                    # NumPy empty arrays may have stride 0; dtype-view requires 1.
                    tensor = torch.empty(tuple(item["shape"]), dtype=_DTYPES[item["dtype"]], device="cpu")
                _tensor(tensor)
                result[key] = tensor
                previous = key
            return result
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise IntegrityError("Invalid tensor archive") from exc
