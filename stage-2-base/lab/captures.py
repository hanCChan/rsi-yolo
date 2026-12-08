"""Host-owned snapshots of real forward captures, with exact provenance.

The adapter's save_dir must be below the store root. Researcher-supplied paths
are never registrations or selections. As with kernel storage, the host must
keep this tree inaccessible to researcher processes.
"""

import os
from pathlib import Path
import re
import secrets
import shutil
import time

import numpy as np

from kernel.common import (
    IntegrityError, Journal, canonical_json, decode_json, is_sha256, safe_id,
    sha256_file,
)

MAX_CAPTURE_BYTES = 512 * 1024 * 1024
MAX_CAPTURE_FILES = 512
MAX_SELECTED_CAPTURES = 8
_FINITE_CHUNK_ELEMENTS = 1024 * 1024


def _capture_id(value):
    if type(value) is not str or re.fullmatch(r"c-[0-9a-f]{32}", value) is None:
        raise ValueError("Unsafe capture id")
    return value


def _directory(path):
    path = Path(path)
    if not path.is_absolute() or not path.is_dir() or path.resolve() != path:
        raise ValueError("Capture root must be a real absolute directory")
    return path


def _capture_file(root, name, *, absolute=False):
    """Require a regular file with no symlink components below a trusted root."""
    root = _directory(root)
    if not isinstance(name, (str, os.PathLike)):
        raise ValueError("Missing capture artifact path")
    relative = Path(name)
    if not relative.parts or ".." in relative.parts:
        raise ValueError("Unsafe capture artifact path")
    if absolute:
        if not relative.is_absolute():
            raise ValueError("Capture artifact path must be absolute")
        try:
            relative = relative.relative_to(root)
        except ValueError as exc:
            raise ValueError("Capture artifact escapes its root") from exc
    elif relative.is_absolute():
        raise ValueError("Capture artifact name must be relative")
    if not relative.parts:
        raise ValueError("Missing capture artifact name")
    path = root
    for component in relative.parts:
        path = path / component
        if path.is_symlink():
            raise ValueError("Capture artifact contains a symlink")
    if not path.is_file():
        raise ValueError("Capture artifact must be an existing regular file")
    return path


def _shape(value, *, input_shape=False):
    if (not isinstance(value, (list, tuple)) or len(value) > 32
            or (input_shape and not value)
            or any(type(dim) is not int or dim < int(input_shape) for dim in value)):
        raise ValueError("Invalid capture shape")
    return list(value)


def _dimension(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Image dimensions must be positive integers")
    return value


def _npy_metadata(path):
    """Validate finite numeric values in bounded mmap slices, without pickle."""
    array = None
    try:
        if path.suffix != ".npy":
            raise ValueError("Capture artifacts must be .npy files")
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        if not isinstance(array, np.ndarray) or array.dtype.kind not in "biufc":
            raise ValueError("Capture artifact must contain a numeric array")
        # .npy arrays are C- or F-contiguous; order="A" keeps this a mmap view.
        flat = array.reshape(-1, order="A")
        for start in range(0, flat.size, _FINITE_CHUNK_ELEMENTS):
            if not np.isfinite(flat[start:start + _FINITE_CHUNK_ELEMENTS]).all():
                raise IntegrityError("Capture artifact contains nonfinite values")
        return {"shape": list(array.shape), "dtype": str(array.dtype)}
    except IntegrityError:
        raise
    except (OSError, ValueError, TypeError, EOFError) as exc:
        raise ValueError("Invalid numeric capture .npy artifact") from exc
    finally:
        mapping = getattr(array, "_mmap", None)
        if mapping is not None:
            mapping.close()
        elif hasattr(array, "close"):
            array.close()


def _verified_artifact(root, item):
    """Verify a selected file and its provenance; also used during staging."""
    if type(item) is not dict:
        raise ValueError("Invalid capture file metadata")
    path = _capture_file(root, item.get("name"))
    size = item.get("bytes")
    if type(size) is not int or not 0 < size <= MAX_CAPTURE_BYTES:
        raise ValueError("Invalid capture artifact size")
    if not is_sha256(item.get("sha256")):
        raise ValueError("Invalid capture artifact SHA256")
    if (not is_sha256(item.get("source_image_sha256"))
            or not is_sha256(item.get("state_sha256"))):
        raise ValueError("Invalid capture provenance SHA256")
    safe_id(item.get("version"))
    if item.get("mode") not in ("fused", "raw"):
        raise ValueError("Invalid capture mode")
    slot = item.get("module_slot")
    if type(slot) is not str or not slot or "\x00" in slot:
        raise ValueError("Invalid capture module slot")
    source = item.get("source_image")
    if type(source) is not str or not Path(source).is_absolute():
        raise ValueError("Invalid capture source image")
    _dimension(item.get("height"))
    _dimension(item.get("width"))
    _shape(item.get("input_shape"), input_shape=True)
    shape = _shape(item.get("shape"))
    if path.stat().st_size != size:
        raise IntegrityError("Capture artifact size mismatch")
    actual = _npy_metadata(path)
    if actual["shape"] != shape or actual["dtype"] != item.get("dtype"):
        raise IntegrityError("Capture artifact shape/dtype mismatch")
    if sha256_file(path) != item["sha256"]:
        raise IntegrityError("Capture artifact SHA256 mismatch")
    return path


class CaptureStore:
    """One opaque capture_id per forward result, possibly containing many files."""

    def __init__(self, root, approved_images):
        paths = approved_images.values() if isinstance(approved_images, dict) else approved_images
        if isinstance(paths, (str, os.PathLike)):
            raise ValueError("approved_images must be a collection of image paths")
        self.approved_images = frozenset(Path(path).resolve(strict=True) for path in paths)
        if any(not path.is_file() for path in self.approved_images):
            raise ValueError("Approved images must be existing regular files")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        self._captures = self.root / "registered"
        if self._captures.is_symlink():
            raise ValueError("Capture registration directory cannot be a symlink")
        self._captures.mkdir(exist_ok=True, mode=0o700)
        self._captures.chmod(0o700)
        self._journal = Journal(self.root / "index.jsonl")

    def register(self, result, version, state_sha256, mode, interventions=None) -> dict:
        """Snapshot all real artifacts, then publish their metadata atomically.

        Summaries alone are not captures. Every listed slot must have an
        absolute .npy artifact beneath root and matching shape/dtype metadata.
        The returned record contains relative names, not usable host paths.
        Rejected source artifacts and their forward directory are left intact.
        """
        safe_id(version)
        if not is_sha256(state_sha256):
            raise ValueError("Invalid capture state SHA256")
        if mode not in ("fused", "raw"):
            raise ValueError("mode must be fused or raw")
        interventions = {} if interventions is None else interventions
        if type(interventions) is not dict:
            raise ValueError("interventions must be a JSON object")
        interventions = decode_json(canonical_json(interventions))
        images = result.get("images") if type(result) is dict else None
        if type(images) is not list or not 1 <= len(images) <= 8:
            raise ValueError("Capture result must contain 1 to 8 images")
        _directory(self._captures)
        files, sources, image_records, seen, total = [], [], [], set(), 0
        source_hashes = {}
        for image_index, image in enumerate(images):
            if type(image) is not dict or not image.get("path"):
                raise ValueError("Invalid capture image result")
            source_image = Path(image["path"]).resolve(strict=True)
            if source_image not in self.approved_images or not source_image.is_file():
                raise ValueError("Capture source image is not approved")
            if source_image not in source_hashes:
                source_hashes[source_image] = sha256_file(source_image)
            provenance = {
                "image_index": image_index, "image": source_image.name,
                "source_image": str(source_image),
                "source_image_sha256": source_hashes[source_image],
                "height": _dimension(image.get("height")),
                "width": _dimension(image.get("width")),
                "input_shape": _shape(image.get("input_shape"), input_shape=True),
                "version": version, "state_sha256": state_sha256, "mode": mode,
            }
            captures = image.get("captures")
            if type(captures) is not dict:
                raise ValueError("Image captures must be an object")
            image_record = dict(provenance, captures={})
            for slot, summary in captures.items():
                if (type(slot) is not str or not slot or "\x00" in slot
                        or type(summary) is not dict):
                    raise ValueError("Invalid capture slot/summary")
                source = _capture_file(self.root, summary.get("artifact"), absolute=True)
                if source in seen:
                    raise ValueError("Capture slots must have distinct artifact files")
                seen.add(source)
                size = source.stat().st_size
                total += size
                if total > MAX_CAPTURE_BYTES or len(files) >= MAX_CAPTURE_FILES:
                    raise ValueError("Capture artifacts exceed the registration limit")
                actual = _npy_metadata(source)
                if (actual["shape"] != _shape(summary.get("shape"))
                        or actual["dtype"] != summary.get("dtype")):
                    raise IntegrityError("Capture summary shape/dtype mismatch")
                details = {key: value for key, value in summary.items() if key != "artifact"}
                details["shape"] = actual["shape"]
                details = decode_json(canonical_json(details))
                name = f"image-{image_index:03d}/slot-{len(files):03d}.npy"
                item = dict(provenance, name=name, module_slot=slot, bytes=size,
                            sha256=sha256_file(source), summary=details, **actual)
                if "module" in details and "invocation" in details:
                    if (type(details["module"]) is not str
                            or type(details["invocation"]) is not int
                            or details["invocation"] < 0):
                        raise ValueError("Invalid capture invocation identity")
                    item.update(module=details["module"], invocation=details["invocation"])
                item["coordinate_space"] = (
                    "letterboxed_input_xyxy" if slot == "model.23"
                    else "module_native")
                if "precision" in image:
                    item["precision"] = decode_json(canonical_json(image["precision"]))
                files.append(item)
                sources.append(source)
                image_record["captures"][slot] = name
            image_records.append(image_record)
        if not files:
            raise ValueError("Capture result has no real artifacts")

        while True:
            capture_id = "c-" + secrets.token_hex(16)
            directory = self._captures / capture_id
            try:
                directory.mkdir(mode=0o700)
                break
            except FileExistsError:
                continue
        record = {
            "id": capture_id, "capture_id": capture_id, "version": version,
            "state_sha256": state_sha256, "mode": mode,
            "interventions": interventions, "created": time.time(),
            "images": image_records, "files": files,
        }
        try:
            for source, item in zip(sources, files):
                target = directory / item["name"]
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                shutil.copyfile(source, target)
                _verified_artifact(directory, item)
                target.chmod(0o400)
            self._journal.append(record)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return decode_json(canonical_json(record))

    def _records(self):
        records = {}
        for entry in self._journal.verify():
            record = entry["event"]
            capture_id = _capture_id(record.get("id"))
            if record.get("capture_id") != capture_id or capture_id in records:
                raise IntegrityError("Invalid or duplicate capture registration")
            records[capture_id] = record
        return records

    def list(self, limit=20):
        """Recent metadata, newest first; no activation arrays are loaded."""
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        return list(reversed(list(self._records().values())))[:min(limit, 200)]

    def select(self, ids):
        """Return verified host-only {id, root, files, ...} staging selections."""
        if not isinstance(ids, (list, tuple)) or len(ids) > MAX_SELECTED_CAPTURES:
            raise ValueError("Select at most eight capture ids")
        ids = [_capture_id(value) for value in ids]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate capture ids")
        records = self._records()
        selected, source_hashes = [], {}
        for capture_id in ids:
            if capture_id not in records:
                raise ValueError("Unknown capture id")
            record = records[capture_id]
            directory = _directory(self._captures / capture_id)
            files = record.get("files")
            if type(files) is not list or not 1 <= len(files) <= MAX_CAPTURE_FILES:
                raise IntegrityError("Invalid registered capture files")
            names, total = set(), 0
            for item in files:
                _verified_artifact(directory, item)
                if item["name"] in names:
                    raise IntegrityError("Duplicate capture artifact names")
                names.add(item["name"])
                total += item["bytes"]
                if total > MAX_CAPTURE_BYTES:
                    raise IntegrityError("Registered capture exceeds the size limit")
                if any(item[key] != record.get(key) for key in
                       ("version", "state_sha256", "mode")):
                    raise IntegrityError("Capture provenance disagrees with its registration")
                source = Path(item["source_image"])
                if (source not in self.approved_images or not source.is_file()
                        or source.resolve() != source):
                    raise IntegrityError("Registered capture source image is no longer approved")
                if source not in source_hashes:
                    source_hashes[source] = sha256_file(source)
                if source_hashes[source] != item["source_image_sha256"]:
                    raise IntegrityError("Capture source image SHA256 mismatch")
            selected.append(dict(record, root=str(directory)))
        return selected

    def replacement(self, capture_id, name, *, image, version, state_sha256,
                    mode, module, invocation=0, math_mode="runtime"):
        """Load only a verified same-image/version/module invocation snapshot.

        The caller resolves `version` in its own registry, including when an
        explicit historical source version is being restored into another one.
        No researcher-supplied filesystem path crosses this boundary.
        """
        from adapters.tensors import module_target
        import torch

        record = self.select([capture_id])[0]
        if record.get("interventions"):
            raise ValueError("Replacement donor must be an unintervened capture")
        items = [item for item in record["files"] if item["name"] == name]
        if len(items) != 1:
            raise ValueError("Unknown registered capture file")
        item = items[0]
        if (Path(item["source_image"]) != Path(image).resolve()
                or item["version"] != version or item["state_sha256"] != state_sha256
                or item["mode"] != mode):
            raise ValueError("Replacement capture image/version/state/mode mismatch")
        base, call = module_target(item["module_slot"])
        call = item.get("summary", {}).get("invocation", call if call is not None else 0)
        if base != module or call != invocation:
            raise ValueError("Replacement capture module/invocation mismatch")
        saved_math = item.get("precision", {}).get("math_mode", "runtime")
        if saved_math != math_mode:
            raise ValueError("Replacement capture math_mode mismatch")
        value = torch.from_numpy(np.load(Path(record["root"]) / name, allow_pickle=False))
        return value, {key: item[key] for key in (
            "version", "state_sha256", "source_image_sha256", "module_slot", "sha256",
            "shape", "dtype", "input_shape")}
