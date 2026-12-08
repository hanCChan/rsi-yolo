"""Offline capture provenance and read-only sandbox staging tests."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from kernel.common import IntegrityError, sha256_file
from lab.captures import CaptureStore, _npy_metadata
from lab.sandbox import LabSandbox, SandboxError, _LAB_API


class CaptureFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.image = self.root / "images" / "one.jpg"
        self.image.parent.mkdir()
        self.image.write_bytes(b"approved-source-image")
        self.store = CaptureStore(self.root / "store", [self.image])
        self.raw = self.store.root / "forward-001"
        self.raw.mkdir()
        self.array = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
        self.artifact = self.raw / "model_1-000.npy"
        np.save(self.artifact, self.array, allow_pickle=False)
        self.result = {"images": [{
            "path": str(self.image), "height": 12, "width": 16,
            "input_shape": [1, 3, 32, 32],
            "captures": {"model.1": {
                "artifact": str(self.artifact), "shape": list(self.array.shape),
                "dtype": "float32", "mean": float(self.array.mean()),
            }},
        }]}
        self.state_sha256 = "a" * 64

    def tearDown(self):
        self.temporary.cleanup()

    def register(self, result=None, **kwargs):
        arguments = {"version": "W003", "state_sha256": self.state_sha256,
                     "mode": "fused", **kwargs}
        return self.store.register(self.result if result is None else result, **arguments)

    def selected_file(self, record):
        selection = self.store.select([record["capture_id"]])[0]
        return Path(selection["root"]) / selection["files"][0]["name"]


class CaptureTests(CaptureFixture):
    def test_registration_records_verified_provenance_and_snapshot(self):
        original = deepcopy(self.result)
        interventions = {"model.1": {"op": "scale", "factor": 0.5}}
        record = self.register(mode="raw", interventions=interventions)
        self.assertRegex(record["capture_id"], r"^c-[0-9a-f]{32}$")
        self.assertEqual(record["id"], record["capture_id"])
        self.assertNotIn("root", record)
        self.assertEqual(self.result, original)
        item = record["files"][0]
        self.assertEqual(item["sha256"], sha256_file(self.artifact))
        self.assertEqual(item["bytes"], self.artifact.stat().st_size)
        self.assertEqual(item["source_image"], str(self.image))
        self.assertEqual(item["source_image_sha256"], sha256_file(self.image))
        self.assertEqual(item["module_slot"], "model.1")
        self.assertEqual(item["version"], "W003")
        self.assertEqual(item["state_sha256"], self.state_sha256)
        self.assertEqual(item["mode"], "raw")
        self.assertEqual(item["input_shape"], [1, 3, 32, 32])
        self.assertEqual((item["height"], item["width"]), (12, 16))
        self.assertEqual(item["shape"], list(self.array.shape))
        self.assertEqual(item["dtype"], "float32")
        self.assertNotIn("artifact", item["summary"])
        self.assertEqual(record["images"][0]["captures"]["model.1"], item["name"])
        snapshot = self.selected_file(record)
        self.assertNotEqual(snapshot.stat().st_ino, self.artifact.stat().st_ino)
        self.assertEqual(snapshot.stat().st_mode & 0o777, 0o400)
        np.save(self.artifact, np.zeros_like(self.array), allow_pickle=False)
        np.testing.assert_array_equal(np.load(self.selected_file(record), allow_pickle=False),
                                      self.array)
        interventions["model.1"]["factor"] = 100
        record["files"][0]["shape"][0] = 100
        saved = self.store.list()[0]
        self.assertEqual(saved["files"][0]["shape"], list(self.array.shape))
        self.assertEqual(saved["interventions"]["model.1"]["factor"], 0.5)

    def test_multiple_images_and_input_slots_are_distinct(self):
        other = self.root / "images" / "two.jpg"
        other.write_bytes(b"second-approved-image")
        self.store = CaptureStore(self.store.root, {"one.jpg": self.image, "two.jpg": other})
        result = deepcopy(self.result)
        second = deepcopy(result["images"][0])
        second["path"] = str(other)
        second["height"], second["width"] = 24, 32
        second_artifact = self.raw / "model_23[input][0]-001.npy"
        second_array = np.ones((1, 4, 2, 2), dtype=np.float16)
        np.save(second_artifact, second_array, allow_pickle=False)
        second["captures"] = {"model.23[input][0]": {
            "artifact": str(second_artifact), "shape": list(second_array.shape),
            "dtype": "float16",
        }}
        result["images"].append(second)
        record = self.register(result)
        self.assertEqual(len(record["files"]), 2)
        self.assertEqual(record["files"][1]["module_slot"], "model.23[input][0]")
        self.assertEqual(record["files"][1]["source_image_sha256"], sha256_file(other))
        self.assertEqual(record["files"][1]["image_index"], 1)
        selection = self.store.select([record["id"]])[0]
        np.testing.assert_array_equal(
            np.load(Path(selection["root"]) / selection["files"][1]["name"], allow_pickle=False),
            second_array)

    def test_scalar_empty_and_integer_arrays_keep_exact_shape_dtype(self):
        for array in (np.array(7, dtype=np.int64), np.empty((0, 2), dtype=np.float32),
                      np.array([True, False], dtype=np.bool_)):
            with self.subTest(shape=array.shape, dtype=array.dtype):
                np.save(self.artifact, array, allow_pickle=False)
                result = deepcopy(self.result)
                result["images"][0]["captures"]["model.1"].update(
                    shape=list(array.shape), dtype=str(array.dtype))
                record = self.register(result)
                item = record["files"][0]
                self.assertEqual(item["shape"], list(array.shape))
                self.assertEqual(item["dtype"], str(array.dtype))
                np.testing.assert_array_equal(
                    np.load(self.selected_file(record), allow_pickle=False), array)

    def test_persistence_recent_order_and_default_limit(self):
        records = [self.register() for _ in range(22)]
        reopened = CaptureStore(self.store.root, [self.image])
        self.assertEqual([item["id"] for item in reopened.list(2)],
                         [records[-1]["id"], records[-2]["id"]])
        self.assertEqual(len(reopened.list()), 20)
        self.assertEqual(reopened.list(0), [])
        self.assertEqual(reopened.select([]), [])
        self.assertEqual(reopened.select([records[0]["id"]])[0]["files"], records[0]["files"])
        self.assertEqual(len({item["id"] for item in records}), 22)

    def test_rejects_absolute_outside_relative_and_traversal_paths(self):
        outside = self.root / "outside.npy"
        np.save(outside, self.array, allow_pickle=False)
        for name in (str(outside), "forward-001/model_1-000.npy",
                     str(self.raw / ".." / self.raw.name / self.artifact.name)):
            with self.subTest(name=name):
                result = deepcopy(self.result)
                result["images"][0]["captures"]["model.1"]["artifact"] = name
                with self.assertRaises(ValueError):
                    self.register(result)
        self.assertEqual(self.store.list(), [])

    def test_rejects_file_and_directory_symlinks(self):
        file_link = self.raw / "link.npy"
        file_link.symlink_to(self.artifact)
        directory_link = self.store.root / "linked"
        directory_link.symlink_to(self.raw, target_is_directory=True)
        for path in (file_link, directory_link / self.artifact.name):
            with self.subTest(path=path):
                result = deepcopy(self.result)
                result["images"][0]["captures"]["model.1"]["artifact"] = str(path)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    self.register(result)

    def test_rejects_unapproved_image_even_with_approved_basename(self):
        unapproved = self.root / "other" / "one.jpg"
        unapproved.parent.mkdir()
        unapproved.write_bytes(self.image.read_bytes())
        result = deepcopy(self.result)
        result["images"][0]["path"] = str(unapproved)
        with self.assertRaisesRegex(ValueError, "not approved"):
            self.register(result)

    def test_rejects_missing_artifact_and_summary_shape_dtype_mismatches(self):
        for change in ({"artifact": None}, {"shape": [24]}, {"dtype": "float64"}):
            with self.subTest(change=change):
                result = deepcopy(self.result)
                result["images"][0]["captures"]["model.1"].update(change)
                with self.assertRaises(ValueError):
                    self.register(result)
        result = deepcopy(self.result)
        result["images"][0]["captures"] = {}
        with self.assertRaisesRegex(ValueError, "no real artifacts"):
            self.register(result)

    def test_rejects_pickle_nonarrays_and_nonnumeric_arrays(self):
        for value in (np.array([{"unsafe": True}], dtype=object),
                      np.array(["text"]), np.array([(1,)], dtype=[("field", "i4")])):
            with self.subTest(dtype=value.dtype):
                np.save(self.artifact, value, allow_pickle=True)
                result = deepcopy(self.result)
                summary = result["images"][0]["captures"]["model.1"]
                summary.update(shape=list(value.shape), dtype=str(value.dtype))
                with self.assertRaisesRegex(ValueError, "numeric capture"):
                    self.register(result)
        with self.artifact.open("wb") as stream:
            np.savez(stream, activation=self.array)
        with self.assertRaisesRegex(ValueError, "numeric capture"):
            self.register()
        self.artifact.write_bytes(b"not-numpy")
        with self.assertRaisesRegex(ValueError, "numeric capture"):
            self.register()

    def test_rejects_nonfinite_sources_and_preserves_failed_forward_directory(self):
        fixtures = (
            (np.float16, np.nan), (np.float32, np.inf), (np.float64, -np.inf),
            (np.complex64, complex(1, np.inf)), (np.complex128, complex(np.nan, 1)),
        )
        for dtype, value in fixtures:
            with self.subTest(dtype=dtype, value=value):
                array = self.array.astype(dtype)
                array.flat[-1] = value
                np.save(self.artifact, array, allow_pickle=False)
                original_sha256 = sha256_file(self.artifact)
                result = deepcopy(self.result)
                result["images"][0]["captures"]["model.1"]["dtype"] = str(array.dtype)
                with self.assertRaisesRegex(IntegrityError, "nonfinite"):
                    self.register(result)
                self.assertEqual(self.store.list(), [])
                self.assertEqual(list((self.store.root / "registered").iterdir()), [])
                self.assertTrue(self.raw.is_dir())
                self.assertTrue(self.artifact.is_file())
                self.assertEqual(sha256_file(self.artifact), original_sha256)

    def test_finite_scan_uses_bounded_mmap_views_for_c_and_fortran_arrays(self):
        isfinite = np.isfinite
        for order in ("C", "F"):
            with self.subTest(order=order):
                array = np.array(self.array, order=order)
                np.save(self.artifact, array, allow_pickle=False)
                sizes = []

                def bounded_isfinite(chunk):
                    self.assertIsInstance(chunk, np.memmap)
                    self.assertIsNotNone(chunk._mmap)
                    self.assertEqual(chunk.ndim, 1)
                    self.assertLessEqual(chunk.size, 7)
                    sizes.append(chunk.size)
                    return isfinite(chunk)

                with patch("lab.captures._FINITE_CHUNK_ELEMENTS", 7), \
                        patch("lab.captures.np.isfinite", side_effect=bounded_isfinite):
                    self.assertEqual(_npy_metadata(self.artifact),
                                     {"shape": list(array.shape), "dtype": "float32"})
                    self.assertEqual(sizes, [7, 7, 7, 3])
                    sizes.clear()
                    array[-1, -1, -1, -1] = np.nan
                    np.save(self.artifact, array, allow_pickle=False)
                    with self.assertRaisesRegex(IntegrityError, "nonfinite"):
                        _npy_metadata(self.artifact)
                    self.assertEqual(sizes, [7, 7, 7, 3])

    def test_rejects_invalid_version_state_mode_and_interventions(self):
        for arguments in ({"version": "../W003"}, {"state_sha256": "not-a-hash"},
                          {"mode": "unknown"}, {"interventions": []},
                          {"interventions": {"model.1": float("nan")}},
                          {"interventions": {"model.1": lambda value: value}}):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    self.register(**arguments)
        for change in ({"input_shape": [1, True, 32, 32]}, {"height": 0}, {"width": -1}):
            with self.subTest(change=change):
                result = deepcopy(self.result)
                result["images"][0].update(change)
                with self.assertRaises(ValueError):
                    self.register(result)

    def test_registration_limit_and_failure_leave_no_partial_record(self):
        with patch("lab.captures.MAX_CAPTURE_BYTES", self.artifact.stat().st_size - 1):
            with self.assertRaisesRegex(ValueError, "registration limit"):
                self.register()
        result = deepcopy(self.result)
        result["images"][0]["captures"]["model.2"] = {
            "artifact": str(self.raw / "missing.npy"), "shape": [1], "dtype": "float32",
        }
        with self.assertRaises(ValueError):
            self.register(result)
        self.assertEqual(self.store.list(), [])
        self.assertEqual(list((self.store.root / "registered").iterdir()), [])

    def test_registration_copy_failure_is_not_published(self):
        copyfile = shutil.copyfile

        def corrupt_copy(source, target):
            copyfile(source, target)
            np.save(target, np.zeros_like(self.array), allow_pickle=False)

        with patch("lab.captures.shutil.copyfile", side_effect=corrupt_copy):
            with self.assertRaisesRegex(IntegrityError, "SHA256 mismatch"):
                self.register()
        self.assertEqual(self.store.list(), [])
        self.assertEqual(list((self.store.root / "registered").iterdir()), [])

    def test_selection_rejects_unsafe_unknown_duplicate_ids_and_bad_limits(self):
        record = self.register()
        for ids in ("../capture", ["../capture"], ["c-" + "0" * 32],
                    [record["id"], record["id"]], [record["id"]] * 9):
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    self.store.select(ids)
        for limit in (-1, True, "20"):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    self.store.list(limit)

    def test_selection_reverifies_snapshot_hash_missing_files_and_symlinks(self):
        for alteration in ("hash", "missing", "symlink"):
            with self.subTest(alteration=alteration):
                record = self.register()
                snapshot = self.selected_file(record)
                if alteration == "hash":
                    snapshot.chmod(0o600)
                    np.save(snapshot, np.zeros_like(self.array), allow_pickle=False)
                else:
                    snapshot.unlink()
                    if alteration == "symlink":
                        snapshot.symlink_to(self.artifact)
                with self.assertRaises(ValueError):
                    self.store.select([record["id"]])

    def test_selection_reverifies_source_image_and_current_approval(self):
        record = self.register()
        narrower = CaptureStore(self.store.root, [])
        with self.assertRaisesRegex(IntegrityError, "no longer approved"):
            narrower.select([record["id"]])
        self.image.write_bytes(b"modified-source-image")
        with self.assertRaisesRegex(IntegrityError, "source image SHA256"):
            self.store.select([record["id"]])

    def test_metadata_tampering_is_detected(self):
        record = self.register()
        index = self.store.root / "index.jsonl"
        index.write_text(index.read_text().replace('"mode":"fused"', '"mode":"raw"'),
                         encoding="utf-8")
        with self.assertRaises(IntegrityError):
            self.store.list()
        with self.assertRaises(IntegrityError):
            self.store.select([record["id"]])


class CaptureStagingTests(CaptureFixture):
    """Exercise staging without requiring namespace privileges or a GPU."""

    def setUp(self):
        super().setUp()
        self.sandbox = LabSandbox.__new__(LabSandbox)
        self.sandbox.root = self.root / "sandbox"
        self.sandbox.kernel_dir = Path(__file__).resolve().parents[1] / "kernel"
        self.sandbox.yolo_env = Path(__file__).resolve().parents[2] / "yolo1"
        self.state_file = self.root / "state.npz"
        np.savez(self.state_file, **{"param:w": np.ones(1, dtype=np.float32)})

    def test_stage_copies_verified_captures_and_readonly_manifests(self):
        record = self.register()
        selection = self.store.select([record["id"]])
        research = self.sandbox.stage(
            "capture-job", state_file=self.state_file, inputs={}, captures=selection)
        manifest = json.loads((research / "manifest.json").read_text())
        index = json.loads((research / "captures" / "index.json").read_text())
        self.assertEqual(manifest["captures"], index)
        self.assertEqual(index, [record])
        self.assertNotIn("root", index[0])
        directory = research / "captures" / record["id"]
        self.assertEqual(json.loads((directory / "manifest.json").read_text()), record)
        staged = directory / record["files"][0]["name"]
        registered = self.selected_file(record)
        self.assertNotEqual(staged.stat().st_ino, registered.stat().st_ino)
        self.assertEqual(staged.stat().st_mode & 0o222, 0)
        np.testing.assert_array_equal(np.load(staged, allow_pickle=False), self.array)
        registered.chmod(0o600)
        np.save(registered, np.zeros_like(self.array), allow_pickle=False)
        np.testing.assert_array_equal(np.load(staged, allow_pickle=False), self.array)
        self.assertIn("mount -o remount,bind,ro", self.sandbox._bootstrap(
            self.root / "tree", research.parent, 61000))

    def test_stage_without_captures_is_backward_compatible(self):
        research = self.sandbox.stage("empty-job", state_file=self.state_file, inputs={})
        manifest = json.loads((research / "manifest.json").read_text())
        self.assertEqual(manifest["captures"], [])
        self.assertEqual(json.loads((research / "captures" / "index.json").read_text()), [])
        self.assertTrue((research / "state.npz").is_file())

    def test_stage_copies_low_threshold_raw_predictions_from_evidence_whitelist(self):
        evidence = self.root / "evidence"
        evidence.mkdir()
        raw = b'{"image":"one.jpg","confidence":0.015,"class":1}\n'
        filtered = b'{"image":"one.jpg","confidence":0.9,"class":1}\n'
        (evidence / "predictions_raw.jsonl").write_bytes(raw)
        (evidence / "predictions.jsonl").write_bytes(filtered)
        (evidence / "unapproved.jsonl").write_bytes(b"not a research input")
        research = self.sandbox.stage(
            "raw-evidence-job", state_file=self.state_file, inputs={},
            evidence_dir=evidence, evidence_version="W003")
        staged = research / "evidence"
        self.assertEqual((staged / "predictions_raw.jsonl").read_bytes(), raw)
        self.assertEqual((staged / "predictions.jsonl").read_bytes(), filtered)
        self.assertFalse((staged / "unapproved.jsonl").exists())
        manifest = json.loads((research / "manifest.json").read_text())
        self.assertEqual(manifest["evidence"], "evidence")
        self.assertEqual(manifest["evidence_version"], "W003")

    def test_selection_and_staging_reject_nonfinite_changes_without_removing_source(self):
        record = self.register()
        selection = self.store.select([record["id"]])
        snapshot = Path(selection[0]["root"]) / selection[0]["files"][0]["name"]
        bad = self.array.copy()
        bad.flat[-1] = np.inf
        snapshot.chmod(0o600)
        np.save(snapshot, bad, allow_pickle=False)
        original_sha256 = sha256_file(snapshot)
        with self.assertRaisesRegex(IntegrityError, "nonfinite"):
            self.store.select([record["id"]])
        research = self.root / "research"
        research.mkdir()
        with self.assertRaisesRegex(SandboxError, "nonfinite"):
            self.sandbox._stage_captures(research, selection)
        self.assertTrue(snapshot.parent.is_dir())
        self.assertEqual(sha256_file(snapshot), original_sha256)
        self.assertFalse((research / "captures").exists())

    def test_staging_rejects_tampering_after_selection(self):
        record = self.register()
        selection = self.store.select([record["id"]])
        snapshot = Path(selection[0]["root"]) / selection[0]["files"][0]["name"]
        snapshot.chmod(0o600)
        np.save(snapshot, np.zeros_like(self.array), allow_pickle=False)
        research = self.root / "research"
        research.mkdir()
        with self.assertRaisesRegex(SandboxError, "SHA256 mismatch"):
            self.sandbox._stage_captures(research, selection)
        self.assertFalse((research / "captures").exists())

    def test_staging_rejects_unsafe_names_ids_and_roots(self):
        record = self.register()
        selection = self.store.select([record["id"]])
        changes = (("id", "../escape"), ("root", ""), ("root", "relative-root"))
        research = self.root / "research"
        research.mkdir()
        for key, value in changes:
            with self.subTest(key=key, value=value):
                selected = deepcopy(selection)
                selected[0][key] = value
                with self.assertRaises(SandboxError):
                    self.sandbox._stage_captures(research, selected)
        for name in ("../outside.npy", str(self.artifact), "missing.npy"):
            with self.subTest(name=name):
                selected = deepcopy(selection)
                selected[0]["files"][0]["name"] = name
                with self.assertRaises(SandboxError):
                    self.sandbox._stage_captures(research, selected)
        selected = deepcopy(selection)
        selected[0]["mode"] = "raw"
        with self.assertRaisesRegex(SandboxError, "provenance mismatch"):
            self.sandbox._stage_captures(research, selected)

    def test_staging_rejects_symlinks_duplicates_and_size_limit(self):
        record = self.register()
        selection = self.store.select([record["id"]])
        research = self.root / "research"
        research.mkdir()
        with self.assertRaises(SandboxError):
            self.sandbox._stage_captures(research, selection * 2)
        with patch("lab.sandbox.MAX_CAPTURE_BYTES", record["files"][0]["bytes"] - 1):
            with self.assertRaisesRegex(SandboxError, "staging limit"):
                self.sandbox._stage_captures(research, selection)
        snapshot = Path(selection[0]["root"]) / selection[0]["files"][0]["name"]
        snapshot.unlink()
        snapshot.symlink_to(self.artifact)
        with self.assertRaisesRegex(SandboxError, "symlink"):
            self.sandbox._stage_captures(research, selection)

    def test_copy_is_reverified_before_publication(self):
        record = self.register()
        selection = self.store.select([record["id"]])
        research = self.root / "research"
        research.mkdir()
        copyfile = shutil.copyfile

        def corrupt_copy(source, target):
            copyfile(source, target)
            np.save(target, np.zeros_like(self.array), allow_pickle=False)

        with patch("lab.sandbox.shutil.copyfile", side_effect=corrupt_copy):
            with self.assertRaisesRegex(SandboxError, "SHA256 mismatch"):
                self.sandbox._stage_captures(research, selection)
        self.assertFalse((research / "captures").exists())

    def test_restaging_removes_unselected_captures(self):
        record = self.register()
        research = self.root / "research"
        research.mkdir()
        self.sandbox._stage_captures(research, self.store.select([record["id"]]))
        self.sandbox._stage_captures(research, [])
        self.assertFalse((research / "captures" / record["id"]).exists())
        self.assertEqual(json.loads((research / "captures" / "index.json").read_text()), [])

    def test_lab_api_lists_and_loads_only_selected_exact_tensors(self):
        record = self.register()
        research = self.sandbox.stage(
            "api-job", state_file=self.state_file, inputs={},
            captures=self.store.select([record["id"]]))
        namespace = {}
        with patch.object(sys, "path", list(sys.path)):
            exec(_LAB_API.replace("/research", str(research)), namespace)
        self.assertEqual(namespace["list_captures"](), [record])
        name = record["files"][0]["name"]
        loaded = namespace["load_capture"](record["id"], name)
        self.assertIsInstance(loaded, torch.Tensor)
        self.assertEqual(loaded.dtype, torch.float32)
        self.assertTrue(torch.equal(loaded, torch.from_numpy(self.array)))
        for capture_id, unsafe_name in (("../escape", name), ("c-" + "0" * 32, name),
                                        (record["id"], "../state.npz"),
                                        (record["id"], str(self.artifact)),
                                        (record["id"], "manifest.json")):
            with self.subTest(capture_id=capture_id, name=unsafe_name):
                with self.assertRaises(ValueError):
                    namespace["load_capture"](capture_id, unsafe_name)


@unittest.skipUnless(os.geteuid() == 0, "namespace sandbox requires root")
class CaptureNamespaceTests(CaptureFixture):
    def test_real_namespace_loads_readonly_captures_and_hides_host_store(self):
        record = self.register()
        sandbox = LabSandbox(self.root / "namespace", timeout=30)
        state_file = self.root / "state.npz"
        np.savez(state_file, **{"param:w": np.ones(1, dtype=np.float32)})
        sandbox.stage("capture-probe", state_file=state_file, inputs={},
                      captures=self.store.select([record["id"]]))
        program = f"""
import os
import sys
import torch
sys.path.insert(0, "/research")
from lab_api import list_captures, capture_path, load_capture
record = list_captures()[0]
name = record["files"][0]["name"]
loaded = load_capture(record["id"], name)
print("EXACT", torch.equal(loaded, torch.arange(24).float().reshape(1, 2, 3, 4)))
print("HOST_STORE_HIDDEN", not os.path.exists({str(self.store.root)!r}))
try:
    capture_path(record["id"], name).open("wb")
    print("CAPTURE_WRITABLE")
except OSError:
    print("CAPTURE_READONLY")
"""
        result = sandbox.run("capture-probe", program, timeout=30)
        self.assertEqual(result.exit_code, 0, result.stdout)
        self.assertIn("EXACT True", result.stdout)
        self.assertIn("HOST_STORE_HIDDEN True", result.stdout)
        self.assertIn("CAPTURE_READONLY", result.stdout)
        self.assertNotIn("CAPTURE_WRITABLE", result.stdout)
        self.assertEqual(record["files"][0]["sha256"], sha256_file(self.selected_file(record)))


if __name__ == "__main__":
    unittest.main()
