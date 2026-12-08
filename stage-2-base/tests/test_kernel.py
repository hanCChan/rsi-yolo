"""CPU-only, synthetic kernel tests. Temporary storage stays inside kernel/."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

# -I excludes the working directory; add only this explicit host-owned project.
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch

from kernel import common, state
from kernel.budget import Budget, BudgetExceeded
from kernel.registry import MergeConflict, Registry


torch.set_num_threads(1)


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix=".kernel-test-", dir=PROJECT / "kernel")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def assertState(self, actual, expected):
        self.assertEqual(state.architecture(actual), state.architecture(expected))
        for key in expected:
            self.assertEqual(state.tensor_bytes(actual[key]), state.tensor_bytes(expected[key]), key)


class CommonTests(TemporaryCase):
    def test_canonical_json_and_sha256(self):
        self.assertEqual(common.canonical_json({"b": 1, "a": [True, None]}),
                         b'{"a":[true,null],"b":1}')
        self.assertEqual(common.sha256(b"abc"),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        for value in ({1: "key"}, {"nan": float("nan")}, {"inf": float("inf")}, (1, 2)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                common.canonical_json(value)
        for data in (b'{"a":1,"a":2}', b'{"n":NaN}', b'{"n":1e999}', b"\xff"):
            with self.subTest(data=data), self.assertRaises(common.IntegrityError):
                common.decode_json(data)

    def test_create_uses_link_and_never_overwrites(self):
        path = self.root / "data"
        with mock.patch.object(common.os, "link", wraps=common.os.link) as link:
            common.create_if_absent(path, b"first")
            with self.assertRaises(FileExistsError):
                common.create_if_absent(path, b"second")
            self.assertEqual(link.call_count, 2)
        self.assertEqual(path.read_bytes(), b"first")

    def test_concurrent_create_has_exactly_one_winner(self):
        path = self.root / "winner"

        def create(index):
            try:
                common.create_if_absent(path, str(index).encode())
                return index
            except FileExistsError:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            winners = [index for index in pool.map(create, range(16)) if index is not None]
        self.assertEqual(len(winners), 1)
        self.assertEqual(path.read_bytes(), str(winners[0]).encode())

    def test_atomic_update_and_failed_replace_leave_complete_old_file(self):
        path = self.root / "data.json"
        common.atomic_json(path, {"value": 1}, create=True)
        with mock.patch.object(common.os, "replace", side_effect=OSError("injected")):
            with self.assertRaises(OSError):
                common.atomic_json(path, {"value": 2})
        self.assertEqual(common.read_json(path), {"value": 1})
        self.assertEqual(list(self.root.iterdir()), [path])
        common.atomic_json(path, {"value": 3})
        self.assertEqual(common.read_json(path), {"value": 3})
        with self.assertRaises(common.IntegrityError):
            common.read_json(path, max_bytes=2)

    def test_path_boundaries(self):
        for value in ("", ".", "..", "../x", "/x", "a/b", "a\\b", "x\n", "a" * 129, 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                common.safe_id(value)
        self.assertEqual(common.safe_id("W001"), "W001")
        inside = self.root / "inside"
        inside.mkdir()
        (inside / "escape").symlink_to(self.root, target_is_directory=True)
        self.assertEqual(common.within(inside, "new"), inside / "new")
        for path in ("../outside", inside / "escape" / "secret"):
            with self.assertRaises(ValueError):
                common.within(inside, path)

    def test_journal_roundtrip_hashes_and_payload_copy(self):
        journal = common.Journal(self.root / "events.jsonl")
        event = {"op": "first", "nested": [1]}
        first = journal.append(event)
        event["nested"].append(2)
        second = journal.append({"op": "second"})
        self.assertEqual(second["prev"], first["hash"])
        entries = common.Journal(journal.path).verify()
        self.assertEqual([entry["seq"] for entry in entries], [1, 2])
        self.assertEqual(entries[0]["event"]["nested"], [1])

    def test_journal_partial_tail_fails_closed_without_appending(self):
        journal = common.Journal(self.root / "events.jsonl")
        journal.append({"op": "complete"})
        damaged = journal.path.read_bytes() + b'{"seq":2'
        common.atomic_bytes(journal.path, damaged)
        for operation in (journal.verify, lambda: journal.append({"op": "new"}),
                          lambda: common.Journal(journal.path)):
            with self.assertRaises(common.IntegrityError):
                operation()
        self.assertEqual(journal.path.read_bytes(), damaged)

    def test_journal_tamper_noncanonical_and_entry_limit(self):
        journal = common.Journal(self.root / "events.jsonl", max_entry_bytes=256)
        entry = journal.append({"op": "good"})
        original = journal.path.read_bytes()
        with self.assertRaises(ValueError):
            journal.append({"op": "x" * 500})
        self.assertEqual(journal.path.read_bytes(), original)
        entry["event"]["op"] = "tampered"
        common.atomic_bytes(journal.path, common.canonical_json(entry) + b"\n")
        with self.assertRaises(common.IntegrityError):
            journal.verify()
        common.atomic_bytes(journal.path, b" " + original)
        with self.assertRaises(common.IntegrityError):
            journal.verify()

    def test_interrupted_journal_write_is_not_repaired(self):
        journal = common.Journal(self.root / "events.jsonl")
        journal.append({"op": "first"})
        real_write = common.os.write
        calls = 0

        def interrupted(descriptor, data):
            nonlocal calls
            calls += 1
            if calls == 1:
                return real_write(descriptor, data[:5])
            raise OSError("injected interrupted append")

        with mock.patch.object(common.os, "write", side_effect=interrupted):
            with self.assertRaises(OSError):
                journal.append({"op": "interrupted"})
        damaged = journal.path.read_bytes()
        with self.assertRaises(common.IntegrityError):
            journal.append({"op": "must not run"})
        self.assertEqual(journal.path.read_bytes(), damaged)


class BudgetTests(TemporaryCase):
    def test_strict_frozen_limits_and_resume(self):
        limits = {"calls": 3, "tokens": 10}
        budget = Budget(self.root, limits)
        limits["calls"] = 100
        self.assertEqual(budget.limits["calls"], 3)
        with self.assertRaises(TypeError):
            budget.limits["calls"] = 100
        budget.precharge({"calls": 1, "tokens": 2})
        resumed = Budget(self.root, {"tokens": 10, "calls": 3})
        self.assertEqual(resumed.snapshot()["used"], {"calls": 1, "tokens": 2})
        with self.assertRaises(common.IntegrityError):
            Budget(self.root, {"calls": 4, "tokens": 10})
        for invalid in (-1, True, 0.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Budget(self.root / "invalid", {"calls": invalid})

    def test_all_or_nothing_and_no_refund_on_execution_failure(self):
        budget = Budget(self.root, {"calls": 2, "tokens": 5})
        receipt = budget.precharge({"calls": 1, "tokens": 4}, reason="before execution")
        self.assertEqual(receipt["event"]["kind"], "charge")
        with self.assertRaises(RuntimeError):
            raise RuntimeError("synthetic operation failed after charging")
        before = (self.root / "budget.jsonl").read_bytes()
        with self.assertRaises(BudgetExceeded):
            budget.precharge({"calls": 1, "tokens": 2})
        self.assertEqual((self.root / "budget.jsonl").read_bytes(), before)
        self.assertEqual(budget.snapshot()["used"], {"calls": 1, "tokens": 4})
        for costs in ({"unknown": 0}, {"calls": -1}, {"calls": True}, {"calls": 0.5}):
            with self.subTest(costs=costs), self.assertRaises(ValueError):
                budget.precharge(costs)

    def test_concurrent_precharges_cannot_overspend(self):
        Budget(self.root, {"calls": 7})

        def charge(_):
            try:
                Budget(self.root, {"calls": 7}).precharge({"calls": 1})
                return 1
            except BudgetExceeded:
                return 0

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(sum(pool.map(charge, range(20))), 7)
        self.assertEqual(Budget(self.root, {"calls": 7}).snapshot()["remaining"], {"calls": 0})

    def test_partial_budget_tail_blocks_resume_and_execution(self):
        budget = Budget(self.root, {"calls": 2})
        budget.precharge({"calls": 1})
        path = self.root / "budget.jsonl"
        common.atomic_bytes(path, path.read_bytes() + b"{")
        with self.assertRaises(common.IntegrityError):
            budget.precharge({"calls": 1})
        with self.assertRaises(common.IntegrityError):
            Budget(self.root, {"calls": 2})

    def test_persisted_bool_cannot_impersonate_integer_limit(self):
        journal = common.Journal(self.root / "budget.jsonl")
        journal.append({"kind": "limits", "limits": {"calls": True}})
        with self.assertRaises(common.IntegrityError):
            Budget(self.root, {"calls": 1})


class StateTests(TemporaryCase):
    @staticmethod
    def tensors():
        result = {}
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64,
                      torch.complex64, torch.complex128, torch.int8, torch.uint8,
                      torch.int16, torch.int32, torch.int64, torch.bool):
            name = str(dtype)
            result[name] = torch.tensor([0, 1], dtype=dtype)
            result[name + ".scalar"] = torch.tensor(1, dtype=dtype)
            result[name + ".empty"] = torch.empty((2, 0, 3), dtype=dtype)
        result["negative_zero"] = torch.tensor([-0.0, 0.0], dtype=torch.float64)
        result["noncontiguous"] = torch.arange(6, dtype=torch.int32).reshape(2, 3).t()
        result["complex_conjugate"] = torch.tensor([1 + 2j, -3 + 4j]).conj()
        result["large_int64"] = torch.tensor([2**62 + 1, -(2**62) - 3], dtype=torch.int64)
        return result

    def archive(self):
        path = self.root / "state.npz"
        digest = state.save_archive(path, {"weight": torch.tensor([1.0, 2.0])})
        return path, digest

    @staticmethod
    def members(path):
        with zipfile.ZipFile(path) as archive:
            return {name: archive.read(name) for name in archive.namelist()}

    @staticmethod
    def npy(value):
        output = io.BytesIO()
        np.save(output, value, allow_pickle=True)  # Only adversarial fixture construction.
        return output.getvalue()

    def write_members(self, path, members, *, compression=zipfile.ZIP_STORED):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=compression) as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        common.atomic_bytes(path, output.getvalue())

    def modify_metadata(self, path, change):
        members = self.members(path)
        raw = np.load(io.BytesIO(members["__metadata__.npy"]), allow_pickle=False)
        metadata = common.decode_json(raw.tobytes())
        change(metadata)
        members["__metadata__.npy"] = self.npy(
            np.frombuffer(common.canonical_json(metadata), dtype=np.uint8),
        )
        self.write_members(path, members)

    def test_exact_roundtrip_all_dtypes_scalar_empty_and_noncontiguous(self):
        tensors = self.tensors()
        path = self.root / "all.npz"
        digest = state.save_archive(path, tensors)
        loaded = state.load_archive(path, expected_sha256=digest)
        self.assertState(loaded, tensors)
        self.assertEqual(state.state_hash(loaded), state.state_hash(tensors))
        state.validate(loaded, state.architecture(tensors))
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                array = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
                self.assertEqual(array.dtype, np.uint8)
                self.assertEqual(array.ndim, 1)
        with self.assertRaises(FileExistsError):
            state.save_archive(path, tensors)

    def test_raw_hash_distinguishes_negative_zero_and_large_integers(self):
        positive = {"x": torch.tensor([0.0])}
        negative = {"x": torch.tensor([-0.0])}
        self.assertNotEqual(state.state_hash(positive), state.state_hash(negative))
        a = {"x": torch.tensor([2**62], dtype=torch.int64)}
        b = {"x": torch.tensor([2**62 + 1], dtype=torch.int64)}
        self.assertNotEqual(state.state_hash(a), state.state_hash(b))

    def test_architecture_and_finite_validation(self):
        baseline = {"x": torch.ones(2, dtype=torch.float32)}
        architecture = state.architecture(baseline)
        for candidate in ({}, {"x": torch.ones(3)}, {"x": torch.ones(2, dtype=torch.float64)},
                          {"x": torch.tensor([float("nan"), 0])},
                          {"x": torch.tensor([float("inf"), 0])}):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                state.validate(candidate, architecture)
        with self.assertRaises(ValueError):
            state.save_archive(self.root / "nonfinite.npz", {"x": torch.tensor([complex(1, float("nan"))])})
        with self.assertRaises(ValueError):
            state.save_archive(self.root / "sparse.npz", {"x": baseline["x"].to_sparse()})

    def test_archive_physical_and_raw_hash_tampering(self):
        path, digest = self.archive()
        members = self.members(path)
        payload = bytearray(members["t000000.npy"])
        payload[-1] ^= 1
        members["t000000.npy"] = bytes(payload)
        self.write_members(path, members)
        with self.assertRaises(common.IntegrityError):
            state.load_archive(path, expected_sha256=digest)
        with self.assertRaises(common.IntegrityError):
            state.load_archive(path)

    def test_metadata_shape_dtype_bytes_and_schema_validation(self):
        for field, value in (("shape", [3]), ("dtype", "float64"), ("nbytes", 7),
                             ("sha256", "0" * 64), ("array", "elsewhere"),
                             ("key", ""), ("shape", [True])):
            with self.subTest(field=field, value=value):
                path = self.root / (field + ".npz")
                state.save_archive(path, {"x": torch.ones(2)})
                self.modify_metadata(path, lambda meta: meta["tensors"][0].update({field: value}))
                with self.assertRaises(common.IntegrityError):
                    state.load_archive(path)
                path.unlink()
        path, _ = self.archive()
        self.modify_metadata(path, lambda meta: meta.update({"extra": 1}))
        with self.assertRaises(common.IntegrityError):
            state.load_archive(path)

    def test_duplicate_key_and_unknown_zip_entry_rejected(self):
        path = self.root / "two.npz"
        state.save_archive(path, {"a": torch.ones(1), "b": torch.zeros(1)})
        self.modify_metadata(path, lambda meta: meta["tensors"][1].update({"key": "a"}))
        with self.assertRaises(common.IntegrityError):
            state.load_archive(path)
        members = self.members(path)
        members["../escape.npy"] = b"not a tensor"
        self.write_members(path, members)
        with self.assertRaises(common.IntegrityError):
            state.load_archive(path)

    def test_object_payload_rejected_without_pickle_loading(self):
        path, _ = self.archive()
        members = self.members(path)
        members["t000000.npy"] = self.npy(np.array([{"untrusted": "object"}], dtype=object))
        self.write_members(path, members)
        with mock.patch.object(state.np, "load", wraps=state.np.load) as load:
            with self.assertRaises(common.IntegrityError):
                state.load_archive(path)
            self.assertTrue(all(call.kwargs["allow_pickle"] is False for call in load.call_args_list))

    def test_zip_bomb_entry_metadata_and_header_limits(self):
        path, _ = self.archive()
        default = state.ArchiveLimits()
        for limits in (replace(default, max_entries=1), replace(default, max_entry_bytes=64),
                       replace(default, max_metadata_bytes=8), replace(default, max_header_bytes=8)):
            with self.subTest(limits=limits), self.assertRaises(common.IntegrityError):
                state.load_archive(path, limits=limits)
        members = self.members(path)
        members["t000000.npy"] = self.npy(np.zeros(20000, dtype=np.uint8))
        self.write_members(path, members, compression=zipfile.ZIP_DEFLATED)
        with mock.patch.object(state.np, "load", side_effect=AssertionError("must reject before load")):
            with self.assertRaises(common.IntegrityError):
                state.load_archive(path, limits=replace(default, max_uncompressed_bytes=4096))

    def test_forged_npy_shape_and_duplicate_zip_entries(self):
        path, _ = self.archive()
        members = self.members(path)
        output = io.BytesIO()
        np.lib.format.write_array_header_1_0(output, {
            "descr": "|u1", "fortran_order": False, "shape": (10**12,),
        })
        members["t000000.npy"] = output.getvalue()
        self.write_members(path, members)
        with self.assertRaises(common.IntegrityError):
            state.load_archive(path)
        output = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(output, "w") as archive:
                archive.writestr("__metadata__.npy", members["__metadata__.npy"])
                archive.writestr("__metadata__.npy", members["__metadata__.npy"])
        common.atomic_bytes(path, output.getvalue())
        with self.assertRaises(common.IntegrityError):
            state.load_archive(path)

    def test_writer_rejects_unreadable_limits_without_publishing(self):
        path = self.root / "too-small.npz"
        limits = replace(state.ArchiveLimits(), max_header_bytes=8)
        with self.assertRaises(ValueError):
            state.save_archive(path, {"x": torch.ones(1)}, limits=limits)
        self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            state.save_archive(path, {"x": torch.ones(1), 1: torch.ones(1)})
        self.assertFalse(path.exists())


class RegistryTests(TemporaryCase):
    def setUp(self):
        super().setUp()
        self.registry = Registry(self.root / "registry")
        self.baseline = {
            "weight": torch.tensor([1.0, 2.0]),
            "bias": torch.tensor(3.0, dtype=torch.bfloat16),
            "counter": torch.tensor(2**62 + 1, dtype=torch.int64),
        }
        self.assertEqual(self.registry.initialize(
            self.baseline, parameter_keys=["weight", "bias"], buffer_keys=["counter"],
        ), "W000")

    def candidate(self, **updates):
        full = state.snapshot(self.baseline)
        full.update(updates)
        return full

    def rewrite_record(self, version, change, *, rehash=True):
        path = self.registry.versions / version / "record.json"
        record = common.read_json(path)
        change(record)
        if rehash:
            record["record_sha256"] = common.sha256(common.canonical_json({
                key: value for key, value in record.items() if key != "record_sha256"
            }))
        common.atomic_json(path, record)

    def test_baseline_immutable_and_active_independent_with_rollback(self):
        self.assertIsNone(self.registry.active)
        self.assertState(self.registry.resolve("W000"), self.baseline)
        original = (self.registry.versions / "W000" / "state.npz").read_bytes()
        with self.assertRaises(FileExistsError):
            self.registry.initialize(self.candidate(), parameter_keys=["weight", "bias"], buffer_keys=["counter"])
        self.assertEqual((self.registry.versions / "W000" / "state.npz").read_bytes(), original)
        self.registry.activate("W000")
        candidate = self.candidate(weight=torch.tensor([8.0, 9.0]))
        version = self.registry.commit("W000", candidate)
        self.assertEqual(self.registry.active, "W000")
        self.registry.activate(version)
        self.assertEqual(self.registry.active, version)
        self.registry.activate("W000")
        self.assertEqual(self.registry.active, "W000")

    def test_exact_replacements_parameter_buffer_changes_and_noop(self):
        candidate = self.candidate(counter=torch.tensor(-(2**62) - 1, dtype=torch.int64))
        version = self.registry.commit("W000", candidate)
        record = self.registry.record(version)
        self.assertEqual(record["changes"], {"parameters": [], "buffers": ["counter"]})
        self.assertFalse(record["noop"])
        payload = state.load_archive(self.registry.versions / version / "state.npz")
        self.assertEqual(set(payload), {"counter"})
        self.assertState(self.registry.resolve(version), candidate)
        noop = self.registry.commit(version, candidate)
        self.assertTrue(self.registry.record(noop)["noop"])
        self.assertEqual(state.load_archive(self.registry.versions / noop / "state.npz"), {})
        self.assertState(self.registry.resolve(noop), candidate)

    def test_branches_and_lineage_parent_do_not_implicitly_merge(self):
        left = self.registry.commit("W000", self.candidate(weight=torch.tensor([10.0, 20.0])))
        right_state = self.candidate(counter=torch.tensor(7, dtype=torch.int64))
        right = self.registry.commit("W000", right_state, lineage_parents=[left])
        self.assertState(self.registry.resolve(right), right_state)
        self.assertEqual([p["id"] for p in self.registry.record(right)["parents"]], ["W000", left])
        self.assertState(self.registry.resolve(left), self.candidate(weight=torch.tensor([10.0, 20.0])))

    def test_disjoint_explicit_combination_preserves_exact_values(self):
        left_state = self.candidate(weight=torch.tensor([10.0, 20.0]))
        right_state = self.candidate(counter=torch.tensor(7, dtype=torch.int64))
        left = self.registry.commit("W000", left_state)
        right = self.registry.commit("W000", right_state)
        combined = self.registry.combine([left, right])
        expected = self.candidate(weight=left_state["weight"], counter=right_state["counter"])
        self.assertState(self.registry.resolve(combined), expected)
        self.assertEqual(self.registry.record(combined)["merge_base"], "W000")
        self.assertIsNone(self.registry.active)

    def test_conflict_requires_choice_and_never_adds_values(self):
        left = self.registry.commit("W000", self.candidate(weight=torch.tensor([10.0, 20.0])))
        right = self.registry.commit("W000", self.candidate(weight=torch.tensor([30.0, 40.0])))
        with self.assertRaises(MergeConflict) as conflict:
            self.registry.combine([left, right])
        self.assertEqual(conflict.exception.keys, ("weight",))
        combined = self.registry.combine([left, right], choices={"weight": right})
        self.assertState(self.registry.resolve(combined), self.registry.resolve(right))
        self.assertEqual(self.registry.record(combined)["selection"]["weight"], right)
        with self.assertRaises(ValueError):
            self.registry.combine([left, right], choices={"weight": "W000"})

    def test_ambiguous_merge_base_requires_explicit_selection(self):
        left = self.registry.commit("W000", self.candidate(weight=torch.tensor([10.0, 20.0])))
        right = self.registry.commit("W000", self.candidate(counter=torch.tensor(7, dtype=torch.int64)))
        first = self.registry.combine([left, right])
        second = self.registry.combine([right, left])
        with self.assertRaises(ValueError):
            self.registry.combine([first, second])
        explicit = self.registry.combine([first, second], base="W000")
        self.assertState(self.registry.resolve(explicit), self.registry.resolve(first))

    def test_reserved_metadata_source_and_journal_refs(self):
        journal = common.Journal(self.root / "events.jsonl")
        receipt = journal.append({"op": "source"})
        reference = {"seq": receipt["seq"], "hash": receipt["hash"]}
        version = self.registry.commit(
            "W000", self.candidate(), metadata={"note": "tiny test"},
            source={"artifact_sha256": "a" * 64}, journal_ref=reference,
        )
        record = self.registry.record(version)
        self.assertEqual(record["journal_ref"], reference)
        self.assertEqual(record["source"], {"artifact_sha256": "a" * 64})
        for key in Registry.RESERVED_FIELDS:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.registry.commit("W000", self.candidate(), metadata={key: "override"})
        with self.assertRaises(ValueError):
            self.registry.commit("W000", self.candidate(), journal_ref={"seq": True, "hash": "a" * 64})

    def test_invalid_architecture_and_role_partition(self):
        for candidate in ({}, self.candidate(weight=torch.ones(3)),
                          self.candidate(weight=torch.ones(2, dtype=torch.float64)),
                          self.candidate(weight=torch.tensor([float("nan"), 1]))):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                self.registry.commit("W000", candidate)
        other = Registry(self.root / "other")
        with self.assertRaises(ValueError):
            other.initialize(self.baseline, parameter_keys=["weight"], buffer_keys=["counter"])
        with self.assertRaises(ValueError):
            other.initialize(self.baseline, parameter_keys=["weight", "bias"], buffer_keys=["weight", "counter"])

    def test_crash_directory_and_persisted_counter_prevent_id_reuse(self):
        (self.registry.versions / "W001").mkdir()
        with self.assertRaises(common.IntegrityError):
            self.registry.resolve("W001")
        version = self.registry.commit("W000", self.candidate())
        self.assertEqual(version, "W002")
        with mock.patch.object(state, "save_archive", side_effect=OSError("injected crash")):
            with self.assertRaises(OSError):
                self.registry.commit("W000", self.candidate())
        self.assertTrue((self.registry.versions / "W003").is_dir())
        (self.registry.versions / "W003").rmdir()
        self.assertEqual(Registry(self.registry.root).commit("W000", self.candidate()), "W004")

    def test_hash_verified_ancestor_including_extra_lineage(self):
        left = self.registry.commit("W000", self.candidate(weight=torch.tensor([9.0, 9.0])))
        child = self.registry.commit("W000", self.candidate(), lineage_parents=[left])
        self.rewrite_record(left, lambda record: record["metadata"].update({"changed": True}))
        with self.assertRaises(common.IntegrityError):
            self.registry.resolve(child)

    def test_archive_tamper_and_invalid_parent_graph_fail_closed(self):
        version = self.registry.commit("W000", self.candidate())
        path = self.registry.versions / "W000" / "state.npz"
        common.atomic_bytes(path, path.read_bytes() + b"corruption")
        with self.assertRaises(common.IntegrityError):
            self.registry.resolve(version)
        self.rewrite_record(version, lambda record: record["parents"][0].update({"id": version}))
        with self.assertRaises(common.IntegrityError):
            self.registry.resolve(version)

    def test_active_pointer_hash_and_detached_snapshots(self):
        self.registry.activate("W000")
        full = self.registry.resolve("W000")
        full["weight"].fill_(99)
        self.assertState(self.registry.resolve("W000"), self.baseline)
        path = self.registry.root / "active.json"
        common.atomic_json(path, {"schema": 1, "id": "W000", "record_sha256": "0" * 64})
        with self.assertRaises(common.IntegrityError):
            _ = self.registry.active

    def test_concurrent_commits_have_distinct_ids_and_do_not_activate(self):
        def commit(index):
            return Registry(self.registry.root).commit(
                "W000", self.candidate(counter=torch.tensor(index, dtype=torch.int64)),
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            versions = list(pool.map(commit, range(6)))
        self.assertEqual(len(set(versions)), 6)
        for version in versions:
            self.registry.resolve(version)
        self.assertIsNone(self.registry.active)

    def test_missing_archive_symlink_and_ancestry_limit_fail_closed(self):
        version = self.registry.commit("W000", self.candidate())
        with self.assertRaises(common.IntegrityError):
            Registry(self.registry.root, max_ancestry=1).resolve(version)
        path = self.registry.versions / version / "state.npz"
        path.unlink()
        with self.assertRaises(common.IntegrityError):
            self.registry.resolve(version)
        path.symlink_to(self.registry.versions / "W000" / "state.npz")
        with self.assertRaises(common.IntegrityError):
            self.registry.resolve(version)


if __name__ == "__main__":
    print("CPU kernel tests; Python", sys.version.split()[0],
          "torch", torch.__version__, "numpy", np.__version__, flush=True)
    unittest.main(verbosity=2)
