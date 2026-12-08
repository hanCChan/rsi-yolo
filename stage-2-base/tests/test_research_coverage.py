"""Offline evidence/anti-rut checks; no Astra learning claim or model inference."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch

from astra_api.errors import APIError
from kernel.common import Journal, sha256_file
from lab.research_coverage import collect_usage, coverage, historical_fit_groups, recollect_usage, requirements_for, transfer_capacity
from lab.sandbox import _LAB_API, sdk_reference
from lab.traffic_research import compact_feedback
from lab.workspace import ResearchWorkspace


class ResearchCoverageTests(unittest.TestCase):
    def test_open_head_edits_and_scientific_boundary(self):
        progress = coverage([{"kind": "evaluation", "observation": {
            "upstream_proof": {"head_unchanged": False, "noop": False,
                               "changed_keys": ["param:model.23.cv3.0.2.weight",
                                                "param:model.23.cv3.1.2.bias"]}}}])
        self.assertEqual(progress["edited_layers"], [23])
        self.assertEqual(progress["counts"]["edited_layers"], 1)
        self.assertTrue(progress["coverage_requirements_satisfied"])
        self.assertFalse(progress["research_validated"])
        self.assertFalse(progress["complete"])

    def test_round09_stored_feedback_visibility_without_inference(self):
        root = Path(__file__).resolve().parents[1] / "traffic-research/traffic-learning-09/workspace"
        if not (root / "journal.jsonl").is_file():
            self.skipTest("Round09 saved artifacts unavailable")
        workspace = ResearchWorkspace.__new__(ResearchWorkspace)
        workspace.root = root
        workspace.journal = Journal(root / "journal.jsonl")
        workspace.prediction_store = SimpleNamespace(
            get=lambda version: None, list_independent=lambda **kwargs: [])
        workspace.evidence_version = "W000"
        # This legacy unit fixture bypasses initialization; supply the now-required
        # real record/profile provenance. Real-entry coverage is in test_traffic_rounds.
        from kernel.common import read_json
        asset = root.parents[1] / "traffic-w000-01"
        workspace.adapter = SimpleNamespace(registry=lambda: SimpleNamespace(
            metadata=lambda version: read_json(asset / "registry/versions" / version / "record.json")))
        dataset = read_json(root.parents[2] / "splits/traffic-research-1024-v1/manifest.json")
        workspace.business_profile = read_json(dataset["integration"]["profile"])
        for version, expected in (("W078", (19, 4, 5, 2)), ("W084", (6, 0, 4, 2))):
            status = workspace.prediction_status({"version": version})
            self.assertIn("business", status)
            feedback = status["object_feedback"]
            keys = ("repaired_fn", "broken_tp", "new_fp", "removed_fp")
            self.assertEqual(tuple(feedback[key] for key in keys), expected)
            for change, count in zip(keys, expected):
                refs = []
                offset = 0
                while True:
                    page = workspace.list_cases({"version": version, "change": change,
                                                 "offset": offset, "limit": 2})
                    self.assertEqual(page["total"], count)
                    refs.extend(page["cases"])
                    if page["next_offset"] is None:
                        break
                    offset = page["next_offset"]
                self.assertEqual(len(refs), count)
                for ref in refs:
                    row = workspace.read_case({"version": version, "case_id": ref["case_id"]})
                    self.assertEqual(row["change"], change)
                    for side in ("before", "after"):
                        if row[side]:
                            self.assertEqual(ref[side]["case_id"], row[side]["case_id"])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.out = self.root / "out"
        self.out.mkdir()
        self.case = {"case_id": "groupra0.jpg:fn:g0", "image": "groupra0.jpg",
                     "gt_index": 0, "metric_contribution": {"fn": 1, "tp": 0, "fp": 0}}
        self.row = {"image": self.case["image"], "case_id": self.case["case_id"],
                    "role": "fn", "phase": "solve", "modules": ["model.4.cv2.conv"],
                    "artifact": "stats.json", "measurements": {"residual": .25}}
        self.reads = [{"kind": "input", "image": self.case["image"]},
                      {"kind": "module", "image": self.case["image"], "module": "model.4.cv2.conv"}]
        (self.out / "stats.json").write_text('{"residual":0.25}')

    def tearDown(self):
        self.temporary.cleanup()

    def collect(self, rows=None, reads=None, programs=None, captures=None):
        (self.out / "research_reads.jsonl").write_text(
            "\n".join(json.dumps(row) for row in (self.reads if reads is None else reads)))
        (self.out / "research_usage.jsonl").write_text(
            "\n".join(json.dumps(row) for row in ([self.row] if rows is None else rows)))
        files = [{"name": path.name, "sha256": sha256_file(path)} for path in self.out.iterdir()]
        return collect_usage(
            self.root, binding={"inputs": [self.case["image"]]}, files=files,
            cases=[self.case], modules={"model.4.cv2.conv", "model.16.cv2.conv"},
            captures=captures or [], programs=programs or [])

    @staticmethod
    def program(usage, job="p-one", **kwargs):
        return {"kind": "program", "observation": {
            "job_id": job, "exit_code": 0, "timed_out": False,
            "inputs": ["groupra0.jpg"], "research_usage": usage, **kwargs}}

    def test_staging_or_reading_is_not_solving(self):
        usage = self.collect(rows=[])
        progress = coverage([self.program(usage)])
        self.assertEqual(progress["staged_images"], 1)
        self.assertEqual(progress["read_images"], 1)
        self.assertEqual(progress["counts"]["solve_images"], 0)
        self.assertFalse(usage["valid"])

    def test_per_sample_numeric_result_and_actual_module_read_are_required(self):
        usage = self.collect()
        self.assertTrue(usage["valid"], usage)
        self.assertEqual(len(usage["samples"]), 1)
        self.assertFalse(self.collect(reads=self.reads[:1])["valid"])
        for update in (
                {"role": "tp"}, {"image": "unauthorized.jpg"}, {"modules": ["model.99"]},
                {"artifact": "../stats.json"}, {"measurements": {"loss": True}},
                {"artifact": "missing.npz"}):
            self.assertFalse(self.collect(rows=[{**self.row, **update}])["valid"], update)

    def test_sdk_and_host_normalize_only_plain_out_artifacts(self):
        namespace = {}
        # Redirect actual SDK I/O only, preserving the virtual /out/ contract.
        exec(_LAB_API.replace('Path("/out")', f"Path({str(self.out)!r})"), namespace)
        for artifact in ("stats.json", "/out/stats.json"):
            with self.subTest(artifact=artifact):
                (self.out / "research_usage.jsonl").write_text("")
                namespace["record_research_use"](**{**self.row, "artifact": artifact})
                recorded = json.loads(
                    (self.out / "research_usage.jsonl").read_text().splitlines()[-1])
                self.assertEqual(recorded["artifact"], "stats.json")
                usage = self.collect(rows=[{**self.row, "artifact": artifact}])
                self.assertTrue(usage["valid"], usage)
                self.assertEqual(usage["samples"][0]["artifact"], "stats.json")
                self.assertEqual(usage["samples"][0]["artifact_sha256"],
                                 sha256_file(self.out / "stats.json"))
                original = json.loads((self.out / "research_usage.jsonl").read_text())
                self.assertEqual(original["artifact"], artifact)

    def test_sdk_and_host_reject_unsafe_artifact_spellings(self):
        namespace = {}
        exec(_LAB_API.replace('Path("/out")', f"Path({str(self.out)!r})"), namespace)
        for artifact in (
                "", ".", "..", "/", "/out", "/out/", "/out/.", "/out/..",
                "../stats.json", "./stats.json", "sub/stats.json", "out/stats.json",
                "/tmp/stats.json", "//out/stats.json", "/out//stats.json",
                "/out/./stats.json", "/out/sub/../stats.json", "/out/sub/stats.json",
                "/out/stats.json/", "sub\\stats.json", "/out/sub\\stats.json",
                "stats.json\x00", None, ["stats.json"]):
            with self.subTest(artifact=artifact):
                with self.assertRaises(ValueError):
                    namespace["record_research_use"](**{**self.row, "artifact": artifact})
                usage = self.collect(rows=[{**self.row, "artifact": artifact}])
                self.assertFalse(usage["valid"], usage)
                self.assertEqual(usage["samples"], [])

    def test_normalized_artifacts_still_need_original_hashes(self):
        rows = [{**self.row, "artifact": "/out/stats.json"}]
        self.assertTrue(self.collect(rows=rows)["valid"])
        files = [{"name": path.name, "sha256": sha256_file(path)}
                 for path in self.out.iterdir()]
        arguments = dict(
            binding={"inputs": [self.case["image"]]}, files=files,
            cases=[self.case], modules=set(self.row["modules"]), captures=[], programs=[])
        (self.out / "stats.json").write_text('{"residual":0.5}')
        usage = collect_usage(self.root, **arguments)
        self.assertFalse(usage["valid"], usage)
        self.assertIn("artifact changed", usage["error"])
        (self.out / "research_usage.jsonl").write_text(json.dumps(self.row))
        usage = collect_usage(self.root, **arguments)
        self.assertFalse(usage["valid"], usage)
        self.assertIn("collected output manifest", usage["error"])

    def test_normalization_does_not_allow_usage_logs_or_symlinks_as_evidence(self):
        for artifact in ("research_reads.jsonl", "/out/research_reads.jsonl",
                         "research_usage.jsonl", "/out/research_usage.jsonl"):
            with self.subTest(artifact=artifact):
                self.assertFalse(self.collect(rows=[{**self.row, "artifact": artifact}])["valid"])
        target = self.root / "outside.json"
        target.write_text('{"residual":0.25}')
        (self.out / "stats.json").unlink()
        (self.out / "stats.json").symlink_to(target)
        self.assertFalse(self.collect(rows=[{**self.row, "artifact": "/out/stats.json"}])["valid"])

    def test_normalization_does_not_relax_finite_scalar_measurements(self):
        for values in ({}, {"loss": True}, {"loss": "0.25"}, {"loss": [0.25]},
                       {"loss": {"value": 0.25}}, {"loss": None},
                       {"loss": float("nan")}, {"loss": float("inf")},
                       {"loss": -float("inf")}):
            with self.subTest(measurements=values):
                usage = self.collect(rows=[{**self.row, "artifact": "/out/stats.json",
                                            "measurements": values}])
                self.assertFalse(usage["valid"], usage)
                self.assertEqual(usage["samples"], [])

    def test_recollection_is_deterministic_separate_and_read_only(self):
        self.collect(rows=[{**self.row, "artifact": "/out/stats.json"}])
        for name, text in (("job.json", '{"exit_code":0}'), ("status.json", '{"valid":false}'),
                           ("journal.jsonl", '{"historical":"unchanged"}'),
                           ("program.py", 'raise AssertionError("must not execute")')):
            (self.root / name).write_text(text)
        before = {str(path.relative_to(self.root)): path.read_bytes()
                  for path in self.root.rglob("*") if path.is_file()}
        arguments = dict(
            binding={"inputs": [self.case["image"]]},
            files=[{"name": path.name, "sha256": sha256_file(path)}
                   for path in self.out.iterdir()],
            cases=[self.case], modules=set(self.row["modules"]), captures=[], programs=[])
        original_arguments = deepcopy(arguments)
        first = recollect_usage(self.root, **arguments)
        self.assertEqual(first, recollect_usage(self.root, **arguments))
        self.assertTrue(first["read_only"])
        self.assertTrue(first["research_usage"]["valid"], first)
        self.assertEqual(first["unresolved_issues"], [])
        self.assertEqual(first["research_usage"]["samples"][0]["artifact"], "stats.json")
        self.assertEqual(arguments, original_arguments)
        self.assertEqual(before, {str(path.relative_to(self.root)): path.read_bytes()
                                  for path in self.root.rglob("*") if path.is_file()})

    def test_full_catalogue_without_all_declared_reads_remains_invalid(self):
        # P94-shaped failure: a correct full catalogue cannot supply a read.
        # Even a valid first row must not credit math if a later row is invalid.
        self.collect(rows=[{**self.row, "artifact": "/out/stats.json"},
                           {**self.row, "artifact": "/out/stats.json",
                            "modules": ["model.4.cv2.conv", "model.16.cv2.conv"]}])
        arguments = dict(
            binding={"inputs": [self.case["image"]]},
            files=[{"name": path.name, "sha256": sha256_file(path)}
                   for path in self.out.iterdir()],
            cases=[self.case], modules={"model.4.cv2.conv", "model.16.cv2.conv"},
            captures=[], programs=[])
        report = recollect_usage(self.root, **arguments)
        self.assertEqual(report, recollect_usage(self.root, **arguments))
        self.assertFalse(report["research_usage"]["valid"], report)
        self.assertEqual(report["research_usage"]["samples"], [])
        self.assertEqual(report["research_usage"]["reads"], [self.case["image"]])
        self.assertIn("actual CPU forward hook", report["unresolved_issues"][0])
        progress = coverage([self.program(report["research_usage"], job="historic-p94")])
        self.assertEqual(progress["counts"]["solve_images"], 0)
        self.assertEqual(progress["invalid_or_unreported_jobs"], ["historic-p94"])

    def test_saved_p94_recollection_keeps_missing_parent_module_reads_invalid(self):
        import sqlite3
        from kernel.common import read_json

        project = Path(__file__).resolve().parents[1]
        database = project / "traffic-research/traffic-w000-01/experience/data_programs.sqlite3"
        if not database.is_file():
            self.skipTest("Saved P94 registration unavailable")
        # Never instantiate DataProgramStore or Journal: their constructors write.
        db = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        registrations = [dict(row) for row in db.execute("SELECT * FROM data_programs ORDER BY id")]
        record = next((row for row in registrations if row["id"] == 94), None)
        if record is None:
            self.skipTest("Saved P94 registration unavailable")
        job = Path(record["root"]).parent
        files = json.loads(record["files"])["files"]
        binding = read_json(job / "job.json")
        captures = read_json(job / "research/captures/index.json")
        rows = [json.loads(line) for line in (job / "out/research_usage.jsonl").read_text().splitlines()
                if line.strip()]
        case_ids = {row["case_id"] for row in rows}
        self.assertTrue(all(row["artifact"] == "/out/binding-and-pathway-report.json" for row in rows))
        cases = []
        with (job / "research/evidence/cases.jsonl").open() as stream:
            for line in stream:
                if line.strip():
                    case = json.loads(line)
                    if case["case_id"] in case_ids:
                        cases.append(case)
        self.assertEqual(len(cases), 2)
        # Grant existence of ALL six exact declared modules to isolate the
        # provenance failure; this is not a substitute host module catalogue.
        modules = {f"model.23.one2one_cv{branch}.{scale}"
                   for branch in (2, 3) for scale in range(3)}
        self.assertTrue(all(set(row["modules"]) == modules for row in rows))
        reads = [json.loads(line) for line in (job / "out/research_reads.jsonl").read_text().splitlines()
                 if line.strip()]
        slots = {(capture["capture_id"], item["name"]): item
                 for capture in captures for item in capture["files"]}
        for image in binding["inputs"]:
            observed = {slots[(read["capture_id"], read["name"])]["module_slot"]
                        for read in reads if read["kind"] == "capture"
                        and slots[(read["capture_id"], read["name"])]["image"] == image}
            for scale in range(3):
                self.assertIn(f"model.23.one2one_cv3.{scale}.2", observed)
                self.assertNotIn(f"model.23.one2one_cv3.{scale}", observed)
                self.assertIn(f"model.23.one2one_cv2.{scale}", observed)
        source = job.parent.parent / "programs" / (record["program_sha256"] + ".py")
        protected = [job / "job.json", job.parents[2] / "journal.jsonl", source]
        protected += [job / "out" / item["name"] for item in files]
        before = {str(path): sha256_file(path) for path in protected}
        self.assertEqual(before[str(source)], record["program_sha256"])
        for item in files:
            self.assertEqual(before[str(job / "out" / item["name"])], item["sha256"])
        arguments = dict(binding=binding, files=files, cases=cases, modules=modules,
                         captures=captures, programs=[])
        report = recollect_usage(job, **arguments)
        self.assertEqual(report, recollect_usage(job, **arguments))
        self.assertTrue(report["read_only"])
        self.assertFalse(report["research_usage"]["valid"], report)
        self.assertEqual(report["research_usage"]["samples"], [])
        self.assertEqual(report["research_usage"]["reads"], binding["inputs"])
        self.assertIn("actual CPU forward hook", report["unresolved_issues"][0])
        for scale in range(3):
            self.assertIn(f"model.23.one2one_cv3.{scale}", report["unresolved_issues"][0])
        self.assertEqual(before, {str(path): sha256_file(path) for path in protected})
        self.assertEqual(registrations,
                         [dict(row) for row in db.execute("SELECT * FROM data_programs ORDER BY id")])

    def test_recollection_reports_missing_usage_without_creating_it(self):
        arguments = dict(
            binding={"inputs": [self.case["image"]]},
            files=[{"name": "stats.json", "sha256": sha256_file(self.out / "stats.json")}],
            cases=[self.case], modules=set(self.row["modules"]), captures=[], programs=[])
        report = recollect_usage(self.root, **arguments)
        self.assertEqual(report, recollect_usage(self.root, **arguments))
        self.assertFalse(report["research_usage"]["valid"])
        self.assertEqual(report["research_usage"]["samples"], [])
        self.assertIn("No per-sample", report["unresolved_issues"][0])
        self.assertEqual({path.name for path in self.out.iterdir()}, {"stats.json"})

    def test_input_capture_slots_are_accepted_with_exact_module_name(self):
        capture = {"capture_id": "c-" + "a" * 32, "files": [{
            "name": "slot.npy", "image": self.case["image"],
            "module_slot": "model.4.cv2.conv[input]"}]}
        for suffix in ("[input]", "[input][0]", "[input][2]"):
            with self.subTest(suffix=suffix):
                capture["files"][0]["module_slot"] = "model.4.cv2.conv" + suffix
                usage = self.collect(
                    reads=[{"kind": "capture", "capture_id": capture["capture_id"], "name": "slot.npy"}],
                    captures=[capture])
                self.assertTrue(usage["valid"], usage)

    def test_input_capture_suffix_is_a_slot_not_a_declared_module(self):
        capture = {"capture_id": "c-" + "a" * 32, "files": [{
            "name": "slot.npy", "image": self.case["image"],
            "module_slot": "model.4.cv2.conv[input]"}]}
        reads = [{"kind": "capture", "capture_id": capture["capture_id"], "name": "slot.npy"}]
        self.assertFalse(self.collect(
            rows=[{**self.row, "modules": ["model.4.cv2.conv[input]"]}],
            reads=reads, captures=[capture])["valid"])
        for slot in ("model.4.cv2.conv[input]extra", "model.4.cv2.conv[input].child",
                     "model.4.cv2.conv[input][input]", "model.4.cv2.conv[input][-1]",
                     "model.4.cv2.conv[input][0].child", "model.4"):
            with self.subTest(slot=slot):
                capture["files"][0]["module_slot"] = slot
                self.assertFalse(self.collect(reads=reads, captures=[capture])["valid"])
        reference = sdk_reference()
        self.assertIn("[input]", reference)
        self.assertIn("not a module name", reference)
        self.assertIn("/out/<plainfile>", reference)

    def test_duplicate_rows_and_jobs_do_not_inflate_image_gt_coverage(self):
        usage = self.collect(rows=[self.row, self.row])
        self.assertEqual(len(usage["samples"]), 1)
        progress = coverage([self.program(usage), self.program(usage, job="p-two")])
        self.assertEqual(progress["phases"]["solve"], {"images": 1, "groups": 1, "gt": 1, "cases": 1})
        self.assertEqual(progress["analyzed_layers"], [4])

    def test_unsuccessful_program_is_not_counted_as_math(self):
        usage = self.collect()
        progress = coverage([self.program(usage, exit_code=1)])
        self.assertEqual(progress["read_images"], 1)
        self.assertEqual(progress["counts"]["solve_images"], 0)

    def test_four_images_and_two_layers_cannot_complete_broad_research(self):
        usage = self.collect()
        events = [self.program(usage)]
        for index in (4, 16):
            events.append({"kind": "evaluation", "observation": {"upstream_proof": {
                "head_unchanged": True, "noop": False,
                "changed_keys": [f"param:model.{index}.cv2.conv.weight"]}}})
        progress = coverage(events, requirements_for(SimpleNamespace(require_broad_research=True)))
        self.assertFalse(progress["complete"])
        self.assertIn("solve_images", progress["missing"])
        self.assertIn("backbone_layers", progress["missing"])
        self.assertEqual(progress["edited_layers"], [4, 16])

    def test_transfer_needs_frozen_source_and_method_evidence(self):
        row = {**self.row, "phase": "transfer", "method_id": 1, "candidate_file": "new.npz"}
        self.assertFalse(self.collect(rows=[row])["valid"])
        method = self.root / "method"
        method.mkdir()
        (method / "solver.py").write_text("# synthetic solver fixture")
        (self.out / "new.npz").write_bytes(b"synthetic archive")
        (method / "method.json").write_text(json.dumps({
            "source_file": "solver.py", "conditions": {"inputs": "parameterized"},
            "failure_reasons": ["synthetic counterexample"], "improvement_over_parent": "changed",
            "predicts": ["predeclared synthetic result"]}))
        program = {"id": 1, "source_available": True, "root": str(method), "files": [
            {"name": path.name, "sha256": sha256_file(path)} for path in method.iterdir()]}
        self.assertFalse(self.collect(rows=[row], programs=[program])["valid"])
        method_read = {"kind": "method", "method_id": 1, "images": [self.case["image"]],
                       "source_sha256": sha256_file(method / "solver.py"),
                       "artifacts": [{"name": "new.npz", "sha256": sha256_file(self.out / "new.npz")}]}
        self.assertTrue(self.collect(rows=[row], reads=self.reads + [method_read], programs=[program])["valid"])
        (method / "method.json").write_text("{}")
        self.assertFalse(self.collect(rows=[row], programs=[program])["valid"])

    def test_transfer_excludes_fitting_selection_and_historical_groups(self):
        usage = self.collect()
        transfer = deepcopy(usage)
        transfer["samples"][0].update(phase="transfer", method_id=1)
        # A different frame in the same group is not a new problem.
        transfer["samples"][0]["image"] = "groupra1.jpg"
        events = [self.program(usage), self.program(transfer, job="p-transfer")]
        self.assertEqual(coverage(events)["counts"]["transfer_images"], 0)
        transfer["samples"][0].update(image="newra0.jpg", group="new")
        events = [self.program(usage), self.program(transfer, job="p-transfer")]
        self.assertEqual(coverage(events)["counts"]["transfer_images"], 1)
        transfer["samples"][0]["historical_fit_overlap"] = True
        self.assertEqual(coverage([self.program(transfer)])["counts"]["transfer_images"], 0)
        transfer["samples"][0]["historical_fit_overlap"] = False
        selected = {"kind": "evaluation", "observation": {"evaluation_images": ["newra1.jpg"]}}
        self.assertEqual(coverage([self.program(transfer), selected])["counts"]["transfer_images"], 0)

    def test_gpu_transfer_must_evaluate_the_actual_new_images_and_job(self):
        transfer = self.collect()
        transfer["samples"][0].update(
            phase="transfer", method_id=1, candidate_file="new.npz", candidate_sha256="2" * 64)
        candidate = {"kind": "candidate", "observation": {
            "version": "W001", "job_id": "p-transfer", "replacement_file": "new.npz",
            "replacement_sha256": "2" * 64, "state_sha256": "1" * 64}}
        base = [self.program(transfer, job="p-transfer"), candidate]
        capture = {"kind": "forward_capture", "observation": {
            "version": "W001", "device": "cuda:3", "capture_artifacts": {},
            "object_feedback": {"state_sha256": "1" * 64, "sha256": "4" * 64},
            "images": [{"image": self.case["image"]}]}}
        capture["observation"]["capture_artifacts"] = {
            "capture_id": "fixture", "state_sha256": "1" * 64, "interventions": {}}
        self.assertEqual(coverage(base + [capture])["transfer_gpu_images"], 1)
        capture["observation"]["device"] = "cpu"
        self.assertEqual(coverage(base + [capture])["transfer_gpu_images"], 0)
        capture["observation"]["device"] = "cuda:3"
        capture["observation"]["images"] = [{"image": "other.jpg"}]
        self.assertEqual(coverage(base + [capture])["transfer_gpu_images"], 0)
        capture["observation"]["images"] = [{"image": self.case["image"]}]
        capture["observation"]["capture_artifacts"]["interventions"] = {"model.4": {"factor": 1.1}}
        self.assertEqual(coverage(base + [capture])["transfer_gpu_images"], 0)
        capture["observation"]["capture_artifacts"]["interventions"] = {}
        capture["observation"]["capture_artifacts"]["state_sha256"] = "3" * 64
        self.assertEqual(coverage(base + [capture])["transfer_gpu_images"], 0)

    def test_invalid_optional_usage_does_not_raise_or_credit_math(self):
        self.assertFalse(self.collect(reads=[None])["valid"])
        self.assertFalse(self.collect(rows=[None])["valid"])

    def test_historical_capture_and_selection_groups_are_not_new_problems(self):
        prior = self.root / "round-old"
        (prior / "workspace").mkdir(parents=True)
        (prior / "workspace/journal.jsonl").write_text("\n".join(json.dumps({"event": event}) for event in [
            {"kind": "forward_capture", "observation": {"images": [{"image": "oldra0.jpg"}]}},
            {"kind": "evaluation", "observation": {"evaluation_images": ["selectedra0.jpg"]}},
        ]))
        groups = historical_fit_groups(self.root, self.root / "round-new")
        self.assertEqual(groups, {"old", "selected"})

    def test_requirements_are_enabled_for_frozen_research_and_not_silently_disabled(self):
        self.assertTrue(requirements_for(SimpleNamespace(research_set_setup="frozen.json")))
        self.assertEqual(requirements_for(SimpleNamespace()), {})
        for overrides in ({"unknown": 1}, {"solve_images": 0}, {"solve_images": True}):
            with self.assertRaises(ValueError):
                requirements_for(SimpleNamespace(require_broad_research=True, research_requirements=overrides))

    def test_insufficient_pool_is_reported_without_lowering_requirements(self):
        requirements = requirements_for(SimpleNamespace(require_broad_research=True))
        names = [f"group{i}ra0.jpg" for i in range(9)]
        capacity = transfer_capacity(names, ["group0ra0.jpg"], {"group1", "group2"}, requirements)
        self.assertFalse(capacity["sufficient"])
        self.assertEqual(capacity["eligible_groups"], 6)
        self.assertEqual(capacity["required_groups"], 8)

    def test_compaction_keeps_numeric_confidence_and_discards_histograms(self):
        self.assertEqual(compact_feedback({"confidence": .73, "nested": {
            "confidence": {"bins": [0]}}}), {"confidence": .73, "nested": {}})

    def test_sdk_tracks_real_module_forward_and_removes_hooks(self):
        research = self.root / "research"
        (research / "inputs").mkdir(parents=True)
        (research / "manifest.json").write_text(json.dumps({"inputs": ["one.jpg"]}))
        import numpy as np
        np.save(research / "inputs/one.jpg.npy", np.ones((1, 2), dtype=np.float32))
        namespace = {}
        exec(_LAB_API.replace("/research", str(research)).replace("/out", str(self.out)), namespace)
        model = torch.nn.Sequential(torch.nn.Linear(2, 1))
        x = namespace["load_input"]("one.jpg")
        with namespace["track_modules"](model, ["one.jpg"], ["0"]):
            model(x)
        self.assertFalse(model[0]._forward_hooks)
        reads = [json.loads(line) for line in (self.out / "research_reads.jsonl").read_text().splitlines()]
        self.assertEqual([row["kind"] for row in reads], ["input", "module"])
        with self.assertRaises(ValueError):
            namespace["load_input"]("../outside")

    def test_sdk_preserves_context_separately_from_finite_metrics(self):
        namespace = {}
        exec(_LAB_API.replace("/research", str(self.root)).replace("/out", str(self.out)), namespace)
        namespace["record_research_use"](
            image="one.jpg", case_id="case", role="fn", phase="analysis",
            modules=["model.23"], artifact="stats.json",
            measurements={"score": .74, "stage": "W000", "details": {"level": 1}},
            metadata={"hypothesis": "classification response"})
        row = json.loads((self.out / "research_usage.jsonl").read_text())
        self.assertEqual(row["measurements"], {"score": .74})
        self.assertEqual(row["metadata"]["stage"], "W000")
        self.assertEqual(row["metadata"]["details"], {"level": 1})
        with self.assertRaises(ValueError):
            namespace["record_research_use"](
                image="one.jpg", case_id="case", role="fn", phase="analysis",
                modules=["model.23"], artifact="stats.json", measurements={"bad": float("nan")})

    def test_sdk_exports_numpy_without_dtype_conversion(self):
        import numpy as np
        from kernel.state import load_archive
        namespace = {}
        exec(_LAB_API.replace("/research", str(self.root)).replace("/out", str(self.out)), namespace)
        values = np.arange(6, dtype=np.float32).reshape(2, 3)
        path = self.out / "export.npz"
        namespace["save_replacements"]({"param:test": values}, str(path))
        loaded = load_archive(path)
        self.assertEqual(loaded["param:test"].dtype, torch.float32)
        self.assertTrue(torch.equal(loaded["param:test"], torch.from_numpy(values)))

    def test_sdk_executes_registered_method_and_binds_new_output(self):
        research = self.root / "research"
        program = research / "data_programs/1"
        program.mkdir(parents=True)
        (program / "method.json").write_text('{"source_file":"solver.py","entrypoint":"solve"}')
        (program / "solver.py").write_text(
            "from pathlib import Path\n"
            "def solve(*, images, value):\n"
            f"    Path({str(self.out / 'new.npz')!r}).write_bytes(str((images,value)).encode())\n"
            "    return {'artifacts':['new.npz']}\n")
        namespace = {}
        exec(_LAB_API.replace("/research", str(research)).replace("/out", str(self.out)), namespace)
        value = namespace["run_data_method"](1, images=["newra0.jpg"], value=3)
        self.assertEqual(value, {"artifacts": ["new.npz"]})
        reads = [json.loads(line) for line in (self.out / "research_reads.jsonl").read_text().splitlines()]
        self.assertEqual(reads[0]["source_sha256"], sha256_file(program / "solver.py"))
        self.assertEqual(reads[0]["artifacts"][0]["sha256"], sha256_file(self.out / "new.npz"))
        # Returning an output left over from the preceding call is not a new
        # execution receipt, even when its bytes happen to be unchanged.
        with self.assertRaises(ValueError):
            namespace["run_data_method"](1, images=["otherra0.jpg"], value=3)

    def test_repeated_layer_rut_requires_new_exploration(self):
        workspace = ResearchWorkspace.__new__(ResearchWorkspace)
        workspace.research_requirements = {"backbone_layers": 3, "neck_layers": 3}
        workspace.research_progress = lambda: {"missing": {"backbone_layers": {"required": 3}}}
        proof = {"changed_keys": ["param:model.4.cv2.conv.weight"]}
        workspace.journal = SimpleNamespace(verify=lambda: [
            {"event": {"kind": "evaluation", "observation": {"upstream_proof": proof}}}
            for _ in range(4)])
        with self.assertRaises(APIError) as error:
            workspace._check_exploration(proof)
        self.assertEqual(error.exception.code, "exploration_required")
        workspace._check_exploration({"changed_keys": ["param:model.7.cv2.conv.weight"]})
        workspace.research_progress = lambda: {"missing": {}}
        workspace._check_exploration(proof)


if __name__ == "__main__":
    unittest.main()
