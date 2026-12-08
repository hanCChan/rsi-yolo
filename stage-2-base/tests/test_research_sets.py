"""Synthetic selection tests; no GPU/model/Astra calls."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "_research_sets_test", Path(__file__).resolve().parents[1] / "lab/research_sets.py")
sets = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sets)


class ResearchSetsTests(unittest.TestCase):
    def names(self, groups=20, frames=5):
        return [f"group{group:03d}ra{frame:04d}.jpg"
                for group in range(groups) for frame in range(frames)]

    def case(self, name, cls=10, kind="low_confidence_fn", confidence=.6):
        return {"image": name, "error_type": kind, "gt_class": cls,
                "pred_class": cls, "confidence": confidence, "gt_threshold": .73,
                "gt_box": [10, 10, 30, 30]}

    def test_exact_group_key_reuse(self):
        self.assertIs(sets.group_key, sets.business.group_key)
        for name in ["a/bra123.jpg", "ra123.jpg", "no_delimiter.jpg"]:
            self.assertEqual(sets.group_key(name), sets.business.group_key(name))

    def test_group_isolation_exact_counts_and_determinism(self):
        names = self.names()
        exposed = {sets.group_key(names[0])}
        validation, reserved = sets.validation_sample(names, exposed, 20, 30)
        research, _ = sets.research_sample(
            [name for name in names if sets.group_key(name) not in reserved],
            [self.case(name) for name in names], 30)
        fast = sets.fast_sample(research, 12)
        self.assertEqual(tuple(map(len, (research, validation, fast))), (30, 20, 12))
        self.assertFalse(set(map(sets.group_key, validation)) & exposed)
        self.assertFalse(set(map(sets.group_key, research)) & reserved)
        self.assertTrue(set(fast) <= set(research))
        self.assertEqual((validation, reserved), sets.validation_sample(
            list(reversed(names)), exposed, 20, 30))
        self.assertEqual(fast, sets.fast_sample(list(reversed(research)), 12))

    def test_insufficient_clean_groups_fail_closed(self):
        names = self.names(3, 5)
        exposed = {sets.group_key(name) for name in names[:10]}
        self.assertFalse(sets.feasibility(names, exposed, 5, 6)["feasible"])
        with self.assertRaises(sets.SelectionBlocked):
            sets.validation_sample(names, exposed, 6, 5)

    def test_capacity_DP_avoids_large_group_starvation(self):
        names = [f"largera{i}.jpg" for i in range(90)] + [
            f"small{g}ra{i}.jpg" for g in range(2) for i in range(5)]
        selected, reserved = sets.validation_sample(names, set(), 10, 80)
        self.assertEqual(len(selected), 10)
        self.assertNotIn("large", reserved)

    def test_impossible_group_allocation_even_with_enough_clean_images(self):
        names = [f"largera{i}.jpg" for i in range(90)] + [f"tinyra{i}.jpg" for i in range(10)]
        with self.assertRaises(sets.SelectionBlocked):
            sets.validation_sample(names, set(), 40, 40)

    def test_research_enrichment_and_low_class_weights_not_metrics(self):
        names = self.names(100, 1)
        cases = [self.case(name, cls=0 if i < 50 else 10,
                           kind="tp" if i < 50 else "low_confidence_fn")
                 for i, name in enumerate(names)]
        selected, reasons = sets.research_sample(names, cases, 30)
        self.assertGreater(sum(row["class_id"] == 10 for row in reasons), 20)
        self.assertTrue(any(row["class_id"] == 0 for row in reasons))
        self.assertEqual(sets.class_weight(0), .25)
        audit = {name: {"instances_per_class": [1] + [0] * 19} for name in names}
        summary = sets.summary(selected, audit, cases)
        self.assertEqual(summary["instances_per_class"][0], 30)  # Never .25 weighted.
        self.assertFalse(summary["metrics_weighted"])
        self.assertEqual(selected, sets.research_sample(names[::-1], cases[::-1], 30)[0])

    def test_exposure_fields_do_not_exclude_all_development_availability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage1 = root / "stage1"
            stage1.mkdir()
            names = self.names(5, 2)
            setup = {}
            for key in ("research_manifest", "eval_manifest"):
                path = stage1 / (key + ".json")
                sets._write(path, [names[0]])
                setup[key] = str(path)
            traffic = root / "traffic-research/old"
            traffic.mkdir(parents=True)
            sets._write(traffic / "task.json", {
                "research_pixel_pool": [names[2]], "development_manifest": names,
                "stage1": {"image_rows": [{"image": name} for name in names]}})
            pilot = root / "pilot-01"
            pilot.mkdir()
            sets._write(pilot / "eval_128.json", [names[4]])
            # resolve_setup_path is project-contained in production.
            from unittest.mock import patch
            with patch.object(sets, "resolve_setup_path", side_effect=lambda p, v: Path(v)):
                exclusions = sets.collect_exposures(root, stage1 / "setup.json",
                                                     setup, names, sets.Inputs())
            self.assertEqual(set(exclusions["excluded_groups"]),
                             {sets.group_key(names[i]) for i in (0, 2, 4)})
            # An actual program-input manifest IS an exclusion set even when it
            # includes every development image. Availability alone above is not.
            job = traffic / "workspace/sandbox/jobs/p-test/research"
            job.mkdir(parents=True)
            sets._write(job / "manifest.json", {"inputs": names})
            with patch.object(sets, "resolve_setup_path", side_effect=lambda p, v: Path(v)):
                used = sets.collect_exposures(root, stage1 / "setup.json",
                                              setup, names, sets.Inputs())
            self.assertEqual(set(used["excluded_groups"]), set(map(sets.group_key, names)))

    def test_create_only_and_change_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "value.json"
            sets._write(path, [1])
            with self.assertRaises(FileExistsError):
                sets._write(path, [2])
            inputs = sets.Inputs()
            inputs.read(path)
            path.write_text("[3]")
            with self.assertRaises(ValueError):
                inputs.verify()

    def test_all_old_and_current_fixed128_groups_are_excluded(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = self.names(256, 2)
            pilot = root / "pilot-01"
            pilot.mkdir()
            sets._write(pilot / "eval_128.json", names[:128])
            stage1 = root / "stage1"
            stage1.mkdir()
            current = stage1 / "eval_manifest.json"
            fitting = stage1 / "research_manifest.json"
            sets._write(current, names[128:256])
            sets._write(fitting, [names[256]])
            setup = {"eval_manifest": str(current), "research_manifest": str(fitting)}
            with patch.object(sets, "resolve_setup_path", side_effect=lambda p, v: Path(v)):
                exposures = sets.collect_exposures(root, stage1 / "setup.json",
                                                   setup, names, sets.Inputs())
            self.assertEqual(set(exposures["excluded_groups"]),
                             set(map(sets.group_key, names[:257])))
            # The unselected sibling of the fitting image must also be excluded.
            self.assertIn(names[257], exposures["excluded_development_images"])

    def test_blocked_freeze_has_diagnostics_not_a_commit_marker(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "splits").mkdir()
            setup = root / "setup.json"
            sets._write(setup, {"status": "incomplete", "version": "W000"})
            output = root / "splits/freeze"
            with patch.object(sets, "ROOT", root):
                with self.assertRaises(sets.SelectionBlocked):
                    sets.freeze(setup, output)
                with self.assertRaises(FileExistsError):
                    sets.freeze(setup, output)
            self.assertTrue((output / "feasibility.json").is_file())
            self.assertFalse((output / "manifest.json").exists())
            self.assertFalse((output / "validation1024.json").exists())

    def test_old_pilot_fixed128_and_current_traffic_exclude_sibling_frames(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pilot = root / "pilot-01"
            stage1 = root / "stage1"
            pilot.mkdir()
            stage1.mkdir()
            names = self.names(130, 2)
            old128 = names[::2][:128]
            sets._write(pilot / "eval_128.json", old128)
            setup = {}
            for key in ("research_manifest", "eval_manifest"):
                target = stage1 / (key + ".json")
                sets._write(target, [names[-2]])
                setup[key] = str(target)
            with patch.object(sets, "resolve_setup_path", side_effect=lambda p, v: Path(v)):
                exposure = sets.collect_exposures(root, stage1 / "setup.json",
                                                  setup, names, sets.Inputs())
            excluded = set(exposure["excluded_development_images"])
            self.assertTrue(set(old128) <= excluded)
            self.assertTrue(set(names[1::2][:128]) <= excluded)  # Unused sibling frames.
            self.assertTrue(set(names[-2:]) <= excluded)  # Current traffic selection group.
            self.assertFalse(set(names[-4:-2]) & excluded)

    def test_actual_program_inputs_not_all_development_availability(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage1 = root / "stage1"
            stage1.mkdir()
            names = self.names(4, 2)
            setup = {}
            for key in ("research_manifest", "eval_manifest"):
                target = stage1 / (key + ".json")
                sets._write(target, [names[0]])
                setup[key] = str(target)
            job = root / "traffic-research/old/workspace/sandbox/jobs/p-test/research"
            job.mkdir(parents=True)
            sets._write(job / "manifest.json", {"inputs": names})
            with patch.object(sets, "resolve_setup_path", side_effect=lambda p, v: Path(v)):
                exposure = sets.collect_exposures(root, stage1 / "setup.json",
                                                  setup, names, sets.Inputs())
            self.assertEqual(set(exposure["excluded_development_images"]), set(names))
            self.assertFalse(sets.feasibility(names, exposure["excluded_groups"], 2, 2)["feasible"])


if __name__ == "__main__":
    unittest.main()
