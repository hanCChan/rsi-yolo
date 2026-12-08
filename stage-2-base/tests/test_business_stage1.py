"""CPU synthetic plumbing tests, NOT scientific results or GPU inference."""

from copy import deepcopy
import hashlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
PROFILE = PROJECT / "stage-2-base" / "configs" / "traffic_business.json"
CLI_PATH = PROJECT / "stage-1" / "run_business_stage1.py"
spec = importlib.util.spec_from_file_location("_business_stage1_test_cli", CLI_PATH)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
business = cli.business  # Avoid importing lab.__init__/workspace.


class BusinessStage1Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="traffic-business-cpu-test-")
        self.root = Path(self.temporary.name)
        self.images, self.labels = self.root / "images", self.root / "labels"
        self.images.mkdir()
        self.labels.mkdir()
        runtime = self.root / "runtime"
        runtime.mkdir()
        self.environment = mock.patch.dict(os.environ, {
            "CUDA_VISIBLE_DEVICES": "", "YOLO_CONFIG_DIR": str(runtime),
            "MPLCONFIGDIR": str(runtime), "YOLO_OFFLINE": "true",
            "YOLO_AUTOINSTALL": "false", "OMP_NUM_THREADS": "2",
        })
        self.environment.start()
        self.profile = business.load_profile(PROFILE)

    def tearDown(self):
        self.environment.stop()
        self.temporary.cleanup()

    def frame(self, name, ground_truth, detections):
        """GT uses class,cx,cy,w,h in pixels; images are synthetic 100x100."""
        self.assertTrue(cv2.imwrite(str(self.images / name), np.zeros((100, 100, 3), np.uint8)))
        lines = [" ".join(map(str, [cls, cx / 100, cy / 100, width / 100, height / 100]))
                 for cls, cx, cy, width, height in ground_truth]
        (self.labels / Path(name).with_suffix(".txt")).write_text("\n".join(lines), encoding="utf-8")
        return {"image": name, "width": 100, "height": 100, "detections": detections}

    def analyze(self, records, **kwargs):
        return business.analyze_records(records, self.labels, self.profile, **kwargs)

    def write_raw(self, records, filename="raw.jsonl"):
        path = self.root / filename
        business.write_jsonl_new(path, records)
        return path

    def test_user_class_names_thresholds_and_weights(self):
        self.assertEqual(self.profile["names"]["17"], "车信标牌")
        self.assertEqual(self.profile["names"]["18"], "独立车信标牌")
        self.assertEqual(self.profile["checkpoint_names"]["17"], "biaopai")
        self.assertEqual(self.profile["checkpoint_names"]["18"], "solo_biaopai")
        self.assertIn("用户明确指定", self.profile["name_source"])
        self.assertIn("对应一致", self.profile["name_warning"])
        values = [.5, .35, .65, .7, .45, .65, .7, .7, .8, .8, .73,
                  .8, .77, .6, .55, .75, .3, .4, .45]
        self.assertEqual(self.profile["thresholds"], {str(i): value for i, value in enumerate(values)})
        for i in range(20):
            self.assertEqual(self.profile["research_weights"][str(i)], .25 if i in (0, 1, 17, 18) else 1)
        bad = deepcopy(self.profile)
        bad["thresholds"]["19"] = .5
        with self.assertRaises(ValueError):
            business.validate_profile(bad)

    def test_class17_and18_names_reach_metrics(self):
        record = self.frame("signra0.jpg", [[17, 25, 50, 20, 20], [18, 75, 50, 20, 20]],
                            [[25, 50, 20, 20, .4, 17], [75, 50, 20, 20, .45, 18]])
        result = self.analyze([record])
        self.assertEqual(result["tp"], 2)
        self.assertEqual(result["per_class"][17]["class_name"], "车信标牌")
        self.assertEqual(result["per_class"][18]["class_name"], "独立车信标牌")

    def test_business_confidence_first_is_not_iou_first(self):
        record = self.frame("scorera0.jpg", [[10, 50, 50, 20, 20]],
                            [[50, 50, 20, 20, .75, 10], [54, 50, 20, 20, .95, 10]])
        result = self.analyze([record])
        tp = next(case for case in result["cases"] if case["error_type"] == "tp")
        self.assertEqual(tp["raw_pred_index"], 1)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        self.assertEqual(result["error_counts"]["duplicate_fp"], 1)
        self.assertAlmostEqual(tp["iou"], 2 / 3, places=6)
        self.assertEqual(tp["pred_box"], [44.0, 40.0, 64.0, 60.0])
        business.canonical_json(result)  # No NumPy scalar leakage in cases.

    def test_threshold_and_iou_effects_are_separate(self):
        record = self.frame("ioura0.jpg", [[3, 50, 50, 20, 20]],
                            [[58, 50, 20, 20, .9, 3]])
        result = self.analyze([record])
        self.assertEqual(result["tp"], 1)
        for scope in ("scientific_conf0.2@IoU.5", "user_thresholds@IoU.5",
                      "user_thresholds@IoU.5_confidence_first"):
            self.assertEqual(result[scope]["tp"], 0)
        low = self.frame("thresholdra0.jpg", [[10, 50, 50, 20, 20]],
                         [[50, 50, 20, 20, .4, 10]])
        result = self.analyze([low])
        self.assertEqual(result["scientific_conf0.2@IoU.5"]["tp"], 1)
        self.assertEqual(result["user_thresholds@IoU.5"]["tp"], 0)
        self.assertEqual(result["error_counts"]["low_confidence_fn"], 1)

    def test_class19_is_diagnostic_only_and_all20_scientific(self):
        record = self.frame("uturnra0.jpg", [[10, 25, 50, 20, 20], [19, 75, 50, 20, 20]],
                            [[25, 50, 20, 20, .9, 10], [75, 50, 20, 20, .9, 19]])
        result = self.analyze([record])
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["scientific_conf0.2@IoU.5"]["tp"], 2)
        self.assertIsNone(result["per_class"][19]["threshold"])
        self.assertIsNone(result["per_class"][19]["tp"])
        self.assertEqual(result["class19_diagnostic"]["instances"], 1)
        self.assertEqual(result["class19_diagnostic"]["raw_predictions"], 1)
        matrix = np.asarray(result["confusion"]["matrix"])
        self.assertEqual(int(matrix[19].sum() + matrix[:, 19].sum()), 0)
        self.assertEqual(result["confidence"]["raw"]["count"], 2)
        self.assertEqual(result["confidence"]["retained"]["count"], 1)

    def test_configuration_excluded_class_never_enters_business(self):
        profile = deepcopy(self.profile)
        del profile["thresholds"]["3"]
        record = self.frame("excludedra0.jpg", [[3, 50, 50, 20, 20]],
                            [[50, 50, 20, 20, .9, 3]])
        result = business.analyze_records([record], self.labels, profile)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 0, 0))
        self.assertEqual(result["scientific_conf0.2@IoU.5"]["tp"], 1)

    def test_low_candidate_cannot_explain_two_fn(self):
        record = self.frame("lowra0.jpg", [[10, 40, 50, 20, 20], [10, 50, 50, 20, 20]],
                            [[45, 50, 30, 20, .3, 10]])
        result = self.analyze([record])
        self.assertEqual(result["fn"], 2)
        self.assertEqual(result["error_counts"]["low_confidence_fn"], 1)
        self.assertEqual(result["error_counts"]["occupied_candidate_fn"], 1)
        occupied = next(c for c in result["cases"] if c["error_type"] == "occupied_candidate_fn")
        candidate = occupied["nearest_correct_class_raw_candidate"]
        self.assertNotEqual(candidate["counterfactual_owner_gt_index"], occupied["gt_index"])
        self.assertNotIn("counterfactual_low_candidate", occupied)

    def test_confusion_is_one_to_one_without_double_counting(self):
        record = self.frame("confusionra0.jpg", [[3, 50, 50, 20, 20], [6, 50, 50, 20, 20]],
                            [[50, 50, 20, 20, .95, 10]])
        result = self.analyze([record])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 2))
        self.assertEqual(result["confusion"]["residual_class_confusion_incidents"], 1)
        self.assertEqual(result["error_counts"]["class_confusion_fp"], 1)
        self.assertEqual(result["error_counts"]["class_confusion_fn"], 1)
        for key in ("tp", "fp", "fn"):
            self.assertEqual(sum(c["metric_contribution"][key] for c in result["cases"]), result[key])
        matrix = np.asarray(result["confusion"]["matrix"])
        self.assertEqual(int(matrix[:20].sum()), 2)
        self.assertEqual(int(matrix[:, :20].sum()), 1)

    def test_no_returned_candidate_fn_and_workspace_name_map(self):
        record = self.frame("emptyra0.jpg", [[10, 50, 50, 20, 20]], [])
        result = self.analyze([record], names={int(k): v for k, v in self.profile["checkpoint_names"].items()})
        case = result["cases"][0]
        self.assertEqual(case["error_type"], "no_returned_candidate_fn")
        self.assertIn("内部 forward", case["raw_candidate_note"])
        self.assertIsNone(case["pred_index"])
        self.assertIsNone(case["nearest_raw_candidate"])
        fields = {"case_id", "image", "version", "error_type", "gt_index", "pred_index",
                  "gt_class", "pred_class", "confidence", "iou", "gt_box", "pred_box", "metric_scope"}
        self.assertTrue(fields.issubset(case))
        bad_names = dict(self.profile["checkpoint_names"], **{"17": "wrong"})
        with self.assertRaises(ValueError):
            self.analyze([record], names=bad_names)
        partial = business.analyze_cache(self.write_raw([record]), self.labels, self.profile)
        self.assertIn("partial", partial["source"]["note"])

    def test_weights_do_not_change_metrics(self):
        record = self.frame("weightra0.jpg", [[17, 50, 50, 20, 20]],
                            [[50, 50, 20, 20, .8, 17], [50, 50, 20, 20, .9, 17]])
        first = self.analyze([record])
        profile = deepcopy(self.profile)
        profile["research_weights"]["17"] = 1
        second = business.analyze_records([record], self.labels, profile)
        for key in ("precision", "recall", "f1", "tp", "fp", "fn", "per_class", "confusion"):
            self.assertEqual(first[key], second[key])
        self.assertFalse(first["metrics_weighted"])

    def test_pinned_development8381_proposal_binding(self):
        # Reads the split JSON only; no real images/labels or inference.
        names, binding = business.bind_development_manifest(PROJECT / "stage-2-base" / "splits" / "proposal.json")
        self.assertEqual(len(names), 8381)
        self.assertEqual(binding["excluded_splits"], ["holdout", "research"])
        self.assertIn("不是全新盲测", binding["holdout_note"])

    def test_manifest_duplicate_traversal_and_missing_labels_are_rejected(self):
        for names in ({"images": ["a.jpg"]}, ["a.jpg", "a.jpg"], ["a.jpg", "a.png"],
                      ["../a.jpg"], ["/a.jpg"], ["a//b.jpg"], ["a\\b.jpg"]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                business.safe_names(names)
        record = {"image": "missing.jpg", "width": 100, "height": 100, "detections": []}
        with self.assertRaises(ValueError):
            self.analyze([record])
        valid = self.frame("validra0.jpg", [], [])
        with self.assertRaises(ValueError):
            self.analyze([valid, valid])
        with self.assertRaises(ValueError):
            self.analyze([valid], names=["validra0.jpg", "extra.jpg"])

    def test_cache_validation_covers_identity_records_dimensions_and_pixels(self):
        records = [self.frame("cachera0.jpg", [[10, 50, 50, 20, 20]], [[50, 50, 20, 20, .9, 10]]),
                   self.frame("cachera1.jpg", [], [])]
        names = [r["image"] for r in records]
        audit = business.audit_manifest(names, self.images, self.labels)
        # Bind the synthetic fixture to the current cache identity contract.
        identity = {"data_sha256": audit["data_sha256"], "runtime": {"batch": 1},
                    "inference": deepcopy(self.profile["inference"]),
                    "names_sha256": audit["names_sha256"],
                    "profile_sha256": business.json_sha256(self.profile), "weights_sha256": cli.WEIGHTS_SHA256}
        path = self.write_raw(records)

        def metadata(raw):
            return {"status": "verified_complete", "identity": identity,
                    "names_sha256": business.json_sha256(names), "raw_sha256": business.sha256_file(raw)}

        verified = metadata(path)
        self.assertEqual(business.verify_raw_cache(path, names, self.profile, verified, identity, audit)["image_count"], 2)
        bad_records = [records + [records[0]], records[:1]]
        for key, value in (("width", 99), ("height", 0), ("detections", [[50, 50, 20, 20, .9, 20]]),
                           ("detections", [[50, 50, 20, 20, .0001, 10]])):
            changed = deepcopy(records)
            changed[0][key] = value
            bad_records.append(changed)
        for index, values in enumerate(bad_records):
            invalid = self.write_raw(values, f"invalid-{index}.jsonl")
            with self.assertRaises(ValueError):
                business.verify_raw_cache(invalid, names, self.profile, metadata(invalid), identity, audit)
        for component in ("runtime", "profile_sha256", "weights_sha256"):
            changed_identity = dict(identity)
            changed_identity[component] = "changed"
            with self.assertRaises(ValueError):
                business.verify_raw_cache(path, names, self.profile, verified, changed_identity, audit)
        invalid = deepcopy(records[0])
        invalid["detections"][0][4] = float("nan")
        with self.assertRaises(ValueError):
            business.validate_record(invalid)
        self.assertTrue(cv2.imwrite(str(self.images / names[0]), np.full((100, 100, 3), 50, np.uint8)))
        changed_audit = business.audit_manifest(names, self.images, self.labels)
        self.assertNotEqual(audit["rows"][0]["image_pixels_sha256"], changed_audit["rows"][0]["image_pixels_sha256"])
        with self.assertRaises(ValueError):
            business.verify_raw_cache(path, names, self.profile, verified, identity, changed_audit)

    def test_scientific_ap_uses_one_global_frozen_call(self):
        records = [self.frame("apra0.jpg", [[10, 50, 50, 20, 20]], [[50, 50, 20, 20, .9, 10]]),
                   self.frame("apra1.jpg", [[10, 50, 50, 20, 20]], []),
                   self.frame("apra2.jpg", [], [[50, 50, 20, 20, .95, 10]])]
        stage1 = business._stage1()
        with mock.patch.object(stage1, "metrics_for_arrays", wraps=stage1.metrics_for_arrays) as calculate:
            result = business.scientific_metrics(records, self.labels, self.profile)
        self.assertEqual(calculate.call_count, 1)
        arrays = calculate.call_args.kwargs
        self.assertEqual(arrays["tp"].shape, (2, 10))
        self.assertEqual(len(arrays["target_cls"]), 2)
        direct = stage1.metrics_for_arrays(**arrays)
        self.assertEqual(result["map50"], direct["map50"])
        self.assertEqual(result["map50_95"], direct["map50_95"])
        self.assertEqual(result["fixed_confidence"], direct["fixed_confidence"])
        self.assertEqual((result["fixed_confidence"]["tp"], result["fixed_confidence"]["fp"],
                          result["fixed_confidence"]["fn"]), (1, 1, 1))
        self.assertIn("CPU/NumPy", result["computation_note"])

    def test_cuda_device_is_forwarded_without_running_cuda(self):
        record = self.frame("devicera0.jpg", [[10, 50, 50, 20, 20]], [[50, 50, 20, 20, .9, 10]])
        cpu_iou = business._iou
        with mock.patch.object(business, "_iou", side_effect=lambda a, b, device: cpu_iou(a, b, "cpu")) as compute:
            result = self.analyze([record], device="cuda:0")
            scientific = business.scientific_metrics([record], self.labels, self.profile, device="cuda:0")
        self.assertEqual(result["tp"], 1)
        self.assertEqual(scientific["iou_device"], "cuda:0")
        self.assertEqual([call.args[2] for call in compute.call_args_list], ["cuda:0", "cuda:0"])

    def test_host_gpu0_and_each_child_single_gpu_environment(self):
        output = self.root / "output"
        output.mkdir()
        with mock.patch.dict(os.environ, {"PYTHONPATH": "bad", "LD_LIBRARY_PATH": "bad", "LD_PRELOAD": "bad"}):
            cli.configure_host_runtime(output)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
            for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD"):
                self.assertNotIn(key, os.environ)
            for gpu in cli.GPUS:
                env = cli.clean_environment(output, gpu)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], gpu)
                for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD"):
                    self.assertNotIn(key, env)
        command = cli.evaluator_command("w.pt", "images", "labels", "manifest.json", "raw.jsonl", self.profile)
        self.assertEqual(command[:7], ["/usr/bin/env", "-u", "PYTHONPATH", "-u", "LD_LIBRARY_PATH", "-u", "LD_PRELOAD"])
        self.assertIn("-I", command)
        self.assertIn("-B", command)
        self.assertEqual(command[command.index("--device") + 1], "0")
        self.assertEqual(command[command.index("--limit") + 1], "0")
        self.assertEqual(cli.REPORT_DEVICE, "cuda:0")

    def test_create_only_outputs_and_locks(self):
        path = self.root / "immutable.json"
        cli.ensure_json(path, {"a": 1})
        before = path.stat().st_mtime_ns
        cli.ensure_json(path, {"a": 1})
        self.assertEqual(path.stat().st_mtime_ns, before)
        with self.assertRaises(ValueError):
            cli.ensure_json(path, {"a": 2})
        with self.assertRaises(FileExistsError):
            business.write_json_new(path, {"a": 2})
        output = self.root / "locked"
        with cli.output_lock(output):
            with self.assertRaises(RuntimeError):
                with cli.output_lock(output):
                    pass
        unowned = self.root / "unowned"
        unowned.mkdir()
        (unowned / "existing").write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            with cli.output_lock(unowned):
                pass

    def test_correct_controls_and_jpeg_evidence_verify_reuse(self):
        records = [self.frame("errorra0.jpg", [[17, 50, 50, 20, 20]], []),
                   self.frame("controlra0.jpg", [[17, 50, 50, 20, 20]], [[50, 50, 20, 20, .8, 17]])]
        analysis = self.analyze(records)
        selection = business.select_research_subset(analysis, self.profile, limit=64, case_limit=1)
        self.assertEqual(len(selection["images"]), 2)
        self.assertTrue(selection["control_pairs"][0]["cross_filename_group"])
        self.assertEqual(selection["control_pairs"][0]["gt_class"], 17)
        raw = self.write_raw(records)
        output = self.root / "evidence"
        args = (raw, selection["images"], self.labels, output, self.profile, cli.STATE_SHA256)
        manifest = business.write_evidence(*args, images_dir=self.images, selection=selection)
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(len(list(business.iter_records(manifest["representative_cases_file"]))), 2)
        for row in manifest["image_exports"]:
            for key in ("jpeg", "annotated_jpeg"):
                self.assertEqual(cv2.imread(row[key]).shape[:2], (100, 100))
        before = {path: Path(path).stat().st_mtime_ns for path in manifest["files"]}
        reused = business.write_evidence(*args, images_dir=self.images, selection=selection)
        self.assertEqual(reused, manifest)
        self.assertEqual(before, {path: Path(path).stat().st_mtime_ns for path in manifest["files"]})

    def test_fixed128_selection_is_deterministic_and_not_error_based(self):
        names = [f"group{i // 4}ra{i}.jpg" for i in range(256)]
        first = cli.fixed_eval_names(names)
        self.assertEqual(len(first), 128)
        self.assertEqual(first, cli.fixed_eval_names(list(reversed(names))))
        self.assertEqual(len(set(first)), 128)
        self.assertTrue(set(first).issubset(names))

    def test_finish_reports_cuda_dispatch_and_stable_setup_contract(self):
        # Synthetic 128-image report plumbing. IoU calls are redirected to CPU;
        # no model, subprocess, GPU forward or real development data is used.
        records = [self.frame(f"fixture{i}ra0.jpg", [[17, 50, 50, 20, 20]],
                              [] if i == 0 else [[50, 50, 20, 20, .8, 17]]) for i in range(128)]
        names = [row["image"] for row in records]
        output = self.root / "stage1-output"
        output.mkdir()
        bundle = output / "cache"
        bundle.mkdir()
        raw = bundle / "raw_predictions.jsonl"
        business.write_jsonl_new(raw, records)
        audit = business.audit_manifest(names, self.images, self.labels)
        audit["split_binding"] = {"holdout_note": "CPU synthetic fixture, not a scientific result"}
        weights = self.root / "synthetic-weights"
        weights.write_bytes(b"not a model; fixture only")
        weight_hash = business.sha256_file(weights)
        identity = {"output": str(output), "split": "synthetic128_NOT_scientific",
                    "inference": deepcopy(self.profile["inference"]),
                    "names_sha256": audit["names_sha256"],
                    "data_sha256": audit["data_sha256"], "profile_sha256": business.json_sha256(self.profile)}
        checkpoint = {"weights_sha256": weight_hash, "state_sha256": cli.STATE_SHA256, "forward_executed": False}
        merged = {
            "status": "verified_complete", "identity": {k: v for k, v in identity.items() if k != "output"},
            "raw_predictions": str(raw), "raw_sha256": business.sha256_file(raw),
            "names_sha256": business.json_sha256(names), "checkpoint": checkpoint,
            "files": {str(raw): business.sha256_file(raw)}, "source": "synthetic_CPU_fixture_NOT_scientific",
        }
        business.write_json_new(bundle / "cache.json", merged)
        for filename, value in (
            ("prepared.json", {"identity": identity}), ("audit.json", audit), ("profile.json", self.profile),
            ("development_manifest.json", names), ("eval_manifest.json", cli.fixed_eval_names(names)),
            ("eval_selection.json", {"images": 128}), ("checkpoint.json", checkpoint), ("raw_cache.json", merged),
        ):
            cli.ensure_json(output / filename, value)
        args = SimpleNamespace(labels=self.labels, images=self.images, weights=weights,
                               research_size=64, case_limit=1)
        cpu_iou = business._iou
        with mock.patch.object(cli, "WEIGHTS_SHA256", weight_hash), \
                mock.patch.object(business, "_iou", side_effect=lambda a, b, device: cpu_iou(a, b, "cpu")) as compute:
            setup = cli.finish_reports(output, names, self.profile, identity, audit, merged, checkpoint, args)
            self.assertTrue(all(call.args[2] == "cuda:0" for call in compute.call_args_list))
            self.assertEqual(cli.verify_setup(output, identity, names, self.profile, audit), setup)
            before = {path: Path(path).stat().st_mtime_ns for path in setup["files"]}
            cli.verify_setup(output, identity, names, self.profile, audit)
            self.assertEqual(before, {path: Path(path).stat().st_mtime_ns for path in setup["files"]})
        required = {"evidence_dir", "profile", "cases", "image_rows", "report", "raw_predictions",
                    "development_manifest", "research_manifest", "eval_manifest", "baseline"}
        self.assertTrue(required.issubset(setup))
        for key in required - {"baseline"}:
            self.assertTrue(Path(setup[key]).is_absolute())
            self.assertTrue(Path(setup[key]).exists())
        self.assertEqual(setup["baseline"]["images"], 128)
        self.assertEqual(setup["eval_manifest_images"], 128)
        self.assertEqual(business.read_json(setup["report"])["report_device"], "cuda:0")
        self.assertTrue((output / "setup.json").is_file())


if __name__ == "__main__":
    unittest.main()
