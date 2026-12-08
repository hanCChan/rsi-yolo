"""CPU-only correctness tests. These do not run the full dataset or touch GPUs."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

STAGE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("baseline", STAGE / "run_baseline.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
baseline.configure_runtime()

import numpy as np


class EvaluationTests(unittest.TestCase):
    def test_class_aware_and_one_to_one(self):
        iou = np.asarray([[0.9, 0.8, 0.99]])
        result = baseline.match_predictions(np.asarray([0, 0, 1]), np.asarray([0]), iou)
        self.assertEqual(result[:, 0].tolist(), [True, False, False])
        self.assertTrue(result[0, :9].all())
        self.assertFalse(result[0, 9])

    def test_fixed_threshold_needs_rematching(self):
        # The low-score detection has the highest IoU, so it wins the AP match.
        iou = np.asarray([[0.95, 0.8]], dtype=np.float32)
        pred_cls = np.asarray([0, 0])
        target_cls = np.asarray([0])
        conf = np.asarray([0.1, 0.9])
        tp = baseline.match_predictions(pred_cls, target_cls, iou)
        self.assertEqual(tp[:, 0].tolist(), [True, False])
        selected = conf >= 0.2
        tp_fixed = np.zeros(2, dtype=bool)
        tp_fixed[selected] = baseline.match_predictions(pred_cls[selected], target_cls, iou[:, selected])[:, 0]
        result = baseline.metrics_for_arrays(tp, tp_fixed, conf, pred_cls, target_cls, {0: "one"}, 0.2)
        self.assertEqual(result["fixed_confidence"]["tp"], 1)
        self.assertEqual(result["fixed_confidence"]["fp"], 0)
        self.assertEqual(result["fixed_confidence"]["fn"], 0)

    def test_no_predictions_and_absent_class(self):
        result = baseline.metrics_for_arrays(
            np.zeros((0, 10), dtype=bool), np.zeros(0, dtype=bool), np.zeros(0),
            np.zeros(0, dtype=int), np.asarray([0, 0]), {0: "present", 1: "absent"}, 0.2,
        )
        self.assertEqual(result["map50"], 0.0)
        self.assertEqual(result["map50_95"], 0.0)
        self.assertEqual(result["fixed_confidence"]["fn"], 2)
        self.assertIsNone(result["per_class"][1]["ap50"])
        self.assertIsNone(result["per_class"][1]["recall_fixed"])

    def test_perfect_predictions_and_global_extra_false_positive(self):
        result = baseline.metrics_for_arrays(
            np.asarray([[True] * 10, [False] * 10]), np.asarray([True, False]),
            np.asarray([0.9, 0.8]), np.asarray([0, 1]), np.asarray([0]), {0: "a", 1: "b"}, 0.2,
        )
        self.assertGreater(result["map50"], 0.99)
        self.assertEqual(result["fixed_confidence"]["precision_micro"], 0.5)
        self.assertEqual(result["fixed_confidence"]["recall_micro"], 1.0)

    def test_label_validation(self):
        with tempfile.TemporaryDirectory(dir=STAGE / ".runtime") as temp:
            path = Path(temp) / "label.txt"
            path.write_text("0 0.5 0.5 0.1 0.2\n")
            self.assertEqual(baseline.read_labels(path, 1).shape, (1, 5))
            path.write_text("0 0.5 0.5 0.1 0.2\n0 0.5 0.5 0.1 0.2\n")
            labels, removed = baseline.read_labels(path, 1, with_duplicate_count=True)
            self.assertEqual(labels.shape, (1, 5))
            self.assertEqual(removed, 1)
            for invalid in ("1 0.5 0.5 0.1 0.2", "0 0.5 0.5 0 0.2", "0 nan 0.5 0.1 0.2", "0 1 2"):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    baseline.read_labels(path, 1)

    def test_aggregate_four_shards_and_reject_incomplete(self):
        import hashlib

        with tempfile.TemporaryDirectory(dir=STAGE / ".runtime") as temp:
            run = Path(temp)
            (run / "shards").mkdir()
            config = {
                "gpus": ["0", "1", "2", "3"], "names": {0: "object"},
                "report_conf": 0.2, "weights_sha256": "test-weights",
                "audit": {"images": 4, "ground_truth_boxes": 4, "dataset_manifest_sha256": "test-data"},
            }
            for index in range(4):
                key = f"image_{index}.jpg"
                baseline.write_json(run / "shards" / f"shard_{index}.json", [key])
                shard = run / "shards" / f"gpu_{index}"
                shard.mkdir()
                baseline.write_json(shard / "done.json", {
                    "processed": 1, "image_manifest_sha256": hashlib.sha256(key.encode()).hexdigest(),
                })
                np.savez_compressed(
                    shard / "stats.npz", tp=np.ones((1, 10), dtype=bool), tp_fixed=np.ones(1, dtype=bool),
                    conf=np.asarray([0.9]), pred_cls=np.asarray([0]), target_cls=np.asarray([0]),
                )
                (shard / "predictions.jsonl").write_text(json.dumps({"image": key, "detections": []}) + "\n")
            metrics = baseline.aggregate(run, config)
            self.assertEqual(metrics["images"], 4)
            self.assertEqual(metrics["fixed_confidence"]["tp"], 4)
            self.assertGreater(metrics["map50"], 0.99)
            self.assertEqual(len((run / "predictions.jsonl").read_text().splitlines()), 4)
            self.assertTrue((run / "per_class.csv").is_file())
            baseline.write_json(run / "shards" / "gpu_0" / "done.json", {"processed": 0, "image_manifest_sha256": ""})
            with self.assertRaises(RuntimeError):
                baseline.aggregate(run, config)

    def test_cpu_worker_on_one_real_image(self):
        import cv2
        from ultralytics import YOLO

        root = STAGE.parent
        weights = root / "checkpoint" / "last.pt"
        images = root / "datasets" / "images" / "val_coco_part_4"
        labels = root / "datasets" / "labels" / "val_coco_part_4"
        first = next(iter(sorted(path for path in images.iterdir() if path.suffix.lower() in baseline.IMAGE_EXTS)))
        names = YOLO(str(weights)).names
        with tempfile.TemporaryDirectory(dir=STAGE / ".runtime") as temp:
            run = Path(temp)
            (run / "shards").mkdir()
            baseline.write_json(run / "shards" / "shard_0.json", [first.name])
            baseline.write_json(run / "config.json", {
                "images_dir": str(images), "labels_dir": str(labels), "names": names,
                "weights": str(weights), "gpus": ["cpu-test"], "batch": 1, "imgsz": [96, 96],
                "half": False, "ap_conf": 0.001, "report_conf": 0.2, "nms_iou": 0.7, "max_det": 300,
            })
            self.assertIsNotNone(cv2.imread(str(first)))
            baseline.worker(run, 0, cpu_test=True)
            shard = run / "shards" / "gpu_0"
            done = json.loads((shard / "done.json").read_text())
            self.assertEqual(done["processed"], 1)
            prediction = json.loads((shard / "predictions.jsonl").read_text())
            self.assertEqual(prediction["image"], first.name)
            with np.load(shard / "stats.npz", allow_pickle=False) as arrays:
                self.assertEqual(arrays["tp"].shape[1], 10)
                self.assertEqual(arrays["tp_fixed"].shape, arrays["conf"].shape)
                expected_labels = baseline.read_labels(labels / first.with_suffix(".txt").name, len(names))
                self.assertEqual(len(arrays["target_cls"]), len(expected_labels))


if __name__ == "__main__":
    unittest.main(verbosity=2)
