import unittest
from lab.task_evolution import counts, eligible, fixed_screen, compact_batch


class TaskEvolutionTests(unittest.TestCase):
    def test_counts_and_precision_floor(self):
        rows = [{"metric_contribution": {"tp": 1}},
                {"metric_contribution": {"fn": 1}},
                {"metric_contribution": {"fp": 1}}]
        base = counts(rows)
        self.assertEqual((base["tp"], base["fp"], base["fn"]), (1, 1, 1))
        self.assertTrue(eligible({"precision": .5, "recall": .6}, base))
        self.assertFalse(eligible({"precision": .49, "recall": .9}, base))
        self.assertFalse(eligible(base, base))

    def test_screen_fixed_and_disjoint(self):
        images = [f"image-{i}.jpg" for i in range(1000)]
        fast = images[:128]
        first = fixed_screen(images, fast)
        self.assertEqual(len(first), 512)
        self.assertFalse(set(first) & set(fast))
        self.assertEqual(first, fixed_screen(list(reversed(images)), fast))

    def test_batch_returns_task_metrics_without_histograms(self):
        result = compact_batch({"trials": [{"ok": True, "version": "W001",
            "evaluation": {"version": "W001", "business": {"precision": .9,
            "recall": .8, "f1": .847, "tp": 10, "fp": 1, "fn": 2,
            "confidence": {"raw": [1] * 1000},
            "per_class": [{"class_id": 0, "precision": .9}]},
            "object_feedback": {"repaired_fn": 3, "broken_tp": 1}}}]})
        item = result["trials"][0]["evaluation"]
        self.assertEqual(item["business"]["precision"], .9)
        self.assertNotIn("confidence", item["business"])
        self.assertNotIn("per_class", item["business"])
        self.assertEqual(item["object_feedback"]["repaired_fn"], 3)


if __name__ == "__main__":
    unittest.main()
