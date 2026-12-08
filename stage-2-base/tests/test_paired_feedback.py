"""CPU synthetic paired-accounting tests, not scientific experiment results."""

from copy import deepcopy
import unittest

from lab.paired_feedback import compare_cases


def gt(image, index, tp):
    return {"case_id": f"{image}:g{index}", "image": image, "gt_index": index,
            "gt_class": 10, "gt_box": [10., 10., 20., 20.],
            "error_type": "tp" if tp else "low_confidence_fn", "version": "W000",
            "metric_contribution": {"tp": int(tp), "fn": int(not tp), "fp": 0}}


def fp(image, box, index=0):
    return {"case_id": f"{image}:p{index}", "image": image, "gt_index": None,
            "pred_class": 10, "pred_box": box, "confidence": .9, "version": "W000",
            "metric_contribution": {"tp": 0, "fn": 0, "fp": 1}}


class PairedFeedbackTests(unittest.TestCase):
    def compare(self, left, right):
        return compare_cases(left, right, parent="W000", version="W037")

    def test_net_tp_is_repairs_minus_breakage(self):
        left = [gt("one.jpg", 0, False), gt("two.jpg", 0, True), gt("three.jpg", 0, False)]
        right = [gt("one.jpg", 0, True), gt("two.jpg", 0, False), gt("three.jpg", 0, True)]
        result = self.compare(left, right)
        self.assertEqual((result["repaired_fn"], result["broken_tp"]), (2, 1))
        self.assertEqual(result["rows"][0]["after"]["version"], "W037")

    def test_fp_jitter_is_not_counted_as_new_and_removed(self):
        left = [fp("one.jpg", [0., 0., 10., 10.])]
        right = [fp("one.jpg", [.1, 0., 10.1, 10.])]
        result = self.compare(left, right)
        self.assertEqual((result["new_fp"], result["removed_fp"], result["persistent_fp"]), (0, 0, 1))

    def test_duplicate_multiplicity_is_preserved(self):
        left = [fp("one.jpg", [0., 0., 10., 10.], 0),
                fp("one.jpg", [0., 0., 10., 10.], 1)]
        right = [fp("one.jpg", [0., 0., 10., 10.], 0)]
        result = self.compare(left, right)
        self.assertEqual((result["removed_fp"], result["persistent_fp"]), (1, 1))

    def test_different_image_class_and_boxes_do_not_match(self):
        left = [fp("one.jpg", [0., 0., 10., 10.])]
        right = [fp("one.jpg", [50., 50., 60., 60.]),
                 fp("two.jpg", [0., 0., 10., 10.])]
        result = self.compare(left, right)
        self.assertEqual((result["new_fp"], result["removed_fp"]), (2, 1))

    def test_missing_duplicate_or_changed_gt_is_rejected(self):
        case = gt("one.jpg", 0, False)
        with self.assertRaises(ValueError):
            self.compare([case], [])
        with self.assertRaises(ValueError):
            self.compare([case, case], [case])
        changed = deepcopy(case)
        changed["gt_class"] = 11
        with self.assertRaises(ValueError):
            self.compare([case], [changed])

    def test_class19_diagnostic_does_not_enter_business_pairing(self):
        result = self.compare(
            [{"case_id": "x", "image": "one.jpg", "gt_index": 0, "metric_contribution": {}}],
            [{"case_id": "y", "image": "one.jpg", "gt_index": 0, "metric_contribution": {}}])
        self.assertEqual(result["ground_truth"], 0)


if __name__ == "__main__":
    unittest.main()
