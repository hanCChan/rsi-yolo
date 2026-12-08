import unittest

from lab import splits


class SplitTests(unittest.TestCase):
    def test_grouped_split_is_disjoint_and_group_safe(self):
        names = [f"20260814{i:03d}ra{i:06d}.jpg" for i in range(200)]
        proposal = splits.propose(
            names, seed="test-seed",
            ratios={"research": 0.2, "development": 0.6, "holdout": 0.2})
        splits.verify(proposal)
        seen = set()
        for key in ("research", "development", "holdout"):
            self.assertTrue(proposal["splits"][key])
            for name in proposal["splits"][key]:
                self.assertNotIn(name, seen)
                seen.add(name)
        self.assertEqual(seen, set(names))
        group_to_split = {}
        for key, groups in proposal["group_assignment"].items():
            for group in groups:
                group_to_split[group] = key
        for key, values in proposal["splits"].items():
            for name in values:
                self.assertEqual(group_to_split[splits.group_key(name)], key)

    def test_ratios_and_freeze_require_operator(self):
        names = [f"g{i}ra{i}.jpg" for i in range(50)]
        with self.assertRaises(ValueError):
            splits.propose(names, seed="x", ratios={"research": 0.5, "development": 0.5})
        proposal = splits.propose(
            names, seed="x", ratios={"research": 0.2, "development": 0.6, "holdout": 0.2})
        with self.assertRaises(ValueError):
            splits.freeze(proposal, operator="")
        frozen = splits.freeze(proposal, operator="operator-A")
        self.assertEqual(frozen["operator"], "operator-A")
        self.assertEqual(frozen["proposal_sha256"], proposal["proposal_sha256"])

    def test_group_key(self):
        self.assertEqual(splits.group_key("20260814591818ra00000023.jpg"),
                         "20260814591818")


if __name__ == "__main__":
    unittest.main()
