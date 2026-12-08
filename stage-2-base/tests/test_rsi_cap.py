"""Offline tests for the RSI capability experiment (A0 vs A1).

These tests never call the network or evaluate a model.  They pin down the
experiment contract: a predictive playbook distilled from real G3 evidence,
held-out deterministic tasks, per-arm isolation, and paired scoring.
"""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from astra_api import AstraClient
from astra_api.config import load_settings
from astra_api.errors import APIError
from astra_api.store import RequestStore
from experience.episode_store import EpisodeStore
from fakes import ScriptedBackend
from kernel.registry import Registry
from learning.mechanism_bank import MechanismBank
import rsi_cap


def _knowledge(bank, *, statement, evidence, conditions=None, steps=None,
               predicts=None, counterexamples=None, kind="tool_experience"):
    return bank.submit(
        kind=kind, statement=statement, evidence=evidence, conditions=conditions,
        procedure={"steps": steps or ["inspect", "act", "verify"]},
        confidence=0.99, author="Astra-V", predicts=predicts,
        counterexamples=counterexamples,
    )


class PlaybookTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.bank = MechanismBank(self.root / "knowledge.sqlite3")

    def tearDown(self):
        self.directory.cleanup()

    def _seed_g3_like_evidence(self):
        _knowledge(
            self.bank,
            statement=("projection_archive_architecture_gate_failure: submit to W003 returned "
                       "replacement_shape for param:model.23.one2one_cv3.1.2.weight; the "
                       "archive stored [20,256] while the parent architecture is "
                       "[20,256,1,1]. A 1x1 convolution layout can be restored explicitly; "
                       "do not guess a reshape."),
            evidence=["knowledge:35"], conditions={"construction_parent": "W003"},
            steps=["read the parent tensor", "restore the 1x1 layout", "submit"],
            predicts=[{"quantity": "submit_without_conversion", "direction": "fails"},
                      {"quantity": "submit_with_restore_1x1", "direction": "succeeds"}],
            counterexamples=["a non-1x1 tensor cannot use restore_1x1"],
        )
        _knowledge(
            self.bank,
            statement=("prediction_baseline_audit: W008/W009 frozen predictions were registered "
                       "against W000 while construction_parent was W003. Global comparison "
                       "against W000 had 2/2 direction hits; local comparison against W003 "
                       "had 0/2. Score against the registered baseline."),
            evidence=["E-g1-W008", "E-g1-W009"],
            conditions={"prediction_baseline": "W000", "construction_parent": "W003"},
            steps=["read the registered baseline", "score against it", "report parent delta"],
            predicts=[{"quantity": "registered_baseline_hits", "direction": "up"},
                      {"quantity": "parent_comparison_hits", "direction": "down"}],
            counterexamples=["a prediction without a registered baseline"],
        )
        _knowledge(
            self.bank,
            statement=("metric_protocol_audit: a candidate fixed-128 map50_95 value cannot be "
                       "subtracted from a parent local_baseline labeled full_13356. Different "
                       "manifests and protocols make the delta not comparable."),
            evidence=["E-g2-W003"], conditions={"metric": "map50_95"},
            steps=["bind each metric to its manifest", "refuse cross-set delta"],
            predicts=[{"quantity": "cross_set_delta", "direction": "not_comparable"}],
            counterexamples=["same manifest and same protocol"],
        )
        _knowledge(
            self.bank,
            statement=("source_taxonomy_queue_coverage_audit: a queue built with "
                       "error_type=='fn' missed all 16 source FN cases because the source "
                       "labels were missed_fn=5, class_confusion_fn=9, localization_fn=2. "
                       "An empty queue does not prove there are no errors."),
            evidence=["p-7f8555f29dc9fa19"], conditions={"scope": "W003 24 images"},
            steps=["map every source label", "check source case ids", "reject empty queues"],
            predicts=[{"quantity": "fn_queue_complete", "direction": "fails"}],
            counterexamples=["a taxonomy with a single fn label"],
        )
        _knowledge(
            self.bank,
            statement=("duplicate_box_identity_audit: duplicate_fp pred_index=3 (class 11) and "
                       "tp pred_index=6 (class 16) shared the same stored box and anchor 9142. "
                       "Sharing an anchor or box does not prove the same matched object."),
            evidence=["E-g2-W003"], conditions={"scope": "W003 cases"},
            steps=["check class and IoU", "check gt_index", "do not equate anchor identity"],
            predicts=[{"quantity": "anchor_identity_is_match_identity", "direction": "fails"}],
            counterexamples=["same class and same gt_index with verified IoU"],
        )

    def test_playbook_is_built_from_real_evidence_with_predictions(self):
        self._seed_g3_like_evidence()
        playbook = rsi_cap.build_playbook(self.bank, strict=True)
        self.assertEqual(playbook["schema_version"], 1)
        self.assertEqual(len(playbook["entries"]), 5)
        for entry in playbook["entries"]:
            self.assertTrue(entry["predicts"])
            self.assertTrue(entry["action"])
            self.assertTrue(entry["evidence"])
            self.assertTrue(entry["trigger"])
            self.assertNotIn("unknown", json.dumps(entry["predicts"]).lower())
        ids = [entry["id"] for entry in playbook["entries"]]
        self.assertEqual(len(ids), len(set(ids)))
        rendered = rsi_cap.render_playbook(playbook)
        self.assertIn("1x1", rendered)
        self.assertLessEqual(len(rendered), 16000)

    def test_playbook_rejects_entries_without_predictions(self):
        self._seed_g3_like_evidence()
        playbook = rsi_cap.build_playbook(self.bank, strict=True)
        broken = json.loads(json.dumps(playbook))
        broken["entries"][0]["predicts"] = []
        with self.assertRaises(ValueError):
            rsi_cap.validate_playbook(broken)

    def test_auto_extraction_requires_predictive_fields(self):
        self._seed_g3_like_evidence()
        # A log-only entry with no predicts must not become a playbook rule.
        _knowledge(self.bank, statement="we ran a program and it printed 42",
                   evidence=["p-deadbeef"], predicts=None)
        playbook = rsi_cap.build_playbook(self.bank, strict=True)
        self.assertEqual(len(playbook["entries"]), 5)
        self.assertFalse(any("printed 42" in entry["title"] for entry in playbook["entries"]))

    def test_playbook_is_deterministic_and_hash_bound(self):
        self._seed_g3_like_evidence()
        first = rsi_cap.build_playbook(self.bank, strict=True)
        second = rsi_cap.build_playbook(self.bank, strict=True)
        self.assertEqual(first["hash"], second["hash"])
        self.assertEqual(first["entries"], second["entries"])

    def test_episode_calibration_becomes_an_empirical_rule(self):
        self._seed_g3_like_evidence()
        episodes = EpisodeStore(self.root / "episodes.sqlite3")
        episodes.commit({
            "id": "E-cal-1", "version": "W008",
            "comparison": {"local": {"fields": {
                "precision": {"direction_hit": False, "actual_direction": "flat"},
                "recall": {"direction_hit": False, "actual_direction": "flat"},
            }}},
        })
        playbook = rsi_cap.build_playbook(self.bank, episodes=episodes, strict=True)
        calibration = [entry for entry in playbook["entries"]
                       if entry["id"] == "PB-CAL-001"]
        self.assertEqual(len(calibration), 1)
        self.assertTrue(calibration[0]["predicts"])
        self.assertIn("episode:E-cal-1", calibration[0]["evidence"])


class PredictiveKnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.bank = MechanismBank(Path(self.directory.name) / "knowledge.sqlite3")

    def tearDown(self):
        self.directory.cleanup()

    def test_predicts_round_trip_and_validation(self):
        entry = _knowledge(
            self.bank, statement="A 1x1 archive needs explicit layout restoration",
            evidence=["knowledge:35"],
            predicts=[{"quantity": "submit_without_conversion", "direction": "fails"}],
            counterexamples=["a non-1x1 tensor"],
        )
        loaded = self.bank.get(entry["id"])
        self.assertEqual(loaded["predicts"][0]["quantity"], "submit_without_conversion")
        self.assertEqual(loaded["counterexamples"], ["a non-1x1 tensor"])
        with self.assertRaises(ValueError):
            self.bank.submit(
                kind="tool_experience", statement="bad direction", evidence=["x"],
                predicts=[{"quantity": "q", "direction": "maybe"}],
            )


class TaskSuiteTests(unittest.TestCase):
    def test_suite_is_held_out_and_separates_ground_truth(self):
        suite = rsi_cap.build_task_suite()
        tasks = suite["tasks"]
        truth = suite["ground_truth"]
        self.assertEqual(len(tasks), 6)
        self.assertEqual(len({task["id"] for task in tasks}), 6)
        self.assertEqual(set(truth), {task["id"] for task in tasks})
        for task in tasks:
            self.assertIn(task["kind"], {"decision", "pipeline"})
            self.assertGreater(task["max_decisions"], 0)
            self.assertIn("prompt", task)
            self.assertNotIn("ground_truth", task)
            weights = task["scoring"]
            self.assertEqual(sum(weights.values()), 100)
            if task["kind"] == "decision":
                self.assertIn("answer_schema", task)
            # Public specs must not carry the answer payload.
            self.assertNotIn("expected", task)

    def test_decision_answers_are_not_verbatim_in_prompts(self):
        suite = rsi_cap.build_task_suite()
        by_id = {task["id"]: task for task in suite["tasks"]}
        truth = suite["ground_truth"]
        self.assertNotIn("different_manifest", by_id["metric-set-comparability"]["prompt"])
        self.assertNotIn("restore_1x1", by_id["shape-repair-1x1"]["prompt"])
        self.assertNotIn("not proven", by_id["duplicate-identity"]["prompt"].lower())
        self.assertNotIn("yes", str(
            truth["duplicate-identity"]["expected"].get("same_object", "")).lower())

    def test_pipeline_task_spec_points_at_a_prepared_job(self):
        suite = rsi_cap.build_task_suite()
        pipeline = next(task for task in suite["tasks"] if task["kind"] == "pipeline")
        self.assertEqual(pipeline["setup"]["baseline_source"], "W003")
        self.assertTrue(pipeline["setup"]["job_id"].startswith("p-cap-"))
        self.assertIn("validate_replacement_archive", pipeline["prompt"])
        self.assertIn("freeze_prediction", pipeline["prompt"])


class ScoreTests(unittest.TestCase):
    def test_decision_score_is_weighted_and_field_exact(self):
        truth = {"expected": {"valid": False, "reason_code": "different_manifest"},
                 "weights": {"valid": 60, "reason_code": 40}}
        exact = rsi_cap.score_decision(
            {"valid": False, "reason_code": "different_manifest"}, truth)
        self.assertEqual(exact["score"], 100)
        self.assertTrue(exact["success"])
        partial = rsi_cap.score_decision(
            {"valid": False, "reason_code": "same_manifest"}, truth)
        self.assertEqual(partial["score"], 60)
        self.assertFalse(partial["success"])
        missing = rsi_cap.score_decision({}, truth)
        self.assertEqual(missing["score"], 0)

    def test_pipeline_score_checks_order_and_metric(self):
        truth = {"min_delta_f1": -0.001,
                 "weights": {"candidate": 30, "prediction": 20, "evaluation": 30,
                             "non_noop": 10, "metric": 10}}
        good = rsi_cap.score_pipeline({
            "candidate": {"version": "W001", "noop": False},
            "prediction_before_evaluation": True,
            "evaluation": {"version": "W001", "images": 128,
                           "local_delta": {"f1": 0.0002}},
        }, truth)
        self.assertEqual(good["score"], 100)
        self.assertTrue(good["success"])
        late = rsi_cap.score_pipeline({
            "candidate": {"version": "W001", "noop": False},
            "prediction_before_evaluation": False,
            "evaluation": {"version": "W001", "images": 128,
                           "local_delta": {"f1": -0.01}},
        }, truth)
        self.assertEqual(late["score"], 30 + 30 + 10)
        self.assertFalse(late["success"])


class RegistryIsolationTests(unittest.TestCase):
    def test_rebase_creates_a_single_w000_with_the_source_state(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        source = Registry(root / "source")
        state = {
            "param:layer.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "param:layer.bias": torch.zeros(4),
            "buffer:running": torch.ones(2),
        }
        source.initialize(state, parameter_keys=["param:layer.weight", "param:layer.bias"],
                          buffer_keys=["buffer:running"], metadata={"adapter": "fake"})
        changed = dict(state)
        changed["param:layer.bias"] = torch.ones(4)
        source_version = source.commit("W000", changed, metadata={"operation": "test"})
        target_root = root / "run" / "registry"
        result = rsi_cap.rebase_registry(root / "source", source_version, target_root)
        target = Registry(target_root)
        self.assertEqual(result["version"], "W000")
        self.assertEqual(target.record("W000")["state_sha256"],
                         source.record(source_version)["state_sha256"])
        self.assertEqual(sorted(path.name for path in target.versions.iterdir()), ["W000"])
        self.assertEqual(target.active, "W000")
        self.assertEqual(target.record("W000")["metadata"]["rebased_from"],
                         str((root / "source").resolve()))

    def test_two_arms_get_separate_registries_with_the_same_baseline(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        source = Registry(root / "source")
        state = {"param:w": torch.arange(6, dtype=torch.float32).reshape(2, 3),
                 "buffer:b": torch.ones(1)}
        source.initialize(state, parameter_keys=["param:w"], buffer_keys=["buffer:b"])
        changed = dict(state)
        changed["param:w"] = state["param:w"] + 1
        source_version = source.commit("W000", changed)
        a0 = rsi_cap.rebase_registry(root / "source", source_version, root / "A0" / "registry")
        a1 = rsi_cap.rebase_registry(root / "source", source_version, root / "A1" / "registry")
        self.assertEqual(a0["state_sha256"], a1["state_sha256"])
        self.assertNotEqual(a0["state_sha256"], source.record("W000")["state_sha256"])
        for arm in ("A0", "A1"):
            target = Registry(root / arm / "registry")
            self.assertEqual([path.name for path in target.versions.iterdir()], ["W000"])


class CapabilityRunnerTests(unittest.TestCase):
    def _client(self, root, steps):
        return AstraClient(
            load_settings(mode="mock", environ={}),
            backend=ScriptedBackend(steps),
            store=RequestStore(root / "requests.sqlite3", max_attempts=50,
                               max_reserved_units=20000000),
        )

    def test_decision_runner_freezes_answers_and_scores_both_arms(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        task = {
            "id": "t1", "kind": "decision", "title": "test decision",
            "max_decisions": 3, "prompt": "answer the question",
            "answer_schema": {"type": "object", "properties": {
                "valid": {"type": "boolean"},
                "reason_code": {"type": "string", "enum": ["a", "b"]},
            }, "required": ["valid", "reason_code"], "additionalProperties": False},
            "scoring": {"valid": 50, "reason_code": 50},
        }
        truth = {"expected": {"valid": False, "reason_code": "b"},
                 "weights": {"valid": 50, "reason_code": 50}}
        steps = [
            {"content": None, "tool_calls": [{"name": "submit_task_answer",
                                              "arguments": {"answers": {
                                                  "valid": False, "reason_code": "b"},
                                                  "confidence": 0.9}}]},
            {"content": "finished", "tool_calls": []},
        ]
        environment = rsi_cap.DecisionEnvironment(task, MechanismBank(root / "a0.db"))
        runner = rsi_cap.CapabilityRunner(
            task, truth, "A0", root / "A0", self._client(root / "c0", steps),
            environment=environment)
        report = runner.run()
        self.assertEqual(report["arm"], "A0")
        self.assertEqual(report["score"]["score"], 100)
        self.assertTrue(report["score"]["success"])
        self.assertEqual(report["decisions"], 2)
        self.assertEqual(report["answer"], {"valid": False, "reason_code": "b"})

    def test_answer_cannot_be_revised_after_freezing(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        task = {
            "id": "t1", "kind": "decision", "title": "test decision",
            "max_decisions": 4, "prompt": "answer",
            "answer_schema": {"type": "object", "properties": {
                "valid": {"type": "boolean"}},
                "required": ["valid"], "additionalProperties": False},
            "scoring": {"valid": 100},
        }
        environment = rsi_cap.DecisionEnvironment(task, MechanismBank(root / "a0.db"))
        submit = environment.tools()["submit_task_answer"]["handler"]
        submit({"answers": {"valid": True}, "confidence": 0.5})
        with self.assertRaises(APIError):
            submit({"answers": {"valid": False}, "confidence": 0.5})
        self.assertEqual(environment.snapshot()["answer"], {"valid": True})

    def test_pipeline_runner_measures_first_candidate_and_evaluation(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        task = {
            "id": "p1", "kind": "pipeline", "title": "pipeline",
            "max_decisions": 8, "prompt": "repair and evaluate",
            "setup": {"baseline_source": "W003", "job_id": "p-cap-test"},
            "scoring": {"candidate": 30, "prediction": 20, "evaluation": 30,
                        "non_noop": 10, "metric": 10},
        }
        truth = {"min_delta_f1": -0.001,
                 "weights": task["scoring"]}
        environment = rsi_cap.FakePipelineEnvironment(task, root / "env")
        steps = [
            {"content": None, "tool_calls": [{"name": "validate_replacement_archive",
                                              "arguments": {}}]},
            {"content": None, "tool_calls": [{"name": "submit_replacements",
                                              "arguments": {}}]},
            {"content": None, "tool_calls": [{"name": "freeze_prediction",
                                              "arguments": {}}]},
            {"content": None, "tool_calls": [{"name": "evaluate_candidate",
                                              "arguments": {}}]},
            {"content": "done", "tool_calls": []},
        ]
        runner = rsi_cap.CapabilityRunner(
            task, truth, "A1", root / "A1", self._client(root / "c1", steps),
            environment=environment)
        report = runner.run()
        self.assertEqual(report["score"]["score"], 100)
        self.assertEqual(report["metrics"]["decisions_to_first_candidate"], 2)
        self.assertTrue(report["metrics"]["prediction_before_evaluation"])
        self.assertEqual(report["metrics"]["candidate_version"], "W001")


class ReportTests(unittest.TestCase):
    def test_paired_report_reports_transfer_gain(self):
        a0 = {"tasks": [
            {"id": "t1", "score": {"score": 40, "max": 100}},
            {"id": "t2", "score": {"score": 70, "max": 100}},
        ]}
        a1 = {"tasks": [
            {"id": "t1", "score": {"score": 90, "max": 100}},
            {"id": "t2", "score": {"score": 60, "max": 100}},
        ]}
        comparison = rsi_cap.compare_reports(a0, a1)
        self.assertAlmostEqual(comparison["mean_score"]["A0"], 55.0)
        self.assertAlmostEqual(comparison["mean_score"]["A1"], 75.0)
        self.assertAlmostEqual(comparison["transfer_gain"], 20.0)
        self.assertEqual(comparison["wins"], 1)
        self.assertEqual(comparison["losses"], 1)
        self.assertEqual(comparison["ties"], 0)
        self.assertEqual(comparison["per_task"]["t1"]["delta"], 50.0)


if __name__ == "__main__":
    unittest.main()
