"""Offline tests for DM-RSI V2 stores, promotion rules and tool routing."""

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest import mock

import torch

from astra_api import AstraClient
from astra_api.config import load_settings
from astra_api.store import RequestStore
from dm_rsi import (DIRECT_TOOLS, _compact_working, compact_data_programs,
                    compact_knowledge, compact_playbook, expert_tools, global_best,
                    load_dm_config, promotion_gate)
import dm_rsi
from evolution.promotion import near_duplicate, select_candidate
from evolution.population import validate_dm_plan
from experience.data_programs import DataProgramStore
from experience.episode_store import EpisodeStore
from experience.mechanism_observations import ObservationStore
from experience.prediction_records import PredictionStore
from kernel.registry import Registry
from lab.sandbox import LabSandbox, SandboxError
from lab.workspace import ResearchWorkspace
from learning.mechanism_bank import MechanismBank
import rsi_cap
from scheduler.research_claims import ResearchClaims
from fakes import FakeAdapter, ScriptedBackend


class PredictionV2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_independent_prediction_is_separate_and_time_bound(self):
        store = PredictionStore(self.root / "predictions.sqlite3")
        main = store.freeze(
            version="W010", parent="W003", state_sha256="1" * 64,
            eval_manifest_sha256="2" * 64,
            prediction={"precision": {"direction": "up"},
                        "recall": {"direction": "up"}},
            author="Astra-E",
        )
        self.assertEqual(main["author"], "Astra-E")
        independent = store.freeze_independent(
            version="W010", author="Astra-V", parent="W003",
            state_sha256="1" * 64, eval_manifest_sha256="2" * 64,
            prediction={"precision": {"direction": "down"},
                        "recall": {"direction": "down"}},
        )
        self.assertTrue(independent["before_actual"])
        with self.assertRaises(ValueError):
            store.freeze_independent(
                version="W010", author="Astra-V",
                prediction={"precision": {"direction": "up"}})
        store.record_actual(
            "W010", metrics={"precision": 0.77, "recall": 0.86},
            baseline={"precision": 0.75, "recall": 0.84},
        )
        rows = store.record_independent_actual(
            "W010", metrics={"precision": 0.77, "recall": 0.86},
            baseline={"precision": 0.75, "recall": 0.84},
        )
        self.assertTrue(rows[0]["comparison"]["fields"]["precision"]["direction_hit"] is False)
        before = store.independent_before_actual("W010")
        self.assertEqual(len(before), 1)
        late = store.freeze_independent(
            version="W010", author="Astra-Late",
            prediction={"precision": {"direction": "up"}})
        self.assertFalse(late["before_actual"])
        self.assertEqual(store.get_independent("W010", "Astra-V")["author"], "Astra-V")


class PromotionTests(unittest.TestCase):
    @staticmethod
    def candidate(version, parent, precision, recall, *, independent=True,
                  duplicate=None, noop=False):
        return {
            "version": version, "parent": parent, "noop": noop,
            "metrics": {"precision": precision, "recall": recall},
            "parent_metrics": {"precision": 0.765, "recall": 0.858},
            "duplicate_of": duplicate,
            "independent_before_actual": ([{"author": "Astra-V"}] if independent else []),
        }

    def test_equal_or_one_sided_candidate_is_not_promoted(self):
        result = select_candidate(
            [self.candidate("W008", "W003", 0.765, 0.858)],
            global_best="W003",
            global_best_metrics={"precision": 0.765, "recall": 0.858})
        self.assertEqual(result["status"], "no_improvement")
        self.assertIsNone(result["promoted"])
        self.assertIn("does_not_dominate_parent", result["rejected"][0]["reasons"])
        one_sided = select_candidate(
            [self.candidate("W010", "W003", 0.78, 0.85)],
            global_best="W003",
            global_best_metrics={"precision": 0.765, "recall": 0.858})
        self.assertIsNone(one_sided["promoted"])

    def test_dominating_candidate_needs_independent_prediction(self):
        candidate = self.candidate("W012", "W003", 0.78, 0.87)
        without = select_candidate(
            [dict(candidate, independent_before_actual=[])],
            global_best="W003",
            global_best_metrics={"precision": 0.765, "recall": 0.858})
        self.assertIsNone(without["promoted"])
        self.assertEqual(without["best_new_for_diagnostics"], "W012")
        with_independent = select_candidate(
            [candidate], global_best="W003",
            global_best_metrics={"precision": 0.765, "recall": 0.858})
        self.assertEqual(with_independent["status"], "promoted")
        self.assertEqual(with_independent["promoted"], "W012")

    def test_duplicate_is_rejected(self):
        result = select_candidate(
            [self.candidate("W008", "W003", 0.77, 0.86, duplicate="W007")],
            global_best="W003",
            global_best_metrics={"precision": 0.765, "recall": 0.858})
        self.assertIn("duplicate_of:W007", result["rejected"][0]["reasons"])

    def test_dev_path_eligible_when_128_flat_but_dev_improves(self):
        """W011-style: 128-image metrics flat vs parent and global best,
        but dev_8381 shows Pareto improvement on both — should be eligible."""
        # 128-image identical to parent/global → not regressing, not dominating
        c = {
            "version": "W011", "parent": "W003", "noop": False,
            "metrics": {
                "precision": 0.765, "recall": 0.858,          # 128-image: flat
                "dev_precision": 0.756, "dev_recall": 0.869,  # dev: better
            },
            "parent_metrics": {
                "precision": 0.765, "recall": 0.858,
                "dev_precision": 0.755, "dev_recall": 0.868,
            },
            "duplicate_of": None,
            "independent_before_actual": [{"author": "Astra-V"}],
        }
        result = select_candidate(
            [c], global_best="W003",
            global_best_metrics={
                "precision": 0.765, "recall": 0.858,
                "dev_precision": 0.755, "dev_recall": 0.868,
            })
        self.assertEqual(result["promoted"], "W011")
        self.assertEqual(result["candidates"][0]["eligible_via"], "dev")

    def test_dev_path_eligible_even_when_128_regresses(self):
        """128-image regression no longer blocks the dev path.
        128 results are diagnostic evidence; formal judgment uses dev_8381."""
        c = {
            "version": "W012", "parent": "W003", "noop": False,
            "metrics": {
                "precision": 0.770, "recall": 0.850,          # 128-image: recall drops
                "dev_precision": 0.760, "dev_recall": 0.870,  # dev: improves on both
            },
            "parent_metrics": {
                "precision": 0.765, "recall": 0.858,
                "dev_precision": 0.755, "dev_recall": 0.868,
            },
            "duplicate_of": None,
            "independent_before_actual": [{"author": "Astra-V"}],
        }
        result = select_candidate(
            [c], global_best="W003",
            global_best_metrics={
                "precision": 0.765, "recall": 0.858,
                "dev_precision": 0.755, "dev_recall": 0.868,
            })
        # dev path: candidate improves dev_8381 vs both parent and global best
        self.assertEqual(result["promoted"], "W012")
        self.assertEqual(result["candidates"][0]["eligible_via"], "dev")
        # 128-image regression is recorded as diagnostic but doesn't block
        self.assertFalse(result["candidates"][0]["parent_improved"])

    def test_global_best_can_exclude_the_current_generation(self):
        lookup = {
            "W003": {"precision": 0.765, "recall": 0.858},
            "W012": {"precision": 0.80, "recall": 0.90},
        }
        self.assertEqual(global_best(lookup, {"W003"})[0], "W003")
        self.assertEqual(global_best(lookup, {"W003", "W012"})[0], "W012")


class NearDuplicateTests(unittest.TestCase):
    def test_tiny_rounding_difference_is_a_duplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = Registry(root / "registry")
            base = {"param:w": torch.zeros(4), "buffer:b": torch.ones(2)}
            registry.initialize(base, parameter_keys=["param:w"],
                                buffer_keys=["buffer:b"], metadata={"adapter": "fake"})
            first = registry.commit("W000", {**base, "param:w": torch.tensor(
                [1.0, 2.0, 3.0, 4.0])}, metadata={"operation": "edit"})
            second = registry.commit("W000", {**base, "param:w": torch.tensor(
                [1.0, 2.0, 3.0, 4.0000005])}, metadata={"operation": "edit"})
            found = near_duplicate(registry, second, [first])
            self.assertEqual(found["duplicate_of"], first)
            self.assertFalse(found["exact"])


class PlanTests(unittest.TestCase):
    def members(self):
        return [
            {"version": "W000", "evaluated": True, "improved_global": False},
            {"version": "W003", "evaluated": True, "improved_global": True},
            {"version": "W007", "evaluated": True, "improved_global": True},
        ]

    def plan(self, tracks, assignments):
        return {"generation": 2, "workers": 4, "mode": "pairs",
                "tracks": tracks, "assignments": assignments,
                "rationale": "two research lines with real population"}

    def test_multi_track_plan_is_allowed(self):
        tracks = [
            {"id": "T0", "target": "W003", "focus": "mechanism",
             "rationale": "continue improvement"},
            {"id": "T1", "target": "W000", "focus": "control",
             "rationale": "clean control", "control": True},
        ]
        plan = self.plan(tracks, {"D": "T0", "U": "T0", "E": "T1", "V": "T1"})
        self.assertEqual(validate_dm_plan(plan, self.members())["tracks"][1]["target"], "W000")

    def test_w000_without_control_is_rejected(self):
        tracks = [{"id": "T0", "target": "W000", "focus": "control",
                   "rationale": "just control"}]
        plan = self.plan(tracks, {role: "T0" for role in ("D", "U", "E", "V")})
        with self.assertRaises(ValueError):
            validate_dm_plan(plan, self.members())

    def test_unassigned_track_is_rejected(self):
        tracks = [
            {"id": "T0", "target": "W003", "focus": "a", "rationale": "a"},
            {"id": "T1", "target": "W007", "focus": "b", "rationale": "b"},
        ]
        plan = self.plan(tracks, {role: "T0" for role in ("D", "U", "E", "V")})
        with self.assertRaises(ValueError):
            validate_dm_plan(plan, self.members())


class DataProgramTests(unittest.TestCase):
    def test_lineage_validation_and_artifact_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = DataProgramStore(root / "programs.sqlite3")
            job = root / "job"
            out = job / "out"
            out.mkdir(parents=True)
            (job / "job.json").write_text(json.dumps(
                {"job_id": "job", "program_sha256": "a" * 64}), encoding="utf-8")
            (out / "index.json").write_text("{\"ok\": true}", encoding="utf-8")
            (out / "validation_v1.json").write_text(json.dumps(
                {"status": "requires_review", "requires_review": True,
                 "errors": ["coordinate mismatch"]}), encoding="utf-8")
            first = store.register(job_dir=job, name="D0", author="Astra-D")
            self.assertEqual(first["status"], "requires_review")
            self.assertTrue(first["validation"]["summary"]["requires_review"])
            second = store.register(job_dir=job, name="D1", author="Astra-D",
                                    parent_id=first["id"], version_label="1.0.1")
            self.assertEqual(second["parent_id"], first["id"])
            self.assertEqual(second["version"], "1.0.1")
            path = store.artifact_path(first["id"], "index.json")
            self.assertEqual(path.read_text(encoding="utf-8"), "{\"ok\": true}")


class ObservationTests(unittest.TestCase):
    def test_observations_are_versioned_and_filtered(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ObservationStore(Path(directory) / "observations.sqlite3")
            store.record(version="W010", author="Astra-U", label="head change",
                         observation={"layer": "model.16", "delta": 0.1},
                         evidence=["trace_case W010"])
            store.record(version="W011", author="Astra-V", label="counterexample",
                         observation={"iou": 0.4})
            self.assertEqual(len(store.list(version="W010")), 1)
            self.assertEqual(store.list(version="W010")[0]["label"], "head change")

    def test_knowledge_can_carry_an_executable_procedure(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = MechanismBank(Path(directory) / "knowledge.sqlite3")
            entry = bank.submit(
                kind="mathematical", statement="bias shifts edges",
                evidence=["W003"],
                procedure={"kind": "research_program", "job_id": "p-abc",
                           "program_sha256": "a" * 64,
                           "entrypoint": "analysis.py"})
            self.assertEqual(entry["procedure"]["job_id"], "p-abc")
            self.assertEqual(bank.get(entry["id"])["procedure"]["program_sha256"],
                             "a" * 64)


class ToolRoutingTests(unittest.TestCase):
    def context(self, root, adapter):
        return SimpleNamespace(
            claims=ResearchClaims(root / "claims.sqlite3"),
            knowledge=MechanismBank(root / "knowledge.sqlite3"),
            episodes=EpisodeStore(root / "episodes.sqlite3"),
            predictions=PredictionStore(root / "predictions.sqlite3"),
            data_programs=DataProgramStore(root / "data_programs.sqlite3"),
            observations=ObservationStore(root / "observations.sqlite3"),
            metric_lookup={}, before=set(), generation=1, adapter=adapter,
        )

    def test_every_expert_has_full_capability_under_the_tool_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = FakeAdapter(root)
            workspace = ResearchWorkspace(
                adapter, root=root / "lab", images=adapter.images,
                prediction_store=PredictionStore(root / "prediction.sqlite3"),
                require_prediction=True)
            context = self.context(root, adapter)
            for role in ("D", "U", "E", "V"):
                tools = expert_tools(role, workspace, context)
                self.assertIn("trace_case", tools)
                self.assertIn("case_intervention", tools)
                self.assertIn("submit_replacements", tools)
                self.assertIn("evaluate_candidate", tools)
                self.assertIn("freeze_independent_prediction", tools)
                self.assertIn("research_action", tools)
                self.assertLessEqual(len(tools) + 1, 32)
                self.assertTrue(DIRECT_TOOLS <= set(tools))

    def test_research_action_routes_claims_and_rejects_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = FakeAdapter(root)
            workspace = ResearchWorkspace(adapter, root=root / "lab",
                                          images=adapter.images)
            context = self.context(root, adapter)
            tools = expert_tools("D", workspace, context)
            catalog = tools["list_research_actions"]["handler"]({})
            self.assertIn("claim_research", [item["action"] for item in catalog["actions"]])
            opened = tools["research_action"]["handler"]({
                "action": "claim_research",
                "arguments": {"topic": "localization", "summary": "test"}})
            self.assertEqual(opened["owner"], "D")
            from astra_api import APIError
            with self.assertRaises(APIError):
                tools["research_action"]["handler"]({"action": "not_registered"})


class FakeIdentityAdapter(FakeAdapter):
    def forward(self, state, images, *, capture=(), capture_inputs=(),
                interventions=None, fused=True, **kwargs):
        self.calls = getattr(self, "calls", 0) + 1
        factor = 1.0
        if interventions:
            factor = float(next(iter(interventions.values()))["factor"])
        if not interventions:
            rows = [[0, 0, 1, 1, 0.9, 0], [2, 2, 3, 3, 0.8, 0]]
            identities = [{"row": 0, "anchor_index": 10, "level": 0, "cell": [1, 1]},
                          {"row": 1, "anchor_index": 11, "level": 0, "cell": [2, 2]}]
        else:
            rows = [[2, 2, 3, 3, 0.8, 0], [0, 0, 1, 1, 0.9 * factor, 0]]
            identities = [{"row": 0, "anchor_index": 11, "level": 0, "cell": [2, 2]},
                          {"row": 1, "anchor_index": 10, "level": 0, "cell": [1, 1]}]
        captures = {name: {"shape": [1], "mean": 0.0}
                    for name in list(capture) + list(capture_inputs)}
        return {"images": [{"path": str(images[0]), "input_shape": [1, 3, 32, 32],
                            "prediction_format": "xyxy_original_pixels",
                            "predictions": rows, "candidate_identities": identities,
                            "captures": captures}], "captures": captures}


class TraceIdentityTests(unittest.TestCase):
    def test_intervention_tracks_pre_decode_identity_across_reordering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = FakeIdentityAdapter(root)
            workspace = ResearchWorkspace(adapter, root=root / "lab",
                                          images=adapter.images)
            evidence = workspace._evidence_dir()
            evidence.mkdir(parents=True, exist_ok=True)
            case = {"case_id": "one.jpg:tp:0", "image": "one.jpg", "error_type": "tp",
                    "gt_class": 0, "pred_class": 0, "gt_box": [0, 0, 1, 1],
                    "pred_box": [0, 0, 1, 1], "iou": 0.9, "confidence": 0.9}
            (evidence / "cases.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
            result = workspace.tools()["case_intervention"]["handler"]({
                "version": "W000", "case_id": "one.jpg:tp:0", "module": "layer",
                "intervention": {"op": "scale", "factor": 1.1}})
            self.assertEqual(result["before"]["pre_decode_identity"]["anchor_index"], 10)
            self.assertEqual(result["after"]["pre_decode_identity"]["anchor_index"], 10)
            self.assertEqual(result["tracking"]["identity_source"], "pre_decode_anchor")
            self.assertFalse(result["tracking"]["identity_ambiguous"])
            self.assertGreater(result["delta"]["confidence"], 0.0)


class PromotionGateTests(unittest.TestCase):
    def context(self, root):
        return SimpleNamespace(generation=1, champion={"champion": "W003"})

    def selection(self, precision, recall):
        return {
            "promoted": "W010",
            "candidates": [{
                "version": "W010", "parent": "W003",
                "metrics": {"precision": precision, "recall": recall},
            }],
        }

    def test_gate_rejects_a_128_only_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            context = self.context(root)
            # Candidate dev metrics are BELOW parent — gate must reject
            dev = {"metrics": {"fixed_confidence": {
                "precision_micro": 0.758, "recall_micro": 0.870},
                "images": 8381, "map50": 0.83, "map50_95": 0.54}}
            # Parent dev metrics: higher recall than candidate
            parent = {"fixed_confidence": {
                "precision_micro": 0.7578, "recall_micro": 0.8735},
                "images": 8381, "map50": 0.8366, "map50_95": 0.5505}
            (root / "dm-rsi").mkdir(parents=True, exist_ok=True)
            with mock.patch.object(dm_rsi, "development_evaluate", return_value=dev), \
                    mock.patch.object(dm_rsi, "stage1_metrics", return_value=parent), \
                    mock.patch.object(dm_rsi, "DM", root / "dm-rsi"):
                result = promotion_gate(context, self.selection(0.78, 0.87))
            self.assertFalse(result["passed"])
            # delta_vs_parent shows recall regression
            self.assertLess(result["delta_vs_parent"]["recall"], 0)

    def test_gate_accepts_a_confirmed_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            context = self.context(root)
            # Candidate dev metrics are strictly better than parent
            dev = {"metrics": {"fixed_confidence": {
                "precision_micro": 0.760, "recall_micro": 0.876},
                "images": 8381, "map50": 0.84, "map50_95": 0.55}}
            parent = {"fixed_confidence": {
                "precision_micro": 0.7578, "recall_micro": 0.8735},
                "images": 8381, "map50": 0.8366, "map50_95": 0.5505}
            (root / "dm-rsi").mkdir(parents=True, exist_ok=True)
            with mock.patch.object(dm_rsi, "development_evaluate", return_value=dev), \
                    mock.patch.object(dm_rsi, "stage1_metrics", return_value=parent), \
                    mock.patch.object(dm_rsi, "DM", root / "dm-rsi"):
                result = promotion_gate(context, self.selection(0.78, 0.87))
            self.assertTrue(result["passed"])
            self.assertGreater(result["delta_vs_parent"]["precision"], 0)


class SelectionRevisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _selection(self, recall=0.86):
        return {
            "schema_version": 1, "generation": 2, "status": "no_improvement",
            "global_best": "W003", "promoted": None, "best_new": "W010",
            "candidates": [{"version": "W010", "status": "evaluated",
                            "metrics": {"precision": 0.75, "recall": recall},
                            "duplicate_of": None, "eligible": False}],
            "rejected": [{"version": "W010", "reasons": ["does_not_dominate_parent"]}],
        }

    def test_selection_revisions_preserve_history(self):
        context = SimpleNamespace(generation=2)
        with mock.patch.object(dm_rsi, "DM", self.root):
            first = dm_rsi.write_selection(context, self._selection(), reason="test")
            self.assertEqual(first["revision"], 1)
            self.assertIsNone(first["supersedes"])
            canonical = self.root / "selection-g2.json"
            self.assertTrue(canonical.is_file())

            unchanged = dm_rsi.write_selection(context, self._selection(), reason="again")
            self.assertEqual(unchanged["revision"], 1)
            self.assertFalse((self.root / "selections" / "generation-2"
                              / "revision-2.json").is_file())

            second = dm_rsi.write_selection(context, self._selection(recall=0.87),
                                            reason="new-evaluation")
            self.assertEqual(second["revision"], 2)
            self.assertEqual(second["supersedes"], 1)
            archived = json.loads((self.root / "selections" / "generation-2"
                                   / "revision-1.json").read_text(encoding="utf-8"))
            self.assertEqual(archived["revision"], 1)
            self.assertAlmostEqual(
                archived["candidates"][0]["metrics"]["recall"], 0.86)
            latest = json.loads(canonical.read_text(encoding="utf-8"))
            self.assertEqual(latest["revision"], 2)
            self.assertAlmostEqual(latest["candidates"][0]["metrics"]["recall"], 0.87)


class GenerationUniverseTests(unittest.TestCase):
    def test_current_generation_versions_are_not_in_the_frozen_universe(self):
        with tempfile.TemporaryDirectory() as temp:
            adapter = FakeAdapter(Path(temp))
            adapter.ensure_baseline()
            base = adapter.read("W000")
            tagged = adapter.registry().commit(
                "W000", {**base, "param:layer.weight": base["param:layer.weight"] + 1},
                metadata={"dm_generation": 2})
            time.sleep(0.05)
            plan_created = time.time()
            time.sleep(0.05)
            untagged = adapter.registry().commit(
                "W000", {**base, "param:layer.weight": base["param:layer.weight"] + 2})
            context = SimpleNamespace(generation=2, plan={"created": plan_created},
                                      adapter=lambda: adapter)
            before = dm_rsi.pre_generation_universe(context)
            self.assertIn("W000", before)
            self.assertNotIn(tagged, before)
            self.assertNotIn(untagged, before)


class CaseIdentityAdapter(FakeAdapter):
    def forward(self, state, images, *, capture=(), capture_inputs=(),
                interventions=None, fused=True, **kwargs):
        rows = [[0, 0, 1, 1, 0.9, 11], [0, 0, 0.99, 0.99, 0.2, 16]]
        identities = [{"row": 0, "anchor_index": 1},
                      {"row": 1, "anchor_index": 2}]
        return {"images": [{"path": str(images[0]), "input_shape": [1, 3, 32, 32],
                            "prediction_format": "xyxy_original_pixels",
                            "predictions": rows, "candidate_identities": identities,
                            "captures": {}}], "captures": {}}


class CaseIdentityTests(unittest.TestCase):
    def test_trace_case_prefers_the_stored_prediction_over_max_iou_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = CaseIdentityAdapter(root)
            workspace = ResearchWorkspace(adapter, root=root / "lab",
                                          images=adapter.images)
            evidence = workspace._evidence_dir()
            evidence.mkdir(parents=True, exist_ok=True)
            case = {"case_id": "one.jpg:tp:0", "image": "one.jpg", "error_type": "tp",
                    "gt_class": 16, "pred_class": 16,
                    "gt_box": [0, 0, 1, 1], "pred_box": [0, 0, 0.99, 0.99],
                    "iou": 0.98, "confidence": 0.2}
            (evidence / "cases.jsonl").write_text(json.dumps(case) + "\n",
                                                  encoding="utf-8")
            result = workspace.tools()["trace_case"]["handler"]({
                "version": "W000", "case_id": "one.jpg:tp:0", "modules": ["layer"]})
            self.assertEqual(result["best_prediction"]["pred_class"], 16)
            self.assertTrue(result["best_prediction"]["identity_match"])
            self.assertEqual(result["best_prediction"]["pre_decode_identity"]["anchor_index"], 2)
            self.assertEqual(result["target_geometry_prediction"]["pred_class"], 11)


class ConfigTests(unittest.TestCase):
    def test_dm_config_is_schema_three(self):
        config = load_dm_config()
        self.assertEqual(config["schema_version"], 3)
        self.assertEqual(config["bootstrap_target"], "W003")
        self.assertEqual(config["budget"]["decisions"], 48)


class StagingTests(unittest.TestCase):
    def test_data_program_artifacts_are_copied_with_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sandbox = LabSandbox(root / "sandbox")
            program_root = root / "program"
            (program_root / "out").mkdir(parents=True)
            (program_root / "out" / "cases.jsonl").write_text("{}\n", encoding="utf-8")
            research = root / "research"
            research.mkdir()
            index = sandbox._stage_data_programs(research, [{
                "id": 1, "name": "D0", "description": "x", "author": "Astra-D",
                "root": str(program_root / "out"),
                "files": [{"name": "cases.jsonl", "bytes": 3}],
            }])
            self.assertEqual(index[0]["id"], 1)
            self.assertTrue((research / "data_programs" / "1" / "cases.jsonl").is_file())
            manifest = json.loads((research / "data_programs" / "index.json").read_text())
            self.assertEqual(manifest[0]["name"], "D0")

    def test_artifact_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sandbox = LabSandbox(root / "sandbox")
            research = root / "research"
            research.mkdir()
            with self.assertRaises(SandboxError):
                sandbox._stage_data_programs(research, [{
                    "id": 1, "root": str(root), "files": [{"name": "../escape"}]}])


class OrchestrationSmokeTests(unittest.TestCase):
    def test_run_completes_a_no_api_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dm = root / "dm-rsi"
            state = dm / "state"
            runtime = root / ".runtime" / "model" / "dm-rsi"
            config_path = root / "dm_rsi.yaml"
            config_path.write_text(
                "schema_version: 3\n"
                "generation: 1\n"
                "experts: [D, U, E, V]\n"
                "steps_per_expert: 1\n"
                "waves: 1\n"
                "recent_messages: 8\n"
                "research_size: 1\n"
                "eval_manifest: pilot-01/eval_128.json\n"
                "baseline: pilot-01/w000_eval_128.json\n"
                f"registry_root: {root / 'registry'}\n"
                "require_independent_prediction: true\n"
                "full_evaluate_best: false\n"
                "bootstrap_target: W003\n"
                "bootstrap_focus: offline orchestration smoke\n"
                "budget: {decisions: 8, forwards: 8, evaluations: 8, "
                "candidates: 8, programs: 8}\n"
                "resources: {evaluation_slots: 1, program_slots: 1, gpu_slots: 1}\n",
                encoding="utf-8")

            adapter = FakeAdapter(root)
            rendered = adapter.ensure_baseline()
            for _ in range(3):
                rendered = adapter.registry().commit(
                    rendered, {key: value for key, value in adapter.read(rendered).items()},
                    metadata={"operation": "smoke"})
            # FakeAdapter commits W001..W003; the third commit is the target.
            self.assertEqual(rendered, "W003")

            for role in ("D", "U", "E", "V"):
                evidence = runtime / "workers" / role / "evidence" / "W003"
                evidence.mkdir(parents=True, exist_ok=True)
                (evidence / "manifest.json").write_text("{}", encoding="utf-8")

            steps = [{"content": "offline smoke conclusion", "tool_calls": []}
                     for _ in range(4)]
            client = AstraClient(
                load_settings(mode="mock", environ={}),
                backend=ScriptedBackend(steps),
                store=RequestStore(root / "requests.db", max_attempts=20,
                                   max_reserved_units=20000000),
            )
            args = SimpleNamespace(generation=1)
            with mock.patch.object(dm_rsi, "DM", dm), \
                    mock.patch.object(dm_rsi, "DM_STATE", state), \
                    mock.patch.object(dm_rsi, "DM_RUNTIME", runtime), \
                    mock.patch.object(dm_rsi, "CONFIG", config_path), \
                    mock.patch.object(dm_rsi.DMContext, "adapter", return_value=adapter), \
                    mock.patch.object(dm_rsi.rsi_v1, "rsi_client", return_value=client), \
                    contextlib.redirect_stdout(io.StringIO()):
                dm_rsi.run(args)

            summary = json.loads((dm / "run-g1.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["generation"], 1)
            self.assertEqual(summary["selection"]["status"], "no_candidate")
            self.assertTrue((dm / "INTERMEDIATE.md").is_file())
            self.assertTrue((dm / "handoff-audit-g1.json").is_file())


class DevEvalMetricLookupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_dev_eval_payload_enters_metric_lookup(self):
        payload = {
            "version": "W011",
            "split": "dev_8381",
            "metrics": {
                "map50": 0.831, "map50_95": 0.541,
                "images": 8381,
                "fixed_confidence": {
                    "precision_micro": 0.755,
                    "recall_micro": 0.869,
                    "f1_micro": 0.808,
                },
            },
        }
        (self.root / "dev-eval-W011.json").write_text(
            json.dumps(payload), encoding="utf-8")
        with mock.patch.object(dm_rsi, "DM", self.root), \
                mock.patch.object(dm_rsi.rsi_v1, "build_metric_lookup",
                                  return_value={}):
            records = dm_rsi.build_metric_lookup()
        self.assertIn("W011", records)
        entry = records["W011"]
        self.assertAlmostEqual(entry["dev_precision"], 0.755)
        self.assertAlmostEqual(entry["dev_recall"], 0.869)
        self.assertAlmostEqual(entry["dev_map50_95"], 0.541)
        self.assertEqual(entry["dev_images"], 8381)

    def test_evaluate_on_dev_registered_in_dm_tools(self):
        context = SimpleNamespace(
            generation=2, plan={"tracks": [], "assignments": {}},
            metric_lookup={}, _assignments={}, _tracks={},
            champion={}, budget=None,
        )
        tools = dm_rsi.dm_tools(context, "E")
        self.assertIn("evaluate_on_dev", tools)
        schema = tools["evaluate_on_dev"]["schema"]
        self.assertIn("version", schema["properties"])
        self.assertIn("version", schema.get("required", []))


class PhaseDynamicBudgetTests(unittest.TestCase):
    def test_phase_uses_remaining_budget_not_steps_arg(self):
        # Verify phase() calls runner.run() with remaining budget, not steps.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            captured = {}

            class FakeRunner:
                def __init__(self, specs, budget, trajectory_path):
                    pass
                def run(self, steps, **kwargs):
                    captured["steps"] = steps
                    return {"decisions": 0, "workers": []}

            class FakeBudget:
                def snapshot(self):
                    return {"remaining": {"decisions": 17},
                            "used": {"decisions": 5},
                            "limits": {"decisions": 22}}

            context = SimpleNamespace(
                generation=2,
                budget=FakeBudget(),
                trajectory_path=root / "traj.jsonl",
                config={},
            )
            with mock.patch.object(dm_rsi, "EXPERTS", ["E"]), \
                    mock.patch.object(dm_rsi, "build_expert",
                                      return_value=SimpleNamespace()), \
                    mock.patch.object(dm_rsi, "ParallelResearch", FakeRunner), \
                    mock.patch.object(dm_rsi, "DM", root), \
                    mock.patch.object(dm_rsi, "write_json", lambda *a, **k: None):
                dm_rsi.phase(context, None, 12, "1")

            # phase() must pass remaining=17, not the steps_per_expert=12 arg
            self.assertEqual(captured["steps"], 17)


class MetricLookupAPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_full_eval_payload_populates_per_class_ap(self):
        payload = {
            "version": "W010",
            "metrics": {
                "map50": 0.83, "map50_95": 0.54,
                "fixed_confidence": {"precision_micro": 0.75,
                                      "recall_micro": 0.87,
                                      "f1_micro": 0.80},
                "per_class": [
                    {"class_id": 11, "class_name": "c11", "instances": 4701,
                     "ap50": 0.97, "ap50_95": 0.69},
                    {"class_id": 16, "class_name": "c16", "instances": 4377,
                     "ap50": 0.62, "ap50_95": 0.28},
                    {"class_id": 14, "class_name": "empty", "instances": 0,
                     "ap50": None, "ap50_95": None},
                ],
            },
        }
        (self.root / "full-eval-W010.json").write_text(
            json.dumps(payload), encoding="utf-8")
        with mock.patch.object(dm_rsi, "DM", self.root), \
                mock.patch.object(dm_rsi.rsi_v1, "build_metric_lookup",
                                  return_value={"W000": {}}):
            records = dm_rsi.build_metric_lookup()
        self.assertIn("W010", records)
        entry = records["W010"]
        self.assertEqual(entry["full_map50"], 0.83)
        self.assertEqual(entry["per_class_ap50"], {"11": 0.97, "16": 0.62})
        self.assertEqual(entry["per_class_ap50_95"], {"11": 0.69, "16": 0.28})
        self.assertNotIn("14", entry["per_class_ap50"])
        self.assertEqual(entry["per_class_names"]["16"], "c16")


class CompactBoardTests(unittest.TestCase):
    def test_knowledge_and_program_previews_are_shortened(self):
        class Knowledge:
            @staticmethod
            def top(limit):
                return [{"id": 7, "kind": "experimental",
                         "statement": "s" * 5000, "confidence": 0.9,
                         "conditions": {"x": "y" * 5000},
                         "procedure": {"p": "q" * 5000}}]

        class Programs:
            @staticmethod
            def list(limit):
                return [{"id": 3, "name": "p", "author": "Astra-D",
                         "status": "unverified", "parent_id": 2, "version": "1.0",
                         "description": "d" * 5000,
                         "files": [{"name": "out.json", "sha256": "0" * 64}]}]

        context = SimpleNamespace(knowledge=Knowledge(), data_programs=Programs())
        knowledge = compact_knowledge(context, limit=12)
        programs = compact_data_programs(context, limit=16)
        self.assertEqual(knowledge[0]["id"], 7)
        self.assertLess(len(knowledge[0]["statement"]), 400)
        self.assertNotIn("conditions", knowledge[0])
        self.assertEqual(programs[0]["files"], ["out.json"])
        self.assertLess(len(programs[0]["description"]), 350)

    def test_learned_playbook_is_validated_and_bounded(self):
        playbook = rsi_cap.validate_playbook({
            "schema_version": 1,
            "entries": [{
                "id": "PB-001", "title": "test rule",
                "trigger": {"task_kind": "decision"},
                "action": ["inspect", "verify"],
                "predicts": [{"quantity": "q", "direction": "up"}],
                "counterexamples": ["a counterexample"],
                "evidence": ["knowledge:1"], "confidence": 0.9,
            }],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learned-playbook.json"
            path.write_text(json.dumps(playbook), encoding="utf-8")
            result = compact_playbook(path)
            self.assertEqual(result["entries"], 1)
            self.assertEqual(result["hash"], playbook["hash"])
            self.assertIn("PB-001", result["text"])
            self.assertLessEqual(len(result["text"]), 6000)
            path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            self.assertIn("error", compact_playbook(path))

    def test_working_state_lists_are_bounded(self):
        value = _compact_working({
            "hypotheses": ["h" * 2000] * 30,
            "next_step": "n" * 2000,
            "counter": 3,
        })
        self.assertLessEqual(len(value["hypotheses"]), 12)
        self.assertLess(len(value["hypotheses"][0]), 450)
        self.assertLess(len(value["next_step"]), 900)
        self.assertEqual(value["counter"], 3)


if __name__ == "__main__":
    unittest.main()
