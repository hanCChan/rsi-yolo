"""Offline tests for RSI stores, prediction gate and concurrent scheduler."""

from pathlib import Path
import tempfile
import unittest

from astra_api.config import load_settings
from experience.episode_store import EpisodeStore
from experience.prediction_records import PredictionStore
from evolution.data_view import DataViewStore, materialize
from evolution.population import validate_plan
from kernel.budget import Budget
from learning.mechanism_bank import MechanismBank
from scheduler.parallel_research import ParallelResearch, WorkerSpec
from scheduler.research_claims import ResearchClaims
from scheduler.resource_broker import ResourceBroker


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_prediction_is_frozen_before_actual_and_compares_direction(self):
        store = PredictionStore(self.root / "predictions.sqlite3")
        frozen = store.freeze(
            version="W008", parent="W000", state_sha256="1" * 64,
            eval_manifest_sha256="2" * 64,
            prediction={"precision": {"direction": "up", "delta": 0.01},
                        "recall": {"direction": "up"}},
        )
        self.assertEqual(frozen["version"], "W008")
        self.assertIsNone(store.get("W008")["actual"])
        with self.assertRaises(ValueError):
            store.freeze(version="W008", parent="W000", state_sha256="1" * 64,
                         eval_manifest_sha256="2" * 64,
                         prediction={"precision": {"direction": "down"}})
        actual = store.record_actual(
            "W008", metrics={"precision": 0.77, "recall": 0.86},
            baseline={"precision": 0.75, "recall": 0.84},
        )
        self.assertTrue(actual["comparison"]["fields"]["precision"]["direction_hit"])
        self.assertAlmostEqual(
            actual["comparison"]["fields"]["precision"]["magnitude_error"], 0.01, places=6)

    def test_prediction_accepts_top_level_direction_strings(self):
        store = PredictionStore(self.root / "predictions-flat.sqlite3")
        store.freeze(
            version="W900", parent="W000", state_sha256="0" * 64,
            eval_manifest_sha256="1" * 64,
            prediction={"precision": "down", "recall": "flat", "baseline": "W000"},
        )
        actual = store.record_actual(
            "W900",
            metrics={"precision": 0.77, "recall": 0.86, "f1": 0.81,
                     "map50": 0.79, "map50_95": 0.51},
            baseline={"precision": 0.75, "recall": 0.84, "f1": 0.79,
                      "map50": 0.77, "map50_95": 0.50},
        )
        comparison = actual["comparison"]
        self.assertEqual(comparison["direction_known"], 2)
        self.assertEqual(comparison["fields"]["precision"]["predicted_direction"], "down")
        self.assertFalse(comparison["fields"]["precision"]["direction_hit"])
        self.assertEqual(comparison["fields"]["recall"]["predicted_direction"], "flat")
        self.assertFalse(comparison["fields"]["recall"]["direction_hit"])

    def test_prediction_declared_baseline_is_scored_against_it(self):
        store = PredictionStore(self.root / "predictions-declared.sqlite3")
        store.freeze(
            version="W901", parent="W000", state_sha256="0" * 64,
            eval_manifest_sha256="1" * 64,
            prediction={"precision": "up", "recall": "up", "baseline": "W000"},
        )
        actual = store.record_actual(
            "W901",
            metrics={"precision": 0.77, "recall": 0.86, "f1": 0.81, "map50": 0.79},
            baseline={"version": "W000", "precision": 0.75, "recall": 0.84,
                      "f1": 0.79, "map50": 0.77},
        )
        declared = actual["comparison"]["declared"]
        self.assertEqual(declared["status"], "scored")
        self.assertEqual(declared["baseline"], "W000")
        self.assertEqual(declared["direction_known"], 2)
        self.assertEqual(declared["direction_hits"], 2)

    def test_episode_store_is_append_only_and_revisioned(self):
        store = EpisodeStore(self.root / "episodes.sqlite3")
        payload = {"id": "E-1", "version": "W008", "prediction": {"x": 1}}
        self.assertEqual(store.commit(payload), "E-1")
        self.assertEqual(store.commit(payload), "E-1")
        with self.assertRaises(ValueError):
            store.commit({"id": "E-1", "version": "W009"})
        store.revise("E-1", {"correction": "new evidence"})
        self.assertEqual(len(store.get("E-1")["revisions"]), 1)

    def test_knowledge_is_versioned_and_searchable(self):
        bank = MechanismBank(self.root / "knowledge.sqlite3")
        first = bank.submit(kind="mathematical", statement="Bias shifts box edges",
                            evidence=["W003"], confidence=0.8)
        revised = bank.revise(first["id"],
                              statement="Bias shifts box edges under linear decoding",
                              evidence=["W003", "E-1"], confidence=0.9)
        self.assertEqual(bank.get(first["id"])["status"], "superseded")
        self.assertEqual(bank.search("linear")[0]["id"], revised["id"])

    def test_claims_owner_and_status(self):
        claims = ResearchClaims(self.root / "claims.sqlite3")
        claims.open("localization", "A0", parent="W000", summary="test")
        with self.assertRaises(ValueError):
            claims.update("localization", "A1", status="closed")
        updated = claims.update("localization", "A0", status="testing")
        self.assertEqual(updated["status"], "testing")

    def test_resource_broker_limits(self):
        broker = ResourceBroker(evaluation_slots=1, program_slots=2, gpu_slots=1)
        with broker.evaluation():
            self.assertEqual(broker.snapshot()["limits"]["evaluation"], 1)


    def test_data_view_is_versioned_and_materialized(self):
        store = DataViewStore(self.root / "data_views.sqlite3")
        view = store.submit(
            name="localization", description="localization cases only",
            spec={"error_types": ["localization_fp", "localization_fn"],
                  "group_by": ["error_type", "class"], "max_cases": 10},
        )
        cases = [
            {"case_id": "a:localization_fp:0", "error_type": "localization_fp",
             "gt_class": 3, "pred_class": 3, "image": "a.jpg"},
            {"case_id": "a:tp:1", "error_type": "tp",
             "gt_class": 3, "pred_class": 3, "image": "a.jpg"},
        ]
        summary = materialize(view, cases)
        self.assertEqual(summary["total_cases"], 1)
        self.assertEqual(summary["groups"][0]["count"], 1)

    def test_plan_must_continue_from_an_improved_version(self):
        members = [
            {"version": "W000", "evaluated": True, "improved_global": False},
            {"version": "W003", "evaluated": True, "improved_global": True},
        ]
        plan = {"generation": 4, "workers": 2, "parents": ["W000", "W000"],
                "tracks": ["open", "counterfactual"], "rationale": "control only"}
        with self.assertRaises(ValueError):
            validate_plan(plan, members, workers=2)
        plan["parents"] = ["W000", "W003"]
        self.assertEqual(validate_plan(plan, members, workers=2)["parents"][1], "W003")


class FakeSession:
    def __init__(self, session_id):
        self.session_id = session_id
        self.calls = 0
        self.events = []

    def snapshot(self):
        return {"decisions": self.calls, "events": list(self.events), "tools": {}}

    def advance(self):
        request_id = f"{self.session_id}-d{self.calls:04d}"
        self.calls += 1
        self.events.append({"kind": "model_response", "request_id": request_id,
                            "usage": {"total_tokens": 10}, "cost_usd": 0.01})
        return {"decisions": self.calls, "context": {"sent_bytes": 1},
                "rejected": None,
                "message": {"role": "assistant", "content": "done", "tool_calls": []}}


class SchedulerTests(unittest.TestCase):
    def test_four_workers_share_the_decision_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            budget = Budget(root / "budget", {"decisions": 8})
            workers = [WorkerSpec(f"A{index}", "open", "W000",
                                  FakeSession(f"rsi-{index}"), "session", None)
                       for index in range(4)]
            runner = ParallelResearch(workers, budget=budget,
                                      trajectory_path=root / "trajectory.jsonl")
            result = runner.run(2)
            self.assertEqual(result["decisions"], 4)
            self.assertEqual(budget.snapshot()["used"]["decisions"], 4)
            self.assertEqual(len(runner.trajectory.verify()), 4)


class ConfigTests(unittest.TestCase):
    def test_api_concurrency_is_configured(self):
        settings = load_settings(mode="mock", environ={})
        self.assertEqual(settings.max_concurrency, 4)


if __name__ == "__main__":
    unittest.main()
