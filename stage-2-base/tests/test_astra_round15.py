"""Zero-paid checks for the restored research model and inherited failure goal."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from dataclasses import replace

from lab.traffic_research import compact_handoff, round_clock
from run_traffic_twohour import CONFIG, ROOT, research_settings, validate_research_settings
from astra_api.config import load_settings
from astra_api.errors import APIError
from astra_api.store import RequestStore
import prompts


class AstraRound15Tests(unittest.TestCase):
    def test_default_uses_astra_max_and_operator_config_not_fixed_historical_caps(self):
        settings = research_settings(CONFIG, offline=True)
        configured = load_settings(CONFIG, mode="mock")
        self.assertEqual((settings.model, settings.effort, settings.model_alias),
                         ("gpt-6.2-astra", "max", "astra-max"))
        self.assertEqual((settings.max_calls, settings.max_reserved_cost_microusd),
                         (configured.max_calls, configured.max_reserved_cost_microusd))
        self.assertEqual(settings.state_dir, ROOT / ".runtime/api-rsi-v1")
        self.assertEqual(settings.max_attempts_per_request, 1)

    def test_sol_and_deepseek_are_not_main_research_fallbacks(self):
        for name in ("api_traffic_sol_full.yaml", "api_traffic_deepseek.yaml"):
            path = ROOT / "configs" / name
            if path.exists():
                with self.assertRaisesRegex(ValueError, "no fallback"):
                    research_settings(path, offline=True)

    def test_alternate_ledgers_and_unsafe_request_policies_are_rejected(self):
        settings = research_settings(CONFIG, offline=True)
        for overrides in ({"state_dir": ROOT / ".runtime/new-ledger"},
                          {"max_budget_usd_per_call": "1"}, {"max_attempts_per_request": 2}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "shared ledger"):
                validate_research_settings(replace(settings, **overrides), offline=True)

    def test_future_authorized_caps_are_not_a_hardcoded_correctness_condition(self):
        settings = research_settings(CONFIG, offline=True)
        amended = replace(settings, max_calls=940, max_reserved_cost_microusd=1497000000)
        self.assertEqual(validate_research_settings(amended, offline=True), amended)

    def test_live_settings_read_effective_authorization_from_the_same_ledger(self):
        from types import SimpleNamespace
        settings = replace(load_settings(CONFIG, mode="mock"), backend="ducc_cli")
        with mock.patch("run_traffic_twohour.load_settings", return_value=settings), \
                mock.patch("run_traffic_twohour.RequestStore.open_existing",
                           return_value=SimpleNamespace(limits=(820, 1257000000))) as opened:
            effective = research_settings(CONFIG)
        opened.assert_called_once_with(ROOT / ".runtime/api-rsi-v1/ducc_cli/requests.sqlite3")
        self.assertEqual((effective.max_calls, effective.max_reserved_cost_microusd),
                         (820, 1257000000))

    def test_new_round_has_full_capacity_and_resume_cannot_renew_it(self):
        resources = {"decisions": 120, "max_seconds": 7200, "closing_reserve": 900,
                     "forward_budget": 160, "program_budget": 200,
                     "candidate_budget": 48, "evaluation_budget": 48}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "historical.sqlite3"
            store = RequestStore(path, max_attempts=713, max_reserved_units=1043000000)
            store.begin("old-timeout", "unchanged", 2000000)
            store.finish("old-timeout", error=APIError("upstream_timeout", "unknown",
                                                      delivery="unknown"))
            with store.transaction() as db:
                # Represent the real historical baseline without 700 test calls.
                db.execute("UPDATE budget SET attempts=700,units=1017000000 WHERE singleton=1")
                protected = {table: db.execute(f"SELECT * FROM {table}").fetchall()
                             for table in ("attempts", "requests")}
            allocation = store.authorize_round(
                "traffic-astra-15", calls=120, reserved_units=240000000,
                resources=resources, reason="test explicit authorization")
            self.assertEqual((allocation["attempt_ceiling"], allocation["reserved_ceiling"]),
                             (820, 1257000000))
            store.begin("traffic-astra-15-d0001", "new", 2000000)
            store.finish("traffic-astra-15-d0001", response={"ok": True})
            resumed = RequestStore.open_existing(path)
            self.assertEqual(resumed.authorize_round(
                "traffic-astra-15", calls=120, reserved_units=240000000,
                resources=resources, reason="restart is not new authorization"), allocation)
            self.assertEqual(resumed.snapshot()["attempts"], 701)
            self.assertEqual(resumed.limits, (820, 1257000000))
            with resumed.transaction() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM budget_authorizations").fetchone()[0], 1)
                for table, rows in protected.items():
                    self.assertEqual(db.execute(f"SELECT * FROM {table} LIMIT ?", (len(rows),)).fetchall(),
                                     rows)
            with self.assertRaisesRegex(APIError, "同轮恢复"):
                resumed.authorize_round(
                    "traffic-astra-15", calls=121, reserved_units=242000000,
                    resources=resources, reason="must not renew")
            with self.assertRaisesRegex(APIError, "同轮恢复"):
                resumed.authorize_round(
                    "traffic-astra-15", calls=120, reserved_units=240000000,
                    resources={**resources, "max_seconds": 14400}, reason="must not renew")
            with self.assertRaises(APIError):
                resumed.round_allocation("traffic-astra-16")

    def test_paid_path_rejects_an_astra_labelled_mock_backend(self):
        settings = research_settings(CONFIG, offline=True)
        with self.assertRaisesRegex(ValueError, "real ducc_cli"):
            validate_research_settings(settings)

    def test_launcher_requires_explicit_live_or_offline_before_detaching(self):
        import contextlib
        import io
        import sys
        import run_traffic_twohour
        for arguments in (["--single-round", "unstarted"],
                          ["--single-round", "unstarted", "--live", "--offline-acceptance"],
                          ["--live"]):
            with self.subTest(arguments=arguments), \
                    mock.patch.object(sys, "argv", ["runner", *arguments]), \
                    mock.patch("run_traffic_twohour.subprocess.Popen") as spawn, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_traffic_twohour.main()
            spawn.assert_not_called()

    def test_failure_principle_and_round14_sources_are_loaded(self):
        system = prompts.load("traffic_research_system")["text"]
        goal = prompts.load("traffic_astra_round15")["text"]
        self.assertIn("失败驱动的计算路径追踪与自主学习", system)
        self.assertIn("不机械回溯或修改所有上游层", system)
        for value in ("traffic-sol-14", "W085", "W086", "W087", "W088",
                      "P93", "P94", "CPU-only", "Validation"):
            self.assertIn(value, goal)
        self.assertNotIn("Sol满血Max是唯一", goal)

    def test_handoff_retains_exact_change_counts_without_old_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            changes = {"repaired_fn": 0, "broken_tp": 4, "new_fp": 0, "removed_fp": 0}
            (root / "status.json").write_text(json.dumps({
                "state": "blocked", "pending": False, "knowledge": [],
                "evaluations": [{"version": "W086", "object_feedback":
                                 {**changes, "huge_details": "x" * 10000}}],
                "messages": ["must not inherit"],
            }))
            result = compact_handoff(root)
            self.assertEqual(result["evaluations"][0]["object_changes"], changes)
            self.assertNotIn("messages", result)
            self.assertNotIn("huge_details", json.dumps(result))

    def test_resume_preserves_original_wallclock_and_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with mock.patch("lab.traffic_research.time.time", return_value=1000):
                first = round_clock(root, seconds=7200, reserve=900)
            with mock.patch("lab.traffic_research.time.time", return_value=4000):
                self.assertEqual(round_clock(root, seconds=7200, reserve=900), first)
            with self.assertRaisesRegex(ValueError, "changed"):
                round_clock(root, seconds=14400, reserve=900)

    def test_legacy_session_does_not_receive_a_fresh_clock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "session.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Legacy"):
                round_clock(root, seconds=7200, reserve=900)

    def test_handoff_retains_saved_program_and_observation_references(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "status.json").write_text(json.dumps({
                "state": "blocked", "pending": False, "knowledge": [], "evaluations": []}))
            def saved(name, value):
                return {"name": name, "status": "done",
                        "content": json.dumps({"ok": True, "observation": value})}
            (root / "session.json").write_text(json.dumps({"tools": {
                "p94": saved("register_data_program", {"id": 94, "source_available": True,
                                                       "status": "unverified"}),
                "o70": saved("record_observation", {"id": 70, "version": "W088",
                                                    "label": "actual response", "evidence": ["program:94"]}),
            }, "messages": ["not inherited"]}))
            result = compact_handoff(root)
            self.assertEqual(result["programs"][0]["id"], 94)
            self.assertEqual(result["observations"][0]["id"], 70)
            self.assertNotIn("messages", result)


if __name__ == "__main__":
    unittest.main()
