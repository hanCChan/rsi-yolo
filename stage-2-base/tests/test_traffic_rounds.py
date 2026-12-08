"""Focused safety checks for the existing traffic runner's round continuation."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from astra_api import APIError
from astra_api.store import RequestStore
from experience.data_programs import DataProgramStore
from lab.traffic_research import compact_handoff


class TrafficRoundTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("RSI_ZERO_PAID_ENTRY") == "1",
                         "Opt-in real GPU initialization, no inference/API")
    def test_real_cli_fresh_and_resume_zero_paid(self):
        import sys
        import sqlite3
        from types import SimpleNamespace
        import torch
        from kernel.common import atomic_json, read_json, sha256_file
        from lab.traffic_research import ROOT
        import run_research_smoke
        self.assertTrue(torch.cuda.is_available(), "No CPU fallback")
        session_id = "traffic-zero-paid-init-20261207-v8"
        run_root = ROOT / "traffic-research" / session_id
        self.assertFalse(run_root.exists(), "Never overwrite previous acceptance artifacts")
        ledger = ROOT / ".runtime/api-rsi-v1/ducc_cli/requests.sqlite3"

        def ledger_snapshot():
            with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
                return [list(row) for row in db.execute("SELECT * FROM budget").fetchall()]

        protected = {
            str(path): sha256_file(path)
            for path in (ROOT / "traffic-research").rglob("*")
            if path.is_file() and path.suffix in {".json", ".jsonl", ".sqlite3", ".pt"}
        }
        protected[str(ledger)] = sha256_file(ledger)
        before = ledger_snapshot()
        wire = []
        versions = ("W037", "W078", "W084", "W074")

        class Client:
            def __init__(self, settings):
                self.settings = SimpleNamespace(
                    backend="offline_acceptance", max_budget_usd_per_call=0,
                    contract=lambda: {"backend": "offline_acceptance", "script": "feedback-v1"})
                self.store = SimpleNamespace(snapshot=lambda: {
                    "max_attempts": 100, "attempts": 0,
                    "max_reserved_units": 0, "reserved_units": 0,
                    "accounting": "deterministic-only; not the paid ledger"})

            def chat(self, messages, *, request_id, tools):
                self_outer.assertTrue((run_root / "prompt-manifest.json").is_file())
                manifest = read_json(run_root / "prompt-manifest.json", max_bytes=32 * 1024**2)
                self_outer.assertEqual(tools, manifest["tools"])
                self_outer.assertEqual(messages[0], manifest["system"])
                wire.append({"request_id": request_id, "messages": messages, "tools": tools})
                calls = []
                for version in versions:
                    for name, arguments in (
                        ("prediction_status", {"version": version}),
                        ("list_cases", {"version": version, "change": "repaired_fn", "limit": 2}),
                        ("read_case", {"case_id": f"paired:{version}:0"})):
                        calls.append({"id": f"call_{request_id}_{len(calls)}", "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(arguments)}})
                for name, arguments in (
                    ("list_cases", {"version": "W999", "change": "repaired_fn"}),
                    ("read_case", {"version": "W084", "case_id": "paired:W074:0"})):
                    calls.append({"id": f"call_{request_id}_{len(calls)}", "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(arguments)}})
                return {"choices": [{"message": {"role": "assistant", "content": None,
                                                 "tool_calls": calls}}],
                        "usage": {}, "rsi": {"mode": "offline_acceptance", "total_cost_usd": 0}}

        self_outer = self
        argv = [
            str(ROOT / "run_research_smoke.py"), "--session-id", session_id,
            "--asset-session", "traffic-w000-01", "--inherit-from", "traffic-learning-09",
            "--stage1-setup", str(ROOT.parent / "stage-1/business-traffic-w000-gpubound/setup.json"),
            "--research-set-setup", str(ROOT / "splits/traffic-research-1024-v1/manifest.json"),
            "--api-config", str(ROOT / "configs/api_traffic_learning_09.yaml"),
            "--goal-file", str(ROOT / "prompts/traffic_mechanism_round.md"),
            "--decisions", "2", "--steps", "1", "--max-seconds", "7200",
            "--focused-round", "--open-layer-exploration", "--device", "cuda:3",
        ]
        for expected in (1, 2):
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch("lab.traffic_research.AstraClient",
                               side_effect=AssertionError("Paid client forbidden")), \
                    mock.patch("adapters.yolo26.Yolo26Adapter.evaluate",
                               side_effect=AssertionError("Inference forbidden")):
                run_research_smoke.main(client_factory=Client)
            state = read_json(run_root / "session.json", max_bytes=32 * 1024**2)
            self.assertEqual(state["decisions"], expected)
            self.assertIsNone(state["pending"])
        counts = {}
        inherited = read_json(run_root / "workspace/evidence/inherited-evaluations.json",
                              max_bytes=32 * 1024**2)
        for version, wanted in zip(versions, ((19, 4, 12, 6), (19, 4, 5, 2),
                                             (6, 0, 4, 2), (6, 0, 4, 2))):
            feedback = inherited[version]["object_feedback"]
            counts[version] = [feedback[key] for key in
                               ("repaired_fn", "broken_tp", "new_fp", "removed_fp")]
            self.assertEqual(tuple(counts[version]), wanted)
        tool_messages = [json.loads(m["content"]) for m in state["messages"] if m["role"] == "tool"]
        self.assertEqual(sum(not row["ok"] for row in tool_messages), 4)
        self.assertEqual(ledger_snapshot(), before)
        changed = [path for path, digest in protected.items() if sha256_file(path) != digest]
        self.assertEqual(changed, [])
        status = read_json(run_root / "status.json", max_bytes=32 * 1024**2)
        self.assertEqual(status["actual_gpu_forward_calls"], 0)
        self.assertEqual(status["evaluations"], [])
        self.assertEqual(status["api_cost_usd"], 0)
        for path, digest in read_json(run_root / "prompt-manifest.json",
                                     max_bytes=32 * 1024**2)["sources"].items():
            self.assertEqual(sha256_file(path), digest)
        # Corruption is rejected before the client, without mutating saved artifacts.
        original_read = read_json
        def altered_manifest(path, **kwargs):
            value = original_read(path, **kwargs)
            if Path(path).name == "prompt-manifest.json":
                value["system_sha256"] = "0" * 64
            return value
        with mock.patch.object(sys, "argv", argv), \
                mock.patch("lab.traffic_research.read_json", side_effect=altered_manifest):
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                run_research_smoke.main(client_factory=Client)
        self.assertEqual(len(wire), 2)
        self.assertEqual(ledger_snapshot(), before)
        self.assertEqual([path for path, digest in protected.items()
                          if sha256_file(path) != digest], [])
        atomic_json(run_root / "zero-paid-acceptance.json", {
            "fresh_resume_decisions": [1, 2], "counts": counts,
            "wire_requests": wire, "protected_files": len(protected),
            "protected_files_unchanged": True, "ledger_before": before,
            "ledger_after": ledger_snapshot(), "paid_calls": 0, "inference_calls": 0,
            "activation": False}, create=True)

    def test_incomplete_learning_does_not_trigger_validation_inference(self):
        from run_traffic_continuous import host_method_validation
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "dataset.json"
            dataset.write_text("{}")
            with mock.patch("adapters.yolo26.Yolo26Adapter") as adapter:
                result = host_method_validation(
                    root, root, {"research_coverage": {"requirements": {"solve_images": 64},
                               "complete": False, "missing": {"solve_images": 4}}},
                    dataset, "cuda:3")
                self.assertEqual(result["state"], "research_learning_incomplete")
                self.assertEqual(result["validation_evaluations"], 0)
                adapter.assert_not_called()

    def test_explicit_amendment_preserves_used_budget_and_replays(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requests.sqlite3"
            store = RequestStore(path, max_attempts=500, max_reserved_units=500000000)
            store.begin("old-request", "digest", 1000000)
            response = {"rsi": {"upstream_verified": True}}
            store.finish("old-request", response=response)
            store.authorize_budget(
                max_attempts=500, max_reserved_units=700000000, reason="explicit user approval")
            state = store.snapshot()
            self.assertEqual((state["attempts"], state["reserved_units"]), (1, 1000000))
            self.assertEqual(store.peek("old-request", "digest"), response)
            with self.assertRaises(APIError):
                RequestStore(path, max_attempts=500, max_reserved_units=500000000)
            restored = RequestStore(path, max_attempts=500, max_reserved_units=700000000)
            self.assertEqual(restored.snapshot(), state)

    def test_source_is_preserved_from_the_host_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            job = root / "sandbox/jobs/p-abc"
            (job / "out").mkdir(parents=True)
            archive = root / "sandbox/programs"
            archive.mkdir()
            code = b"print('Astra source')\n"
            digest = hashlib.sha256(code).hexdigest()
            (archive / (digest + ".py")).write_bytes(code)
            (job / "job.json").write_text(json.dumps({"program_sha256": digest}))
            (job / "out/result.json").write_text("{}")
            store = DataProgramStore(root / "programs.sqlite3")
            result = store.register(job_dir=job, name="real-program")
            self.assertTrue(result["source_available"])
            source = store.artifact_path(result["id"], "_source.py")
            self.assertEqual(source.read_bytes(), code)
            source.chmod(0o600)
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                store.artifact_path(result["id"], "_source.py")

    def test_round_handoff_excludes_old_transcript(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "status.json").write_text(json.dumps({
                "state": "decision_budget_finished", "pending": False,
                "knowledge": [{"statement": "measured rule"}],
                "evaluations": [{"version": "W001", "business": {
                    "tp": 1, "confidence": {"huge": "histogram"}}}],
                "messages": ["old huge conversation"],
            }))
            handoff = compact_handoff(root)
            self.assertNotIn("messages", handoff)
            self.assertEqual(handoff["evaluations"][0]["business"], {"tp": 1})
            self.assertNotIn("confidence", handoff["evaluations"][0]["business"])

    def test_handoff_does_not_inherit_per_class_details(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "status.json").write_text(json.dumps({
                "state": "round_success_budget_finished", "pending": False,
                "knowledge": [], "evaluations": [
                    {"version": f"W{i:03d}", "business": {"tp": 285,
                     "per_class": [{"nested": "x" * 10000}] * 20}}
                    for i in range(15)],
            }))
            handoff = compact_handoff(root)
            self.assertLess(len(json.dumps(handoff).encode()), 12000)
            self.assertNotIn("per_class", json.dumps(handoff))

    def test_unknown_running_handoff_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "status.json").write_text(json.dumps({"state": "running", "pending": False}))
            with self.assertRaises(ValueError):
                compact_handoff(root)


if __name__ == "__main__":
    unittest.main()
