"""Full action/observation loop over the real workspace tools, offline model."""

import tempfile
from pathlib import Path
import unittest

from agent.session import ResearchSession
from astra_api import AstraClient
from astra_api.config import load_settings
from astra_api.store import RequestStore
from lab.workspace import ResearchWorkspace
from fakes import FakeAdapter, ScriptedBackend


class ResearchLoopTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.adapter = FakeAdapter(self.root)
        self.workspace = ResearchWorkspace(self.adapter, root=self.root / "lab",
                                           images=self.adapter.images)
        self.client = AstraClient(
            load_settings(mode="mock", environ={}),
            backend=ScriptedBackend([
                {"content": None, "tool_calls": [{"name": "inspect_model", "arguments": {}}]},
                {"content": None, "tool_calls": [{"name": "tensor_info", "arguments": {
                    "version": "W000", "name": "param:layer.weight"}}]},
                {"content": None, "tool_calls": [{"name": "propose_scaled_tensor", "arguments": {
                    "parent": "W000", "name": "param:layer.weight", "factor": 2.0}}]},
                {"content": None, "tool_calls": [{"name": "evaluate_candidate", "arguments": {
                    "version": "W001", "limit": 2}}]},
                {"content": "W001 evaluated; the observation is the evidence.", "tool_calls": []},
            ]),
            store=RequestStore(self.root / "requests.db", max_attempts=20,
                               max_reserved_units=20000000),
        )

    def tearDown(self):
        self.directory.cleanup()

    def test_real_tools_execute_and_feed_back(self):
        session = ResearchSession(
            self.root / "session.json", self.client, session_id="loop",
            messages=[{"role": "user", "content": "Offline wiring test only."}],
            tools=self.workspace.tools(), max_decisions=6,
        )
        observations = []
        for _ in range(5):
            result = session.advance()
            if result["message"] is None:
                continue
            calls = result["message"].get("tool_calls", [])
            if calls:
                observations.append(calls[0]["function"]["name"])
            elif result["message"].get("content"):
                final = result["message"]["content"]
        self.assertEqual(observations, ["inspect_model", "tensor_info",
                                        "propose_scaled_tensor", "evaluate_candidate"])
        self.assertIn("observation is the evidence", final)
        state = session.snapshot()
        self.assertEqual(state["decisions"], 5)
        tool_messages = [message for message in state["messages"] if message["role"] == "tool"]
        self.assertEqual(len(tool_messages), 4)
        self.assertTrue(all('"ok":true' in message["content"] for message in tool_messages))
        self.assertTrue((self.adapter.registry_root / "versions" / "W001").is_dir())


if __name__ == "__main__":
    unittest.main()
