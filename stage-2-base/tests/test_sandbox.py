"""Real namespace/chroot tests. Skipped unless the process has root privileges."""

import os
from pathlib import Path
import tempfile
import unittest

import torch

from kernel import state
from lab.sandbox import LabSandbox, SandboxError


@unittest.skipUnless(os.geteuid() == 0, "namespace sandbox requires root")
class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.sandbox = LabSandbox(self.root / "sandbox", timeout=30)
        self.state_file = self.root / "state.npz"
        state.save_archive(self.state_file, {
            "param:w": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        })

    def tearDown(self):
        self.directory.cleanup()

    def stage(self, job, checkpoint=None):
        return self.sandbox.stage(job, state_file=self.state_file, inputs={},
                                  checkpoint=checkpoint)

    def test_uid_network_readonly_and_output(self):
        job = "probe-" + os.urandom(4).hex()
        self.stage(job)
        program = """
import os, socket, sys
sys.path.insert(0, "/research")
from lab_api import load_state, save_replacements
print("uid", os.getuid())
try:
    socket.create_connection(("1.1.1.1", 80), timeout=1)
    print("NETWORK_OPEN")
except OSError:
    print("NETWORK_BLOCKED")
print("stage1_visible", os.path.exists("/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-1/run_baseline.py"))
print("shadow_visible", os.path.exists("/etc/shadow"))
try:
    open("/usr/probe-write", "w").write("x")
    print("USR_WRITABLE")
except OSError:
    print("USR_READONLY")
loaded = load_state()
print("keys", sorted(loaded))
save_replacements({"param:w": loaded["param:w"] * 2})
print("OUT_WRITTEN")
"""
        result = self.sandbox.run(job, program, timeout=30)
        self.assertEqual(result.exit_code, 0, result.stdout)
        self.assertFalse(result.timed_out)
        self.assertIn("NETWORK_BLOCKED", result.stdout)
        self.assertIn("stage1_visible False", result.stdout)
        self.assertIn("shadow_visible False", result.stdout)
        self.assertIn("USR_READONLY", result.stdout)
        self.assertIn("OUT_WRITTEN", result.stdout)
        self.assertNotIn("uid 0", result.stdout)
        output = Path(result.out_dir) / "replacements.npz"
        self.assertTrue(output.is_file())
        loaded = state.load_archive(output)
        self.assertTrue(torch.equal(loaded["param:w"], torch.arange(6, dtype=torch.float32).reshape(2, 3) * 2))

    def test_timeout_kills_the_namespace(self):
        job = "timeout-" + os.urandom(4).hex()
        self.stage(job)
        result = self.sandbox.run(job, "import time\ntime.sleep(30)\n", timeout=1)
        self.assertTrue(result.timed_out)
        self.assertNotEqual(result.exit_code, 0)

    def test_symlink_output_is_refused(self):
        job = "symlink-" + os.urandom(4).hex()
        self.stage(job)
        program = """
import os
os.symlink("/etc/shadow", "/out/leak")
"""
        with self.assertRaises(SandboxError):
            self.sandbox.run(job, program, timeout=10)

    def test_program_size_limit(self):
        job = "large-" + os.urandom(4).hex()
        self.stage(job)
        with self.assertRaises(SandboxError):
            self.sandbox.run(job, "x = 1\n" * 20000, timeout=10)


if __name__ == "__main__":
    unittest.main()
