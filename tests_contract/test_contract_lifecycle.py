"""r8: warm sessions closed at the end of each lease and warm processes recycled, on the real launcher and Vibe 2.24.5
against the fake (brief criteria 1 to 4, tests L6 and L7)."""
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import fake_mistral
import warm_session
from test_contract_wire import VibeContractCase

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
LEASE_LIMIT = 30.0
EXIT_LIMIT = 5.0
CONFIG = """enable_update_checks = false
api_timeout = 5.0
api_retry_max_elapsed_time = 2.0
vibe_base_url = "{base}"
vibe_code_sessions_base_url = "{base}"

[[providers]]
name = "mistral"
api_base = "{base}/v1"
api_key_env_var = "MISTRAL_API_KEY"
backend = "mistral"
browser_auth_base_url = "{base}"
browser_auth_api_base_url = "{base}"
"""


def end_process(proc):
    """Close stdin, terminate, wait 2 s, kill: no launcher outlives its test."""
    try:
        proc.stdin.close()
    except OSError:
        pass
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class Owner:
    """What warm_session.Worker needs from its owner: the real launcher started with VibeContractCase's environment.

    `_release_process` only records the process: the launcher must end by itself once Worker.close() closes its stdin.
    """

    label = "Mistral Vibe ACP"

    def __init__(self, case, env, cwd):
        self.case = case
        self.env = env
        self._acp_cwd = str(cwd)
        self.spawned = []
        self.released = []

    def _spawn(self):
        proc = subprocess.Popen([str(ROOT / "vibe-acp-local"), "--hermes-native"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                errors="replace", bufsize=1, cwd=self._acp_cwd, env=self.env)
        self.spawned.append(proc)
        self.case.addCleanup(end_process, proc)
        return proc

    def _release_process(self, proc):
        self.released.append(proc)

    def early_exit_error(self, text):
        return None

    def _request_error(self, method, err):
        message = err.get("message") if isinstance(err, dict) else None
        return f"{self.label} {method} failed: {message or err}"


class ContractLifecycleTest(VibeContractCase):
    """L6 and L7: warm_session.Pool drives the real launcher."""

    def make_owner(self):
        """The fake, temp HOME and VIBE_HOME with the test key and the fake's config, and an Owner for the pool."""
        self.fake = fake_mistral.FakeMistral("text")
        self.addCleanup(self.fake.stop)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        vibe_home = self.tmp / "vibe-home"
        tools = self.tmp / "tools"
        home = self.tmp / "home"
        self.cwd = self.tmp / "cwd"
        for folder in (vibe_home, tools, home, self.cwd):
            folder.mkdir()
        (vibe_home / ".env").write_text(f"MISTRAL_API_KEY={KEY}\n", encoding="utf-8")
        (vibe_home / "config.toml").write_text(CONFIG.format(base=self.fake.base_url), encoding="utf-8")
        (tools / "mistral-vibe").symlink_to(sys.prefix)
        env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "VIBE_HOME": str(vibe_home),
               "VIBE_TEST_DISABLE_KEYRING": "1", "MISTRAL_ACP_VIBE_TOOL_DIR": str(tools)}
        return Owner(self, env, self.cwd)

    def make_pool(self, **options):
        pool = warm_session.Pool(**options)
        self.addCleanup(pool.close)
        return pool

    def lease(self, pool, owner):
        return pool.lease("key", lambda: warm_session.Worker(owner), time.monotonic() + LEASE_LIMIT, None)

    def ask(self, worker):
        """One _hermes/v1/complete on the lease's session; the fake answers OK."""
        result = worker.request("_hermes/v1/complete", {
            "sessionId": worker.session["sessionId"], "model": None,
            "messages": [{"role": "user", "content": "Reply with OK."}], "tools": [], "toolChoice": None,
            "stream": False}, deadline=time.monotonic() + LEASE_LIMIT)
        self.assertEqual(result["message"]["content"], "OK")

    def test_pool_closes_each_session(self):
        owner = self.make_owner()
        pool = self.make_pool(limit=1)
        sessions = []
        pids = []
        after = []
        for _ in range(20):
            with self.lease(pool, owner) as worker:
                sessions.append(worker.session["sessionId"])
                pids.append(worker.proc.pid)
                self.ask(worker)
            after.append(worker.session)
        self.assertEqual(len(set(sessions)), 20)
        self.assertEqual(len(owner.spawned), 1)
        self.assertEqual(set(pids), {owner.spawned[0].pid})
        self.assertEqual(len(self.fake.completion_posts()), 20)
        with self.lease(pool, owner) as worker:
            self.assertEqual(worker.proc.pid, pids[0])
            for closed in (sessions[0], sessions[-1]):
                with self.assertRaises(RuntimeError) as caught:
                    worker.request("session/close", {"sessionId": closed}, deadline=time.monotonic() + LEASE_LIMIT)
                self.assertTrue(str(caught.exception).endswith(f"Session not found: {closed}"), str(caught.exception))
        self.assertEqual(after, [None] * 20)
        self.assertEqual(owner.released, [])
        self.assertIsNone(owner.spawned[0].poll())

    def test_recycle_starts_a_new_process(self):
        owner = self.make_owner()
        pool = self.make_pool(limit=1, max_leases=2)
        pids = []
        for _ in range(3):
            with self.lease(pool, owner) as worker:
                pids.append(worker.proc.pid)
                self.ask(worker)
        p1, p2 = owner.spawned
        self.assertEqual(pids, [p1.pid, p1.pid, p2.pid])
        self.assertNotEqual(p1.pid, p2.pid)
        self.assertEqual(owner.released, [p1])
        self.assertEqual(p1.wait(EXIT_LIMIT), 0)
        self.assertIsNone(p2.poll())
        self.assertEqual(len(self.fake.completion_posts()), 3)


if __name__ == "__main__":
    unittest.main()
