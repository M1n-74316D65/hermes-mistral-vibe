"""r7: --sign-in and the environment allowlist on the real launcher and Vibe 3.2.7 against the fake (brief
criteria 2 and 4 to 11, tests V10 to V12, and the fake's sign-in routes)."""
import datetime
import http.client
import json
import os
import queue
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import fake_mistral
from test_contract_wire import VibeContractCase

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
OTHER = "KEYMARK-other-provider-key"
PYTHON_PREFIX = "OK   vibe-python: "
SIGNED_IN = "OK   sign-in: authenticated (vibe_home_env_file)"
SIGN_IN_REQUESTS = [("POST", "/vibe/sign-in"), ("GET", "/vibe/sign-in/p1/status"), ("GET", "/vibe/sign-in/p1/status"),
                    ("POST", "/vibe/sign-in/p1/exchange")]
# Vibe 3.2.7 ends a completed legacy browser sign-in with one more request (measured).
SIGN_IN_REQUESTS_COMPLETED = [*SIGN_IN_REQUESTS, ("GET", "/api/vibe/whoami")]
EXPIRES_LINE = re.compile(r"INFO sign-in-expires: (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{6})?)Z")
EXPIRES_AT = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{6})?)Z")
MARKERS = {"OPENAI_API_KEY": OTHER, "ANTHROPIC_API_KEY": OTHER, "MISTRAL_HERMES_API_KEY": OTHER,
           "AWS_SECRET_ACCESS_KEY": OTHER, "OPENROUTER_API_KEY": OTHER}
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

[[models]]
name = "devstral-small-latest"
provider = "mistral"
alias = "devstral-small"
"""


def utc(text):
    """The UTC time of an ISO text captured by EXPIRES_LINE or EXPIRES_AT (without its Z)."""
    return datetime.datetime.fromisoformat(text).replace(tzinfo=datetime.timezone.utc)


class SignInContractCase(VibeContractCase):
    """Helpers: run `vibe-acp-local --sign-in` to its end, or start the launcher with extra variables. No tests."""

    def make_home(self, fake, with_key):
        """Temp folders and the launcher's environment; VIBE_HOME holds the config, and the key only if asked."""
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.vibe_home = self.tmp / "vibe-home"
        self.tools = self.tmp / "tools"
        home = self.tmp / "home"
        self.cwd = self.tmp / "cwd"
        for folder in (self.vibe_home, self.tools, home, self.cwd):
            folder.mkdir()
        if with_key:
            (self.vibe_home / ".env").write_text(f"MISTRAL_API_KEY={KEY}\n", encoding="utf-8")
        (self.vibe_home / "config.toml").write_text(CONFIG.format(base=fake.base_url), encoding="utf-8")
        (self.tools / "mistral-vibe").symlink_to(sys.prefix)
        return {"HOME": str(home), "PATH": "/usr/bin:/bin", "VIBE_HOME": str(self.vibe_home),
                "VIBE_TEST_DISABLE_KEYRING": "1", "MISTRAL_ACP_VIBE_TOOL_DIR": str(self.tools)}

    def sign_in(self, outcome, extra_env=None):
        """`vibe-acp-local --sign-in` against a fake whose sign-in ends with `outcome`; return (result, start time)."""
        self.fake = fake_mistral.FakeMistral("text", sign_in=outcome, sign_in_key=KEY)
        self.addCleanup(self.fake.stop)
        env = {**self.make_home(self.fake, with_key=False), **(extra_env or {})}
        started = datetime.datetime.now(datetime.timezone.utc)
        result = subprocess.run([str(ROOT / "vibe-acp-local"), "--sign-in"], cwd=self.cwd, env=env,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        return result, started

    def assert_sign_in_report(self, result, started, last):
        """The eight report lines: the two launcher checks, the three doctor checks, the two INFO lines, `last`."""
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 8)
        self.assertEqual(lines[0], f"check uv-tool-dir: {self.tools} (MISTRAL_ACP_VIBE_TOOL_DIR)")
        self.assertEqual(lines[1], f"check vibe-home: {self.vibe_home} (VIBE_HOME)")
        self.assertTrue(lines[2].startswith(PYTHON_PREFIX))
        self.assertEqual(os.path.realpath(lines[2][len(PYTHON_PREFIX):]), os.path.realpath(sys.executable))
        self.assertEqual(lines[3:6], ["OK   vibe-version: 3.2.8 (validated)", "OK   internals: 34 of 34 present",
                                      f"INFO sign-in-url: {self.fake.base_url}/vibe/sign-in/p1?challenge=abc"])
        match = EXPIRES_LINE.fullmatch(lines[6])
        self.assertIsNotNone(match)
        self.assertGreaterEqual(utc(match.group(1)), started + datetime.timedelta(minutes=9))
        self.assertLessEqual(utc(match.group(1)), started + datetime.timedelta(minutes=11))
        self.assertEqual(lines[7], last)
        self.assertTrue(result.stdout.endswith("\n"))
        self.assertEqual(result.stderr, "")
        self.assertNotIn(KEY, result.stdout + result.stderr)

    def routes(self):
        return [(entry["method"], entry["path"]) for entry in self.fake.snapshot()]

    def start_launcher(self, args, extra_env):
        """VibeContractCase.start("text") with launcher arguments and extra environment variables."""
        self.fake = fake_mistral.FakeMistral("text")
        self.addCleanup(self.fake.stop)
        env = {**self.make_home(self.fake, with_key=True), **extra_env}
        self.stderr_file = open(self.tmp / "vibe-stderr.log", "wb")
        self.addCleanup(self.stderr_file.close)
        self.proc = subprocess.Popen([str(ROOT / "vibe-acp-local"), *args], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.stderr_file, cwd=self.cwd, env=env)
        self.deadline = time.monotonic() + 60.0
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.read_stdout, daemon=True)
        self.reader.start()
        self.addCleanup(self.stop_vibe)
        self.next_id = 0
        self.notifications = []

    def open_session_with(self, args, extra_env):
        """initialize and session/new on a launcher started with extra variables; return the session/new answer."""
        self.start_launcher(args, extra_env)
        answer, _ = self.call("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                             "clientInfo": {"name": "contract-test", "version": "0"}})
        self.assertIn("result", answer)
        answer, _ = self.call("session/new", {"cwd": str(self.cwd), "mcpServers": []})
        self.session_id = (answer.get("result") or {}).get("sessionId")
        self.assertIsInstance(self.session_id, str)
        return answer

    def model_option(self, answer):
        options = [option for option in answer["result"]["configOptions"] if option.get("id") == "model"]
        self.assertEqual(len(options), 1)
        return options[0]


class ContractSignInTest(SignInContractCase):
    """V10 to V12: the real launcher's --sign-in mode and the environment allowlist, against the fake."""

    def test_sign_in_completes(self):
        result, started = self.sign_in("completed")
        self.assertEqual(result.returncode, 0)
        self.assert_sign_in_report(result, started, SIGNED_IN)
        env_file = self.vibe_home / ".env"
        self.assertTrue(env_file.is_file())
        self.assertEqual(stat.S_IMODE(env_file.stat().st_mode), 0o600)
        text = env_file.read_text(encoding="utf-8")
        self.assertIn(KEY, text)
        self.assertEqual(len(text.splitlines()), 1)
        self.assertEqual(self.routes(), SIGN_IN_REQUESTS_COMPLETED)
        recorded = self.fake.snapshot()
        self.assertEqual(sorted(recorded[0]["json"]), ["code_challenge", "code_challenge_method"])
        self.assertEqual(sorted(recorded[3]["json"]), ["code_verifier", "exchange_token"])
        self.assertEqual(recorded[3]["json"]["exchange_token"], "xtok")

    def test_sign_in_denied_and_expired(self):
        for outcome, last in (("denied", "FAIL sign-in: denied"), ("expired", "FAIL sign-in: expired")):
            with self.subTest(outcome=outcome):
                result, started = self.sign_in(outcome)
                self.assertEqual(result.returncode, 1)
                self.assert_sign_in_report(result, started, last)
                self.assertFalse((self.vibe_home / ".env").exists())
                self.assertEqual(self.routes(), SIGN_IN_REQUESTS[:3])

    def test_sign_in_child_gets_the_allowlist(self):
        result, started = self.sign_in("completed", {**MARKERS, "MISTRAL_API_KEY": OTHER, "DEBUG_MODE": "1",
                                                     "VIBE_ACTIVE_MODEL": "devstral-small"})
        self.assertEqual(result.returncode, 0)
        self.assert_sign_in_report(result, started, SIGNED_IN)
        self.assertNotIn(OTHER, result.stdout)
        text = (self.vibe_home / ".env").read_text(encoding="utf-8")
        self.assertIn(KEY, text)
        self.assertNotIn(OTHER, text)
        self.assertEqual(self.routes(), SIGN_IN_REQUESTS_COMPLETED)
        self.assertNotIn(OTHER, json.dumps(self.fake.snapshot()))

    def test_markers_do_not_change_vibe(self):
        extra = {**MARKERS, "VIBE_ACTIVE_MODEL": "devstral-small", "vibe_active_model": "devstral-small"}
        answer = self.open_session_with(["--hermes-native"], extra)
        option = self.model_option(answer)
        self.assertIn("devstral-small", [item.get("value") for item in option["options"]])
        self.assertEqual(option["currentValue"], "mistral-large-4-0")
        answer, _, _ = self.complete(False)
        self.assertEqual(answer["result"]["model"], "mistral-large-4-0")
        posts = self.fake.completion_posts()
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0]["json"]["model"], "mistral-large-4-0")
        self.wait_for_managed_config()
        self.assertNotIn(OTHER, json.dumps(self.fake.snapshot()))

    def test_markers_do_not_change_vibe_stock(self):
        extra = {**MARKERS, "VIBE_ACTIVE_MODEL": "devstral-small", "vibe_active_model": "devstral-small"}
        answer = self.open_session_with([], extra)
        option = self.model_option(answer)
        self.assertIn("devstral-small", [item.get("value") for item in option["options"]])
        self.assertEqual(option["currentValue"], "mistral-large-4-0")
        self.wait_for_managed_config()
        self.assertNotIn(OTHER, json.dumps(self.fake.snapshot()))


class FakeSignInRoutesTest(unittest.TestCase):
    """The fake's sign-in routes alone, over http.client, with no Vibe process (criterion 11)."""

    def serve(self, **options):
        fake = fake_mistral.FakeMistral("text", **options)
        self.addCleanup(fake.stop)
        return fake

    def request(self, fake, method, path, body=None):
        """One request; return (status, content type, decoded JSON body)."""
        connection = http.client.HTTPConnection("127.0.0.1", fake.port, timeout=10)
        self.addCleanup(connection.close)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
        response = connection.getresponse()
        return response.status, response.getheader("content-type"), json.loads(response.read())

    def test_constants(self):
        self.assertEqual(fake_mistral.SIGN_IN_PATH, "/vibe/sign-in")
        self.assertEqual(fake_mistral.SIGN_IN_STATUS_PATH, "/vibe/sign-in/p1/status")
        self.assertEqual(fake_mistral.SIGN_IN_EXCHANGE_PATH, "/vibe/sign-in/p1/exchange")
        self.assertEqual(fake_mistral.SIGN_IN_OUTCOMES, ("completed", "denied", "expired"))

    def test_routes_answer_404_without_sign_in(self):
        fake = self.serve()
        self.assertIsNone(fake.sign_in)
        self.assertIsNone(fake.sign_in_key)
        self.assertEqual(fake.sign_in_polls, 0)
        calls = (("POST", fake_mistral.SIGN_IN_PATH, {"code_challenge": "c"}),
                 ("GET", fake_mistral.SIGN_IN_STATUS_PATH, None),
                 ("POST", fake_mistral.SIGN_IN_EXCHANGE_PATH, {"exchange_token": "xtok"}))
        for method, path, body in calls:
            with self.subTest(method=method, path=path):
                self.assertEqual(self.request(fake, method, path, body),
                                 (404, "application/json", fake_mistral.NOT_FOUND_BODY))
        self.assertEqual([(entry["method"], entry["path"]) for entry in fake.snapshot()],
                         [(method, path) for method, path, _ in calls])
        status, _, body = self.request(fake, "POST", fake_mistral.COMPLETIONS_PATH,
                                       {"model": "m", "stream": False, "messages": []})
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "OK")

    def test_sign_in_start_body(self):
        fake = self.serve(sign_in="completed", sign_in_key=KEY)
        before = datetime.datetime.now(datetime.timezone.utc)
        status, ctype, body = self.request(fake, "POST", fake_mistral.SIGN_IN_PATH,
                                           {"code_challenge": "c", "code_challenge_method": "S256"})
        after = datetime.datetime.now(datetime.timezone.utc)
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "application/json")
        self.assertEqual(sorted(body), ["expires_at", "poll_url", "process_id", "sign_in_url"])
        self.assertEqual(body["process_id"], "p1")
        self.assertEqual(body["sign_in_url"], f"{fake.base_url}/vibe/sign-in/p1?challenge=abc")
        self.assertEqual(body["poll_url"], f"{fake.base_url}/vibe/sign-in/p1/status")
        match = EXPIRES_AT.fullmatch(body["expires_at"])
        self.assertIsNotNone(match)
        self.assertGreaterEqual(utc(match.group(1)),
                                before + datetime.timedelta(minutes=10) - datetime.timedelta(seconds=1))
        self.assertLessEqual(utc(match.group(1)),
                             after + datetime.timedelta(minutes=10) + datetime.timedelta(seconds=1))
        recorded = fake.snapshot()
        self.assertEqual(len(recorded), 1)
        self.assertEqual((recorded[0]["method"], recorded[0]["path"]), ("POST", fake_mistral.SIGN_IN_PATH))
        self.assertEqual(recorded[0]["json"], {"code_challenge": "c", "code_challenge_method": "S256"})

    def test_poll_outcomes(self):
        cases = (
            ("completed", [(200, {"status": "pending"}),
                           (200, {"status": "completed", "exchange_token": "xtok"}),
                           (200, {"status": "completed", "exchange_token": "xtok"})]),
            ("denied", [(200, {"status": "pending"}),
                        (200, {"status": "denied", "message": "nope"}),
                        (200, {"status": "denied", "message": "nope"})]),
            ("expired", [(200, {"status": "pending"}),
                         (410, {"detail": "gone"}),
                         (410, {"detail": "gone"})]),
        )
        for outcome, answers in cases:
            with self.subTest(outcome=outcome):
                fake = self.serve(sign_in=outcome, sign_in_key=KEY)
                replies = [self.request(fake, "GET", fake_mistral.SIGN_IN_STATUS_PATH) for _ in range(3)]
                self.assertEqual([(reply[0], reply[2]) for reply in replies], answers)
                self.assertEqual([reply[1] for reply in replies], ["application/json"] * 3)
                self.assertEqual(fake.sign_in_polls, 3)
                self.assertEqual([(entry["method"], entry["path"]) for entry in fake.snapshot()],
                                 [("GET", fake_mistral.SIGN_IN_STATUS_PATH)] * 3)

    def test_exchange_returns_the_key(self):
        for outcome in fake_mistral.SIGN_IN_OUTCOMES:
            with self.subTest(outcome=outcome):
                fake = self.serve(sign_in=outcome, sign_in_key=KEY)
                self.assertEqual(self.request(fake, "POST", fake_mistral.SIGN_IN_EXCHANGE_PATH,
                                              {"code_verifier": "v", "exchange_token": "xtok"}),
                                 (200, "application/json", {"api_key": KEY}))

    def test_unknown_sign_in_is_refused(self):
        for value in ("nope", "", "Completed", "pending", True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    fake_mistral.FakeMistral("text", sign_in=value)


if __name__ == "__main__":
    unittest.main()
