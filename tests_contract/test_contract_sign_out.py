"""Tests C1 to C5 (brief D1 and D2): `vibe-acp-local --sign-out` on the real launcher and the real Vibe 3.2.7 wheel.

They run under the Python that has mistral-vibe 3.2.7 installed (the contract gate). Each run passes its whole
environment with a throwaway HOME. An API key sign-in is a key marker in the Vibe home's `.env`; a Mistral account
sign-in is a bundle of marker tokens that Vibe's own code writes for Vibe's default OIDC settings, so that Vibe counts
it as its sign-in. HTTP_PROXY, HTTPS_PROXY and ALL_PROXY name a local recorder that keeps the first line of each
connection and answers 403: no request of Vibe leaves the machine.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
OTHER = "KEYMARK-other-home-not-a-real-key"
PYTHON_PREFIX = "OK   vibe-python: "
CHECKS_OK = ["OK   vibe-version: 3.2.7 (validated)", "OK   internals: 22 of 22 present"]
CONFIG = "enable_update_checks = false\nenable_telemetry = false\n"
SKIPPED = {"logs", "vibehistory", "crash-reports"}
OTHER_PROVIDER_CONFIG = CONFIG + """active_model = "other-model"

[[providers]]
name = "other"
api_base = "http://127.0.0.1:9/v1"
api_key_env_var = "OTHER_PROVIDER_KEY"
backend = "generic"

[[models]]
name = "other-model"
provider = "other"
alias = "other-model"
"""
MAKE_BUNDLE = r'''import asyncio
import time
from urllib.parse import urlsplit

from pydantic import SecretStr

from vibe.setup.auth._auth_mechanism import AuthMechanism, write_persisted_auth_mechanism
from vibe.setup.auth._oidc_config import OidcConfig
from vibe.setup.auth._oidc_credentials import OidcCredentialStore, OidcTokens

config = OidcConfig.from_env(require_flag=False)
tokens = OidcTokens(issuer=config.issuer, client_id=config.client_id, audience=config.audience,
                    subject="fake-subject", access_token=SecretStr("KEYMARK-access-not-real"),
                    refresh_token=SecretStr("KEYMARK-refresh-not-real"), id_token=SecretStr("KEYMARK-id-not-real"),
                    expires_at=time.time() + 3600, id_token_expires_at=time.time() + 3600,
                    session_id="fake-session")
asyncio.run(OidcCredentialStore().save(tokens))
write_persisted_auth_mechanism(AuthMechanism.OIDC)
print(urlsplit(config.issuer).hostname)
'''


class Recorder:
    """A local stand-in for an HTTP proxy: keeps the first line of each connection, answers 403, closes."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.lines = []
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                conn.settimeout(5)
                data = b""
                try:
                    while b"\r\n\r\n" not in data and len(data) < 65536:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        data += chunk
                except OSError:
                    pass
                self.lines.append(data.split(b"\r\n", 1)[0].decode("latin-1"))
                try:
                    conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                except OSError:
                    pass

    def stop(self):
        self.sock.close()
        self.thread.join(10)


class SignOutContractCase(unittest.TestCase):
    """Helpers: throwaway folders, signed-in Vibe homes, the launcher run with a whole environment. No tests."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.cwd = self.tmp / "cwd"
        self.home.mkdir()
        self.cwd.mkdir()
        self.data = self.home / ".local" / "share" / "hermes-mistral-acp"
        self.plugin_home = self.data / "vibe-home"
        tools = self.data / "tools"
        tools.mkdir(parents=True)
        (tools / "mistral-vibe").symlink_to(sys.prefix)
        self.recorder = Recorder()
        self.addCleanup(self.recorder.stop)

    def env(self, **extra):
        proxy = f"http://127.0.0.1:{self.recorder.port}"
        env = {"HOME": str(self.home), "PATH": "/usr/bin:/bin", "HTTP_PROXY": proxy, "HTTPS_PROXY": proxy,
               "ALL_PROXY": proxy}
        env.update(extra)
        return env

    def key_home(self, folder, key=KEY):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.toml").write_text(CONFIG, encoding="utf-8")
        (folder / ".env").write_text(f"MISTRAL_API_KEY={key}\n", encoding="utf-8")
        return folder

    def account_home(self, folder):
        """A Vibe home holding a fake Mistral account sign-in written by Vibe's own code; return the issuer host."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.toml").write_text(CONFIG, encoding="utf-8")
        result = subprocess.run([sys.executable, "-I", "-c", MAKE_BUNDLE], cwd=self.cwd,
                                env={"HOME": str(self.home), "PATH": "/usr/bin:/bin", "VIBE_HOME": str(folder),
                                     "VIBE_TOKEN_STORE": "file", "VIBE_TEST_DISABLE_KEYRING": "1"},
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertTrue((folder / "oidc_tokens.json").is_file())
        self.assertTrue((folder / "auth_mechanism.json").is_file())
        return result.stdout.strip()

    def launcher(self, mode, env):
        start = time.monotonic()
        result = subprocess.run([str(ROOT / "vibe-acp-local"), mode], cwd=self.cwd, env=env,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90)
        self.assertLess(time.monotonic() - start, 60.0)
        self.assertNotIn("KEYMARK", result.stdout + result.stderr)
        return result

    def assert_report(self, result, shown, last, code):
        """The check lines of the report modes, then `last`; exit status `code`; nothing on stderr."""
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 6, result.stdout)
        self.assertEqual(lines[:2], [f"check uv-tool-dir: {self.data / 'tools'} (plugin default)",
                                     f"check vibe-home: {shown}"])
        self.assertTrue(lines[2].startswith(PYTHON_PREFIX))
        self.assertEqual(os.path.realpath(lines[2][len(PYTHON_PREFIX):]), os.path.realpath(sys.executable))
        self.assertEqual(lines[3:5], CHECKS_OK)
        self.assertEqual(lines[5], last)
        self.assertEqual(result.returncode, code)
        self.assertTrue(result.stdout.endswith("\n"))
        self.assertEqual(result.stderr, "")

    def snapshot(self, folder):
        """Names and contents of the files of a Vibe home, but Vibe's logs, history and crash reports."""
        out = {}
        for path in sorted(folder.rglob("*")):
            rel = path.relative_to(folder)
            if rel.parts[0] in SKIPPED or not path.is_file():
                continue
            out[str(rel)] = path.read_bytes()
        return out


class SignOutContractTest(SignOutContractCase):
    def test_api_key(self):
        """C1: an API key: removed from `.env` with `auth_mechanism.json`, nothing sent; a second call changes
        nothing and exits 3."""
        self.key_home(self.plugin_home)
        shown = f"{self.plugin_home} (plugin default)"
        result = self.launcher("--sign-out", self.env())
        self.assert_report(result, shown, "OK   sign-out: signed out", 0)
        self.assertNotIn(KEY, (self.plugin_home / ".env").read_text(encoding="utf-8"))
        self.assertFalse((self.plugin_home / "auth_mechanism.json").exists())
        self.assertEqual((self.plugin_home / "config.toml").read_text(encoding="utf-8"), CONFIG)
        self.assert_report(self.launcher("--doctor", self.env()), shown, "FAIL sign-in: not authenticated", 1)
        before = self.snapshot(self.plugin_home)
        again = self.launcher("--sign-out", self.env())
        self.assert_report(again, shown, "SKIP sign-out: not signed in", 3)
        self.assertEqual(self.snapshot(self.plugin_home), before)
        self.assertEqual(self.recorder.lines, [])

    def test_mistral_account(self):
        """C2: a Mistral account sign-in: its token file and `auth_mechanism.json` removed although the one connection
        Vibe opens towards its issuer during the sign-out is refused (offline); a second call changes nothing, opens no
        connection and exits 3."""
        host = self.account_home(self.plugin_home)
        self.assertEqual(host, "auth.mistral.ai")
        issuer = f"CONNECT {host}:443 HTTP/1.1"
        shown = f"{self.plugin_home} (plugin default)"
        self.assert_report(self.launcher("--doctor", self.env()), shown, "OK   sign-in: authenticated (os_keyring)", 0)
        self.assertNotIn(issuer, self.recorder.lines)
        seen = len(self.recorder.lines)
        result = self.launcher("--sign-out", self.env())
        self.assert_report(result, shown, "OK   sign-out: signed out", 0)
        self.assertFalse((self.plugin_home / "oidc_tokens.json").exists())
        self.assertFalse((self.plugin_home / "auth_mechanism.json").exists())
        during = self.recorder.lines[seen:]
        self.assertEqual(during.count(issuer), 1)
        self.assertEqual(set(during) - {"CONNECT api.mistral.ai:443 HTTP/1.1"}, {issuer})
        self.assert_report(self.launcher("--doctor", self.env()), shown, "FAIL sign-in: not authenticated", 1)
        before = self.snapshot(self.plugin_home)
        seen = len(self.recorder.lines)
        again = self.launcher("--sign-out", self.env())
        self.assert_report(again, shown, "SKIP sign-out: not signed in", 3)
        self.assertEqual(self.snapshot(self.plugin_home), before)
        self.assertEqual(self.recorder.lines[seen:], [])

    def test_never_signed_in(self):
        """C3: no sign-in at all: `SKIP sign-out: not signed in`, exit 3, no credential file appears."""
        result = self.launcher("--sign-out", self.env())
        self.assert_report(result, f"{self.plugin_home} (plugin default)", "SKIP sign-out: not signed in", 3)
        for name in (".env", "oidc_tokens.json", "auth_mechanism.json"):
            self.assertFalse((self.plugin_home / name).exists(), name)
        self.assertEqual(self.recorder.lines, [])

    def test_sources(self):
        """C4: the folder named by MISTRAL_ACP_VIBE_HOME, then by an inherited VIBE_HOME, is the one signed out and
        the one shown; the plugin's default folder keeps its key."""
        self.key_home(self.plugin_home)
        cases = [("MISTRAL_ACP_VIBE_HOME", self.tmp / "named"), ("VIBE_HOME", self.tmp / "inherited")]
        self.assertEqual(len(cases), 2)
        for variable, folder in cases:
            with self.subTest(variable):
                self.key_home(folder, OTHER)
                result = self.launcher("--sign-out", self.env(**{variable: str(folder)}))
                self.assert_report(result, f"{folder} ({variable})", "OK   sign-out: signed out", 0)
                self.assertNotIn(OTHER, (folder / ".env").read_text(encoding="utf-8"))
                self.assertIn(KEY, (self.plugin_home / ".env").read_text(encoding="utf-8"))
        self.assertEqual(self.recorder.lines, [])

    def test_sign_in_vibe_does_not_sign_out(self):
        """C5: the key of a provider that Vibe's config names with another variable: Vibe reports it signed in and
        its sign-out unavailable: `FAIL sign-out: not available for this sign-in`, exit 1, the key kept."""
        self.plugin_home.mkdir(parents=True)
        (self.plugin_home / "config.toml").write_text(OTHER_PROVIDER_CONFIG, encoding="utf-8")
        (self.plugin_home / ".env").write_text(f"OTHER_PROVIDER_KEY={KEY}\n", encoding="utf-8")
        shown = f"{self.plugin_home} (plugin default)"
        self.assert_report(self.launcher("--doctor", self.env()), shown,
                           "OK   sign-in: authenticated (unsupported_provider)", 0)
        before = self.snapshot(self.plugin_home)
        result = self.launcher("--sign-out", self.env())
        self.assert_report(result, shown, "FAIL sign-out: not available for this sign-in", 1)
        self.assertEqual(self.snapshot(self.plugin_home), before)
        self.assertEqual(self.recorder.lines, [])


if __name__ == "__main__":
    unittest.main()
