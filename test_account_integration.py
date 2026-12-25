"""Unit tests for account_integration.py: /usage, account_status, device login, disconnect, and auth_handler."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent


def _load_module():
    name = "mistral_acp_account_integration_under_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "account_integration.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class FakeUsageWindow:
    label: str
    used_percent: float | None = None
    reset_at: datetime | None = None
    detail: str | None = None
    scope: str = "account"


@dataclass(frozen=True)
class FakeUsageSnapshot:
    provider: str
    source: str
    fetched_at: datetime
    title: str = "Account limits"
    plan: str | None = None
    windows: tuple = ()
    details: tuple = ()
    unavailable_reason: str | None = None
    usage_window: bool = False


class FakeNative:
    def __init__(self, home="/tmp/hermes-local", raises=False):
        self.home = home
        self.raises = raises

    def _pool_home(self):
        if self.raises:
            raise RuntimeError("scope error")
        return self.home


class FakeProfile:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.invalidated = 0
        self.calls = []

    def invalidate_catalog_cache(self):
        self.invalidated += 1

    @contextmanager
    def lease_shared_worker(self, *, deadline):
        outer = self

        class FakeWorker:
            session = {"sessionId": "sess-1"}

            def request(self, method, params, *, deadline):
                outer.calls.append((method, params, deadline))
                if outer.error is not None:
                    raise outer.error
                return outer.result

        yield FakeWorker()


class FakeWarm:
    def __init__(self):
        self.closed = 0
        self.POOL = NS(close=self._close)

    def _close(self):
        self.closed += 1


FAKE_RPC_SCRIPT = """#!{python}
import json
import os
import sys
import time

MODE = os.environ.get("FAKE_MODE", "approve")
DELAY = float(os.environ.get("FAKE_DELAY", "0"))
OUT_ENV = os.environ.get("FAKE_ENV_LOG")
if OUT_ENV:
    with open(OUT_ENV, "w", encoding="utf-8") as fh:
        json.dump({{"VIBE_CLI_OIDC_FLOW": os.environ.get("VIBE_CLI_OIDC_FLOW")}}, fh)

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

signed_in = MODE in ("oauth_signout", "apikey_signout", "signout_fail", "signout_still_in")

for raw in sys.stdin:
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {{}}
    if method == "initialize":
        send({{"jsonrpc": "2.0", "id": mid, "result": {{"protocolVersion": 1}}}})
    elif method == "authenticate":
        action = (params.get("_meta") or {{}}).get("action")
        if action == "start":
            if MODE == "bad_url":
                send({{"jsonrpc": "2.0", "id": mid, "result": {{"_meta": {{"browser-auth-delegated": {{
                    "attemptId": "a1",
                    "signInUrl": "javascript:alert('LEAK_URL')",
                    "expiresAt": "2099-01-01T00:00:00Z",
                    "userCode": "ABCD-1234",
                }}}}}}}})
            elif MODE == "bad_code":
                send({{"jsonrpc": "2.0", "id": mid, "result": {{"_meta": {{"browser-auth-delegated": {{
                    "attemptId": "a1",
                    "signInUrl": "https://auth.example.test/device",
                    "expiresAt": "2099-01-01T00:00:00Z",
                    "userCode": "bad code with spaces",
                }}}}}}}})
            elif MODE == "start_error":
                send({{"jsonrpc": "2.0", "id": mid, "error": {{"code": -32000, "message": "SECRET_PAYLOAD"}}}})
            elif MODE == "no_code":
                send({{"jsonrpc": "2.0", "id": mid, "result": {{"_meta": {{"browser-auth-delegated": {{
                    "attemptId": "a1",
                    "signInUrl": "https://auth.example.test/device",
                    "expiresAt": "{future_iso}",
                }}}}}}}})
            elif MODE == "short_expiry":
                send({{"jsonrpc": "2.0", "id": mid, "result": {{"_meta": {{"browser-auth-delegated": {{
                    "attemptId": "a1",
                    "signInUrl": "https://auth.example.test/device",
                    "expiresAt": "{past_iso}",
                    "userCode": "CODE-9",
                }}}}}}}})
            else:
                send({{"jsonrpc": "2.0", "id": mid, "result": {{"_meta": {{"browser-auth-delegated": {{
                    "attemptId": "attempt-123",
                    "signInUrl": "https://auth.example.test/device",
                    "expiresAt": "{future_iso}",
                    "userCode": "ABCD-1234",
                }}}}}}}})
        elif action == "complete":
            if DELAY:
                time.sleep(DELAY)
            if MODE == "approve" or MODE == "no_code" or MODE == "short_expiry":
                send({{"jsonrpc": "2.0", "id": mid, "result": {{"_meta": {{"browser-auth-delegated": {{
                    "status": "completed"
                }}}}}}}})
            elif MODE == "approve_unauth":
                send({{"jsonrpc": "2.0", "id": mid, "result": {{"_meta": {{"browser-auth-delegated": {{
                    "status": "completed"
                }}}}}}}})
            elif MODE == "denied":
                send({{"jsonrpc": "2.0", "id": mid, "error": {{"code": -32001, "message": "Browser sign-in was denied."}}}})
            elif MODE == "expired":
                send({{"jsonrpc": "2.0", "id": mid, "error": {{"code": -32002, "message": "Browser sign-in expired."}}}})
            elif MODE == "other_error":
                send({{"jsonrpc": "2.0", "id": mid, "error": {{"code": -32003, "message": "RAW_SECRET_ERROR"}}}})
            elif MODE == "hang":
                time.sleep(60)
    elif method == "_auth/status":
        if MODE == "oauth_signout":
            send({{"jsonrpc": "2.0", "id": mid, "result": {{"authenticated": signed_in, "signOutAvailable": signed_in}}}})
        elif MODE == "apikey_signout":
            send({{"jsonrpc": "2.0", "id": mid, "result": {{"authenticated": True, "signOutAvailable": False}}}})
        elif MODE == "already_out":
            send({{"jsonrpc": "2.0", "id": mid, "result": {{"authenticated": False, "signOutAvailable": False}}}})
        elif MODE == "signout_fail":
            send({{"jsonrpc": "2.0", "id": mid, "result": {{"authenticated": True, "signOutAvailable": True}}}})
        elif MODE == "signout_still_in":
            send({{"jsonrpc": "2.0", "id": mid, "result": {{"authenticated": True, "signOutAvailable": True}}}})
        elif MODE == "approve_unauth":
            send({{"jsonrpc": "2.0", "id": mid, "result": {{"authenticated": False, "signOutAvailable": False}}}})
        else:
            send({{"jsonrpc": "2.0", "id": mid, "result": {{"authenticated": True, "signOutAvailable": True}}}})
    elif method == "_auth/signOut":
        if MODE == "signout_fail":
            send({{"jsonrpc": "2.0", "id": mid, "error": {{"code": -32000, "message": "RAW_SIGNOUT_ERR"}}}})
        elif MODE == "signout_still_in":
            send({{"jsonrpc": "2.0", "id": mid, "result": {{}}}})
        else:
            signed_in = False
            send({{"jsonrpc": "2.0", "id": mid, "result": {{}}}})
"""


class AccountIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load_module()
        self.tmp = Path(tempfile.mkdtemp(prefix="acct-int-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(self.mod._cleanup_login_sessions)
        self.mod._AUTH_CACHE.clear()
        self.fake_usage_mod = NS(AccountUsageSnapshot=FakeUsageSnapshot, AccountUsageWindow=FakeUsageWindow)
        future_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
        past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
        self.launcher = self.tmp / "fake-vibe"
        self.launcher.write_text(
            FAKE_RPC_SCRIPT.format(python=sys.executable, future_iso=future_iso, past_iso=past_iso),
            encoding="utf-8",
        )
        self.launcher.chmod(self.launcher.stat().st_mode | stat.S_IXUSR)

    def _run_with_usage_stub(self, fn):
        agent_pkg = sys.modules.get("agent")
        had_usage = "agent.account_usage" in sys.modules
        with patch.dict(sys.modules, {"agent.account_usage": self.fake_usage_mod}):
            if agent_pkg is None:
                pass
            res = fn()
        self.assertEqual(had_usage, "agent.account_usage" in sys.modules)
        return res

    # --- Auth cache & account_status ---

    def test_auth_cache_per_home_and_none(self):
        self.assertFalse(self.mod.get_auth_cached(None))
        self.mod.set_auth_cached(None, True)
        self.assertFalse(self.mod.get_auth_cached(None))
        self.mod.set_auth_cached("/home/a", True)
        self.assertTrue(self.mod.get_auth_cached("/home/a"))
        self.assertFalse(self.mod.get_auth_cached("/home/b"))

    def test_account_status_is_subprocess_free_and_fail_closed(self):
        self.mod.set_auth_cached("/home/a", True)
        with patch.object(subprocess, "Popen", side_effect=AssertionError("no Popen")), \
                patch.object(subprocess, "run", side_effect=AssertionError("no run")):
            self.assertEqual(
                self.mod.account_status(FakeNative("/home/a")),
                {"logged_in": True, "source": "vibe_acp", "source_label": "Mistral Vibe ACP"},
            )
            self.assertEqual(
                self.mod.account_status(FakeNative("/home/b")),
                {"logged_in": False, "source": "vibe_acp", "source_label": "Mistral Vibe ACP"},
            )
            self.assertEqual(
                self.mod.account_status(FakeNative(None)),
                {"logged_in": False, "source": "vibe_acp", "source_label": "Mistral Vibe ACP"},
            )
            self.assertEqual(
                self.mod.account_status(FakeNative(raises=True)),
                {"logged_in": False, "source": "vibe_acp", "source_label": "Mistral Vibe ACP"},
            )

    def test_build_account_card(self):
        self.assertEqual(
            self.mod.build_account_card("/opt/vibe-acp-local"),
            {
                "name": "Mistral Vibe (subscription)",
                "flow": "device_code",
                "cli_command": "/opt/vibe-acp-local --sign-in",
                "docs_url": "https://console.mistral.ai/",
            },
        )

    # --- fetch_account_usage ---

    def test_fetch_account_usage_fail_closed(self):
        profile = FakeProfile(result={"signedIn": True})
        self.assertIsNone(self._run_with_usage_stub(lambda: self.mod.fetch_account_usage(profile, FakeNative(None))))
        self.assertIsNone(self._run_with_usage_stub(lambda: self.mod.fetch_account_usage(profile, FakeNative(raises=True))))
        self.assertEqual(profile.calls, [])

    def test_fetch_account_usage_signed_in_windows_and_sanitization(self):
        payload = {
            "signedIn": True,
            "subscription": {"planName": "Pro\x00\u200b  Plan\nExtra", "vibePaygEnabled": False},
            "budget": {
                "hasAllowance": True,
                "usagePercentage": 40.0,
                "resetAt": "2026-12-31T23:59:59Z",
                "paygEnabled": True,
                "windows": [
                    {"name": "5h\x1b\u202e window", "usagePercentage": 12.5, "resetsAt": "2026-12-26T00:00:00z"},
                    {"name": "Weekly", "usagePercentage": True, "resetsAt": "bad-date"},
                    {"name": "Naive", "usagePercentage": 110, "resetsAt": "2026-12-28T12:00:00"},
                    {"name": "InvalidPct", "usagePercentage": float("nan"), "resetsAt": None},
                    {"name": "   ", "usagePercentage": 0, "resetsAt": "not-an-iso"},
                ],
            },
        }
        profile = FakeProfile(result=payload)
        snap = self._run_with_usage_stub(lambda: self.mod.fetch_account_usage(profile, FakeNative("/home/a")))
        self.assertTrue(self.mod.get_auth_cached("/home/a"))
        self.assertEqual(len(profile.calls), 1)
        method, params, _deadline = profile.calls[0]
        self.assertEqual(method, "_hermes/v1/status")
        self.assertEqual(params, {"sessionId": "sess-1", "includeBilling": True, "timeout": 9.0})
        self.assertEqual(snap.provider, "mistral-acp")
        self.assertEqual(snap.source, "vibe_acp")
        self.assertEqual(snap.title, "Mistral Vibe allowance")
        self.assertEqual(snap.plan, "Pro Plan Extra")
        self.assertTrue(snap.usage_window)
        self.assertIsNone(snap.unavailable_reason)
        self.assertEqual(snap.details, ("Pay-as-you-go: enabled",))
        self.assertEqual(len(snap.windows), 3)
        self.assertEqual(snap.windows[0].label, "5h window")
        self.assertEqual(snap.windows[0].used_percent, 12.5)
        self.assertEqual(snap.windows[0].reset_at, datetime(2026, 12, 26, 0, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(snap.windows[1].label, "Naive")
        self.assertEqual(snap.windows[1].used_percent, 110.0)
        self.assertEqual(snap.windows[1].reset_at, datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(snap.windows[2].label, "Window")
        self.assertEqual(snap.windows[2].used_percent, 0.0)
        self.assertIsNone(snap.windows[2].reset_at)

    def test_fetch_account_usage_single_budget_fallback_and_payg_false(self):
        payload = {
            "signedIn": True,
            "subscription": {"planName": "Team", "vibePaygEnabled": False},
            "budget": {
                "hasAllowance": False,
                "usagePercentage": 55,
                "resetAt": "2027-01-01T00:00:00+02:00",
                "paygEnabled": None,
                "windows": [],
            },
        }
        profile = FakeProfile(result=payload)
        snap = self._run_with_usage_stub(lambda: self.mod.fetch_account_usage(profile, FakeNative("/home/a")))
        self.assertEqual(len(snap.windows), 1)
        self.assertEqual(snap.windows[0].label, "Allowance")
        self.assertEqual(snap.windows[0].used_percent, 55.0)
        self.assertEqual(snap.windows[0].reset_at.utcoffset(), timedelta(hours=2))
        self.assertEqual(snap.details, ("Pay-as-you-go: disabled", "No allowance reported"))
        self.assertTrue(snap.usage_window)

    def test_fetch_account_usage_billing_unavailable(self):
        payload = {"signedIn": True, "billingAvailable": False, "subscription": None, "budget": None}
        profile = FakeProfile(result=payload)
        snap = self._run_with_usage_stub(lambda: self.mod.fetch_account_usage(profile, FakeNative("/home/a")))
        self.assertTrue(self.mod.get_auth_cached("/home/a"))
        self.assertEqual(snap.windows, ())
        self.assertEqual(snap.details, ())
        self.assertIsNone(snap.plan)
        self.assertFalse(snap.usage_window)
        self.assertEqual(snap.unavailable_reason, "Billing unavailable for this account")

    def test_fetch_account_usage_signed_out(self):
        self.mod.set_auth_cached("/home/a", True)
        profile = FakeProfile(result={"signedIn": False, "authReason": "SECRET_REASON"})
        snap = self._run_with_usage_stub(lambda: self.mod.fetch_account_usage(profile, FakeNative("/home/a")))
        self.assertFalse(self.mod.get_auth_cached("/home/a"))
        self.assertEqual(
            snap.unavailable_reason,
            "Not signed in — run vibe-acp-local --sign-in or sign in from Accounts",
        )
        self.assertNotIn("SECRET_REASON", snap.unavailable_reason)

    # --- Device login ---

    def _wait_settled(self, state, native, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            res = self.mod.poll_device_login(state, native)
            if res["status"] != "pending":
                return res
            time.sleep(0.05)
        self.fail("device login did not settle in time")

    def test_device_login_fail_closed(self):
        native_none = FakeNative(None)
        with self.assertRaisesRegex(RuntimeError, "local launch profile"):
            self.mod.start_device_login(str(self.launcher), native_none)
        with self.assertRaisesRegex(RuntimeError, "local launch profile"):
            self.mod.poll_device_login("abc", native_none)
        with self.assertRaisesRegex(RuntimeError, "local launch profile"):
            self.mod.save_device_login(FakeProfile(), {"authenticated": True}, native_none, FakeWarm())

    def test_device_login_happy_path_env_and_save(self):
        env_log = self.tmp / "env.json"
        native = FakeNative("/home/a")
        with patch.dict(os.environ, {"FAKE_MODE": "approve", "FAKE_DELAY": "0.15", "FAKE_ENV_LOG": str(env_log)}):
            started = self.mod.start_device_login(str(self.launcher), native)
            self.assertEqual(started["user_code"], "ABCD-1234")
            self.assertEqual(started["verification_url"], "https://auth.example.test/device")
            self.assertEqual(started["interval"], 2)
            self.assertTrue(30 <= started["expires_in"] <= 900)
            self.assertTrue(started["state"])
            first_poll = self.mod.poll_device_login(started["state"], native)
            self.assertEqual(first_poll["status"], "pending")
            self.assertEqual(first_poll["interval"], 2)
            self.assertEqual(first_poll["state"], started["state"])
            final = self._wait_settled(started["state"], native)
            self.assertEqual(final, {"status": "approved", "credential": {"authenticated": True}})
            self.assertEqual(
                self.mod.poll_device_login(started["state"], native)["status"],
                "expired",
            )
        self.assertEqual(json.loads(env_log.read_text(encoding="utf-8")), {"VIBE_CLI_OIDC_FLOW": "device"})
        profile = FakeProfile()
        warm = FakeWarm()
        self.mod.save_device_login(profile, final["credential"], native, warm)
        self.assertTrue(self.mod.get_auth_cached("/home/a"))
        self.assertEqual(profile.invalidated, 1)
        self.assertEqual(warm.closed, 1)

    def test_device_login_denied_expired_other_and_unauth(self):
        native = FakeNative("/home/a")
        cases = (
            ("denied", "denied", "Sign-in was denied."),
            ("expired", "expired", "Sign-in expired."),
            ("other_error", "error", "Sign-in did not complete."),
            ("approve_unauth", "error", "Sign-in did not authenticate."),
        )
        for mode, status, message in cases:
            with self.subTest(mode=mode):
                with patch.dict(os.environ, {"FAKE_MODE": mode, "FAKE_DELAY": "0"}):
                    started = self.mod.start_device_login(str(self.launcher), native)
                    final = self._wait_settled(started["state"], native)
                self.assertEqual(final, {"status": status, "message": message})
                self.assertNotIn("RAW_SECRET_ERROR", final["message"])

    def test_device_login_rejects_invalid_payloads_without_echoing(self):
        native = FakeNative("/home/a")
        for mode, secret in (("bad_url", "LEAK_URL"), ("bad_code", "bad code"), ("start_error", "SECRET_PAYLOAD")):
            with self.subTest(mode=mode):
                with patch.dict(os.environ, {"FAKE_MODE": mode}):
                    with self.assertRaises(RuntimeError) as ctx:
                        self.mod.start_device_login(str(self.launcher), native)
                self.assertNotIn(secret, str(ctx.exception))

    def test_device_login_cross_home_handle_denied_and_no_code_and_clamped_expiry(self):
        native_a = FakeNative("/home/a")
        native_b = FakeNative("/home/b")
        with patch.dict(os.environ, {"FAKE_MODE": "no_code", "FAKE_DELAY": "0.1"}):
            started = self.mod.start_device_login(str(self.launcher), native_a)
            self.assertEqual(started["user_code"], "")
            self.assertEqual(
                self.mod.poll_device_login(started["state"], native_b),
                {"status": "expired", "message": "Sign-in session not found or expired."},
            )
            self.assertEqual(self._wait_settled(started["state"], native_a)["status"], "approved")
        with patch.dict(os.environ, {"FAKE_MODE": "short_expiry", "FAKE_DELAY": "0"}):
            started = self.mod.start_device_login(str(self.launcher), native_a)
            self.assertEqual(started["expires_in"], 30)
            self.assertEqual(self._wait_settled(started["state"], native_a)["status"], "approved")

    def test_device_login_caps_active_sessions_at_four(self):
        native = FakeNative("/home/a")
        handles = []
        with patch.dict(os.environ, {"FAKE_MODE": "hang"}):
            for _ in range(4):
                handles.append(self.mod.start_device_login(str(self.launcher), native)["state"])
            with self.assertRaisesRegex(RuntimeError, "Too many active"):
                self.mod.start_device_login(str(self.launcher), native)
        self.mod._cleanup_login_sessions()
        with patch.dict(os.environ, {"FAKE_MODE": "approve", "FAKE_DELAY": "0"}):
            started = self.mod.start_device_login(str(self.launcher), native)
            self.assertEqual(self._wait_settled(started["state"], native)["status"], "approved")

    def test_device_login_poll_expires_past_deadline(self):
        native = FakeNative("/home/a")
        with patch.dict(os.environ, {"FAKE_MODE": "hang"}):
            started = self.mod.start_device_login(str(self.launcher), native)
            with self.mod._LOGIN_LOCK:
                self.mod._LOGIN_SESSIONS[started["state"]].deadline = time.monotonic() - 1.0
            res = self.mod.poll_device_login(started["state"], native)
            self.assertEqual(res, {"status": "expired", "message": "Sign-in expired."})
            self.assertNotIn(started["state"], self.mod._LOGIN_SESSIONS)

    # --- Disconnect ---

    def test_disconnect_fail_closed_and_modes(self):
        profile = FakeProfile()
        warm = FakeWarm()
        with self.assertRaisesRegex(RuntimeError, "local launch profile"):
            self.mod.disconnect_account(profile, str(self.launcher), FakeNative(None), warm)

        self.mod.set_auth_cached("/home/a", True)
        with patch.dict(os.environ, {"FAKE_MODE": "oauth_signout"}):
            res = self.mod.disconnect_account(profile, str(self.launcher), FakeNative("/home/a"), warm, mode="sign_out")
        self.assertEqual(
            res,
            {"mode": "sign_out", "revoked": True, "removed_subs": [], "removed_pool_entries": 1},
        )
        self.assertFalse(self.mod.get_auth_cached("/home/a"))
        self.assertEqual(profile.invalidated, 1)
        self.assertEqual(warm.closed, 1)

        with patch.dict(os.environ, {"FAKE_MODE": "apikey_signout"}):
            with self.assertRaisesRegex(RuntimeError, "environment/file API key"):
                self.mod.disconnect_account(profile, str(self.launcher), FakeNative("/home/a"), warm)

        with patch.dict(os.environ, {"FAKE_MODE": "signout_fail"}):
            with self.assertRaises(RuntimeError) as ctx:
                self.mod.disconnect_account(profile, str(self.launcher), FakeNative("/home/a"), warm)
        self.assertEqual(str(ctx.exception), "Mistral Vibe sign-out did not complete")
        self.assertNotIn("RAW_SIGNOUT_ERR", str(ctx.exception))

        with patch.dict(os.environ, {"FAKE_MODE": "signout_still_in"}):
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                self.mod.disconnect_account(profile, str(self.launcher), FakeNative("/home/a"), warm)

        self.mod.set_auth_cached("/home/a", True)
        profile2 = FakeProfile()
        warm2 = FakeWarm()
        with patch.dict(os.environ, {"FAKE_MODE": "already_out"}):
            res = self.mod.disconnect_account(profile2, str(self.launcher), FakeNative("/home/a"), warm2)
        self.assertEqual(
            res,
            {"mode": "disconnect", "revoked": False, "removed_subs": [], "removed_pool_entries": 0},
        )
        self.assertFalse(self.mod.get_auth_cached("/home/a"))
        self.assertEqual(profile2.invalidated, 1)
        self.assertEqual(warm2.closed, 1)

    # --- auth_handler ---

    def test_auth_handler_mapping_cache_and_fail_closed(self):
        profile = FakeProfile()
        warm = FakeWarm()
        with self.assertRaisesRegex(RuntimeError, "local launch profile"):
            self.mod.auth_handler(profile, str(self.launcher), FakeNative(None), warm, "add", NS())

        with patch.object(subprocess, "run") as run_mock:
            self.assertFalse(
                self.mod.auth_handler(profile, "/bin/vibe-acp-local", FakeNative("/home/a"), warm, "refresh", NS())
            )
            run_mock.assert_not_called()

            run_mock.return_value = NS(returncode=0)
            self.assertTrue(
                self.mod.auth_handler(profile, "/bin/vibe-acp-local", FakeNative("/home/a"), warm, "add", NS())
            )
            run_mock.assert_called_with(["/bin/vibe-acp-local", "--sign-in"], check=False)
            self.assertTrue(self.mod.get_auth_cached("/home/a"))
            self.assertEqual(profile.invalidated, 1)
            self.assertEqual(warm.closed, 1)

            self.mod.set_auth_cached("/home/a", False)
            run_mock.return_value = NS(returncode=0)
            self.assertTrue(
                self.mod.auth_handler(profile, "/bin/vibe-acp-local", FakeNative("/home/a"), warm, "status", NS())
            )
            run_mock.assert_called_with(["/bin/vibe-acp-local", "--doctor"], check=False)
            self.assertTrue(self.mod.get_auth_cached("/home/a"))

            for action, code in (("logout", 0), ("disconnect", 3)):
                self.mod.set_auth_cached("/home/a", True)
                p = FakeProfile()
                w = FakeWarm()
                run_mock.return_value = NS(returncode=code)
                self.assertTrue(
                    self.mod.auth_handler(p, "/bin/vibe-acp-local", FakeNative("/home/a"), w, action, NS())
                )
                run_mock.assert_called_with(["/bin/vibe-acp-local", "--sign-out"], check=False)
                self.assertFalse(self.mod.get_auth_cached("/home/a"))
                self.assertEqual(p.invalidated, 1)
                self.assertEqual(w.closed, 1)

            # Non-zero failure does not mutate cache/pool on add/logout
            self.mod.set_auth_cached("/home/a", False)
            p_fail = FakeProfile()
            w_fail = FakeWarm()
            run_mock.return_value = NS(returncode=1)
            self.assertTrue(
                self.mod.auth_handler(p_fail, "/bin/vibe-acp-local", FakeNative("/home/a"), w_fail, "add", NS())
            )
            self.assertFalse(self.mod.get_auth_cached("/home/a"))
            self.assertEqual(p_fail.invalidated, 0)
            self.assertEqual(w_fail.closed, 0)


if __name__ == "__main__":
    unittest.main()
