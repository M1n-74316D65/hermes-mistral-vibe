"""Hermes-side tests for native /usage, account_status, device-code login registration, disconnect, and auth_handler."""
from contextlib import contextmanager
import importlib
import importlib.util
import socket
import subprocess
import sys
import types
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_account_hermes"

plugin = None


def setUpModule():
    global plugin
    if "hermes_bootstrap" not in sys.modules:
        stub = types.ModuleType("hermes_bootstrap")
        stub._happy_eyeballs_create_connection = socket.create_connection
        sys.modules["hermes_bootstrap"] = stub
    spec = importlib.util.spec_from_file_location(
        PLUGIN_NAME, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    spec.loader.exec_module(module)
    plugin = module


def tearDownModule():
    for name in [n for n in sys.modules if n == PLUGIN_NAME or n.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


class AccountHermesTest(unittest.TestCase):
    def _profile(self):
        providers = importlib.import_module("providers")
        profile = providers.get_provider_profile("mistral-acp")
        self.assertIs(type(profile), plugin.MistralACPProfile)
        return profile

    def test_fetch_account_usage_returns_real_hermes_types_and_overrides_base(self):
        from agent import account_usage
        from providers.base import ProviderProfile

        profile = self._profile()
        self.assertIsNot(type(profile).fetch_account_usage, ProviderProfile.fetch_account_usage)

        payload = {
            "signedIn": True,
            "subscription": {"planName": "Pro"},
            "budget": {
                "hasAllowance": True,
                "paygEnabled": False,
                "windows": [
                    {"name": "Session", "usagePercentage": 25.0, "resetsAt": "2026-12-26T00:00:00Z"}
                ],
            },
        }

        @contextmanager
        def fake_lease(*, deadline):
            class FakeWorker:
                session = {"sessionId": "hermes-sess-1"}

                def request(self, method, params, *, deadline):
                    return payload

            yield FakeWorker()

        with patch.object(plugin._native, "_pool_home", return_value="/tmp/hermes-test-home"), \
                patch.object(profile, "lease_shared_worker", fake_lease):
            snap = profile.fetch_account_usage()
            via_core = account_usage.fetch_account_usage("mistral-acp")

        self.assertIsInstance(snap, account_usage.AccountUsageSnapshot)
        self.assertIsInstance(snap.windows[0], account_usage.AccountUsageWindow)
        self.assertEqual(snap.provider, "mistral-acp")
        self.assertEqual(snap.source, "vibe_acp")
        self.assertEqual(snap.plan, "Pro")
        self.assertTrue(snap.usage_window)
        self.assertIsInstance(via_core, account_usage.AccountUsageSnapshot)
        self.assertEqual(via_core.plan, "Pro")

    def test_oauth_router_recognizes_device_login_profile_and_status_is_subprocess_free(self):
        from hermes_cli.web_routers import oauth as oauth_router

        profile = self._profile()
        found = oauth_router._device_login_profile("mistral-acp")
        self.assertIs(found, profile)
        self.assertEqual(profile.account_card["flow"], "device_code")
        self.assertTrue(profile.account_card["cli_command"].endswith("vibe-acp-local --sign-in"))

        plugin._account.set_auth_cached("/tmp/hermes-test-home", True)
        with patch.object(plugin._native, "_pool_home", return_value="/tmp/hermes-test-home"), \
                patch.object(subprocess, "Popen", side_effect=AssertionError("no Popen")), \
                patch.object(subprocess, "run", side_effect=AssertionError("no run")):
            status = oauth_router._resolve_provider_status("mistral-acp", profile.account_status)
        self.assertEqual(
            status,
            {"logged_in": True, "source": "vibe_acp", "source_label": "Mistral Vibe ACP"},
        )

    def test_auth_plugin_provider_hooks_and_disconnect_refusal_contract(self):
        from hermes_cli import auth_plugin_providers

        profile = self._profile()
        self.assertIs(auth_plugin_providers.plugin_auth_handler("mistral-acp"), profile.auth_handler)
        self.assertIsNone(
            auth_plugin_providers.disconnect_refusal(
                {"mode": "disconnect", "revoked": True, "removed_subs": [], "removed_pool_entries": 1},
                "mistral-acp",
            )
        )
        self.assertIsNotNone(
            auth_plugin_providers.disconnect_refusal(
                {"mode": "disconnect", "revoked": False, "removed_subs": [], "removed_pool_entries": 0},
                "mistral-acp",
            )
        )


if __name__ == "__main__":
    unittest.main()
