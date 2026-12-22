"""r14 Hermes-side tests S1 and S2 (brief J4): the sign-in command Hermes v1.0.7 builds for this provider, and what a
turn shows when Vibe is not signed in, under Hermes' runtime Python.

The plugin is loaded under its own module name. Hermes' `hermes_bootstrap` module is replaced by a stub before
Hermes' turn loop is imported: the real one acts on the live install, which no test may touch. In S2 the profile's
create_client is replaced by a fake client whose every call fails with the exception warm_session.Worker.request
raises for Vibe's signed-out answer (-32000 "Authentication required"); Hermes' own waits are recorded, not slept.
"""
import importlib
import importlib.util
import json
import socket
import sys
import types
import unittest
from itertools import count
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_sign_in_command_hermes"
METHOD = "_hermes/v1/complete"
AUTH = {"code": -32000, "message": "Authentication required"}
HINT = "Sign in with the plugin's launcher: vibe-acp-local --sign-in, from the plugin's folder (see its README)."
TEXT = "Mistral Vibe ACP _hermes/v1/complete failed: Authentication required " + HINT

plugin = None
warm = None


def setUpModule():
    global plugin, warm
    if "hermes_bootstrap" not in sys.modules:
        stub = types.ModuleType("hermes_bootstrap")
        stub._happy_eyeballs_create_connection = socket.create_connection
        sys.modules["hermes_bootstrap"] = stub
    spec = importlib.util.spec_from_file_location(PLUGIN_NAME, ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    spec.loader.exec_module(module)
    plugin = module
    warm = sys.modules[PLUGIN_NAME + ".warm_session"]


def tearDownModule():
    for name in [n for n in sys.modules if n == PLUGIN_NAME or n.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


def raised(error):
    """The exception warm_session.Worker.request raises for the ACP error answer `error`."""
    owner = plugin._client.__new__(plugin._client)
    worker = warm.Worker.__new__(warm.Worker)
    worker.ids = count(1)
    worker._write = lambda data, deadline: None
    worker.inbox = Queue()
    worker.owner = owner
    worker.inbox.put(json.dumps({"jsonrpc": "2.0", "id": 1, "error": error}))
    with patch.object(warm, "monotonic", return_value=0):
        try:
            worker.request(METHOD, {"sessionId": "test"}, deadline=10)
        except Exception as exc:  # the plugin's own exception for this answer
            return exc
    raise AssertionError("no exception for the answer")


class SignInCommandHermesTest(unittest.TestCase):
    def profile(self):
        providers = importlib.import_module("providers")
        profile = providers.get_provider_profile("mistral-acp")
        self.assertIs(type(profile), plugin.MistralACPProfile)
        return profile

    def test_profile_sign_in_command(self):
        """S1: login_args and the auth hint are J4's; Hermes' sign-in command is the launcher with --sign-in."""
        profile = self.profile()
        self.assertEqual(tuple(profile.login_args), ("--sign-in",))
        self.assertEqual(plugin.VibeTransport.auth_required_hint, HINT)
        self.assertEqual(plugin._client.auth_required_hint, HINT)
        copy = importlib.import_module("agent.turn_failure_copy")
        command = copy.declared_login_command(profile)
        self.assertEqual(command, str((ROOT / "vibe-acp-local").resolve()) + " --sign-in")
        self.assertTrue(command.endswith("/vibe-acp-local --sign-in"))
        self.assertNotIn("--setup", command)

    def test_signed_out_turn(self):
        """S2: a turn whose Vibe answers -32000 fails at once as `auth` and names the launcher's --sign-in."""
        exc = raised(AUTH)
        self.assertIs(type(exc), RuntimeError)
        self.assertEqual(str(exc), TEXT)
        profile = self.profile()
        command = importlib.import_module("agent.turn_failure_copy").declared_login_command(profile)
        CCH = importlib.import_module("agent.chat_completion_helpers")
        TAE = importlib.import_module("agent.turn_api_error")
        TRA = importlib.import_module("agent.turn_recovery_autorecover")
        AIAgent = importlib.import_module("run_agent").AIAgent
        calls = []
        waits = []
        def failing_stream(error):
            raise error
            yield  # a generator: the error comes at the first chunk, as from the plugin's LiveStream

        class Completions:
            def create(self, **kwargs):
                calls.append(bool(kwargs.get("stream")))
                error = raised(AUTH)
                if not kwargs.get("stream"):
                    raise error
                return failing_stream(error)

        class FakeClient:
            def __init__(self, **kwargs):
                self.chat = NS(completions=Completions())
                self.api_key = kwargs.get("api_key") or ""
                self.base_url = kwargs.get("base_url") or plugin._client.marker_base_url
                self._client_kwargs = kwargs

            def close(self):
                pass

        with patch.object(plugin.MistralACPProfile, "create_client", lambda self, **kw: FakeClient(**kw)), \
                patch.object(TAE, "compute_error_backoff", lambda *a, **k: waits.append("backoff") or 0.0), \
                patch.object(TRA, "ladder_wait_seconds", lambda *a, **k: waits.append("ladder") or 0.0), \
                patch.object(CCH, "_wait_stream_retry_backoff", lambda *a, **k: waits.append("reconnect")):
            agent = AIAgent(model="mistral-5-0-flash", provider="mistral-acp", base_url=plugin._client.marker_base_url,
                            api_key="", api_mode="chat_completions", quiet_mode=True, skip_memory=True,
                            skip_background_review=True, skip_context_files=True, save_trajectories=False,
                            session_id="r14-signed-out-turn", platform="cli", max_iterations=4, enabled_toolsets=[])
            result = agent.run_conversation("Reply with OK.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(waits, [])
        self.assertIs(result.get("failed"), True)
        self.assertEqual(str(result.get("failure_reason")), "auth")
        final = result.get("final_response")
        self.assertIsInstance(final, str)
        self.assertIn("Sign in again: `" + command + "`.", final)
        self.assertTrue(command.endswith("/vibe-acp-local --sign-in"))
        self.assertIn(HINT, final)
        self.assertNotIn("--setup", final)


if __name__ == "__main__":
    unittest.main()
