"""r13b Hermes-side tests R7 to R9 (brief B8, B9; facts RA1, RA2): Hermes' reasoning setting reaches the plugin's
ACP payload, under Hermes' runtime Python.

R7 runs Hermes v1.0.7's own resolve_reasoning_config and build_api_kwargs for provider `mistral-acp` (this
repository's plugin, loaded under its own module name), then the plugin's client with a recording ACP session in
place of Vibe; R8 and R9 read the profile hook and the client alone. No test starts Vibe.

Hermes' `hermes_bootstrap` module is replaced by a stub before Hermes' agent is imported: the real one acts on the
live install (it finishes an interrupted update), which no test may touch.
"""
import importlib
import importlib.util
import socket
import sys
import types
import unittest
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_reasoning_hermes"
METHOD = "_hermes/v1/complete"
RESULT = {"model": "mistral-5-0-flash", "message": {"content": "OK"},
          "usage": {"prompt_tokens": 5, "completion_tokens": 1, "cached_tokens": 0}}
# agent.reasoning_effort -> the `reasoning_effort` keyword the client's create() gets (None: no keyword), RA2.
SETTINGS = {"": None, "none": "none", "minimal": "minimal", "low": "low", "medium": "medium", "high": "high",
            "xhigh": "xhigh", "max": "max", "ultra": "max", "hgih": None}
WORDS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

plugin = None


def setUpModule():
    global plugin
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


def tearDownModule():
    for name in [n for n in sys.modules if n == PLUGIN_NAME or n.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


def recording_client():
    """The plugin's client class over a recording ACP session (no Vibe); returns (client, recorded payloads)."""
    payloads = []

    class RecordingACP:
        @contextmanager
        def _session(self, seconds, *, allow_file_requests):
            def send(method, params, **options):
                payloads.append((method, params))
                return dict(RESULT)
            yield {"sessionId": "s-1"}, send

        def _select_requested_model(self, session, request, requested):
            pass

    cls = plugin._native.client_class(RecordingACP, ContextVar("r13b-reasoning", default=None),
                                      sys.modules[PLUGIN_NAME + ".live_stream"])
    return cls(), payloads


class ReasoningHermesTest(unittest.TestCase):
    def test_setting_reaches_the_payload(self):
        resolve_reasoning_config = importlib.import_module("hermes_constants").resolve_reasoning_config
        build_api_kwargs = importlib.import_module("agent.chat_completion_helpers").build_api_kwargs
        providers = importlib.import_module("providers")
        AIAgent = importlib.import_module("run_agent").AIAgent
        self.assertIs(type(providers.get_provider_profile("mistral-acp")), plugin.MistralACPProfile)
        self.assertEqual(len(SETTINGS), 10)
        for value, expected in SETTINGS.items():
            with self.subTest(value=value):
                config = resolve_reasoning_config({"agent": {"reasoning_effort": value}}, "mistral-5-0-flash")
                agent = AIAgent(model="mistral-5-0-flash", provider="mistral-acp",
                                base_url=plugin._client.marker_base_url, api_key="", api_mode="chat_completions",
                                quiet_mode=True, skip_memory=True, skip_background_review=True,
                                skip_context_files=True, save_trajectories=False, session_id="r13b-reasoning",
                                platform="cli", enabled_toolsets=[], reasoning_config=config)
                kwargs = build_api_kwargs(agent, [{"role": "user", "content": "hi"}])
                self.assertEqual(kwargs.get("reasoning_effort"), expected)
                self.assertNotIn("temperature", kwargs)
                client, payloads = recording_client()
                client._create_chat_completion(**kwargs)
                self.assertEqual(len(payloads), 1)
                method, payload = payloads[0]
                self.assertEqual(method, METHOD)
                if expected is None:
                    self.assertNotIn("reasoning", payload)
                else:
                    self.assertEqual(payload["reasoning"], expected)

    def test_profile_hook(self):
        profile = plugin.MistralACPProfile(name="mistral-acp-reasoning-under-test")
        cases = [
            (None, {}),
            ("high", {}),
            ({}, {}),
            ({"enabled": False}, {"reasoning_effort": "none"}),
            ({"enabled": False, "effort": "high"}, {"reasoning_effort": "none"}),
            ({"enabled": True}, {}),
            ({"enabled": True, "effort": "ultra"}, {}),
            ({"enabled": True, "effort": "High"}, {}),
            ({"enabled": True, "effort": "none"}, {}),
            ({"enabled": True, "effort": ""}, {}),
            ({"enabled": True, "effort": 1}, {}),
            ({"enabled": True, "effort": None}, {}),
            ({"enabled": 0, "effort": "low"}, {"reasoning_effort": "low"}),
        ] + [({"enabled": True, "effort": word}, {"reasoning_effort": word}) for word in WORDS[1:]]
        self.assertEqual(len(cases), 19)
        for config, top_level in cases:
            with self.subTest(config=config):
                first = profile.build_api_kwargs_extras(reasoning_config=config, model="mistral-5-0-flash",
                                                        supports_reasoning=True, base_url="x")
                second = profile.build_api_kwargs_extras(reasoning_config=config)
                self.assertEqual(first, ({}, top_level))
                self.assertEqual(second, ({}, top_level))
                self.assertIsNot(first[0], second[0])
                self.assertIsNot(first[1], second[1])
        self.assertEqual(profile.build_api_kwargs_extras(), ({}, {}))

    def test_client_sends_the_seven_words_only(self):
        values = list(WORDS) + ["ultra", "lowest", "off", "", "LOW", " low", None, 1, True, ["low"], {"low": 1}]
        self.assertEqual(len(values), 18)
        for value in values:
            with self.subTest(value=repr(value)):
                client, payloads = recording_client()
                client._create_chat_completion(model="mistral-5-0-flash", messages=[{"role": "user", "content": "hi"}],
                                               reasoning_effort=value)
                self.assertEqual(len(payloads), 1)
                payload = payloads[0][1]
                if value in WORDS:
                    self.assertEqual(payload["reasoning"], value)
                else:
                    self.assertNotIn("reasoning", payload)
        client, payloads = recording_client()
        client._create_chat_completion(model="mistral-5-0-flash", messages=[{"role": "user", "content": "hi"}])
        self.assertNotIn("reasoning", payloads[0][1])


if __name__ == "__main__":
    unittest.main()
