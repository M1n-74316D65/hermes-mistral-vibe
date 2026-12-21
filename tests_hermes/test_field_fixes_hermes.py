"""r10 field fixes, Hermes-side tests H1 and H2 (brief: criteria 7 and 10).

Written before the code: both tests fail against today's __init__.py. This file runs
under Hermes' own runtime Python (the tests-hermes gate, PYTHONPATH=.:<Hermes checkout>).
"""
import importlib.util
from pathlib import Path
import sys
import unittest

import agent.model_metadata
import providers
from agent.error_classifier import FailoverReason, classify_api_error

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_field_fixes_hermes"
PROFILE_NAME = "mistral-acp-under-test"
BASE_URL = "process://mistral-vibe-native"
REAL_OPTIONS = [
    {"value": "mistral-medium-3.5", "name": "Mistral Medium 3.5", "description": "mistral-vibe-cli-latest"},
    {"value": "devstral-small", "name": "Devstral Small", "description": "devstral-small-latest"},
    {"value": "local", "name": "Devstral (local)", "description": "devstral"},
]
# The real wheel's session/new answer (brief, sources/r10-models-real.json), model option only.
REAL_SESSION = {"sessionId": "s-1", "configOptions": [
    {"id": "model", "currentValue": "mistral-medium-3.5", "options": REAL_OPTIONS}]}
REFUSAL = ("Unknown model 'mistral-large-4' for Mistral Vibe: this Vibe session offers "
           "mistral-medium-3.5, devstral-small, local.")
WARNING_TEXT = "Could not determine context length"

plugin = None
profile = None


def setUpModule():
    global plugin, profile
    spec = importlib.util.spec_from_file_location(PLUGIN_NAME, ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    spec.loader.exec_module(module)
    plugin = module
    profile = plugin.MistralACPProfile(name=PROFILE_NAME)
    providers.register_provider(profile)


def tearDownModule():
    providers._REGISTRY.pop(PROFILE_NAME, None)
    providers._SOURCES.pop(PROFILE_NAME, None)
    for name in [n for n in sys.modules if n == PLUGIN_NAME or n.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


def refuse(requested, session):
    """Return (the RuntimeError _select_requested_model raised, the recorded requests)."""
    transport = object.__new__(plugin.VibeTransport)
    requests = []

    def request(method, params):
        requests.append((method, params))

    try:
        transport._select_requested_model(session, request, requested)
    except RuntimeError as exc:
        return exc, requests
    raise AssertionError(f"_select_requested_model raised nothing for {requested!r}")


class FieldFixesHermesTest(unittest.TestCase):
    def test_unknown_model_is_model_not_found(self):
        many_session = {"sessionId": "s-1", "configOptions": [
            {"id": "model", "currentValue": "m01",
             "options": [{"value": f"m{i:02d}"} for i in range(1, 12)]}]}
        cases = [
            ("real session", REAL_SESSION, REFUSAL),
            ("no config options", {"sessionId": "s-1", "configOptions": []},
             "Unknown model 'mistral-large-4' for Mistral Vibe: this Vibe session offers none."),
            ("eleven offered values", many_session,
             "Unknown model 'mistral-large-4' for Mistral Vibe: this Vibe session offers m01, m02, m03, m04, m05, m06, m07, m08, m09, m10."),
        ]
        for label, session, expected in cases:
            with self.subTest(case=label):
                exception, requests = refuse("mistral-large-4", session)
                self.assertIs(type(exception), plugin.VibeModelNotOffered)
                self.assertIsInstance(exception, RuntimeError)
                self.assertEqual(str(exception), expected)
                self.assertEqual(requests, [])
                verdict = classify_api_error(exception, provider=PROFILE_NAME, model="mistral-large-4")
                self.assertEqual(verdict.reason, FailoverReason.model_not_found)
                self.assertIs(verdict.retryable, False)

    def test_context_length_reaches_hermes(self):
        self.assertIs(providers.get_provider_profile(PROFILE_NAME), profile)
        agent.model_metadata._FALLBACK_WARNED.discard(("mistral-5-0-flash", BASE_URL))
        with self.assertNoLogs("agent.model_metadata", level="WARNING"):
            value = agent.model_metadata.get_model_context_length(
                "mistral-5-0-flash", base_url=BASE_URL, provider=PROFILE_NAME)
        self.assertEqual(value, 400000)
        self.assertIs(type(value), int)
        agent.model_metadata._FALLBACK_WARNED.discard(("devstral-small", BASE_URL))
        with self.assertLogs("agent.model_metadata", level="WARNING") as logs:
            value = agent.model_metadata.get_model_context_length(
                "devstral-small", base_url=BASE_URL, provider=PROFILE_NAME)
        self.assertEqual(value, 256000)
        self.assertTrue(any(WARNING_TEXT in line and "'devstral-small'" in line
                            for line in logs.output))


if __name__ == "__main__":
    unittest.main()
