"""r12 contract tests C1 to C3: the models the real Vibe 3.2.7 offers at session/new, with and
without a model catalog, through the real launcher against the local fake (brief K1, K2 and K10)."""
import importlib.util
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import fake_catalog
import fake_mistral
from test_contract_wire import VibeContractCase

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
PATHS_WAIT = 4.0
CATALOG_GET = "/v1/model-catalog?surface=vibe-code"
GET_PATHS = {fake_mistral.MANAGED_CONFIG_PATH, "/v1/models/mistral-large-4-0", CATALOG_GET}

native = None


def setUpModule():
    global native
    spec = importlib.util.spec_from_file_location("mistral_acp_catalog_contract_native",
                                                  ROOT / "native_provider.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)


REAL7_OPTIONS = [
    {"value": "mistral-large-4-0", "name": "Mistral Large 4", "description": "mistral-large-4-0", "_meta": {"thinking_levels": ["low", "medium", "high"]}},
    {"value": "mistral-5-0-flash", "name": "Mistral 5 Flash (Preview)", "description": "mistral-5-0-flash", "_meta": {"thinking_levels": ["low", "high", "max"]}},
    {"value": "mistral-5-0-nano", "name": "Mistral 5 Nano (Preview)", "description": "mistral-5-0-nano", "_meta": {"thinking_levels": ["low", "high", "max"]}},
    {"value": "mistral-medium-latest", "name": "Mistral Medium 3.5", "description": "mistral-medium-latest", "_meta": {"thinking_levels": ["off", "high"]}},
    {"value": "zai-glm-5-3", "name": "GLM 5.3 (Mistral Hosted)", "description": "zai-glm-5-3", "_meta": {"thinking_levels": ["low", "high", "max"]}},
    {"value": "zai-glm-5-3-flash", "name": "GLM 5.3 Flash (Mistral Hosted)", "description": "zai-glm-5-3-flash", "_meta": {"thinking_levels": ["low", "high", "max"]}},
    {"value": "deepseek-v4-1-flash-1017", "name": "DeepSeek V4.1 Flash (Mistral Hosted)", "description": "deepseek-v4-1-flash-1017", "_meta": {"thinking_levels": ["off", "low", "high", "max"]}},
]
REAL7_ROWS = [
    {"id": "mistral-large-4-0", "label": "Mistral Large 4"},
    {"id": "mistral-5-0-flash", "label": "Mistral 5 Flash (Preview)"},
    {"id": "mistral-5-0-nano", "label": "Mistral 5 Nano (Preview)"},
    {"id": "mistral-medium-latest", "label": "Mistral Medium 3.5"},
    {"id": "zai-glm-5-3", "label": "GLM 5.3 (Mistral Hosted)"},
    {"id": "zai-glm-5-3-flash", "label": "GLM 5.3 Flash (Mistral Hosted)"},
    {"id": "deepseek-v4-1-flash-1017", "label": "DeepSeek V4.1 Flash (Mistral Hosted)"},
]


class ContractCatalogTest(VibeContractCase):
    """C1 to C3: the session/new model option and `offered_models`, with and without a catalog."""

    def start_with_catalog(self, catalog):
        """Start with fake_mistral.FakeMistral patched to a CatalogFake carrying `catalog`."""
        def make(scenario, **kwargs):
            return fake_catalog.CatalogFake(scenario, catalog, **kwargs)
        with patch.object(fake_mistral, "FakeMistral", make):
            self.start("text")
        self.assertIs(type(self.fake), fake_catalog.CatalogFake)

    def session_new(self):
        """initialize then session/new, exactly as open_session does; return the whole session/new answer."""
        answer, _ = self.call("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                             "clientInfo": {"name": "contract-test", "version": "0"}})
        self.assertIn("result", answer)
        answer, _ = self.call("session/new", {"cwd": str(self.cwd), "mcpServers": []})
        self.session_id = (answer.get("result") or {}).get("sessionId")
        self.assertIsInstance(self.session_id, str)
        return answer

    def model_option(self, answer):
        """The one configOptions item whose id is "model"."""
        options = [item for item in answer["result"]["configOptions"] if item.get("id") == "model"]
        self.assertEqual(len(options), 1)
        return options[0]

    def wait_for_get_paths(self, expected):
        """Poll the fake's snapshot until its GET paths contain every path of `expected`; return it."""
        end = time.monotonic() + PATHS_WAIT
        while True:
            snapshot = self.fake.snapshot()
            paths = {entry["path"] for entry in snapshot if entry["method"] == "GET"}
            if expected <= paths:
                return snapshot
            if time.monotonic() >= end:
                self.fail(f"the fake never saw the GET paths {sorted(expected - paths)}")
            time.sleep(0.05)

    def test_session_new_offers_the_catalog(self):
        self.start_with_catalog(fake_catalog.REAL7)
        answer = self.session_new()
        option = self.model_option(answer)
        self.assertEqual(option["currentValue"], "mistral-large-4-0")
        self.assertEqual(
            [{key: item.get(key) for key in ("value", "name", "description", "_meta")}
             for item in option["options"]],
            REAL7_OPTIONS)
        self.assertEqual(native.offered_models(answer["result"]), REAL7_ROWS)
        requests = self.wait_for_get_paths(GET_PATHS)
        self.assertEqual({entry["path"] for entry in requests if entry["method"] == "GET"}, GET_PATHS)
        self.assertEqual([entry for entry in requests if entry["method"] == "POST"], [])
        for entry in requests:
            # Every request, the model-catalog GET included, carries the test key.
            self.assertEqual(entry["headers"].get("authorization"), f"Bearer {KEY}")

    def test_catalog_filters_on_the_wheel(self):
        self.start_with_catalog(fake_catalog.FILTERS)
        answer = self.session_new()
        option = self.model_option(answer)
        self.assertEqual(option["currentValue"], "mistral-large-4-0")
        # Vibe itself drops no-tools-model, locked-unknown and other-provider.
        self.assertEqual([item.get("value") for item in option["options"]],
                         [row["id"] for row in REAL7_ROWS] + ["bad id", "x" * 81, "escape-label"])
        escape = [item for item in option["options"] if item.get("value") == "escape-label"]
        self.assertEqual(len(escape), 1)
        self.assertEqual(escape[0]["name"], "Bad\x1b[31mlabel")
        self.assertEqual(native.offered_models(answer["result"]),
                         REAL7_ROWS + [{"id": "escape-label", "label": "escape-label"}])
        requests = self.wait_for_get_paths(GET_PATHS)
        self.assertEqual([entry for entry in requests if entry["method"] == "POST"], [])

    def test_no_catalog_offers_only_the_default(self):
        self.start("text")
        answer = self.session_new()
        option = self.model_option(answer)
        self.assertEqual([item.get("value") for item in option["options"]], ["mistral-large-4-0"])
        self.assertEqual(native.offered_models(answer["result"]),
                         [{"id": "mistral-large-4-0", "label": "Mistral Large 4"}])
        self.assertIs(type(self.fake), fake_mistral.FakeMistral)

    def test_models_extension_returns_metadata(self):
        self.start_with_catalog(fake_catalog.REAL7)
        self.session_new()
        answer, _ = self.call("_hermes/v1/models", {"sessionId": self.session_id})
        self.assertNotIn("error", answer)
        meta = native.parse_model_metadata(answer.get("result"))
        self.assertIn("mistral-large-4-0", meta)
        entry = meta["mistral-large-4-0"]
        self.assertIsInstance(entry["supportsImages"], bool)
        if entry["contextLength"] is not None:
            self.assertGreaterEqual(entry["contextLength"], 1024)
            self.assertLessEqual(entry["contextLength"], 10_000_000)


if __name__ == "__main__":
    unittest.main()
