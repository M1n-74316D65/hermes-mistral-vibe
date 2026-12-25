"""r12 Hermes-side tests: the models Hermes lists for this provider, the memo, the fallback and the
context windows (brief K2 to K7 and K10; H1 to H6 and the adversarial cases). They run under Hermes' own runtime
Python; no test starts the real Vibe: `_discover` is a recorder, or the launcher is a fake ACP agent."""
import ast
import contextlib
import dataclasses
import importlib.util
import inspect
import io
import json
import logging
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import types
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import agent.model_metadata
import providers
from agent.error_classifier import FailoverReason, classify_api_error
from hermes_cli import model_setup_flows, models, models_validate
from providers.base import ProviderProfile

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_catalog_hermes"
PROFILE_NAME = "mistral-acp-catalog-under-test"
BASE_URL = "process://mistral-vibe-native"
HOME_A = "home-a"
HOME_B = "home-b"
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
REAL7_IDS = [row["id"] for row in REAL7_ROWS]
REAL7_NOTES = {row["id"]: row["label"] for row in REAL7_ROWS}
REAL7_PICKER = [{"id": row["id"], "label": row["label"], "note": row["label"]} for row in REAL7_ROWS]
K7 = {"mistral-large-4-0": 400000, "mistral-5-0-flash": 400000, "mistral-5-0-nano": 400000,
      "mistral-medium-latest": 262144, "zai-glm-5-3": 400000, "zai-glm-5-3-flash": 400000,
      "deepseek-v4-1-flash-1017": 400000}
REFUSAL_5_FLASH = ("Unknown model 'mistral-5-flash' for Mistral Vibe: this Vibe session offers "
                   "mistral-large-4-0, mistral-5-0-flash, mistral-5-0-nano, mistral-medium-latest, zai-glm-5-3, "
                   "zai-glm-5-3-flash, deepseek-v4-1-flash-1017.")
WARNING_TEXT = "Could not determine context length"

FAKE_AGENT = r"""import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
mode, record = sys.argv[1], sys.argv[2]
Path(record + ".pid").write_text(str(os.getpid()), encoding="utf-8")
with open(record + ".start", "a", encoding="utf-8") as handle:
    handle.write(json.dumps({"argv": sys.argv[1:], "env": dict(os.environ)}) + "\n")
sys.stderr.write("KEYMARK-stderr\n")
sys.stderr.flush()
if mode == "exit":
    sys.exit(3)


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    try:
        message = json.loads(line)
    except ValueError:
        continue
    method = message.get("method") if isinstance(message, dict) else None
    if not isinstance(method, str):
        continue
    with open(record, "a", encoding="utf-8") as handle:
        handle.write(method + "\n")
    if "id" not in message:
        continue
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"protocolVersion": 1}})
    elif method == "session/new" and mode == "hang":
        time.sleep(60)
    elif method == "session/new" and mode == "error":
        send({"jsonrpc": "2.0", "id": message["id"],
              "error": {"code": -32000, "message": "Missing API key for mistral provider."}})
    elif method == "session/new":
        options = json.loads((HERE / (mode + ".json")).read_text(encoding="utf-8"))
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"sessionId": "s-1", "configOptions": [
            {"id": "model", "name": "Model", "currentValue": "mistral-large-4-0", "category": "model",
             "type": "select", "options": options}]}})
    else:
        send({"jsonrpc": "2.0", "id": message["id"],
              "error": {"code": -32601, "message": "Method not found: " + method}})
"""

HOSTILE_OPTIONS = [
    {"value": "mistral-5-0-flash", "name": "Mistral 5 Flash (Preview)"},
    {"value": "esc\u001b[31m", "name": "Escape in id"},
    {"value": "new\nline", "name": "Newline in id"},
    {"value": "trail\n", "name": "Trailing newline in id"},
    {"value": "x" * 81, "name": "Eighty-one"},
    {"value": "caf\u00e9", "name": "Non-ASCII id"},
    {"value": 7, "name": "Int id"},
    {"value": None, "name": "None id"},
    {"value": ["a"], "name": "List id"},
    "not-a-dict",
    {"value": "mistral-5-0-flash", "name": "Duplicate"},
    {"value": "escape-label", "name": "Bad\u001b[31mlabel"},
    {"value": "newline-label", "name": "Bad\nlabel"},
    {"value": "long-label", "name": "L" * 81},
    {"value": "unicode-label", "name": "Caf\u00e9"},
    {"value": "type-label", "name": 7},
] + [{"value": f"m{i:02d}", "name": f"Model {i:02d}"} for i in range(40)]
HOSTILE_ROWS = [
    {"id": "mistral-5-0-flash", "label": "Mistral 5 Flash (Preview)"},
    {"id": "escape-label", "label": "escape-label"},
    {"id": "newline-label", "label": "newline-label"},
    {"id": "long-label", "label": "long-label"},
    {"id": "unicode-label", "label": "unicode-label"},
    {"id": "type-label", "label": "type-label"},
] + [{"id": f"m{i:02d}", "label": f"Model {i:02d}"} for i in range(26)]
HOSTILE_TEXTS = ["\u001b", "new\nline", "trail\n", "x" * 81, "caf\u00e9", "Caf\u00e9", "Bad", "L" * 81,
                 "Escape in id", "Non-ASCII id", "Int id"]
HOSTILE_PICKER = [{"id": row["id"], "label": row["label"], "note": row["label"] if row["label"] != row["id"] else ""}
                  for row in HOSTILE_ROWS]

AUDIT = {"on": False, "writes": [], "reads": [], "watched": ()}
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
WRITE_EVENTS = ("os.rename", "os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.symlink", "os.link",
                "os.chmod", "os.utime", "shutil.copyfile", "shutil.copymode", "shutil.move", "shutil.rmtree")


def audit_hook(event, args):
    """Records, while AUDIT["on"] is set, every write-like event and every read of a watched folder."""
    if not AUDIT["on"]:
        return
    # An "open" whose first argument is an int is an open file descriptor (a pipe), not a file on disk.
    if event == "open" and args and not isinstance(args[0], int):
        path = str(args[0])
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else None
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & WRITE_FLAGS):
            AUDIT["writes"].append((event, path))
        if any(path.startswith(folder) for folder in AUDIT["watched"]):
            AUDIT["reads"].append((event, path))
    elif event in WRITE_EVENTS:
        AUDIT["writes"].append((event, repr(args)[:200]))
    elif event in ("os.listdir", "os.scandir") and args:
        path = str(args[0])
        if any(path.startswith(folder) for folder in AUDIT["watched"]):
            AUDIT["reads"].append((event, path))


FORBIDDEN = [row["id"] for row in REAL7_ROWS] + [row["label"] for row in REAL7_ROWS] + ["KEYMARK-stderr",
            "Missing API key for mistral provider.", "exited early"]

plugin = None
profile = None
REGISTERED = None
REAL_DISCOVER = None


def setUpModule():
    global plugin, profile, REGISTERED, REAL_DISCOVER
    spec = importlib.util.spec_from_file_location(PLUGIN_NAME, ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    spec.loader.exec_module(module)
    plugin = module
    REGISTERED = providers.get_provider_profile("mistral-acp")
    profile = dataclasses.replace(REGISTERED, name=PROFILE_NAME, aliases=())
    providers.register_provider(profile)
    REAL_DISCOVER = getattr(plugin, "_discover", None)
    sys.addaudithook(audit_hook)


def tearDownModule():
    providers._REGISTRY.pop(PROFILE_NAME, None)
    providers._SOURCES.pop(PROFILE_NAME, None)
    for name in [key for key in sys.modules if key == PLUGIN_NAME or key.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


class CatalogCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.hermes_home = self.tmp / "hermes-home"
        self.hermes_home.mkdir()
        env_patcher = patch.dict(os.environ, {"HERMES_HOME": str(self.hermes_home)})
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        self.calls = []
        self.result = tuple(REAL7_ROWS)
        self.delay = 0.0
        self.gate = None
        self.entered = threading.Event()
        self.ended = None
        self.home = HOME_A
        discover_patcher = patch.object(plugin, "_discover", self.recorder, create=True)
        discover_patcher.start()
        self.addCleanup(discover_patcher.stop)
        home_patcher = patch.object(plugin._native, "_pool_home", self.pool_home)
        home_patcher.start()
        self.addCleanup(home_patcher.stop)
        plugin._DISCOVERED.clear()
        self.addCleanup(plugin._DISCOVERED.clear)

    def recorder(self):
        self.calls.append(time.monotonic())
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(5)
        if self.delay:
            time.sleep(self.delay)
        self.ended = time.monotonic()
        return self.result

    def pool_home(self):
        return self.home

    def quiet(self, function, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return function(*args, **kwargs)


class HermesListTest(CatalogCase):
    def test_hermes_lists_the_discovered_models(self):
        self.assertEqual(models.provider_model_ids(PROFILE_NAME), REAL7_IDS)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(models.provider_model_ids(PROFILE_NAME), REAL7_IDS)
        self.assertEqual(len(self.calls), 1)
        entry = plugin._DISCOVERED[HOME_A]
        self.assertIs(type(entry), tuple)
        self.assertEqual(len(entry), 2)
        self.assertIs(type(entry[0]), float)
        self.assertEqual(entry[1], tuple(REAL7_ROWS))
        self.assertGreaterEqual(entry[0], self.ended)
        models.clear_provider_models_cache()
        self.assertEqual(plugin._DISCOVERED, {})
        self.assertEqual(models.provider_model_ids(PROFILE_NAME), REAL7_IDS)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(models.merge_profile_catalog(PROFILE_NAME, profile, profile.fetch_models()),
                         REAL7_IDS)
        self.assertEqual(self.quiet(model_setup_flows._plugin_flow_live_rows, profile, "", ""),
                         (REAL7_IDS, REAL7_NOTES))
        first = profile.discover_models()
        self.assertEqual(first, REAL7_PICKER)
        self.assertIs(type(first), list)
        first[0]["id"] = "changed"
        first[1]["note"] = "changed"
        first.append({"id": "x", "label": "x", "note": ""})
        second = profile.discover_models()
        self.assertEqual(second, REAL7_PICKER)
        self.assertIsNot(first, second)
        self.assertIsNot(first[2], second[2])
        ids = profile.fetch_models()
        self.assertEqual(ids, REAL7_IDS)
        self.assertIs(type(ids), list)
        ids.append("x")
        self.assertEqual(profile.fetch_models(), REAL7_IDS)
        self.assertEqual(profile.fetch_models(api_key="KEYMARK-not-a-real-provider-key",
                                             base_url="http://127.0.0.1:9", timeout=0.1),
                         REAL7_IDS)
        self.assertEqual(len(self.calls), 2)

    def test_one_discovery_at_a_time(self):
        self.delay = 0.3
        barrier = threading.Barrier(2)
        results = []

        def worker():
            barrier.wait(10)
            results.append(profile.discover_models())

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        for thread in threads:
            self.assertFalse(thread.is_alive())
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(results), 2)
        for index, result in enumerate(results):
            with self.subTest(index=index):
                self.assertEqual(result, REAL7_PICKER)
        self.assertGreaterEqual(plugin._DISCOVERED[HOME_A][0], self.ended)

    def test_memo_per_home(self):
        self.assertEqual(profile.discover_models(), REAL7_PICKER)
        self.assertEqual(len(self.calls), 1)
        entry_a = plugin._DISCOVERED[HOME_A]
        self.home = HOME_B
        self.assertEqual(profile.discover_models(), REAL7_PICKER)
        self.assertEqual(len(self.calls), 2)
        self.assertIs(plugin._DISCOVERED[HOME_A], entry_a)
        self.assertEqual(set(plugin._DISCOVERED), {HOME_A, HOME_B})
        self.home = HOME_A
        self.assertEqual(profile.discover_models(), REAL7_PICKER)
        self.assertEqual(len(self.calls), 2)

    def test_invalidate_during_discovery(self):
        self.gate = threading.Event()
        results = []
        b_done = []

        def run_discovery():
            results.append(profile.discover_models())

        def run_invalidate():
            profile.invalidate_catalog_cache()
            b_done.append(time.monotonic())

        thread_a = threading.Thread(target=run_discovery)
        thread_a.start()
        self.assertTrue(self.entered.wait(5))
        thread_b = threading.Thread(target=run_invalidate)
        thread_b.start()
        time.sleep(0.2)
        self.gate.set()
        thread_a.join(10)
        thread_b.join(10)
        self.assertFalse(thread_a.is_alive())
        self.assertFalse(thread_b.is_alive())
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0], REAL7_PICKER)
        self.assertEqual(len(b_done), 1)
        self.assertGreaterEqual(b_done[0], self.ended)
        self.assertEqual(plugin._DISCOVERED, {})
        self.assertEqual(profile.discover_models(), REAL7_PICKER)
        self.assertEqual(len(self.calls), 2)


class ValidationContextTest(CatalogCase):
    def test_validation_and_context(self):
        verdict = models_validate.validate_requested_model("mistral-5-0-flash", PROFILE_NAME)
        self.assertIs(verdict["accepted"], True)
        self.assertIs(verdict["recognized"], True)
        self.assertIs(verdict["message"], None)
        alias_verdict = models_validate.validate_requested_model("mistral-5-flash", PROFILE_NAME)
        self.assertIs(alias_verdict["accepted"], True)
        self.assertIs(alias_verdict["recognized"], True)
        unrecognized = ["mistral-medium-3.5", "mistral-unknown-99"]
        self.assertEqual(len(unrecognized), 2)
        for model in unrecognized:
            with self.subTest(model=model):
                verdict = models_validate.validate_requested_model(model, PROFILE_NAME)
                self.assertIs(verdict["recognized"], False)
        self.assertEqual(len(K7), 7)
        for model, window in K7.items():
            with self.subTest(model=model):
                agent.model_metadata._FALLBACK_WARNED.discard((model, BASE_URL))
                with self.assertNoLogs("agent.model_metadata", level="WARNING"):
                    value = agent.model_metadata.get_model_context_length(
                        model, base_url=BASE_URL, provider=PROFILE_NAME)
                self.assertEqual(value, window)
                self.assertIs(type(value), int)
        agent.model_metadata._FALLBACK_WARNED.discard(("mistral-6-0-preview", BASE_URL))
        with self.assertLogs("agent.model_metadata", level="WARNING") as logs:
            value = agent.model_metadata.get_model_context_length(
                "mistral-6-0-preview", base_url=BASE_URL, provider=PROFILE_NAME)
        self.assertEqual(value, 256000)
        self.assertTrue(any(WARNING_TEXT in line and "'mistral-6-0-preview'" in line
                            for line in logs.output))
        self.assertEqual(len(self.calls), 1)


class FallbackTest(CatalogCase):
    def test_no_discovery_falls_back(self):
        self.result = None
        self.assertEqual(models.provider_model_ids(PROFILE_NAME), ["mistral-large-4-0"])
        self.assertEqual(len(self.calls), 1)
        models.clear_provider_models_cache()
        self.assertEqual(models.cached_provider_model_ids(PROFILE_NAME), ["mistral-large-4-0"])
        self.assertEqual(len(self.calls), 2)
        path = models._provider_models_cache_path()
        self.assertEqual(path.parent, self.hermes_home)
        stored = json.loads(path.read_text(encoding="utf-8"))[PROFILE_NAME]
        self.assertEqual(stored["models"], ["mistral-large-4-0"])
        self.assertIs(stored["fallback"], True)
        self.assertIsNone(profile.discover_models())
        self.assertIsNone(profile.fetch_models())
        self.assertEqual(len(self.calls), 2)
        plugin._DISCOVERED[HOME_A] = (time.monotonic() - 59, None)
        self.assertIsNone(profile.discover_models())
        self.assertEqual(len(self.calls), 2)
        plugin._DISCOVERED[HOME_A] = (time.monotonic() - 61, None)
        self.assertIsNone(profile.discover_models())
        self.assertEqual(len(self.calls), 3)
        self.home = None
        snapshot = dict(plugin._DISCOVERED)
        self.assertIsNone(profile.discover_models())
        self.assertIsNone(profile.fetch_models())
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(plugin._DISCOVERED, snapshot)

        def raising_pool_home():
            raise RuntimeError("KEYMARK-scope")

        with patch.object(plugin._native, "_pool_home", raising_pool_home):
            self.assertIsNone(profile.discover_models())
            self.assertIsNone(profile.fetch_models())
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(profile.fallback_models, ("mistral-large-4-0",))
        self.assertEqual(profile.model_aliases, plugin.DEFAULT_MODEL_ALIASES)

    def test_durations(self):
        self.assertEqual(plugin.DISCOVERY_TTL, 600.0)
        self.assertIs(type(plugin.DISCOVERY_TTL), float)
        self.assertEqual(plugin.DISCOVERY_RETRY, 60.0)
        self.assertIs(type(plugin.DISCOVERY_RETRY), float)
        self.assertEqual(plugin.DISCOVERY_TIMEOUT, 10.0)
        self.assertIs(type(plugin.DISCOVERY_TIMEOUT), float)
        self.assertEqual(plugin.VIBE_DEFAULT_MODEL, "mistral-large-4-0")
        self.assertIs(type(plugin._DISCOVERY_LOCK), type(threading.Lock()))
        self.assertIs(type(plugin._DISCOVERED), dict)
        NANO = ({"id": "mistral-5-0-nano", "label": "Mistral 5 Nano (Preview)"},)
        NANO_PICKER = [{"id": "mistral-5-0-nano", "label": "Mistral 5 Nano (Preview)",
                        "note": "Mistral 5 Nano (Preview)"}]
        plugin._DISCOVERED[HOME_A] = (time.monotonic() - 599, NANO)
        self.assertEqual(profile.discover_models(), NANO_PICKER)
        self.assertEqual(self.calls, [])
        plugin._DISCOVERED[HOME_A] = (time.monotonic() - 61, NANO)
        self.assertEqual(profile.discover_models(), NANO_PICKER)
        self.assertEqual(self.calls, [])
        plugin._DISCOVERED[HOME_A] = (time.monotonic() - 601, NANO)
        self.assertEqual(profile.discover_models(), REAL7_PICKER)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(plugin._DISCOVERED[HOME_A][1], tuple(REAL7_ROWS))


class ProfileShapeTest(CatalogCase):
    def test_profile_hooks_only(self):
        overridden = {name for name, value in vars(plugin.MistralACPProfile).items()
                      if callable(value) and not name.startswith("__") and hasattr(ProviderProfile, name)}
        self.assertEqual(overridden, {"create_client", "get_model_context_length", "resolve_aux_model",
                                      "discover_models", "fetch_models", "invalidate_catalog_cache",
                                      "build_api_kwargs_extras", "fetch_account_usage"})
        kept = ("picker_catalog", "static_models", "catalog_credential_files", "model_capabilities",
                "live_context_length")
        self.assertEqual(len(kept), 5)
        for name in kept:
            with self.subTest(name=name):
                self.assertNotIn(name, vars(plugin.MistralACPProfile))
        self.assertNotIn("live_context_length", vars(plugin.MistralACPProfile))
        self.assertIs(plugin.MistralACPProfile.live_context_length, ProviderProfile.live_context_length)
        self.assertIsNone(REGISTERED.picker_catalog)
        self.assertEqual(REGISTERED.static_models, ())
        self.assertEqual(REGISTERED.catalog_credential_files, ())
        self.assertEqual(REGISTERED.model_capabilities, {})
        fetch_signature = inspect.signature(plugin.MistralACPProfile.fetch_models)
        fetch_parameters = list(fetch_signature.parameters.values())
        self.assertEqual(len(fetch_parameters), 4)
        self.assertEqual([parameter.name for parameter in fetch_parameters],
                         ["self", "api_key", "base_url", "timeout"])
        self.assertIs(fetch_parameters[1].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(fetch_parameters[2].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(fetch_parameters[3].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(fetch_parameters[1].default, None)
        self.assertIs(fetch_parameters[2].default, None)
        self.assertEqual(fetch_parameters[3].default, 8.0)
        discover_signature = inspect.signature(plugin.MistralACPProfile.discover_models)
        discover_parameters = list(discover_signature.parameters.values())
        self.assertEqual(len(discover_parameters), 2)
        self.assertEqual([parameter.name for parameter in discover_parameters], ["self", "kwargs"])
        self.assertIs(discover_parameters[1].kind, inspect.Parameter.VAR_KEYWORD)
        self.assertEqual(profile.discover_models(api_key="x", base_url="y"), REAL7_PICKER)

    def test_registration_keywords(self):
        source = (ROOT / "__init__.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id == "MistralACPProfile"]
        self.assertEqual(len(calls), 1)
        keywords = {keyword.arg for keyword in calls[0].keywords}
        self.assertEqual(keywords, {"name", "aliases", "api_mode", "display_name", "description",
                                    "signup_url", "env_vars", "base_url", "auth_type", "process_command",
                                    "process_args", "login_args", "supports_health_check", "supports_vision",
                                    "supports_streaming", "forwards_max_tokens", "fallback_models",
                                    "model_aliases", "classify_api_error", "account_card", "account_status",
                                    "start_device_login", "poll_device_login", "save_device_login",
                                    "disconnect_account", "auth_handler"})
        values = {keyword.arg: keyword.value for keyword in calls[0].keywords}
        self.assertEqual(ast.literal_eval(values["fallback_models"]), ("mistral-large-4-0",))
        self.assertIs(ast.literal_eval(values["forwards_max_tokens"]), True)
        self.assertEqual(ast.unparse(values["model_aliases"]), "dict(DEFAULT_MODEL_ALIASES)")
        self.assertEqual(REGISTERED.name, "mistral-acp")
        self.assertEqual(REGISTERED.aliases, ("vibe-acp", "mistral-vibe-acp", "mistral-acp-native"))
        self.assertEqual(REGISTERED.api_mode, "chat_completions")
        self.assertEqual(REGISTERED.display_name, "Mistral Vibe (subscription)")
        self.assertEqual(REGISTERED.description,
                         "Local Vibe ACP with structured Hermes-owned tools and live streaming")
        self.assertEqual(REGISTERED.signup_url, "https://console.mistral.ai/")
        self.assertEqual(REGISTERED.env_vars, ())
        self.assertEqual(REGISTERED.base_url, BASE_URL)
        self.assertEqual(REGISTERED.auth_type, "external_process")
        self.assertEqual(REGISTERED.process_command, plugin.VibeTransport.default_command)
        self.assertTrue(REGISTERED.process_command.endswith("vibe-acp-local"))
        self.assertEqual(REGISTERED.process_args, ("--hermes-native",))
        self.assertEqual(REGISTERED.login_args, ("--sign-in",))
        self.assertIs(REGISTERED.supports_health_check, False)
        self.assertIs(REGISTERED.supports_vision, True)
        self.assertIs(REGISTERED.supports_streaming, True)
        self.assertIs(REGISTERED.forwards_max_tokens, True)
        self.assertEqual(REGISTERED.fallback_models, ("mistral-large-4-0",))
        self.assertEqual(REGISTERED.model_aliases, plugin.DEFAULT_MODEL_ALIASES)
        lines = source.splitlines()
        starts = [position for position, line in enumerate(lines)
                  if line.startswith("VIBE_DEFAULT_MODEL = ")]
        self.assertEqual(len(starts), 1)
        position = starts[0]
        window = lines[max(0, position - 5):position + 1]
        self.assertTrue(any("vibe/core/config/vibe_schema.py:259-273" in line for line in window))


class FakeAgentCase(CatalogCase):
    def setUp(self):
        super().setUp()
        self.agent_dir = self.tmp / "agent"
        self.agent_dir.mkdir()
        (self.agent_dir / "fake_agent.py").write_text(FAKE_AGENT, encoding="utf-8")
        (self.agent_dir / "real7.json").write_text(json.dumps(REAL7_OPTIONS), encoding="utf-8")
        (self.agent_dir / "default-only.json").write_text(json.dumps(REAL7_OPTIONS[:1]), encoding="utf-8")
        (self.agent_dir / "hostile.json").write_text(json.dumps(HOSTILE_OPTIONS), encoding="utf-8")
        (self.tmp / "ws").mkdir()
        env_patcher = patch("agent.acp_client._build_subprocess_env",
                            return_value={"PATH": "/usr/bin:/bin", "HOME": str(self.tmp)})
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        discover_patcher = patch.object(plugin, "_discover", REAL_DISCOVER)
        discover_patcher.start()
        self.addCleanup(discover_patcher.stop)
        command_patcher = patch.object(plugin.VibeTransport, "default_command", str(self.tmp / "no-launcher"))
        command_patcher.start()
        self.addCleanup(command_patcher.stop)
        args_patcher = patch.object(plugin.VibeTransport, "default_args", ())
        args_patcher.start()
        self.addCleanup(args_patcher.stop)
        self.pids = []
        self.addCleanup(self.kill_left)

    def use_agent(self, mode, *extra):
        record = self.agent_dir / f"record-{mode}-{len(self.pids)}"
        command_patcher = patch.object(plugin.VibeTransport, "default_command", sys.executable)
        command_patcher.start()
        self.addCleanup(command_patcher.stop)
        args_patcher = patch.object(plugin.VibeTransport, "default_args",
                                    (str(self.agent_dir / "fake_agent.py"), mode, str(record), *extra))
        args_patcher.start()
        self.addCleanup(args_patcher.stop)
        self.pids.append(record)
        return record

    def methods(self, record):
        if not record.exists():
            return []
        return record.read_text(encoding="utf-8").splitlines()

    def assert_gone(self, record):
        pid = int(Path(str(record) + ".pid").read_text(encoding="utf-8"))
        deadline = time.monotonic() + 3.0
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        self.fail(f"process {pid} of {record} is still alive after 3 s")

    def kill_left(self):
        for record in self.pids:
            pid_file = Path(str(record) + ".pid")
            if not pid_file.exists():
                continue
            with contextlib.suppress(OSError):
                os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)


class DiscoverTest(FakeAgentCase):
    def test_discover_with_fake_agent(self):
        class Stream:
            def __init__(self):
                self.attached = []

            def attach(self, function):
                self.attached.append(function)

        cases = [
            ("real7", tuple(REAL7_ROWS)),
            ("default-only", None),
            ("error", None),
            ("exit", None),
            ("hang", None),
            ("missing", None),
        ]
        self.assertEqual(len(cases), 6)
        for mode, expected in cases:
            with self.subTest(mode=mode):
                stream = Stream()
                token = plugin._STREAM.set(stream)
                record = None
                try:
                    if mode == "missing":
                        with (
                            patch.object(plugin.VibeTransport, "default_command",
                                         str(self.tmp / "no-such-launcher")),
                            patch.object(plugin.VibeTransport, "default_args", ()),
                        ):
                            result = plugin._discover()
                    else:
                        record = self.use_agent(mode)
                        if mode == "hang":
                            with patch.object(plugin, "DISCOVERY_TIMEOUT", 1.0):
                                started = time.monotonic()
                                result = plugin._discover()
                                elapsed = time.monotonic() - started
                            self.assertLess(elapsed, 5.0)
                        else:
                            result = plugin._discover()
                    self.assertIs(plugin._STREAM.get(), stream)
                finally:
                    plugin._STREAM.reset(token)
                self.assertEqual(result, expected)
                if mode == "real7":
                    self.assertIs(type(result), tuple)
                self.assertEqual(stream.attached, [])
                if mode != "missing":
                    methods = self.methods(record)
                    expected_methods = (["initialize", "session/new", "_hermes/v1/models"]
                                        if mode == "real7" else ["initialize", "session/new"])
                    self.assertEqual(methods, expected_methods[:len(methods)])
                    self.assertEqual(methods, [] if mode == "exit" else expected_methods)
                    self.assert_gone(record)

    def test_discover_ends_the_process_when_filtering_raises(self):
        record = self.use_agent("real7")

        def disabled(self, entry):
            raise RuntimeError("KEYMARK-filter")

        with patch.object(plugin.VibeTransport, "model_entry_disabled", disabled):
            result = plugin._discover()
        self.assertIsNone(result)
        self.assertEqual(self.methods(record), ["initialize", "session/new"])
        self.assert_gone(record)

    def test_discover_session_arguments(self):
        seen = []
        sent = []

        @contextlib.contextmanager
        def fake_session(transport, timeout_seconds, *, allow_file_requests=True):
            seen.append((timeout_seconds, allow_file_requests, plugin._STREAM.get()))
            if self.raise_on_enter is not None:
                raise self.raise_on_enter

            def request(*args, **kwargs):
                sent.append((args, kwargs))

            yield self.session_answer, request

        def answer(options):
            return {"sessionId": "s-1", "configOptions": [
                {"id": "model", "currentValue": "mistral-large-4-0", "options": options}]}

        cases = [
            (answer(REAL7_OPTIONS), tuple(REAL7_ROWS)),
            (answer(REAL7_OPTIONS[:1]), None),
            (answer([REAL7_OPTIONS[0], REAL7_OPTIONS[0]]), None),
            (answer(REAL7_OPTIONS[1:2]),
             ({"id": "mistral-5-0-flash", "label": "Mistral 5 Flash (Preview)"},)),
            (answer([]), None),
            ({"sessionId": "s-1", "configOptions": []}, None),
            (RuntimeError("Mistral Vibe ACP process exited early: KEYMARK-stderr"), None),
            (TimeoutError("KEYMARK-timeout"), None),
            (OSError("KEYMARK-spawn"), None),
        ]
        self.assertEqual(len(cases), 9)
        with patch.object(plugin.VibeTransport, "_session", fake_session):
            for index, (given, expected) in enumerate(cases):
                with self.subTest(index=index):
                    if isinstance(given, Exception):
                        self.session_answer = None
                        self.raise_on_enter = given
                    else:
                        self.session_answer = given
                        self.raise_on_enter = None
                    seen.clear()
                    sent.clear()
                    sentinel = object()
                    token = plugin._STREAM.set(sentinel)
                    try:
                        result = plugin._discover()
                        self.assertIs(plugin._STREAM.get(), sentinel)
                    finally:
                        plugin._STREAM.reset(token)
                    self.assertEqual(result, expected)
                    self.assertEqual(seen, [(plugin.DISCOVERY_TIMEOUT, False, None)])
                    self.assertEqual(sent, [(("_hermes/v1/models", {"sessionId": "s-1"}), {})]
                                     if expected is not None else [])

    def test_turn_never_discovers(self):
        discover_patcher = patch.object(plugin, "_discover", self.recorder)
        discover_patcher.start()
        self.addCleanup(discover_patcher.stop)
        record = self.use_agent("real7", "--hermes-native")
        plugin._DISCOVERED[HOME_A] = (time.monotonic(),
                                     tuple(REAL7_ROWS) + ({"id": "mistral-5-flash",
                                                           "label": "mistral-5-flash"},))
        snapshot = dict(plugin._DISCOVERED)
        client = profile.create_client(acp_cwd=str(self.tmp / "ws"))
        self.addCleanup(client.close)

        def close_pool():
            pool_module = sys.modules.get(PLUGIN_NAME + ".warm_session")
            if pool_module is not None:
                pool_module.POOL.close()

        self.addCleanup(close_pool)
        self.assertIs(type(client), plugin._client)
        with self.assertRaises(RuntimeError) as ctx:
            client.chat.completions.create(model="mistral-5-flash",
                                           messages=[{"role": "user", "content": "Say OK"}],
                                           timeout=20)
        self.assertEqual(str(ctx.exception), REFUSAL_5_FLASH)
        self.assertEqual(self.calls, [])
        self.assertEqual(plugin._DISCOVERED, snapshot)
        methods = self.methods(record)
        self.assertGreaterEqual(len(methods), 2)
        self.assertEqual(methods[:2], ["initialize", "session/new"])
        self.assertNotIn("_hermes/v1/complete", methods)
        self.assertNotIn("session/set_config_option", methods)
        self.assert_gone(record)

    def test_discovery_process_like_a_turn(self):
        environment = {"PATH": "/usr/bin:/bin", "HOME": str(self.tmp), "KEYMARK_ENV": "KEYMARK-env-value"}
        env_patcher = patch("agent.acp_client._build_subprocess_env", return_value=dict(environment))
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        record = self.use_agent("real7", "--hermes-native")
        self.assertEqual(plugin._discover(), tuple(REAL7_ROWS))
        self.assert_gone(record)
        client = profile.create_client(acp_cwd=str(self.tmp / "ws"))
        self.addCleanup(client.close)

        def close_pool():
            pool_module = sys.modules.get(PLUGIN_NAME + ".warm_session")
            if pool_module is not None:
                pool_module.POOL.close()

        self.addCleanup(close_pool)
        with self.assertRaises(RuntimeError) as ctx:
            client.chat.completions.create(model="mistral-5-flash",
                                           messages=[{"role": "user", "content": "Say OK"}],
                                           timeout=20)
        self.assertEqual(str(ctx.exception), REFUSAL_5_FLASH)
        starts = [json.loads(line) for line in
                  Path(str(record) + ".start").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(starts), 2)
        discovery, turn = starts
        self.assertEqual(discovery["argv"], ["real7", str(record), "--hermes-native"])
        self.assertEqual(discovery["argv"], turn["argv"])
        self.assertEqual(discovery["env"], turn["env"])
        self.assertEqual(discovery["env"].get("KEYMARK_ENV"), "KEYMARK-env-value")
        self.assertNotIn("VIBE_HOME", discovery["env"])
        self.assertNotIn("HERMES_HOME", discovery["env"])
        self.assert_gone(record)

    def test_hostile_catalog_never_reaches_hermes(self):
        record = self.use_agent("hostile")
        self.assertEqual(len(HOSTILE_ROWS), 32)
        rows = profile.discover_models()
        self.assertEqual(len(rows), len(HOSTILE_ROWS))
        self.assertEqual([row["id"] for row in rows], [row["id"] for row in HOSTILE_ROWS])
        self.assertEqual([row["label"] for row in rows], [row["label"] for row in HOSTILE_ROWS])
        for row in rows:
            with self.subTest(id=row["id"]):
                self.assertIsNotNone(re.fullmatch(r"[A-Za-z0-9._:/-]{1,80}", row["id"]))
                expected_note = row["label"] if row["label"] != row["id"] else ""
                self.assertEqual(row["note"], expected_note)
                for text in (row["label"], row["note"]):
                    self.assertIs(type(text), str)
                    self.assertLessEqual(len(text), 80)
                    for char in text:
                        self.assertGreaterEqual(char, " ")
                        self.assertLessEqual(char, "~")
        expected_ids = ["mistral-large-4-0"] + [row["id"] for row in HOSTILE_ROWS]
        self.assertEqual(models.provider_model_ids(PROFILE_NAME), expected_ids)
        models.clear_provider_models_cache()
        self.assertEqual(models.cached_provider_model_ids(PROFILE_NAME), expected_ids)
        patterns = (b"\x1b", b"\\u001b", b"\\n", b"\\u00e9", b"\xc3\xa9", b"x" * 81)
        self.assertEqual(len(patterns), 6)
        data = models._provider_models_cache_path().read_bytes()
        for pattern in patterns:
            with self.subTest(pattern=pattern):
                self.assertNotIn(pattern, data)
        self.assertEqual(self.quiet(model_setup_flows._plugin_flow_live_rows, profile, "", ""),
                         ([row["id"] for row in HOSTILE_ROWS],
                          {row["id"]: row["label"] for row in HOSTILE_ROWS if row["label"] != row["id"]}))
        methods = self.methods(record)
        self.assertGreaterEqual(len(methods), 2)
        for line in methods:
            with self.subTest(line=line):
                self.assertIn(line, ("initialize", "session/new", "_hermes/v1/models"))
        self.assert_gone(record)

    def test_nothing_logged_or_written(self):
        class ListHandler(logging.Handler):
            def __init__(self):
                super().__init__()
                self.records = []

            def emit(self, record):
                self.records.append(record)

        def snapshot(folder):
            shot = {}
            for dirpath, _dirnames, filenames in os.walk(folder):
                for name in filenames:
                    path = Path(dirpath) / name
                    stat = path.stat()
                    shot[str(path.relative_to(folder))] = (stat.st_size, stat.st_mtime_ns)
            return shot

        vibe_home = self.tmp / "vibe-home"
        vibe_home.mkdir()
        (vibe_home / "model_catalog_cache.json").write_text('{"KEYMARK": "catalog"}', encoding="utf-8")
        (vibe_home / "oidc_tokens.json").write_text('{"KEYMARK": "token"}', encoding="utf-8")
        (vibe_home / ".env").write_text("MISTRAL_API_KEY=KEYMARK-not-a-real-provider-key\n",
                                        encoding="utf-8")
        env_patcher = patch.dict(os.environ, {"VIBE_HOME": str(vibe_home)})
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        AUDIT["watched"] = (str(vibe_home), os.path.realpath(vibe_home))
        cases = [("real7", REAL7_PICKER), ("error", None), ("exit", None),
                 ("hostile", HOSTILE_PICKER), ("hang", None)]
        self.assertEqual(len(cases), 5)
        forbidden_texts = FORBIDDEN + HOSTILE_TEXTS + [row["id"] for row in HOSTILE_ROWS[1:6]]
        for mode, expected in cases:
            with self.subTest(mode=mode):
                plugin._DISCOVERED.clear()
                record = self.use_agent(mode)
                handler = ListHandler()
                root = logging.getLogger()
                loggers = [root, logging.getLogger("agent.vibe_acp"), logging.getLogger(PLUGIN_NAME)]
                old_levels = [logger.level for logger in loggers]
                root.addHandler(handler)
                try:
                    for logger in loggers:
                        logger.setLevel(logging.DEBUG)
                    handler.setLevel(logging.DEBUG)
                    before_hermes = snapshot(self.hermes_home)
                    before_vibe = snapshot(vibe_home)
                    AUDIT["writes"].clear()
                    AUDIT["reads"].clear()
                    AUDIT["on"] = True
                    out = io.StringIO()
                    err = io.StringIO()
                    try:
                        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", ResourceWarning)
                                with patch.object(plugin, "DISCOVERY_TIMEOUT", 1.0):
                                    result = profile.discover_models()
                    finally:
                        AUDIT["on"] = False
                finally:
                    root.removeHandler(handler)
                    for logger, level in zip(loggers, old_levels):
                        logger.setLevel(level)
                self.assertEqual(result, expected)
                for captured in handler.records:
                    parts = [captured.getMessage(), str(captured.msg), repr(captured.args),
                             captured.exc_text or ""]
                    if captured.exc_info is not None:
                        parts.append("".join(traceback.format_exception(*captured.exc_info)))
                    for part in parts:
                        for forbidden in forbidden_texts:
                            self.assertNotIn(forbidden, part)
                self.assertEqual(out.getvalue(), "")
                self.assertEqual(err.getvalue(), "")
                self.assertEqual(AUDIT["writes"], [])
                self.assertEqual(AUDIT["reads"], [])
                self.assertEqual(snapshot(self.hermes_home), before_hermes)
                self.assertEqual(snapshot(vibe_home), before_vibe)
                self.assert_gone(record)


class RefusalTest(CatalogCase):
    def test_refusal_unchanged(self):
        transport = object.__new__(plugin.VibeTransport)
        session = {"sessionId": "s-1", "configOptions": [
            {"id": "model", "currentValue": "mistral-large-4-0", "category": "model",
             "options": REAL7_OPTIONS}]}
        requests = []

        def request(method, params):
            requests.append((method, params))
            return {"configOptions": [{"id": "model", "currentValue": params.get("value"),
                                       "options": REAL7_OPTIONS}]}

        states = [
            ("empty", None),
            ("rows", (time.monotonic(), tuple(REAL7_ROWS) + ({"id": "mistral-5-flash",
                                                             "label": "mistral-5-flash"},))),
            ("none", (time.monotonic(), None)),
        ]
        self.assertEqual(len(states), 3)
        for label, entry in states:
            with self.subTest(state=label):
                plugin._DISCOVERED.clear()
                if entry is not None:
                    plugin._DISCOVERED[HOME_A] = entry
                requests.clear()
                with self.assertRaises(RuntimeError) as ctx:
                    transport._select_requested_model(session, request, "mistral-5-flash")
                error = ctx.exception
                self.assertIs(type(error), plugin.VibeModelNotOffered)
                self.assertIsInstance(error, RuntimeError)
                self.assertEqual(str(error), REFUSAL_5_FLASH)
                self.assertEqual(requests, [])
                verdict = classify_api_error(error, provider=PROFILE_NAME, model="mistral-5-flash")
                self.assertEqual(verdict.reason, FailoverReason.model_not_found)
                self.assertIs(verdict.retryable, False)
                requests.clear()
                transport._select_requested_model(session, request, "mistral-5-0-flash")
                self.assertEqual(requests, [("session/set_config_option",
                                             {"sessionId": "s-1", "configId": "model",
                                              "value": "mistral-5-0-flash"})])
        self.assertEqual(self.calls, [])


class DynamicContextTest(CatalogCase):
    def test_dynamic_context_length_used_and_falls_back_to_static(self):
        profile = plugin.MistralACPProfile(
            name=PROFILE_NAME, api_mode="chat_completions", display_name="d",
            description="d", signup_url="https://example.com/", base_url=BASE_URL,
        )
        session_answer = {
            "sessionId": "s-dyn",
            "configOptions": [{"id": "model", "currentValue": "mistral-6-0-ultra", "options": [
                {"value": "mistral-large-4-0", "name": "Mistral Large 4"},
                {"value": "mistral-6-0-ultra", "name": "Mistral 6 Ultra"},
            ]}],
        }
        meta_response = {"models": [
            {"id": "mistral-6-0-ultra", "contextLength": 512_000, "supportsImages": True},
        ]}

        @contextlib.contextmanager
        def fake_session(transport, timeout_seconds, *, allow_file_requests=True):
            def request(method, params):
                if isinstance(meta_response, Exception):
                    raise meta_response
                return meta_response

            yield session_answer, request

        with (
            patch.object(plugin, "_discover", REAL_DISCOVER),
            patch.object(plugin.VibeTransport, "_session", fake_session),
        ):
            profile.invalidate_catalog_cache()
            rows = profile.discover_models()
            self.assertEqual([r["id"] for r in rows], ["mistral-large-4-0", "mistral-6-0-ultra"])
            self.assertEqual(profile.get_model_context_length("mistral-6-0-ultra"), 512_000)
            self.assertEqual(profile.get_model_context_length("mistral-large-4-0"), 400_000)

            profile.invalidate_catalog_cache()
            self.assertIsNone(profile.get_model_context_length("mistral-6-0-ultra"))
            self.assertEqual(profile.get_model_context_length("mistral-large-4-0"), 400_000)

            meta_response = RuntimeError("Method not found (-32601)")
            rows = profile.discover_models()
            self.assertEqual([r["id"] for r in rows], ["mistral-large-4-0", "mistral-6-0-ultra"])
            self.assertIsNone(profile.get_model_context_length("mistral-6-0-ultra"))
            self.assertEqual(profile.get_model_context_length("mistral-large-4-0"), 400_000)


class SharedWorkerAndAuxModelTest(CatalogCase):
    def setUp(self):
        super().setUp()
        if hasattr(plugin, "_DISCOVERED_METADATA"):
            plugin._DISCOVERED_METADATA.clear()
            self.addCleanup(plugin._DISCOVERED_METADATA.clear)
        if hasattr(plugin, "_DISCOVERED_CONTEXTS"):
            plugin._DISCOVERED_CONTEXTS.clear()
            self.addCleanup(plugin._DISCOVERED_CONTEXTS.clear)

    def test_forwards_max_tokens_and_default_model_aliases(self):
        self.assertIs(REGISTERED.forwards_max_tokens, True)
        expected = {
            "mistral-5-flash": "mistral-5-0-flash",
            "mistral-5-nano": "mistral-5-0-nano",
            "mistral-large": "mistral-large-4-0",
        }
        self.assertEqual(plugin.DEFAULT_MODEL_ALIASES, expected)
        self.assertEqual(REGISTERED.model_aliases, expected)

    def test_discover_merges_aliases_and_drops_colliding_baseline_key(self):
        prof = dataclasses.replace(REGISTERED, name=PROFILE_NAME, aliases=(),
                                   model_aliases=dict(plugin.DEFAULT_MODEL_ALIASES))
        session_answer = {
            "sessionId": "s-alias",
            "configOptions": [{"id": "model", "currentValue": "mistral-5-0-flash", "options": [
                {"value": "mistral-5-0-flash", "name": "Mistral 5 Flash"},
                {"value": "mistral-large", "name": "Offered Named Large"},
            ]}],
        }
        meta_response = {
            "models": [
                {"id": "mistral-5-0-flash", "contextLength": 400_000, "supportsImages": True},
                {"id": "mistral-large", "contextLength": 200_000, "supportsImages": False},
            ],
            "aliases": {
                "flash-fast": "mistral-5-0-flash",
                "mistral-large": "mistral-5-0-flash",  # collides with offered id -> dropped
                "ghost": "not-offered",  # target not offered -> dropped
            },
        }

        @contextlib.contextmanager
        def fake_session(transport, timeout_seconds, *, allow_file_requests=True):
            yield session_answer, lambda method, params: meta_response

        with patch.object(plugin, "_discover", REAL_DISCOVER), \
                patch.object(plugin.VibeTransport, "_session", fake_session):
            prof.discover_models()
        self.assertEqual(prof.model_aliases.get("flash-fast"), "mistral-5-0-flash")
        self.assertEqual(prof.model_aliases.get("mistral-5-flash"), "mistral-5-0-flash")
        self.assertNotIn("mistral-large", prof.model_aliases)
        self.assertNotIn("ghost", prof.model_aliases)

    def test_resolve_aux_model_cache_only_vision_and_fail_closed(self):
        prof = dataclasses.replace(REGISTERED, name=PROFILE_NAME, aliases=())
        # Empty cache -> '' without calling _discover.
        self.assertEqual(prof.resolve_aux_model(vision=False), "")
        self.assertEqual(prof.resolve_aux_model(vision=True), "")
        self.assertEqual(self.calls, [])

        # Populate cache directly: nano text-only, flash supportsImages=True.
        plugin._DISCOVERED[HOME_A] = (time.monotonic(), (
            {"id": "mistral-5-0-nano", "label": "Nano"},
            {"id": "mistral-5-0-flash", "label": "Flash"},
        ))
        plugin._DISCOVERED_METADATA[HOME_A] = {
            "mistral-5-0-nano": {"contextLength": 400_000, "supportsImages": False},
            "mistral-5-0-flash": {"contextLength": 400_000, "supportsImages": True},
        }
        self.assertEqual(prof.resolve_aux_model(vision=False), "mistral-5-0-nano")
        self.assertEqual(prof.resolve_aux_model(vision=True), "mistral-5-0-flash")
        self.assertEqual(self.calls, [])

        # Fail closed when _pool_home() is None or raises.
        self.home = None
        self.assertEqual(prof.resolve_aux_model(vision=False), "")
        with patch.object(plugin._native, "_pool_home", side_effect=RuntimeError("boom")):
            self.assertEqual(prof.resolve_aux_model(vision=True), "")
        self.home = HOME_A

        # invalidate_catalog_cache clears metadata too.
        prof.invalidate_catalog_cache()
        self.assertEqual(plugin._DISCOVERED_METADATA, {})
        self.assertEqual(prof.resolve_aux_model(vision=False), "")

    def test_lease_shared_worker_fails_closed_and_forces_native_mode(self):
        prof = dataclasses.replace(REGISTERED, name=PROFILE_NAME, aliases=())
        self.home = None
        with self.assertRaisesRegex(RuntimeError, "local launch profile"):
            with prof.lease_shared_worker(deadline=time.monotonic() + 5.0):
                pass
        self.home = HOME_A

        seen = {}

        @contextlib.contextmanager
        def fake_lease(key, create, deadline, stream):
            seen["key"] = key
            seen["deadline"] = deadline
            seen["stream"] = stream
            owner_holder = {}

            def wrapped_create():
                w = create()
                owner_holder["worker"] = w
                return w

            seen["create"] = wrapped_create
            yield types.SimpleNamespace(session={"sessionId": "shared-1"})

        fake_owner = types.SimpleNamespace(_acp_command="cmd", _acp_args=["--hermes-native"], _acp_cwd=str(self.tmp))
        with patch.dict(os.environ, {"MISTRAL_ACP_MODE": "stock"}, clear=False), \
                patch.object(plugin._warm.POOL, "lease", fake_lease), \
                patch.object(plugin, "_client", return_value=fake_owner) as mock_client, \
                patch.object(plugin._warm, "Worker", return_value="W") as mock_worker:
            with prof.lease_shared_worker(deadline=123.0, cwd=str(self.tmp)) as worker:
                self.assertEqual(worker.session["sessionId"], "shared-1")
                self.assertEqual(seen["create"](), "W")
        self.assertEqual(seen["key"][0], HOME_A)
        self.assertEqual(seen["key"][2], ("--hermes-native",))
        self.assertEqual(seen["key"][3], str(self.tmp.resolve()))
        self.assertIsNone(seen["key"][4])
        self.assertEqual(seen["deadline"], 123.0)
        mock_client.assert_called_once_with(
            acp_command=plugin.VibeTransport.default_command,
            acp_args=("--hermes-native",),
            acp_cwd=str(self.tmp.resolve()),
        )
        mock_worker.assert_called_once_with(fake_owner)


if __name__ == "__main__":
    unittest.main()

