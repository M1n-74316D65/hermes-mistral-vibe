"""Hermes v1.0.8 integration tests for the standalone mistral-acp-extras plugin."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
EXTRAS_DIR = ROOT / "extras"
PLUGIN_ID = "mistral-acp-extras"


def _write_config(home, payload):
    import hermes_yaml as yaml

    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


class ExtrasHermesIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _load_extras_via_manager(self, config_payload=None, *, label="default"):
        import agent.web_search_registry as web_reg
        import hermes_cli.plugins as plugins_mod
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from tools.registry import registry as tool_registry
        from tools.web_result_cache import search_memo

        home = self.tmp / f"hermes-home-{label}"
        plugins_dir = home / "plugins"
        empty_bundled = self.tmp / f"empty-bundled-{label}"
        plugins_dir.mkdir(parents=True, exist_ok=True)
        empty_bundled.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            EXTRAS_DIR,
            plugins_dir / PLUGIN_ID,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        config = {
            "plugins": {
                "enabled": [PLUGIN_ID],
            }
        }
        if config_payload:
            for key, value in config_payload.items():
                if key == "plugins":
                    config["plugins"] = {**config["plugins"], **value}
                else:
                    config[key] = value
        _write_config(home, config)

        env_patch = patch.dict(os.environ, {"HERMES_HOME": str(home)})
        env_patch.start()
        self.addCleanup(env_patch.stop)

        token = set_hermes_home_override(home)
        self.addCleanup(reset_hermes_home_override, token)

        search_memo.clear()
        self.addCleanup(search_memo.clear)

        prior_modules = set(sys.modules)
        manager = plugins_mod.PluginManager(scope_key=str(home), owner_home=home)

        def _cleanup_manager():
            manager.unload()
            for name in list(sys.modules):
                if name not in prior_modules and name.startswith("hermes_plugins."):
                    sys.modules.pop(name, None)

        self.addCleanup(_cleanup_manager)

        with patch.object(plugins_mod, "get_bundled_plugins_dir", return_value=empty_bundled):
            manager.discover_and_load()

        loaded = manager._plugins.get(PLUGIN_ID)
        self.assertIsNotNone(loaded, "mistral-acp-extras was not discovered by PluginManager")
        self.assertTrue(loaded.enabled, f"mistral-acp-extras failed to enable: {loaded.error}")
        self.assertFalse(loaded.load_failed, f"mistral-acp-extras failed to load: {loaded.error}")
        return manager, loaded.module, web_reg, tool_registry, home

    def test_manifest_valid_schema_and_scan_directory_skips_nested_extras(self):
        from hermes_cli.plugins_discovery import scan_directory
        from hermes_cli.plugins_manifest import (
            _KNOWN_MANIFEST_FIELDS,
            parse_manifest_file,
            requires_hermes_error,
            validate_config_schema,
        )
        from utils import fast_safe_load

        manifest_path = EXTRAS_DIR / "plugin.yaml"
        raw_manifest = fast_safe_load(manifest_path.read_text(encoding="utf-8-sig"))
        self.assertEqual(raw_manifest["provides_web_providers"], ["mistral-acp"])
        self.assertIn("provides_web_providers", _KNOWN_MANIFEST_FIELDS)

        with self.assertNoLogs("hermes_cli.plugins", level="WARNING"):
            manifest = parse_manifest_file(manifest_path, EXTRAS_DIR, "user", "")
        self.assertIsNotNone(manifest)
        self.assertEqual(manifest.name, PLUGIN_ID)
        self.assertEqual(manifest.kind, "standalone")
        self.assertEqual(manifest.version, "1.3.0")
        self.assertIsNone(requires_hermes_error(manifest))
        self.assertEqual(manifest.provides_tools, ["mistral_ocr"])
        if hasattr(manifest, "provides_web_providers"):
            self.assertEqual(manifest.provides_web_providers, ["mistral-acp"])
        self.assertEqual(
            validate_config_schema(
                PLUGIN_ID,
                manifest.config_schema,
                {"enable_web_search": True, "enable_ocr": True, "enable_status": True, "enable_web_extract": True},
            ),
            [],
        )
        self.assertEqual(
            validate_config_schema(
                PLUGIN_ID,
                manifest.config_schema,
                {"enable_web_search": False, "enable_ocr": False, "enable_status": False, "enable_web_extract": False},
            ),
            [],
        )
        self.assertIn("enable_web_extract", manifest.config_schema)

        plugins_root = self.tmp / "plugins"
        nested = plugins_root / "mistral-acp"
        (nested / "voice").mkdir(parents=True)
        (nested / "extras").mkdir(parents=True)
        shutil.copyfile(ROOT / "plugin.yaml", nested / "plugin.yaml")
        shutil.copyfile(ROOT / "voice" / "plugin.yaml", nested / "voice" / "plugin.yaml")
        shutil.copyfile(EXTRAS_DIR / "plugin.yaml", nested / "extras" / "plugin.yaml")

        found = scan_directory(plugins_root, source="user")
        names = [item.name for item in found]
        self.assertEqual(names, ["mistral-acp"])
        self.assertNotIn("mistral-acp-voice", names)
        self.assertNotIn(PLUGIN_ID, names)

    def test_all_three_manifests_aligned(self):
        from hermes_cli.plugins_manifest import parse_manifest_file, requires_hermes_error

        for plugin_dir in (ROOT, ROOT / "voice", EXTRAS_DIR):
            manifest_path = plugin_dir / "plugin.yaml"
            with self.subTest(manifest=str(manifest_path.relative_to(ROOT))):
                with self.assertNoLogs("hermes_cli.plugins", level="WARNING"):
                    manifest = parse_manifest_file(manifest_path, plugin_dir, "user", "")
                self.assertIsNotNone(manifest)
                self.assertEqual(manifest.version, "1.3.0")
                self.assertEqual(manifest.requires_hermes, ">=1.0.0")
                self.assertIsNone(requires_hermes_error(manifest))

    def test_plugin_manager_registers_all_surfaces_and_honors_toggles(self):
        manager, _, web_reg, tool_reg, _ = self._load_extras_via_manager(label="all-on")
        prov = web_reg.get_provider("mistral-acp")
        self.assertIsNotNone(prov)
        self.assertTrue(prov.supports_search())
        self.assertTrue(prov.supports_extract())
        self.assertIsNotNone(tool_reg.get_entry("mistral_ocr"))
        self.assertIn("vibe-status", manager._plugin_commands)
        self.assertIn("vibe-status", manager._cli_commands)
        manager.unload()
        self.assertIsNone(web_reg.get_provider("mistral-acp"))
        self.assertIsNone(tool_reg.get_entry("mistral_ocr"))
        self.assertNotIn("vibe-status", manager._plugin_commands)
        self.assertNotIn("vibe-status", manager._cli_commands)

        cases = (
            ({"enable_web_search": False}, True, False, True, True, True),
            ({"enable_web_extract": False}, True, True, False, True, True),
            ({"enable_web_search": False, "enable_web_extract": False}, False, False, False, True, True),
            ({"enable_ocr": False}, True, True, True, False, True),
            ({"enable_status": False}, True, True, True, True, False),
        )
        for idx, (settings, expect_web, expect_search, expect_extract, expect_ocr, expect_status) in enumerate(cases):
            with self.subTest(settings=settings):
                sub_mgr, _, sub_web, sub_tool, _ = self._load_extras_via_manager(
                    config_payload={
                        "plugins": {
                            "enabled": [PLUGIN_ID],
                            "entries": {PLUGIN_ID: {"settings": settings}},
                        }
                    },
                    label=f"off-{idx}",
                )
                sub_prov = sub_web.get_provider("mistral-acp")
                self.assertEqual(sub_prov is not None, expect_web)
                if sub_prov is not None:
                    self.assertEqual(sub_prov.supports_search(), expect_search)
                    self.assertEqual(sub_prov.supports_extract(), expect_extract)
                self.assertEqual(sub_tool.get_entry("mistral_ocr") is not None, expect_ocr)
                self.assertEqual("vibe-status" in sub_mgr._plugin_commands, expect_status)
                self.assertEqual("vibe-status" in sub_mgr._cli_commands, expect_status)
                sub_mgr.unload()

    def test_web_search_tool_dispatch_and_cache_slicing(self):
        import tools.web_tools as web_tools

        _, module, _, _, home = self._load_extras_via_manager(
            config_payload={
                "web": {
                    "search_backend": "mistral-acp",
                    "keyless_fallback": False,
                    "keyless_rescue": False,
                }
            },
            label="web-search",
        )
        sources = [
            {"title": f"Result {idx}", "url": f"https://example.com/{idx}"}
            for idx in range(1, 6)
        ]
        seen = {}

        def fake_call_web_search(query, *, limit=5, model=None, timeout=120.0):
            seen["query"] = query
            seen["limit"] = limit
            return {
                "query": query,
                "answer": "Synthesized result",
                "sources": sources,
                "model": "mistral-small-latest",
            }

        with patch("hermes_cli.plugins._ensure_plugins_discovered", return_value=None), \
                patch.object(module._extras, "pool_home", return_value=str(home)), \
                patch.object(module._extras, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(module._extras, "call_web_search", side_effect=fake_call_web_search):
            raw = web_tools.web_search_tool("mistral vibe", limit=2)

        payload = json.loads(raw)
        self.assertTrue(payload["success"])
        data = payload["data"]
        self.assertEqual(seen, {"query": "mistral vibe", "limit": 10})
        self.assertEqual(len(data["web"]), 2)
        self.assertEqual(data["answer"], "Synthesized result")
        self.assertEqual(data["web"][0]["url"], "https://example.com/1")
        self.assertEqual(data["web"][1]["url"], "https://example.com/2")

    def test_registry_dispatch_mistral_ocr_local_pdf_and_error_handling(self):
        _, module, _, tool_reg, home = self._load_extras_via_manager(label="ocr")
        pdf_path = self.tmp / "sample.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n")
        missing_path = self.tmp / "does-not-exist-secret-dir" / "missing.pdf"
        seen = {}

        def fake_call_ocr(**kwargs):
            seen.update(kwargs)
            return {
                "model": "mistral-ocr-latest",
                "pageCount": 1,
                "pagesProcessed": 1,
                "pages": [{"index": 0, "markdown": "# Sample PDF", "header": None, "footer": None}],
                "markdown": "# Sample PDF",
            }

        with patch.object(module._extras, "pool_home", return_value=str(home)), \
                patch.object(module._extras, "call_ocr", side_effect=fake_call_ocr):
            ok_raw = tool_reg.dispatch("mistral_ocr", {"file_path": str(pdf_path)})
            missing_raw = tool_reg.dispatch("mistral_ocr", {"file_path": str(missing_path)})
            empty_raw = tool_reg.dispatch("mistral_ocr", {})

        ok_payload = json.loads(ok_raw)
        self.assertTrue(ok_payload["success"])
        self.assertEqual(ok_payload["markdown"], "# Sample PDF")
        self.assertEqual(ok_payload["page_count"], 1)
        self.assertEqual(seen["mime_type"], "application/pdf")
        self.assertEqual(seen["file_name"], "sample.pdf")

        missing_payload = json.loads(missing_raw)
        self.assertFalse(missing_payload["success"])
        self.assertTrue(missing_payload.get("error"))
        self.assertNotIn(str(missing_path), missing_payload["error"])

        empty_payload = json.loads(empty_raw)
        self.assertFalse(empty_payload["success"])
        self.assertTrue(empty_payload.get("error"))

    def test_slash_command_dispatch_and_cli_subparser(self):
        from hermes_cli.main import _attach_plugin_cli_command
        from hermes_cli.plugin_command_dispatch import invoke_plugin_command

        manager, module, _, _, home = self._load_extras_via_manager(label="commands")
        handler = manager._plugin_commands["vibe-status"]["handler"]
        cli_cmd = manager._cli_commands["vibe-status"]

        status_payload = {
            "vibeVersion": "2.1.0",
            "backend": "api",
            "activeModel": "mistral-vibe-cli-latest",
            "modelsCount": 3,
            "endpointHost": "api.mistral.ai",
            "signedIn": True,
            "authReason": None,
            "billingAvailable": True,
            "subscription": {"planName": "Pro", "vibePaygEnabled": False},
            "budget": {
                "hasAllowance": True,
                "usagePercentage": 42.5,
                "resetAt": "2027-01-01T00:00:00Z",
                "paygEnabled": False,
                "windows": [],
            },
        }
        models_payload = [
            {"id": "mistral-vibe-cli-latest", "contextLength": 128000, "supportsImages": True},
        ]

        with patch.object(module._extras, "pool_home", return_value=str(home)), \
                patch.object(module._extras, "call_status", return_value=status_payload) as mock_status, \
                patch.object(module._extras, "call_models", return_value=models_payload) as mock_models, \
                patch.object(module._extras, "run_doctor", return_value=(0, "OK: launcher ready")) as mock_doctor:
            status_out = invoke_plugin_command(handler, "", source="cli", session_id="s1")
            models_out = invoke_plugin_command(handler, "models", source="cli", session_id="s1")
            doctor_out = invoke_plugin_command(handler, "doctor", source="cli", session_id="s1")

        self.assertIn("Mistral Vibe status", status_out)
        self.assertIn("42.5% used", status_out)
        self.assertIn("Mistral Vibe models", models_out)
        self.assertIn("mistral-vibe-cli-latest", models_out)
        self.assertIn("[images]", models_out)
        self.assertIn("Mistral Vibe doctor exited with status 0", doctor_out)
        self.assertIn("OK: launcher ready", doctor_out)
        mock_status.assert_called_once_with(include_billing=True)
        mock_models.assert_called_once_with()
        mock_doctor.assert_called_once_with()

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="command")
        _attach_plugin_cli_command(subparsers, cli_cmd)
        args = parser.parse_args(["vibe-status", "--json", "--no-billing"])
        self.assertTrue(args.json)
        self.assertTrue(args.no_billing)

        no_billing_status = {**status_payload, "billingAvailable": False, "budget": None}
        buf = io.StringIO()
        with patch.object(module._extras, "pool_home", return_value=str(home)), \
                patch.object(module._extras, "call_status", return_value=no_billing_status) as mock_cli_status, \
                redirect_stdout(buf):
            rc = args.func(args)

        self.assertEqual(rc, 0)
        mock_cli_status.assert_called_once_with(include_billing=False)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["vibeVersion"], "2.1.0")
        self.assertFalse(parsed["billingAvailable"])
        self.assertIsNone(parsed["budget"])

    def test_foreign_profile_fails_closed_across_all_surfaces(self):
        from hermes_cli.plugin_command_dispatch import invoke_plugin_command
        import tools.web_tools as web_tools

        manager, module, web_reg, tool_reg, _ = self._load_extras_via_manager(
            config_payload={
                "web": {
                    "search_backend": "mistral-acp",
                    "keyless_fallback": False,
                    "keyless_rescue": False,
                }
            },
            label="foreign",
        )
        pdf_path = self.tmp / "foreign.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
        provider = web_reg.get_provider("mistral-acp")
        handler = manager._plugin_commands["vibe-status"]["handler"]

        with patch("hermes_cli.plugins._ensure_plugins_discovered", return_value=None), \
                patch.object(module._extras, "pool_home", return_value=None), \
                patch.object(module._extras, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(module._extras, "call_web_search") as mock_search, \
                patch.object(module._extras, "call_ocr") as mock_ocr, \
                patch.object(module._extras, "call_status") as mock_status:
            self.assertFalse(provider.is_available())
            search_raw = web_tools.web_search_tool("query", limit=2)
            ocr_raw = tool_reg.dispatch("mistral_ocr", {"file_path": str(pdf_path)})
            slash_out = invoke_plugin_command(handler, "", source="cli", session_id="s1")

        search_payload = json.loads(search_raw)
        ocr_payload = json.loads(ocr_raw)
        self.assertFalse(search_payload["success"])
        self.assertIn("local launch profile", search_payload["error"])
        self.assertFalse(ocr_payload["success"])
        self.assertIn("local launch profile", ocr_payload["error"])
        self.assertIn("local launch profile", slash_out)
        mock_search.assert_not_called()
        mock_ocr.assert_not_called()
        mock_status.assert_not_called()

    def test_ocr_file_safety_blocks_env_and_hermes_auth_json(self):
        _, module, _, tool_reg, home = self._load_extras_via_manager(label="ocr-safety")
        env_file = self.tmp / ".env"
        env_file.write_text("SECRET_KEY=supersecret\n", encoding="utf-8")
        auth_file = home / "auth.json"
        auth_file.write_text('{"token":"supersecret"}', encoding="utf-8")
        symlink_auth = self.tmp / "innocent.pdf"
        symlink_auth.symlink_to(auth_file)

        with patch.object(module._extras, "pool_home", return_value=str(home)), \
                patch.object(module._extras, "call_ocr", side_effect=AssertionError("must not call")):
            for blocked_path in (env_file, auth_file, symlink_auth):
                with self.subTest(path=blocked_path.name):
                    raw = tool_reg.dispatch("mistral_ocr", {"file_path": str(blocked_path)})
                    payload = json.loads(raw)
                    self.assertFalse(payload["success"])
                    self.assertEqual(payload["error"], "Access to OCR file path is denied")
                    self.assertNotIn(str(blocked_path), raw)
                    self.assertNotIn(blocked_path.name, raw)

    def test_origin_http_error_compatibility(self):
        from plugins.web._common import is_origin_http_error

        self.assertTrue(is_origin_http_error("HTTP 404 from origin"))
        self.assertTrue(is_origin_http_error("HTTP 503 from origin"))
        self.assertFalse(is_origin_http_error("Web fetch URL host is not allowed"))


if __name__ == "__main__":
    unittest.main()
