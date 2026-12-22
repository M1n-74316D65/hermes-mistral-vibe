import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_under_test"
plugin = None


def setUpModule():
    global plugin
    spec = importlib.util.spec_from_file_location(PLUGIN_NAME, ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    spec.loader.exec_module(module)
    plugin = module


def tearDownModule():
    for name in [n for n in sys.modules if n == PLUGIN_NAME or n.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


FAKE_AGENT = r'''import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


with (HERE / "pids.log").open("a", encoding="utf-8") as pids:
    pids.write(f"{os.getpid()}\n")
for line in sys.stdin:
    message = json.loads(line)
    method = message.get("method")
    if not isinstance(method, str) or "id" not in message:
        continue
    with (HERE / "methods.log").open("a", encoding="utf-8") as log:
        log.write(method + "\n")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"protocolVersion": 1}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"sessionId": "s1"}})
    elif method == "session/prompt":
        send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s1", "update": {
            "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "OK"}}}})
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"stopReason": "end_turn"}})
    else:
        send({"jsonrpc": "2.0", "id": message["id"],
              "error": {"code": -32601, "message": f"Method not found: {method}"}})
'''

JUNK = dict(command="/bin/false", args=["--junk-args"], acp_command="/bin/false",
            acp_args=["--junk-acp-args"], cwd="/")


class ClientModeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.profile = plugin.MistralACPProfile(name="mistral-acp-under-test")

    def make_client(self, **kwargs):
        client = self.profile.create_client(acp_cwd=str(self.tmp), **kwargs)
        self.addCleanup(client.close)
        return client

    def close_pool(self):
        pool_module = sys.modules.get(PLUGIN_NAME + ".warm_session")
        if pool_module is not None:
            pool_module.POOL.close()

    def test_default_is_native(self):
        client = self.make_client(**JUNK)
        self.assertEqual(type(client).__name__, "NativeVibeClient")
        self.assertIs(type(client), plugin._client)
        self.assertIsInstance(client, plugin.VibeTransport)
        self.assertEqual(client._acp_args, ["--hermes-native"])
        self.assertEqual(client._acp_command, plugin.VibeTransport.default_command)
        self.assertEqual(client._acp_cwd, str(self.tmp.resolve()))

    def test_native_client_has_no_own_default_args(self):
        self.assertNotIn("default_args", vars(plugin._client))
        self.assertEqual(plugin._client.default_args, ("--hermes-native",))
        self.assertEqual(plugin.VibeTransport.default_args, ("--hermes-native",))

    def test_without_flag_returns_plain_transport(self):
        cases = (
            ((), plugin.VibeTransport, []),
            (("--other-flag",), plugin.VibeTransport, ["--other-flag"]),
            (("--other-flag", "--hermes-native"), plugin._client,
             ["--other-flag", "--hermes-native"]),
        )
        for args, expected_type, expected_acp_args in cases:
            with self.subTest(args=args):
                with patch.object(plugin.VibeTransport, "default_args", args):
                    client = self.make_client(**JUNK)
                    self.assertIs(type(client), expected_type)
                    self.assertEqual(client._acp_args, expected_acp_args)
                    self.assertEqual(client._acp_command,
                                     plugin.VibeTransport.default_command)

    def test_without_flag_uses_session_prompt(self):
        path = self.tmp / "fake-agent"
        path.write_text("#!" + sys.executable + "\n" + FAKE_AGENT, encoding="utf-8")
        os.chmod(path, 0o755)
        (self.tmp / "ws").mkdir()
        self.addCleanup(self.close_pool)
        with (
            patch.object(plugin.VibeTransport, "default_args", ()),
            patch.object(plugin.VibeTransport, "default_command", str(path)),
            patch(
                "agent.acp_client._build_subprocess_env",
                return_value={"PATH": "/usr/bin:/bin", "HOME": str(self.tmp)},
            ),
        ):
            client = self.profile.create_client(acp_cwd=str(self.tmp / "ws"))
            self.addCleanup(client.close)
            response = client.chat.completions.create(
                model=None,
                messages=[{"role": "user", "content": "Say OK"}],
                timeout=20,
            )
        self.assertEqual(response.choices[0].message.content, "OK")
        self.assertEqual(response.choices[0].finish_reason, "stop")
        self.assertEqual(
            (self.tmp / "methods.log").read_text(encoding="utf-8").splitlines(),
            ["initialize", "session/new", "session/prompt"],
        )
        self.assertEqual(
            len((self.tmp / "pids.log").read_text(encoding="utf-8").splitlines()), 1
        )

    def test_mode_env_switches_between_native_and_stock(self):
        with self.subTest(mode="stock"):
            with patch.dict(os.environ, {"MISTRAL_ACP_MODE": "stock"}):
                client = self.make_client(**JUNK)
            self.assertIs(type(client), plugin.VibeTransport)
            self.assertEqual(client._acp_args, [])
            self.assertEqual(plugin.VibeTransport.default_args, ("--hermes-native",))

        with self.subTest(mode="native"):
            with (
                patch.object(plugin.VibeTransport, "default_args", ()),
                patch.dict(os.environ, {"MISTRAL_ACP_MODE": "native"}),
            ):
                client = self.make_client(**JUNK)
            self.assertIs(type(client), plugin._client)
            self.assertEqual(client._acp_args, ["--hermes-native"])
            self.assertEqual(plugin.VibeTransport.default_args, ("--hermes-native",))

        with self.subTest(mode="invalid"):
            with (
                patch.dict(os.environ, {"MISTRAL_ACP_MODE": "bogus"}),
                self.assertLogs("agent.vibe_acp", level="WARNING") as logs,
            ):
                client = self.make_client(**JUNK)
            self.assertIs(type(client), plugin._client)
            self.assertEqual(client._acp_args, ["--hermes-native"])
            joined = "\n".join(record.getMessage() for record in logs.records)
            self.assertIn("MISTRAL_ACP_MODE", joined)
            self.assertNotIn("bogus", joined)


if __name__ == "__main__":
    unittest.main()
