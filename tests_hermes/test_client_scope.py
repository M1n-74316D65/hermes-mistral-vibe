import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_scope_under_test"
plugin = None

MESSAGE = "Mistral Vibe ACP is available only in the local launch profile"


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


class PlainScopeTest(unittest.TestCase):
    def setUp(self):
        from agent.secret_scope import reset_multiplex_context, set_multiplex_context
        from hermes_constants import get_routing_process_hermes_home
        from hermes_scope import BoundSecrets, LOCAL_OWNER, LOCAL_TENANT, Scope, push_state
        self.addCleanup(reset_multiplex_context, set_multiplex_context(True))
        self.launch = str(get_routing_process_hermes_home())
        self.foreign = str(Path(self.launch) / 'profiles' / 'foreign')
        self.local = Scope(LOCAL_TENANT, self.launch, LOCAL_OWNER)
        self.hosted = Scope('test-tenant', self.launch, LOCAL_OWNER, owner=LOCAL_OWNER, can_administer=True)
        self.secrets = BoundSecrets({}, None)
        self.foreign_secrets = BoundSecrets({}, self.foreign)
        self.push_state = push_state
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        path = self.tmp / "fake-agent"
        path.write_text("#!" + sys.executable + "\n" + FAKE_AGENT, encoding="utf-8")
        os.chmod(path, 0o755)
        (self.tmp / "ws").mkdir()
        self.addCleanup(self.close_pool)
        self.profile = plugin.MistralACPProfile(name="mistral-acp-under-test")
        args_patch = patch.object(plugin.VibeTransport, "default_args", ())
        command_patch = patch.object(plugin.VibeTransport, "default_command", str(self.tmp / "fake-agent"))
        env_patch = patch("agent.acp_client._build_subprocess_env",
                          return_value={"PATH": "/usr/bin:/bin", "HOME": str(self.tmp)})
        for p in (args_patch, command_patch, env_patch):
            p.start()
            self.addCleanup(p.stop)
        # Clients are cached and shared, so the scope check must happen per
        # request, not at creation: create the client outside any pushed scope.
        self.client = self.profile.create_client(acp_cwd=str(self.tmp / "ws"))
        self.addCleanup(self.client.close)
        self.assertIs(type(self.client), plugin.VibeTransport)

    def close_pool(self):
        pool_module = sys.modules.get(PLUGIN_NAME + ".warm_session")
        if pool_module is not None:
            pool_module.POOL.close()

    def ask(self, stream=False):
        return self.client.chat.completions.create(
            model=None, messages=[{"role": "user", "content": "Say OK"}], timeout=20, stream=stream)

    def started(self):
        path = self.tmp / "pids.log"
        if not path.exists():
            return 0
        return len(path.read_text(encoding="utf-8").splitlines())

    def test_rejected_scopes_fail_before_spawn(self):
        cases = (
            (None, self.launch, None),
            (None, self.launch, self.secrets),
            (self.local, self.launch, None),
            (self.local, self.foreign, self.secrets),
            (self.local, self.launch, self.foreign_secrets),
            (self.hosted, self.launch, self.secrets),
        )
        self.assertEqual(len(cases), 6)
        for i, (scope, home, secrets) in enumerate(cases):
            with self.subTest(index=i):
                with self.push_state(scope=scope, home=home, secrets=secrets):
                    with self.assertRaises(RuntimeError) as ctx:
                        self.ask()
                    self.assertEqual(str(ctx.exception), MESSAGE)
                    self.assertEqual(self.started(), 0)

    def test_rejected_scope_stream_fails_before_spawn(self):
        with self.push_state(scope=self.hosted, home=self.launch, secrets=self.secrets):
            with self.assertRaises(RuntimeError) as ctx:
                self.ask(stream=True)
            self.assertEqual(str(ctx.exception), MESSAGE)
            self.assertEqual(self.started(), 0)

    def test_launch_scope_still_uses_session_prompt(self):
        with self.push_state(scope=self.local, home=self.launch, secrets=self.secrets):
            response = self.ask()
        self.assertEqual(response.choices[0].message.content, "OK")
        self.assertEqual(
            (self.tmp / "methods.log").read_text(encoding="utf-8").splitlines(),
            ["initialize", "session/new", "session/prompt"],
        )
        self.assertEqual(self.started(), 1)


if __name__ == "__main__":
    unittest.main()
