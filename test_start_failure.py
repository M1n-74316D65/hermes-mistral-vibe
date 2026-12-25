"""Tests F1 to F4 (brief B2 and C3): every refusal to start Vibe in turn mode exits 78 with one line on stderr, the
report modes keep exit 1, no uv tool is ever looked at, and the README says so.

The launcher runs with fake `mistral-vibe/bin/python` scripts that leave a mark when they run and a fake `uv` that
leaves a mark when called; vibe_session_model.py runs as a script under this Python with `-I -S` (no site-packages,
so no Vibe), through a small runner that may add a fake `mistral-vibe` distribution. Every run passes its whole
environment with a throwaway HOME.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import vibe_session_model

ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT / "vibe-acp-local"
SCRIPT = ROOT / "vibe_session_model.py"
TURN_MODES = ([], ["--hermes-native"], ["--hermes-native", "--doctor"], ["--setup"])
REPORT_MODES = (["--doctor"], ["--sign-in"])
NO_BASE = "MISTRAL_ACP_VIBE_TOOL_DIR is not set and neither XDG_DATA_HOME nor HOME is an absolute path"
FAKE_PYTHON = "#!/bin/sh\n: > \"$0.ran\"\nexit 0\n"
FAKE_UV = "#!/bin/sh\n: > \"$FAKE_UV_MARK\"\necho \"$FAKE_UV_DIR\"\n"
RUNNER = '''import os
import runpy
import sys

case, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]
if case in ("p2", "p3"):
    version = "3.2.6" if case == "p2" else "3.2.8"
    site = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site-" + case)
    info = os.path.join(site, "mistral_vibe-" + version + ".dist-info")
    os.makedirs(info, exist_ok=True)
    with open(os.path.join(info, "METADATA"), "w", encoding="utf-8") as handle:
        handle.write("Metadata-Version: 2.1\\nName: mistral-vibe\\nVersion: " + version + "\\n")
    sys.path.insert(0, site)
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
'''
ERRORS_BULLET = (
    "- Vibe cannot start (no Vibe where the launcher looks for it, a Vibe version not validated with this plugin, "
    "missing Vibe internals, `MISTRAL_ACP_VIBE_TOOL_DIR` or `MISTRAL_ACP_VIBE_HOME` not an absolute path, or no "
    "default folder): `format_error`, which the plugin gives Hermes itself with a fixed message that names "
    "`vibe-acp-local --doctor`; the launcher runs once and Hermes does not retry it.")
UV_PARAGRAPH = (
    "A Vibe installed as a uv tool is used only when `MISTRAL_ACP_VIBE_TOOL_DIR` names uv's tool folder, the one "
    "`uv tool dir` prints. `uv tool install mistral-vibe==3.2.8` replaces any `mistral-vibe` uv tool already installed, "
    "and an update of that tool replaces 3.2.8. The launcher gives that Vibe the sign-in folder described above, not "
    "`~/.vibe`: to keep the sign-in it already has in `~/.vibe`, which any other Vibe of the account also uses, also set "
    "`MISTRAL_ACP_VIBE_HOME` to the absolute path of that `~/.vibe`. Sign in with `./vibe-acp-local --sign-in` rather "
    "than `vibe --setup`: `vibe --setup` may keep the sign-in in the system keychain, which the plugin's Vibe does not "
    "read.")


class StartFailureCase(unittest.TestCase):
    """Helpers: a throwaway HOME, fake Vibe Pythons in every uv folder, a fake uv. No tests."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp + "/home"
        self.cwd = self.tmp + "/cwd"
        self.bin = self.tmp + "/bin"
        self.uv_mark = self.tmp + "/uv-called"
        self.data = self.home + "/.local/share/hermes-mistral-acp"
        for folder in (self.home, self.cwd, self.bin):
            os.makedirs(folder)
        self.fakes = [self.fake_python(folder) for folder in (
            self.tmp + "/uv-tool-dir", self.tmp + "/uv-answer", self.home + "/.local/share/uv/tools",
            self.cwd + "/rel/tools", self.cwd + "/rel-home/.local/share/hermes-mistral-acp/tools")]
        self.write(self.bin + "/uv", FAKE_UV)

    def write(self, path, text, mode=0o755):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(path, mode)
        return path

    def fake_python(self, folder):
        return self.write(folder + "/mistral-vibe/bin/python", FAKE_PYTHON)

    def env(self, **extra):
        env = {"PATH": self.bin + ":/usr/bin:/bin", "HOME": self.home, "UV_TOOL_DIR": self.tmp + "/uv-tool-dir",
               "FAKE_UV_DIR": self.tmp + "/uv-answer", "FAKE_UV_MARK": self.uv_mark}
        env.update(extra)
        return {name: value for name, value in env.items() if value is not None}

    def run_launcher(self, args, env):
        return subprocess.run([str(LAUNCHER), *args], cwd=self.cwd, env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=30)

    def assert_run(self, result, code, stdout, stderr):
        self.assertEqual((result.returncode, result.stdout, result.stderr), (code, stdout, stderr))

    def assert_nothing_ran(self):
        self.assertEqual([path for path in self.fakes if os.path.exists(path + ".ran")], [])
        self.assertFalse(os.path.exists(self.uv_mark))


class LauncherRefusalTest(StartFailureCase):
    def test_turn_mode_refusals_exit_78(self):
        """F1 (B2, C3): each refusal of the launcher exits 78 in turn mode with its one line on stderr, and exits 1
        in the report modes; no fake Vibe runs and uv is never called."""
        empty = self.tmp + "/empty"
        os.makedirs(empty)
        tools = self.tmp + "/tools"
        self.fakes.append(self.fake_python(tools))
        default_python = self.data + "/tools/mistral-vibe/bin/python"
        cases = [
            ("tool dir relative", self.env(MISTRAL_ACP_VIBE_TOOL_DIR="rel/tools"),
             "MISTRAL_ACP_VIBE_TOOL_DIR is not an absolute path\n",
             "FAIL vibe-tool-dir: MISTRAL_ACP_VIBE_TOOL_DIR is not an absolute path\n"),
            ("no default folder, HOME relative", self.env(HOME="rel-home"), NO_BASE + "\n",
             "FAIL vibe-tool-dir: " + NO_BASE + "\n"),
            ("no default folder, HOME empty", self.env(HOME=""), NO_BASE + "\n", "FAIL vibe-tool-dir: " + NO_BASE + "\n"),
            ("no default folder, both relative", self.env(HOME="rel-home", XDG_DATA_HOME="rel-xdg"), NO_BASE + "\n",
             "FAIL vibe-tool-dir: " + NO_BASE + "\n"),
            ("vibe home relative", self.env(MISTRAL_ACP_VIBE_TOOL_DIR=tools, MISTRAL_ACP_VIBE_HOME="rel-home"),
             "MISTRAL_ACP_VIBE_HOME is not an absolute path\n",
             "FAIL vibe-home: MISTRAL_ACP_VIBE_HOME is not an absolute path\n"),
            ("no Vibe in the tool dir", self.env(MISTRAL_ACP_VIBE_TOOL_DIR=empty),
             f"Vibe not found at {empty}/mistral-vibe/bin/python (MISTRAL_ACP_VIBE_TOOL_DIR)\n",
             f"check uv-tool-dir: {empty} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
             f"check vibe-home: {self.data}/vibe-home (plugin default)\n"
             f"FAIL vibe-python: not found at {empty}/mistral-vibe/bin/python\n"),
            ("no Vibe in the default folder", self.env(),
             f"Vibe not found at {default_python} (plugin default)\n",
             f"check uv-tool-dir: {self.data}/tools (plugin default)\n"
             f"check vibe-home: {self.data}/vibe-home (plugin default)\n"
             f"FAIL vibe-python: not found at {default_python}\n"),
        ]
        self.assertEqual(len(cases), 7)
        for name, env, stderr, report in cases:
            for args in TURN_MODES:
                with self.subTest(case=name, args=args):
                    self.assert_run(self.run_launcher(args, env), 78, "", stderr)
            for args in REPORT_MODES:
                with self.subTest(case=name, args=args):
                    self.assert_run(self.run_launcher(args, env), 1, report, "")
        self.assert_nothing_ran()

    def test_a_vibe_found_starts(self):
        """F1 (control): with a Vibe in the folder the launcher looks in, the turn mode execs it (exit 0)."""
        tools = self.tmp + "/tools"
        python = self.fake_python(tools)
        result = self.run_launcher(["--hermes-native"], self.env(MISTRAL_ACP_VIBE_TOOL_DIR=tools))
        self.assert_run(result, 0, "", "")
        self.assertTrue(os.path.exists(python + ".ran"))
        self.assertFalse(os.path.exists(self.uv_mark))

    def test_launcher_names_no_uv_lookup(self):
        """F2 (B2): the launcher reads no UV_TOOL_DIR, calls no `uv tool dir` and names no uv folder."""
        text = LAUNCHER.read_text(encoding="utf-8")
        for gone in ("UV_TOOL_DIR", "uv tool dir", "/uv/tools", "command -v uv", "(default)"):
            with self.subTest(gone=gone):
                self.assertNotIn(gone, text)
        self.assertEqual(text.count("exit 78"), 4)


class SessionModelRefusalTest(StartFailureCase):
    def run_script(self, case, env=None):
        runner = self.write(self.tmp + "/runner/run.py", RUNNER, 0o644)
        return subprocess.run([sys.executable, "-I", "-S", runner, case, str(SCRIPT), "--hermes-native"],
                              cwd=self.cwd, env=env or {"PATH": "/usr/bin:/bin", "HOME": self.home},
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)

    def test_refusals_exit_78(self):
        """F3 (C3): run as a script, each refusal of vibe_session_model.main() exits 78, its reason alone on
        stderr, nothing on stdout."""
        required = ", ".join(vibe_session_model.REQUIRED_SYMBOLS)
        self.assertEqual(len(vibe_session_model.REQUIRED_SYMBOLS), 42)
        cases = [
            ("p1", f"Mistral Vibe is not installed for this Python ({sys.executable}). Validated: 3.2.8, 3.2.9.\n"),
            ("p2", "Mistral Vibe 3.2.6 is not validated with this plugin (validated: 3.2.8, 3.2.9). Install 3.2.8, or set "
                   "MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1 to try it.\n"),
            ("p3", f"Mistral Vibe 3.2.8 lacks internals this plugin needs: {required} (validated: 3.2.8, 3.2.9).\n"),
        ]
        self.assertEqual(len(cases), 3)
        for case, stderr in cases:
            with self.subTest(case=case):
                self.assert_run(self.run_script(case), 78, "", stderr)

    def test_refusal_type(self):
        """F3: main() raises LaunchRefused, a SystemExit whose text is the reason; the script's status is 78."""
        self.assertTrue(issubclass(vibe_session_model.LaunchRefused, SystemExit))
        self.assertEqual(vibe_session_model.LAUNCH_REFUSED, 78)
        self.assertEqual(str(vibe_session_model.LaunchRefused("reason")), "reason")


class ReadmeStartFailureTest(unittest.TestCase):
    def section(self, heading):
        lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        start = lines.index(heading)
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
        return lines[start:end]

    def test_readme(self):
        """F4 (B2, C3): the Errors bullet and the uv tool paragraph, each exactly once, in their sections."""
        text = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        for heading, line in (("## Errors", ERRORS_BULLET), ("## Install", UV_PARAGRAPH)):
            with self.subTest(heading=heading):
                self.assertEqual(text.count(line), 1)
                self.assertIn(line, self.section(heading))
        for gone in ("before any uv tool", "(uv tool dir)", "`uv tool dir` or `default`"):
            with self.subTest(gone=gone):
                self.assertNotIn(gone, "\n".join(text))


if __name__ == "__main__":
    unittest.main()
