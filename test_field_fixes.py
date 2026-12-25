"""r10 field fixes, tests written before the code (brief: criteria 1 to 12, tests F1 to F9).

The launcher tests copy the setup of test_doctor.py (a temp HOME, a fake uv, fake Vibe Pythons that
print their own path and arguments). The plugin tests load __init__.py with providers.register_provider
patched by a recorder. Most of these tests fail against today's vibe-acp-local, __init__.py and README.md.
"""
import importlib.util
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_env_allowlist import EXPECTED, START, build_import, launch
import vibe_session_model

ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT / "vibe-acp-local"
VAR = "MISTRAL_ACP_VIBE_TOOL_DIR"
OLD_MESSAGE = "Install Vibe with: uv tool install mistral-vibe==2.24.5\n"
RELATIVE_FAIL = "FAIL vibe-tool-dir: MISTRAL_ACP_VIBE_TOOL_DIR is not an absolute path\n"
RELATIVE_MESSAGE = "MISTRAL_ACP_VIBE_TOOL_DIR is not an absolute path\n"
# A fake Vibe Python: prints its own path and its arguments, one per line, and leaves "<its path>.ran" beside itself.
FAKE_PYTHON = "#!/bin/sh\nprintf '%s\\n' \"$0\" \"$@\"\n: > \"$0.ran\"\n"
# A fake uv: leaves $FAKE_UV_MARK when called; `uv tool dir` prints $FAKE_UV_DIR.
FAKE_UV = (
    "#!/bin/sh\n"
    ": > \"$FAKE_UV_MARK\"\n"
    "if [ \"$#\" -eq 2 ] && [ \"$1\" = tool ] && [ \"$2\" = dir ]; then\n"
    "    printf '%s\\n' \"$FAKE_UV_DIR\"\n"
    "    exit 0\n"
    "fi\n"
    "exit 2\n"
)


def write_script(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(path, 0o755)


class LauncherCase(unittest.TestCase):
    """The launcher setup of test_doctor.py, copied: temp folders as strings, fake uv, fake Pythons."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp + "/home"
        self.cwd = self.tmp + "/cwd"
        self.bin = self.tmp + "/bin"
        self.uv_dir = self.tmp + "/uv-dir"
        self.uv_mark = self.tmp + "/uv-called"
        os.makedirs(self.home, exist_ok=True)
        os.makedirs(self.cwd, exist_ok=True)
        os.makedirs(self.uv_dir, exist_ok=True)
        write_script(self.bin + "/uv", FAKE_UV)

    def fake_python(self, folder):
        path = folder + "/mistral-vibe/bin/python"
        write_script(path, FAKE_PYTHON)
        return path

    def env(self, **extra):
        env = {
            "PATH": self.bin + ":/usr/bin:/bin",
            "HOME": self.home,
            "FAKE_UV_DIR": self.uv_dir,
            "FAKE_UV_MARK": self.uv_mark,
        }
        env.update(extra)
        return env

    def run_launcher(self, args, env):
        return subprocess.run(
            [str(LAUNCHER), *args],
            env=env,
            cwd=self.cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def assert_run(self, result, code, stdout, stderr):
        self.assertEqual((result.returncode, result.stdout, result.stderr), (code, stdout, stderr))

    def ran_files(self):
        found = []
        for dirpath, _, filenames in os.walk(self.tmp):
            for name in filenames:
                if name.endswith(".ran"):
                    found.append(dirpath + "/" + name)
        return sorted(found)

    def uv_called(self):
        return os.path.exists(self.uv_mark)


class LauncherToolDirTest(LauncherCase):
    def test_tool_dir_variable_wins(self):
        own = self.tmp + "/own"
        uv = self.tmp + "/uv"
        self.fake_python(own)
        self.fake_python(uv)
        root = str(ROOT)
        doctor = (
            f"check uv-tool-dir: {own} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
            f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n"
            f"{own}/mistral-vibe/bin/python\n-I\n{root}/doctor.py\n"
        )
        sign_in = (
            f"check uv-tool-dir: {own} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
            f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n"
            f"{own}/mistral-vibe/bin/python\n-I\n{root}/doctor.py\n--sign-in\n"
        )
        plain = f"{own}/mistral-vibe/bin/python\n-I\n{root}/vibe_session_model.py\n"
        native = f"{own}/mistral-vibe/bin/python\n-I\n{root}/vibe_session_model.py\n--hermes-native\n"
        setup = f"{own}/mistral-vibe/bin/python\n-I\n{root}/vibe_session_model.py\n--setup\na b\n"
        cases = [
            (["--doctor"], doctor),
            (["--sign-in"], sign_in),
            ([], plain),
            (["--hermes-native"], native),
            (["--setup", "a b"], setup),
            (["--doctor", "extra"], doctor),
            (["--sign-in", "extra"], sign_in),
        ]
        rounds = [
            {VAR: own, "UV_TOOL_DIR": uv},
            {VAR: own, "FAKE_UV_DIR": uv},
        ]
        for index, extra in enumerate(rounds):
            for args, expected in cases:
                with self.subTest(round=index, args=args):
                    self.assert_run(self.run_launcher(args, self.env(**extra)), 0, expected, "")
        self.assertEqual(self.ran_files(), [own + "/mistral-vibe/bin/python.ran"])
        self.assertFalse(self.uv_called())

    def test_empty_variable_is_unset(self):
        root = str(ROOT)
        # (a) the plugin's default folder holds a fake Python; UV_TOOL_DIR holds another, which is never taken.
        uvt = self.tmp + "/uvt"
        self.fake_python(uvt)
        plugin = self.home + "/.local/share/hermes-mistral-acp/tools"
        self.fake_python(plugin)
        base = self.env(UV_TOOL_DIR=uvt)
        for args in (["--doctor"], ["--sign-in"], [], ["--hermes-native"]):
            with self.subTest(setup="UV_TOOL_DIR", args=args):
                without = self.run_launcher(args, base)
                empty = self.run_launcher(args, {**base, VAR: ""})
                self.assertEqual((without.returncode, without.stdout, without.stderr),
                                 (empty.returncode, empty.stdout, empty.stderr))
                if args == ["--doctor"]:
                    expected = (
                        f"check uv-tool-dir: {plugin} (plugin default)\n"
                        f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n"
                        f"{plugin}/mistral-vibe/bin/python\n-I\n{root}/doctor.py\n"
                    )
                    self.assertEqual((without.returncode, without.stdout, without.stderr), (0, expected, ""))
                    self.assertEqual((empty.returncode, empty.stdout, empty.stderr), (0, expected, ""))
        # (b) no UV_TOOL_DIR: the fake uv on PATH would answer `uv tool dir`, and is never asked.
        self.fake_python(self.uv_dir)
        base = self.env()
        for args in (["--doctor"], ["--sign-in"], [], ["--hermes-native"]):
            with self.subTest(setup="uv tool dir", args=args):
                without = self.run_launcher(args, base)
                empty = self.run_launcher(args, {**base, VAR: ""})
                self.assertEqual((without.returncode, without.stdout, without.stderr),
                                 (empty.returncode, empty.stdout, empty.stderr))
                if args == ["--doctor"]:
                    prefix = f"check uv-tool-dir: {plugin} (plugin default)\n"
                    self.assertTrue(without.stdout.startswith(prefix))
                    self.assertTrue(empty.stdout.startswith(prefix))
        self.assertFalse(self.uv_called())
        # (c) no uv on PATH: the default folder, and no Python anywhere.
        xdg = self.tmp + "/xdg"
        base = self.env(PATH="/usr/bin:/bin", XDG_DATA_HOME=xdg)
        for args in (["--doctor"], ["--sign-in"], [], ["--hermes-native"]):
            with self.subTest(setup="default", args=args):
                without = self.run_launcher(args, base)
                empty = self.run_launcher(args, {**base, VAR: ""})
                self.assertEqual((without.returncode, without.stdout, without.stderr),
                                 (empty.returncode, empty.stdout, empty.stderr))
                if args == ["--doctor"]:
                    expected = (
                        f"check uv-tool-dir: {xdg}/hermes-mistral-acp/tools (plugin default)\n"
                        f"check vibe-home: {xdg}/hermes-mistral-acp/vibe-home (plugin default)\n"
                        f"FAIL vibe-python: not found at {xdg}/hermes-mistral-acp/tools/mistral-vibe/bin/python\n"
                    )
                    self.assertEqual((without.returncode, without.stdout, without.stderr), (1, expected, ""))
                    self.assertEqual((empty.returncode, empty.stdout, empty.stderr), (1, expected, ""))
                if args == []:
                    self.assertEqual((without.returncode, without.stdout, without.stderr), (78, "", f"Vibe not found at {xdg}/hermes-mistral-acp/tools/mistral-vibe/bin/python (plugin default)\n"))
                    self.assertEqual((empty.returncode, empty.stdout, empty.stderr), (78, "", f"Vibe not found at {xdg}/hermes-mistral-acp/tools/mistral-vibe/bin/python (plugin default)\n"))

    def test_relative_variable_is_refused(self):
        self.fake_python(self.cwd + "/rel/tools")
        self.fake_python(self.cwd)
        self.fake_python(self.cwd + "/~/tools")
        self.fake_python(self.home + "/tools")
        self.fake_python(self.tmp + "/abs")
        uvt = self.tmp + "/uvt"
        self.fake_python(uvt)
        values = [
            "rel/tools", ".", "..", "./rel/tools", "rel/tools/", "~/tools", "-x", "tools",
            " " + self.tmp + "/abs", "\n" + self.tmp + "/abs", "\\" + self.tmp + "/abs",
        ]
        for value in values:
            env = self.env(UV_TOOL_DIR=uvt, **{VAR: value})
            for args in (["--doctor"], ["--sign-in"], ["--doctor", "extra"]):
                with self.subTest(value=value, args=args):
                    self.assert_run(self.run_launcher(args, env), 1, RELATIVE_FAIL, "")
            for args in ([], ["--hermes-native"], ["--setup"], ["--sign-inx"],
                         ["--hermes-native", "--doctor"], ["--setup", "--sign-in"]):
                with self.subTest(value=value, args=args):
                    self.assert_run(self.run_launcher(args, env), 78, "", RELATIVE_MESSAGE)
        self.assertEqual(self.ran_files(), [])
        self.assertFalse(self.uv_called())

    def test_variable_without_python(self):
        uvt = self.tmp + "/uvt"
        self.fake_python(uvt)
        empty = self.tmp + "/empty"
        os.makedirs(empty, exist_ok=True)
        noexec = self.tmp + "/noexec"
        noexec_python = noexec + "/mistral-vibe/bin/python"
        write_script(noexec_python, FAKE_PYTHON)
        os.chmod(noexec_python, 0o644)
        missing = self.tmp + "/missing"
        spaced = self.tmp + "/no python here"
        os.makedirs(spaced, exist_ok=True)
        for folder in (empty, noexec, "/", "/-x", missing, spaced):
            env = self.env(UV_TOOL_DIR=uvt, **{VAR: folder})
            for args in (["--doctor"], ["--sign-in"]):
                with self.subTest(folder=folder, args=args):
                    self.assert_run(
                        self.run_launcher(args, env), 1,
                        f"check uv-tool-dir: {folder} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
                        f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n"
                        f"FAIL vibe-python: not found at {folder}/mistral-vibe/bin/python\n",
                        "")
            for args in ([], ["--hermes-native"]):
                with self.subTest(folder=folder, args=args):
                    self.assert_run(
                        self.run_launcher(args, env), 78, "",
                        f"Vibe not found at {folder}/mistral-vibe/bin/python (MISTRAL_ACP_VIBE_TOOL_DIR)\n")
        self.assertEqual(self.ran_files(), [])
        self.assertFalse(self.uv_called())
        self.assert_run(self.run_launcher([], self.env(UV_TOOL_DIR=empty)), 78, "",
                        f"Vibe not found at {self.home}/.local/share/hermes-mistral-acp/tools/mistral-vibe/bin/python "
                        "(plugin default)\n")

    def test_value_is_not_evaluated(self):
        names = [
            "with space",
            "$(touch KEYMARK-ran)",
            "`touch KEYMARK-ran`",
            "semi;touch KEYMARK-ran",
            "quote'single",
            'quote"double',
            "star*",
            "q?",
            "[ab]",
            "back\\slash",
            "$HOME",
            "${IFS}x",
            "-x",
            "new\nline",
            "tab\tx",
            "a|b&c>d",
            "dir with space $(touch KEYMARK-ran);`touch KEYMARK-ran`",
            "pct%s%%x",
            "bs\\nx",
        ]
        folders = []
        for name in names:
            folder = self.tmp + "/" + name
            self.fake_python(folder)
            folders.append(folder)
        for decoy in ("starX", "qX", "a", "b"):
            self.fake_python(self.tmp + "/" + decoy)
        root = str(ROOT)
        for folder in folders:
            for value in (folder, folder + "/", "/" + folder):
                env = self.env(**{VAR: value})
                with self.subTest(value=value, args=["--doctor"]):
                    self.assert_run(
                        self.run_launcher(["--doctor"], env), 0,
                        f"check uv-tool-dir: {value} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
                        f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n"
                        f"{value}/mistral-vibe/bin/python\n-I\n{root}/doctor.py\n",
                        "")
                with self.subTest(value=value, args=["--hermes-native"]):
                    self.assert_run(
                        self.run_launcher(["--hermes-native"], env), 0,
                        f"{value}/mistral-vibe/bin/python\n-I\n{root}/vibe_session_model.py\n--hermes-native\n",
                        "")
        for base in (self.tmp, self.cwd):
            for dirpath, dirnames, filenames in os.walk(base):
                self.assertNotIn("KEYMARK-ran", dirnames + filenames, dirpath)
        self.assertFalse(os.path.exists(str(ROOT) + "/KEYMARK-ran"))
        expected_ran = sorted(folder + "/mistral-vibe/bin/python.ran" for folder in folders)
        self.assertEqual(self.ran_files(), expected_ran)
        self.assertFalse(self.uv_called())
        text = (ROOT / "vibe-acp-local").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\beval\b", text))

    def test_variable_never_reaches_vibe(self):
        self.assertNotIn(VAR, vibe_session_model.ENV_ALLOWLIST)
        self.assertFalse(VAR.startswith(vibe_session_model.ENV_ALLOWED_PREFIXES))
        for argv in ([], ["--hermes-native"]):
            with self.subTest(argv=argv):
                run = launch(argv, {**START, VAR: "/own/tools"}, build_import())
                self.assertIsNone(run.error)
                self.assertEqual(run.seen, [EXPECTED])
                self.assertNotIn(VAR, run.env)


SESSION_ID = "s-1"
REAL_OPTIONS = [
    {"value": "mistral-medium-3.5", "name": "Mistral Medium 3.5", "description": "mistral-vibe-cli-latest"},
    {"value": "devstral-small", "name": "Devstral Small", "description": "devstral-small-latest"},
    {"value": "local", "name": "Devstral (local)", "description": "devstral"},
]
# The real wheel's session/new answer (brief, sources/r10-models-real.json), model option only.
REAL_SESSION = {"sessionId": SESSION_ID, "configOptions": [
    {"id": "model", "currentValue": "mistral-medium-3.5", "options": REAL_OPTIONS}]}
REFUSAL = ("Unknown model 'mistral-large-4' for Mistral Vibe: this Vibe session offers "
           "mistral-medium-3.5, devstral-small, local.")


@unittest.skipIf(importlib.util.find_spec("openai") is None, "the plugin needs Hermes' own runtime (openai)")
class PluginFieldsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import providers
        cls.recorded = []
        name = "mistral_acp_field_fixes_under_test"
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        with patch.object(providers, "register_provider", cls.recorded.append):
            spec.loader.exec_module(module)
        cls.plugin = module

    @classmethod
    def tearDownClass(cls):
        name = "mistral_acp_field_fixes_under_test"
        for loaded in [n for n in sys.modules if n == name or n.startswith(name + ".")]:
            sys.modules.pop(loaded)

    def transport(self):
        return object.__new__(self.plugin.VibeTransport)

    def session(self, options, current="mistral-medium-3.5"):
        return {"sessionId": SESSION_ID, "configOptions": [
            {"id": "model", "currentValue": current, "options": options}]}

    def recorder(self):
        requests = []

        def request(method, params):
            requests.append((method, params))
            return {"configOptions": [
                {"id": "model", "currentValue": params.get("value"), "options": REAL_OPTIONS}]}

        return requests, request

    def refusal(self, session, requested):
        requests, request = self.recorder()
        with self.assertRaises(RuntimeError) as caught:
            self.transport()._select_requested_model(session, request, requested)
        exception = caught.exception
        self.assertIs(type(exception), self.plugin.VibeModelNotOffered)
        self.assertIsInstance(exception, RuntimeError)
        self.assertEqual(requests, [])
        return str(exception)

    def test_profile_fields(self):
        self.assertEqual(len(self.recorded), 1)
        profile = self.recorded[0]
        self.assertIs(type(profile), self.plugin.MistralACPProfile)
        self.assertEqual(profile.name, "mistral-acp")
        self.assertEqual(profile.aliases, ("vibe-acp", "mistral-vibe-acp", "mistral-acp-native"))
        self.assertEqual(profile.display_name, "Mistral Vibe (subscription)")
        self.assertEqual(profile.fallback_models, ("mistral-large-4-0",))
        self.assertIs(type(profile.fallback_models), tuple)
        self.assertEqual(profile.model_aliases, self.plugin.DEFAULT_MODEL_ALIASES)
        for target in profile.model_aliases.values():
            self.assertIn(target, self.plugin.CONTEXT_LENGTHS)
        self.assertNotIn("local", profile.fallback_models)
        self.assertNotIn("local", profile.model_aliases)
        self.assertNotIn("local", profile.model_aliases.values())
        self.assertEqual(profile.description,
                         "Local Vibe ACP with structured Hermes-owned tools and live streaming")
        self.assertEqual(profile.base_url, "process://mistral-vibe-native")
        self.assertEqual(profile.auth_type, "external_process")
        self.assertEqual(self.plugin.VibeTransport.label, "Mistral Vibe ACP")

    def test_context_lengths(self):
        expected = {"mistral-large-4-0": 400000, "mistral-5-0-flash": 400000, "mistral-5-0-nano": 400000,
                          "mistral-medium-latest": 262144, "zai-glm-5-3": 400000,
                          "zai-glm-5-3-flash": 400000, "deepseek-v4-1-flash-1017": 400000}
        self.assertEqual(len(expected), 7)
        self.assertEqual(self.plugin.CONTEXT_LENGTHS, expected)
        self.assertIs(type(self.plugin.CONTEXT_LENGTHS), dict)
        self.assertIn("get_model_context_length", vars(self.plugin.MistralACPProfile))
        parameters = inspect.signature(self.plugin.MistralACPProfile.get_model_context_length).parameters
        self.assertEqual(list(parameters), ["self", "model"])
        profiles = [self.recorded[0], self.plugin.MistralACPProfile(name="mistral-acp-under-test")]
        for profile in profiles:
            for model, window in expected.items():
                value = profile.get_model_context_length(model)
                self.assertEqual(value, window)
                self.assertIs(type(value), int)
            for model in ("mistral-medium-3.5", "devstral-small", "local", "mistral-large-4", "", None,
                          "MISTRAL-5-0-FLASH", " mistral-5-0-flash", "mistral-5-0-flash ", "mistral-5-0-flash\n",
                          "mistral-5-flash", "medium", "devstral", "mistral-6-0-preview",
                          b"mistral-5-0-flash", ["mistral-5-0-flash"], {"mistral-5-0-flash": 1}, 400000, 3.5):
                with self.subTest(model=model):
                    self.assertIsNone(profile.get_model_context_length(model))
        lines = (ROOT / "__init__.py").read_text(encoding="utf-8").splitlines()
        starts = [index for index, line in enumerate(lines) if line.startswith("CONTEXT_LENGTHS = ")]
        self.assertEqual(len(starts), 1)
        comment = []
        index = starts[0] - 1
        while index >= 0 and lines[index].startswith("#"):
            comment.append(lines[index])
            index -= 1
        joined = "\n".join(reversed(comment))
        self.assertIn("vibe_schema.py", joined)
        self.assertIn("max_context_length", joined)
        self.assertIn("2026-12-21", joined)

    def test_unknown_model_message(self):
        with self.subTest(case=1):
            self.assertEqual(self.refusal(REAL_SESSION, "mistral-large-4"), REFUSAL)
        with self.subTest(case=2):
            values = [
                "mistral-medium-3.5", "bad\x1b[31mred", "x" * 81, "x" * 80, "devstral-small", "café",
                "a b", "a\nb", "", "\u0661", 12345, None, b"bytes", "ok:/._-AZ09", "tab\tx", "line\n",
                "local",
            ]
            expected = ("Unknown model 'mistral-large-4' for Mistral Vibe: this Vibe session offers "
                        "mistral-medium-3.5, " + "x" * 80 + ", devstral-small, ok:/._-AZ09, local.")
            options = [{"value": value} for value in values]
            self.assertEqual(self.refusal(self.session(options), "mistral-large-4"), expected)
        eleven = ["m01", "m02", "m03", "m04", "m05", "m06", "m07", "m08", "m09", "m10", "m11"]
        ten = ("Unknown model 'mistral-large-4' for Mistral Vibe: this Vibe session offers "
               "m01, m02, m03, m04, m05, m06, m07, m08, m09, m10.")
        with self.subTest(case=3):
            options = [{"value": value} for value in eleven]
            self.assertEqual(self.refusal(self.session(options), "mistral-large-4"), ten)
        with self.subTest(case=4):
            options = []
            for value in eleven:
                options.append({"value": "bad value"})
                options.append({"value": value})
            self.assertEqual(self.refusal(self.session(options), "mistral-large-4"), ten)
        none_message = "Unknown model 'mistral-large-4' for Mistral Vibe: this Vibe session offers none."
        with self.subTest(case=5):
            invalid = [{"value": "bad value"}, {"value": "x" * 81}, {"value": None}]
            self.assertEqual(self.refusal(self.session(invalid), "mistral-large-4"), none_message)
            self.assertEqual(self.refusal(self.session([]), "mistral-large-4"), none_message)
            self.assertEqual(self.refusal({"sessionId": SESSION_ID, "configOptions": []}, "mistral-large-4"),
                             none_message)
            self.assertEqual(self.refusal({"sessionId": SESSION_ID}, "mistral-large-4"), none_message)
            mode_only = {"sessionId": SESSION_ID, "configOptions": [
                {"id": "mode", "currentValue": "mistral-medium-3.5", "options": REAL_OPTIONS}]}
            self.assertEqual(self.refusal(mode_only, "mistral-large-4"), none_message)
        with self.subTest(case=6):
            by_category = {"sessionId": SESSION_ID, "configOptions": [
                {"id": "model-picker", "category": "model", "currentValue": "mistral-medium-3.5",
                 "options": REAL_OPTIONS}]}
            self.assertEqual(self.refusal(by_category, "mistral-large-4"), REFUSAL)
        with self.subTest(case=7):
            transport = self.transport()
            transport.model_entry_disabled = lambda item: item.get("value") == "devstral-small"
            requests, request = self.recorder()
            with self.assertRaises(RuntimeError) as caught:
                transport._select_requested_model(REAL_SESSION, request, "mistral-large-4")
            self.assertIs(type(caught.exception), self.plugin.VibeModelNotOffered)
            self.assertIsInstance(caught.exception, RuntimeError)
            self.assertEqual(str(caught.exception),
                             "Unknown model 'mistral-large-4' for Mistral Vibe: this Vibe session offers "
                             "mistral-medium-3.5, local.")
            with self.assertRaises(RuntimeError) as caught:
                transport._select_requested_model(REAL_SESSION, request, "devstral-small")
            self.assertIs(type(caught.exception), self.plugin.VibeModelNotOffered)
            self.assertIsInstance(caught.exception, RuntimeError)
            self.assertEqual(str(caught.exception),
                             "Unknown model 'devstral-small' for Mistral Vibe: this Vibe session offers "
                             "mistral-medium-3.5, local.")
            self.assertEqual(requests, [])
        with self.subTest(case=8):
            self.assertEqual(self.refusal(REAL_SESSION, "it's"),
                             "Unknown model \"it's\" for Mistral Vibe: this Vibe session offers "
                             "mistral-medium-3.5, devstral-small, local.")
        with self.subTest(case=9):
            requests, request = self.recorder()
            result = self.transport()._select_requested_model(REAL_SESSION, request, "devstral-small")
            self.assertIsNone(result)
            self.assertEqual(requests, [("session/set_config_option",
                                         {"sessionId": "s-1", "configId": "model",
                                          "value": "devstral-small"})])
            for requested in ("mistral-medium-3.5", "", None):
                requests, request = self.recorder()
                result = self.transport()._select_requested_model(REAL_SESSION, request, requested)
                self.assertIsNone(result)
                self.assertEqual(requests, [])
        with self.subTest(case=10):
            requests, request = self.recorder()
            session = self.session(REAL_OPTIONS + [{"value": "weird model"}])
            result = self.transport()._select_requested_model(session, request, "weird model")
            self.assertIsNone(result)
            self.assertEqual(requests, [("session/set_config_option",
                                         {"sessionId": "s-1", "configId": "model",
                                          "value": "weird model"})])
        with self.subTest(case=11):
            def answer_current(method, params):
                return {"configOptions": [{"id": "model", "currentValue": "mistral-medium-3.5",
                                           "options": REAL_OPTIONS}]}

            with self.assertRaises(RuntimeError) as caught:
                self.transport()._select_requested_model(REAL_SESSION, answer_current, "devstral-small")
            self.assertIs(type(caught.exception), RuntimeError)
            self.assertEqual(str(caught.exception), "Vibe did not confirm model 'devstral-small'")


INSTALL_BLOCK = (
    "```sh\n"
    "hermes plugins install M1n-74316D65/hermes-mistral-vibe --enable\n"
    "VIBE_TOOLS=\"$HOME/.local/share/hermes-mistral-acp/tools\"\n"
    "python3.12 -m venv \"$VIBE_TOOLS/mistral-vibe\"\n"
    "\"$VIBE_TOOLS/mistral-vibe/bin/python\" -m pip install --require-hashes \\\n"
    "  -r \"$HOME/.hermes/plugins/mistral-acp/ci/requirements-vibe.txt\"\n"
    "```"
)
LINE_15 = "Vibe offers to update itself, and an update replaces 3.2.8: the plugin then refuses to start. Turn that prompt off with `enable_update_checks = false` in Vibe's config (`config.toml` in `VIBE_HOME`). To try an unvalidated Vibe version anyway, set `MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1` in the environment Hermes runs in: the launcher still checks that every Vibe internal it patches or calls is present, refuses to start otherwise, and prints a warning line when it runs. An unvalidated version may behave differently even when every internal is present."
LINE_17 = ("Select **Mistral Vibe (subscription)** in `/model`, or use `hermes -z 'Reply with OK.' --provider mi"
           "stral-acp -m mistral-5-0-flash`. For this provider Hermes lists the models the signed-in Vibe 3.2.8 "
           "offers, under the ids Vibe gives them: on the account we tested, seven models, among them `mistral-l"
           "arge-4-0` (Vibe's default model) and `mistral-5-0-flash` (Mistral 5 Flash). `hermes model` also show"
           "s the name Vibe gives each model, such as `Mistral 5 Flash (Preview)`; `/model` and the app show the"
           " ids. Without `-m`, Vibe's own default model answers. Give `-m` one of the listed ids exactly: an al"
           "ias that Vibe itself accepts, such as `mistral-5-flash`, is refused like any model Vibe does not lis"
           "t. A model Vibe does not offer is refused before any call to Mistral, with Hermes' `model_not_found`"
           " verdict, rather than silently switched; the refusal message lists the ids Vibe offers.")
DIAGNOSE_TOOL_DIR = ("- `check uv-tool-dir`: the folder where the launcher looks for Vibe, and how it found it "
                     "(`MISTRAL_ACP_VIBE_TOOL_DIR` or `plugin default`). Without `MISTRAL_ACP_VIBE_TOOL_DIR`, when "
                     "neither `XDG_DATA_HOME` nor `HOME` is an absolute path, there is no default folder: the report is "
                     "then the one line `FAIL vibe-tool-dir`.")
DIAGNOSE_PYTHON = ("- `vibe-python`: Vibe's own Python, which runs the plugin's launcher. `FAIL` means Vibe is not "
                   "installed in that folder, as a uv tool or as a `mistral-vibe` virtual environment.")
OLD_DIAGNOSE_TOOL_DIR = "- `check uv-tool-dir`: the folder where the launcher looks for Vibe, and how it found it (`UV_TOOL_DIR`, `uv tool dir` or `default`)."
OLD_DIAGNOSE_PYTHON = "- `vibe-python`: Vibe's own Python, which runs the plugin's launcher. `FAIL` means Vibe is not installed as a uv tool in that folder."
ERRORS_BULLET = ("- Model not offered by this Vibe (an id missing from the session's model list): `model_not_found`, "
                 "before any call to Mistral; Hermes does not retry it.")


class ReadmeFieldFixesTest(unittest.TestCase):
    def setUp(self):
        self.text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.lines = self.text.splitlines()

    def section(self, heading):
        start = self.lines.index(heading)
        end = len(self.lines)
        for index in range(start + 1, len(self.lines)):
            if self.lines[index].startswith("## "):
                end = index
                break
        return "\n".join(self.lines[start:end])

    def test_readme(self):
        text = self.text
        lines = self.lines
        install = self.section("## Install")
        with self.subTest(section="Install", check="block"):
            self.assertEqual(install.count(INSTALL_BLOCK), 1)
        for needle in ("MISTRAL_ACP_VIBE_TOOL_DIR", "--require-hashes", "ci/requirements-vibe.txt",
                       "mistral-vibe/bin/python", "./vibe-acp-local --sign-in", "VIBE_HOME", "replaces",
                       "3.2.8", "MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1",
                       "uv tool install mistral-vibe==3.2.8", "enable_update_checks = false"):
            with self.subTest(section="Install", needle=needle):
                self.assertIn(needle, install)
        with self.subTest(section="Install", check="order"):
            end_of_block = install.index(INSTALL_BLOCK) + len(INSTALL_BLOCK)
            first_variable = install.index("MISTRAL_ACP_VIBE_TOOL_DIR")
            first_uv = install.index("uv tool install mistral-vibe==3.2.8")
            line_15 = install.index(LINE_15)
            line_17 = install.index(LINE_17)
            self.assertTrue(end_of_block < first_variable < first_uv < line_15 < line_17)
        install_lines = install.split("\n")
        with self.subTest(section="Install", check="whole lines"):
            self.assertIn(LINE_15, install_lines)
            self.assertIn(LINE_17, install_lines)
        with self.subTest(section="Install", check="uv tool install paragraph"):
            matches = [line for line in install_lines if "uv tool install mistral-vibe==3.2.8" in line]
            self.assertEqual(len(matches), 1)
            line = matches[0]
            for needle in ("vibe --setup", "replaces any", "`mistral-vibe` uv tool",
                           "an update of that tool replaces 3.2.8"):
                self.assertIn(needle, line)
            self.assertNotEqual(line, LINE_15)
        with self.subTest(section="Install", check="tool dir paragraph"):
            matches = [line for line in install_lines if "MISTRAL_ACP_VIBE_TOOL_DIR" in line]
            self.assertTrue(len(matches) >= 1)
            line = matches[0]
            for needle in ("absolute", "mistral-vibe/bin/python", "the environment Hermes runs in",
                           "does not receive", "./vibe-acp-local --sign-in", "## Machine without a screen",
                           "rather than `vibe --setup`", "~/.vibe", "VIBE_HOME"):
                self.assertIn(needle, line)
        with self.subTest(check="old install block gone"):
            self.assertNotIn("uv tool install mistral-vibe==2.24.5\nvibe --setup\nhermes plugins install", text)
        for needle in ("deepseek-v4-1-flash-1017", "zai-glm", "Mistral Large 4", "GLM 5.3", "DeepSeek",
                       "**Mistral Vibe (ACP)**"):
            with self.subTest(check="absent from README", needle=needle):
                self.assertNotIn(needle, text)
        with self.subTest(check="title"):
            self.assertEqual(lines[0], "# Mistral Vibe ACP for Hermes Agent")
        # The section "## About this fork", before "## Install", has its own exact test (test_readme_fork.py).
        after_install = "\n".join(lines[lines.index("## Install"):])
        with self.subTest(check="subscription and billing caveats"):
            for needle in (
                "Billing is not guaranteed",
                "Mistral's billing documentation says",
                "https://docs.mistral.ai/admin/billing-usage/subscriptions",
                "Voxtral TTS/STT",
                "/v1/billing/subscription",
                "web search and OCR",
            ):
                with self.subTest(needle=needle):
                    self.assertIn(needle, after_install)
            subscription_lines = [line for line in lines[lines.index("## Install"):]
                                  if "subscription" in line.lower()]
            self.assertTrue(any(
                "**Billing caveat:**" in line and "Voxtral TTS/STT" in line
                for line in subscription_lines
            ))
            self.assertTrue(any(
                "**Billing caveat:**" in line and "web search and OCR" in line
                for line in subscription_lines
            ))
        diagnose_lines = self.section("## Diagnose").split("\n")
        with self.subTest(section="Diagnose"):
            self.assertIn(DIAGNOSE_TOOL_DIR, diagnose_lines)
            self.assertIn(DIAGNOSE_PYTHON, diagnose_lines)
            self.assertNotIn(OLD_DIAGNOSE_TOOL_DIR, diagnose_lines)
            self.assertNotIn(OLD_DIAGNOSE_PYTHON, diagnose_lines)
        errors_lines = self.section("## Errors").split("\n")
        with self.subTest(section="Errors"):
            indices = [index for index, line in enumerate(errors_lines) if line == ERRORS_BULLET]
            self.assertEqual(len(indices), 1)
            position = indices[0]
            self.assertTrue(errors_lines[position - 1].startswith("- Timeout ("))
            self.assertEqual(errors_lines[position + 1], "")
            self.assertTrue(errors_lines[position + 2].startswith(
                "Other errors that are not Mistral HTTP or network failures"))
            for line in errors_lines:
                self.assertFalse(line.startswith("Errors that are not Mistral HTTP"))
        screen = self.section("## Machine without a screen")
        for needle in ("VIBE_TEST_DISABLE_KEYRING=1", "`VIBE_TOKEN_STORE=file`", "`oidc_tokens.json`",
                       "0600", "does not use the system keychain", "Anyone who can read that folder",
                       "./vibe-acp-local --doctor", "os_keyring", "vibe_home_env_file", "`cli_oidc`"):
            with self.subTest(section="Machine without a screen", needle=needle):
                self.assertIn(needle, screen)
        with self.subTest(section="Machine without a screen", check="old paragraph gone"):
            self.assertNotIn("Vibe stores the key itself: in the macOS keychain, or in", screen)
            self.assertNotIn("security add-generic-password", screen)


if __name__ == "__main__":
    unittest.main()
