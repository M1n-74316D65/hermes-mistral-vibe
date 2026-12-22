"""r14: the plugin's own Vibe home and default folders in the launcher (brief J1 to J3 and A1; tests O1 to O7, A1 to A7).

The launcher runs with fake Vibe Pythons (shell scripts) that print their own path and arguments, one per line, and
write the VIBE_HOME and VIBE_CLI_OIDC_FLOW they received beside themselves (`<python>.VIBE_HOME`, only when the
variable is set). Every run passes its whole environment with a throwaway HOME: no test reads or writes a real folder.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_env_allowlist import EXPECTED, START, build_import, launch
import vibe_session_model

ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT / "vibe-acp-local"
HOME_VAR = "MISTRAL_ACP_VIBE_HOME"
TOOL_VAR = "MISTRAL_ACP_VIBE_TOOL_DIR"
RECORDED = ("VIBE_HOME", "VIBE_CLI_OIDC_FLOW")
HOME_FAIL = "FAIL vibe-home: MISTRAL_ACP_VIBE_HOME is not an absolute path\n"
HOME_MESSAGE = "MISTRAL_ACP_VIBE_HOME is not an absolute path\n"
TOOL_FAIL = "FAIL vibe-tool-dir: MISTRAL_ACP_VIBE_TOOL_DIR is not an absolute path\n"
TOOL_MESSAGE = "MISTRAL_ACP_VIBE_TOOL_DIR is not an absolute path\n"
REPORT_MODES = (["--doctor"], ["--sign-in"])
TURN_MODES = ([], ["--hermes-native"])
# A fake Vibe Python: prints its own path and its arguments, one per line, writes each RECORDED variable it received
# to "<its path>.<name>" (only when set), and leaves "<its path>.ran" beside itself.
FAKE_PYTHON = (
    "#!/bin/sh\n"
    "printf '%s\\n' \"$0\" \"$@\"\n"
    "if [ -n \"${VIBE_HOME+x}\" ]; then printf '%s' \"$VIBE_HOME\" > \"$0.VIBE_HOME\"; fi\n"
    "if [ -n \"${VIBE_CLI_OIDC_FLOW+x}\" ]; then printf '%s' \"$VIBE_CLI_OIDC_FLOW\" > \"$0.VIBE_CLI_OIDC_FLOW\"; fi\n"
    ": > \"$0.ran\"\n"
)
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


def write_script(path, text, mode=0o755):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(path, mode)


class OwnHomeCase(unittest.TestCase):
    """Temp folders as strings, a fake uv, fake Pythons, and the launcher run with a whole environment. No tests."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp + "/home"
        self.cwd = self.tmp + "/cwd"
        self.bin = self.tmp + "/bin"
        self.uv_dir = self.tmp + "/uv-dir"
        self.uv_mark = self.tmp + "/uv-called"
        self.data = self.home + "/.local/share/hermes-mistral-acp"
        for folder in (self.home, self.cwd, self.uv_dir):
            os.makedirs(folder, exist_ok=True)
        write_script(self.bin + "/uv", FAKE_UV)

    def fake_python(self, folder, mode=0o755):
        path = folder + "/mistral-vibe/bin/python"
        write_script(path, FAKE_PYTHON, mode)
        return path

    def env(self, **extra):
        env = {"PATH": self.bin + ":/usr/bin:/bin", "HOME": self.home, "FAKE_UV_DIR": self.uv_dir,
               "FAKE_UV_MARK": self.uv_mark}
        env.update(extra)
        return env

    def leftovers(self):
        found = []
        for dirpath, _, filenames in os.walk(self.tmp):
            for name in filenames:
                if name.endswith((".ran", ".VIBE_HOME", ".VIBE_CLI_OIDC_FLOW")):
                    found.append(dirpath + "/" + name)
        return sorted(found)

    def run_launcher(self, args, env):
        """Run the launcher with `args` and the whole environment `env`, after removing the records of earlier runs."""
        for path in self.leftovers():
            os.remove(path)
        if os.path.exists(self.uv_mark):
            os.remove(self.uv_mark)
        return subprocess.run([str(LAUNCHER), *args], env=env, cwd=self.cwd, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=60)

    def ran(self):
        """The fake Pythons that ran in the last run."""
        return sorted(path[:-len(".ran")] for path in self.leftovers() if path.endswith(".ran"))

    def received(self, python):
        """{name: value or None} of what the fake `python` received in the last run."""
        self.assertEqual(self.ran(), [python])
        values = {}
        for name in RECORDED:
            path = python + "." + name
            values[name] = Path(path).read_bytes().decode("utf-8") if os.path.exists(path) else None
        return values

    def assert_run(self, result, code, stdout, stderr):
        self.assertEqual((result.returncode, result.stdout, result.stderr), (code, stdout, stderr))

    def doctor_lines(self, python):
        return f"{python}\n-I\n{ROOT}/doctor.py\n"

    def sign_in_lines(self, python):
        return f"{python}\n-I\n{ROOT}/doctor.py\n--sign-in\n"

    def turn_lines(self, python, args):
        return f"{python}\n-I\n{ROOT}/vibe_session_model.py\n" + "".join(arg + "\n" for arg in args)

    def uv_called(self):
        return os.path.exists(self.uv_mark)


class OwnHomeVariableTest(OwnHomeCase):
    """O1 to O6 (J1, J2): MISTRAL_ACP_VIBE_HOME becomes the VIBE_HOME of Vibe's process alone."""

    def test_variable_becomes_vibe_home(self):
        """O1: an absolute value reaches the fake as VIBE_HOME, over an inherited one, in every mode."""
        uvt = self.tmp + "/uvt"
        default_python = self.fake_python(self.data + "/tools")
        own = self.tmp + "/own"
        own_python = self.fake_python(own)
        rounds = [
            ({}, default_python, f"check uv-tool-dir: {self.data}/tools (plugin default)\n"),
            ({TOOL_VAR: own, "UV_TOOL_DIR": uvt}, own_python,
             f"check uv-tool-dir: {own} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"),
        ]
        inherited = [{}, {"VIBE_HOME": "/abs/two"}, {"VIBE_HOME": ""}]
        cases = 0
        for tools, python, check in rounds:
            for extra in inherited:
                env = self.env(**tools, **extra, **{HOME_VAR: "/abs/one"})
                report = check + "check vibe-home: /abs/one (MISTRAL_ACP_VIBE_HOME)\n"
                for args, stdout in ((["--doctor"], report + self.doctor_lines(python)),
                                     (["--sign-in"], report + self.sign_in_lines(python)),
                                     ([], self.turn_lines(python, [])),
                                     (["--hermes-native"], self.turn_lines(python, ["--hermes-native"]))):
                    with self.subTest(tools=sorted(tools), inherited=extra, args=args):
                        cases += 1
                        self.assert_run(self.run_launcher(args, env), 0, stdout, "")
                        self.assertEqual(self.received(python)["VIBE_HOME"], "/abs/one")
        self.assertEqual(cases, 24)
        self.assertFalse(self.uv_called())
        self.assertFalse(os.path.exists("/abs/one"))

    def test_without_variable_inherited_vibe_home_passes(self):
        """O2 (control): unset or empty, an inherited VIBE_HOME reaches the fake unchanged; an empty one or none gives
        the plugin's default folder (B2: every Vibe now comes from MISTRAL_ACP_VIBE_TOOL_DIR or the default)."""
        uvt = self.tmp + "/uvt"
        python = self.fake_python(uvt)
        cases = 0
        for own in ({}, {HOME_VAR: ""}):
            for inherited, expected in (({"VIBE_HOME": "/abs/two"}, "/abs/two"),
                                        ({"VIBE_HOME": ""}, self.data + "/vibe-home"), ({}, self.data + "/vibe-home")):
                env = self.env(**{TOOL_VAR: uvt}, **own, **inherited)
                for args in (["--doctor"], ["--sign-in"], [], ["--hermes-native"]):
                    with self.subTest(own=own, inherited=inherited, args=args):
                        cases += 1
                        result = self.run_launcher(args, env)
                        self.assertEqual((result.returncode, result.stderr), (0, ""))
                        self.assertEqual(self.received(python)["VIBE_HOME"], expected)
        self.assertEqual(cases, 24)

    def test_relative_value_is_refused(self):
        """O3: a value that does not start with / is refused in every mode; Vibe's Python never starts."""
        uvt = self.tmp + "/uvt"
        self.fake_python(uvt)
        own = self.tmp + "/own"
        self.fake_python(own)
        for folder in ("x", "./x", "~/x", "rel/x", "~"):
            self.fake_python(self.cwd + "/" + folder)
        self.fake_python(self.home + "/x")
        values = ["~/x", "x", "./x", "../x", " /abs/one", "-x", "~"]
        self.assertEqual(len(values), 7)
        cases = 0
        for value in values:
            for tools in ({"UV_TOOL_DIR": uvt}, {TOOL_VAR: own}):
                env = self.env(**tools, VIBE_HOME="/abs/two", **{HOME_VAR: value})
                for args in (["--doctor"], ["--sign-in"], ["--doctor", "extra"]):
                    with self.subTest(value=value, tools=sorted(tools), args=args):
                        cases += 1
                        self.assert_run(self.run_launcher(args, env), 1, HOME_FAIL, "")
                        self.assertEqual(self.ran(), [])
                for args in ([], ["--hermes-native"], ["--setup"], ["--sign-inx"]):
                    with self.subTest(value=value, tools=sorted(tools), args=args):
                        cases += 1
                        self.assert_run(self.run_launcher(args, env), 78, "", HOME_MESSAGE)
                        self.assertEqual(self.ran(), [])
        self.assertEqual(cases, 98)
        self.assertFalse(self.uv_called())

    def test_refused_tool_dir_is_checked_first(self):
        """O3: with both variables relative, the tool folder's refusal, unchanged."""
        env = self.env(**{TOOL_VAR: "rel/tools", HOME_VAR: "x"})
        for args in REPORT_MODES:
            with self.subTest(args=args):
                self.assert_run(self.run_launcher(args, env), 1, TOOL_FAIL, "")
        for args in TURN_MODES:
            with self.subTest(args=args):
                self.assert_run(self.run_launcher(args, env), 78, "", TOOL_MESSAGE)
        self.assertEqual(self.ran(), [])

    def test_value_is_not_evaluated(self):
        """O4: the value reaches Vibe as written; nothing it holds runs, expands or gets created."""
        uvt = self.tmp + "/uvt"
        python = self.fake_python(uvt)
        for decoy in ("starX", "qX", "a", "b"):
            os.makedirs(self.tmp + "/homes/" + decoy, exist_ok=True)
        names = ["with space", "$(touch KEYMARK-ran)", "`touch KEYMARK-ran`", "semi;touch KEYMARK-ran", "star*",
                 "q?", "[ab]", "$HOME", "${IFS}x", "quote'single", 'quote"double', "back\\slash", "pct%s%%x",
                 "bs\\nx", "a|b&c>d", "tab\tx", "new\nline", "~"]
        self.assertEqual(len(names), 18)
        for name in names:
            value = self.tmp + "/homes/" + name
            env = self.env(**{TOOL_VAR: uvt, HOME_VAR: value})
            report = (f"check uv-tool-dir: {uvt} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
                      f"check vibe-home: {value} (MISTRAL_ACP_VIBE_HOME)\n")
            for args, stdout in ((["--doctor"], report + self.doctor_lines(python)),
                                 (["--hermes-native"], self.turn_lines(python, ["--hermes-native"]))):
                with self.subTest(name=name, args=args):
                    self.assert_run(self.run_launcher(args, env), 0, stdout, "")
                    self.assertEqual(self.received(python)["VIBE_HOME"], value)
                    self.assertFalse(os.path.exists(value))
        for base in (self.tmp, ROOT):
            for dirpath, dirnames, filenames in os.walk(base):
                self.assertNotIn("KEYMARK-ran", dirnames + filenames, dirpath)
        self.assertEqual(sorted(os.listdir(self.tmp + "/homes")), ["a", "b", "qX", "starX"])

    def test_report_line(self):
        """O5 (J2): `check vibe-home` is the second line, for each source, also when Vibe is missing."""
        uvt = self.tmp + "/uvt"
        python = self.fake_python(uvt)
        empty = self.tmp + "/empty"
        os.makedirs(empty)
        cases = [
            ({HOME_VAR: "/abs/one", "VIBE_HOME": "/abs/two"}, "/abs/one (MISTRAL_ACP_VIBE_HOME)"),
            ({"VIBE_HOME": "/abs/two"}, "/abs/two (VIBE_HOME)"),
            ({HOME_VAR: "", "VIBE_HOME": "rel two"}, "rel two (VIBE_HOME)"),
            ({}, f"{self.data}/vibe-home (plugin default)"),
            ({HOME_VAR: "", "VIBE_HOME": ""}, f"{self.data}/vibe-home (plugin default)"),
        ]
        for extra, shown in cases:
            for args in REPORT_MODES:
                with self.subTest(extra=extra, args=args, vibe="present"):
                    result = self.run_launcher(args, self.env(**{TOOL_VAR: uvt}, **extra))
                    tail = self.doctor_lines(python) if args == ["--doctor"] else self.sign_in_lines(python)
                    self.assert_run(result, 0,
                                    f"check uv-tool-dir: {uvt} (MISTRAL_ACP_VIBE_TOOL_DIR)\ncheck vibe-home: {shown}\n"
                                    + tail, "")
                with self.subTest(extra=extra, args=args, vibe="missing"):
                    result = self.run_launcher(args, self.env(**{TOOL_VAR: empty}, **extra))
                    self.assert_run(result, 1,
                                    f"check uv-tool-dir: {empty} (MISTRAL_ACP_VIBE_TOOL_DIR)\ncheck vibe-home: {shown}\n"
                                    f"FAIL vibe-python: not found at {empty}/mistral-vibe/bin/python\n", "")
                    self.assertEqual(self.ran(), [])

    def test_variable_never_reaches_vibe(self):
        """O6: MISTRAL_ACP_VIBE_HOME is not allowlisted and Vibe's code never sees it."""
        self.assertNotIn(HOME_VAR, vibe_session_model.ENV_ALLOWLIST)
        self.assertFalse(HOME_VAR.startswith(vibe_session_model.ENV_ALLOWED_PREFIXES))
        for argv in ([], ["--hermes-native"]):
            with self.subTest(argv=argv):
                run = launch(argv, {**START, HOME_VAR: "/own/vibe-home"}, build_import())
                self.assertIsNone(run.error)
                self.assertEqual(run.seen, [EXPECTED])
                self.assertNotIn(HOME_VAR, run.env)


class TurnRefusalTest(OwnHomeCase):
    """O7 (J3, B2): the turn-mode refusal names the path and its source, for every source of the tool folder; a uv
    tool folder is never one."""

    def test_refusal_names_the_source(self):
        empty = self.tmp + "/empty"
        os.makedirs(empty)
        xdg = self.tmp + "/xdg"
        cases = [
            (self.env(**{TOOL_VAR: empty}), f"{empty}/mistral-vibe/bin/python (MISTRAL_ACP_VIBE_TOOL_DIR)"),
            (self.env(UV_TOOL_DIR=empty), f"{self.data}/tools/mistral-vibe/bin/python (plugin default)"),
            (self.env(), f"{self.data}/tools/mistral-vibe/bin/python (plugin default)"),
            (self.env(PATH="/usr/bin:/bin", XDG_DATA_HOME=xdg),
             f"{xdg}/hermes-mistral-acp/tools/mistral-vibe/bin/python (plugin default)"),
            (self.env(PATH="/usr/bin:/bin"), f"{self.data}/tools/mistral-vibe/bin/python (plugin default)"),
        ]
        self.assertEqual(len(cases), 5)
        for env, where in cases:
            for args in (*TURN_MODES, ["--setup"], ["--sign-inx"]):
                with self.subTest(where=where, args=args):
                    self.assert_run(self.run_launcher(args, env), 78, "", f"Vibe not found at {where}\n")
                    self.assertFalse(self.uv_called())
        self.assertEqual(self.ran(), [])

    def test_no_old_version_advice(self):
        text = LAUNCHER.read_text(encoding="utf-8")
        self.assertNotIn("2.24.5", text)
        self.assertNotIn("uv tool install", text)


class PluginDefaultTest(OwnHomeCase):
    """A1 to A7 (block A2): the plugin's own folders when no variable names one."""

    def test_default_folders(self):
        """A1: Vibe in <data>/tools is taken before UV_TOOL_DIR and uv, with <data>/vibe-home as its VIBE_HOME."""
        python = self.fake_python(self.data + "/tools")
        uvt = self.tmp + "/uvt"
        self.fake_python(uvt)
        self.fake_python(self.uv_dir)
        report = (f"check uv-tool-dir: {self.data}/tools (plugin default)\n"
                  f"check vibe-home: {self.data}/vibe-home (plugin default)\n")
        cases = 0
        for extra in ({}, {"UV_TOOL_DIR": uvt}, {TOOL_VAR: "", HOME_VAR: "", "VIBE_HOME": ""}):
            env = self.env(**extra)
            for args, stdout in ((["--doctor"], report + self.doctor_lines(python)),
                                 (["--sign-in"], report + self.sign_in_lines(python)),
                                 ([], self.turn_lines(python, [])),
                                 (["--hermes-native"], self.turn_lines(python, ["--hermes-native"]))):
                with self.subTest(extra=extra, args=args):
                    cases += 1
                    self.assert_run(self.run_launcher(args, env), 0, stdout, "")
                    self.assertEqual(self.received(python)["VIBE_HOME"], self.data + "/vibe-home")
                    self.assertFalse(self.uv_called())
        self.assertEqual(cases, 12)
        self.assertFalse(os.path.exists(self.data + "/vibe-home"))

    def test_variables_win(self):
        """A2: MISTRAL_ACP_VIBE_TOOL_DIR, MISTRAL_ACP_VIBE_HOME and an inherited VIBE_HOME each win over a default."""
        self.fake_python(self.data + "/tools")
        own = self.tmp + "/own"
        own_python = self.fake_python(own)
        default_python = self.data + "/tools/mistral-vibe/bin/python"
        cases = [
            ({TOOL_VAR: own}, own_python, f"{own} (MISTRAL_ACP_VIBE_TOOL_DIR)",
             f"{self.data}/vibe-home (plugin default)", self.data + "/vibe-home"),
            ({TOOL_VAR: own, "VIBE_HOME": ""}, own_python, f"{own} (MISTRAL_ACP_VIBE_TOOL_DIR)",
             f"{self.data}/vibe-home (plugin default)", self.data + "/vibe-home"),
            ({TOOL_VAR: own, "VIBE_HOME": "/abs/two"}, own_python, f"{own} (MISTRAL_ACP_VIBE_TOOL_DIR)",
             "/abs/two (VIBE_HOME)", "/abs/two"),
            ({"VIBE_HOME": "/abs/two"}, default_python, f"{self.data}/tools (plugin default)",
             "/abs/two (VIBE_HOME)", "/abs/two"),
            ({HOME_VAR: "/abs/one", "VIBE_HOME": "/abs/two"}, default_python, f"{self.data}/tools (plugin default)",
             "/abs/one (MISTRAL_ACP_VIBE_HOME)", "/abs/one"),
            ({TOOL_VAR: own, HOME_VAR: "/abs/one"}, own_python, f"{own} (MISTRAL_ACP_VIBE_TOOL_DIR)",
             "/abs/one (MISTRAL_ACP_VIBE_HOME)", "/abs/one"),
        ]
        for extra, python, tools, shown, vibe_home in cases:
            env = self.env(**extra)
            with self.subTest(extra=extra, args=["--doctor"]):
                self.assert_run(self.run_launcher(["--doctor"], env), 0,
                                f"check uv-tool-dir: {tools}\ncheck vibe-home: {shown}\n" + self.doctor_lines(python),
                                "")
                self.assertEqual(self.received(python)["VIBE_HOME"], vibe_home)
            with self.subTest(extra=extra, args=["--hermes-native"]):
                self.assert_run(self.run_launcher(["--hermes-native"], env), 0,
                                self.turn_lines(python, ["--hermes-native"]), "")
                self.assertEqual(self.received(python)["VIBE_HOME"], vibe_home)

    def test_uv_tool_vibe_keeps_its_own_home(self):
        """A3 (B2): a Vibe among uv tools is never taken: the launcher refuses, naming the plugin's default folder."""
        uvt = self.tmp + "/uvt"
        xdg = self.tmp + "/xdg"
        cases = [
            (self.env(UV_TOOL_DIR=uvt), uvt, self.data),
            (self.env(), self.uv_dir, self.data),
            (self.env(PATH="/usr/bin:/bin"), self.home + "/.local/share/uv/tools", self.data),
            (self.env(PATH="/usr/bin:/bin", XDG_DATA_HOME=xdg), xdg + "/uv/tools", xdg + "/hermes-mistral-acp"),
        ]
        for env, folder, data in cases:
            python = self.fake_python(folder)
            with self.subTest(folder=folder, args=["--doctor"]):
                self.assert_run(self.run_launcher(["--doctor"], env), 1,
                                f"check uv-tool-dir: {data}/tools (plugin default)\n"
                                f"check vibe-home: {data}/vibe-home (plugin default)\n"
                                f"FAIL vibe-python: not found at {data}/tools/mistral-vibe/bin/python\n", "")
                self.assertEqual(self.ran(), [])
            with self.subTest(folder=folder, args=["--hermes-native"]):
                self.assert_run(self.run_launcher(["--hermes-native"], env), 78, "",
                                f"Vibe not found at {data}/tools/mistral-vibe/bin/python (plugin default)\n")
                self.assertEqual(self.ran(), [])
                self.assertFalse(self.uv_called())
            os.remove(python)

    def test_xdg_data_home(self):
        """A4: <data> is $XDG_DATA_HOME when it starts with /, else $HOME/.local/share; never a relative folder."""
        xdg = self.tmp + "/xdg"
        xdg_python = self.fake_python(xdg + "/hermes-mistral-acp/tools")
        home_python = self.fake_python(self.data + "/tools")
        for relative in ("rel", "./rel", "~/rel", "rel/"):
            self.fake_python(self.cwd + "/" + relative + "/hermes-mistral-acp/tools")
        cases = [
            ({"XDG_DATA_HOME": xdg}, xdg_python, xdg + "/hermes-mistral-acp"),
            ({"XDG_DATA_HOME": xdg + "/"}, xdg + "//hermes-mistral-acp/tools/mistral-vibe/bin/python",
             xdg + "//hermes-mistral-acp"),
            ({"XDG_DATA_HOME": ""}, home_python, self.data),
            ({}, home_python, self.data),
            ({"XDG_DATA_HOME": "rel"}, home_python, self.data),
            ({"XDG_DATA_HOME": "./rel"}, home_python, self.data),
            ({"XDG_DATA_HOME": "~/rel"}, home_python, self.data),
            ({"XDG_DATA_HOME": "rel/"}, home_python, self.data),
        ]
        self.assertEqual(len(cases), 8)
        for extra, python, data in cases:
            env = self.env(**extra)
            with self.subTest(extra=extra, args=["--doctor"]):
                self.assert_run(self.run_launcher(["--doctor"], env), 0,
                                f"check uv-tool-dir: {data}/tools (plugin default)\n"
                                f"check vibe-home: {data}/vibe-home (plugin default)\n" + self.doctor_lines(python), "")
                self.assertEqual(self.received(os.path.normpath(python))["VIBE_HOME"], data + "/vibe-home")
            with self.subTest(extra=extra, args=["--hermes-native"]):
                self.assert_run(self.run_launcher(["--hermes-native"], env), 0,
                                self.turn_lines(python, ["--hermes-native"]), "")

    def test_no_absolute_base_no_default(self):
        """A4: with neither an absolute XDG_DATA_HOME nor an absolute HOME there is no plugin default."""
        for relative in ("rel", ".", "~"):
            self.fake_python(self.cwd + "/" + relative + "/.local/share/hermes-mistral-acp/tools")
            self.fake_python(self.cwd + "/" + relative + "/hermes-mistral-acp/tools")
        uvt = self.tmp + "/uvt"
        self.fake_python(uvt)
        own = self.tmp + "/own"
        own_python = self.fake_python(own)
        cases = 0
        for home in ("", "rel", ".", "~"):
            for xdg in ({}, {"XDG_DATA_HOME": ""}, {"XDG_DATA_HOME": "rel"}):
                base = {"PATH": self.bin + ":/usr/bin:/bin", "HOME": home, "FAKE_UV_DIR": self.uv_dir,
                        "FAKE_UV_MARK": self.uv_mark, **xdg}
                with self.subTest(home=home, xdg=xdg, tools="UV_TOOL_DIR"):
                    cases += 1
                    env = {**base, "UV_TOOL_DIR": uvt}
                    self.assert_run(self.run_launcher(["--doctor"], env), 1,
                                    "FAIL vibe-tool-dir: MISTRAL_ACP_VIBE_TOOL_DIR is not set and neither XDG_DATA_HOME "
                                    "nor HOME is an absolute path\n", "")
                    self.assertEqual(self.ran(), [])
                    self.assertFalse(self.uv_called())
                with self.subTest(home=home, xdg=xdg, tools=TOOL_VAR):
                    cases += 1
                    env = {**base, TOOL_VAR: own}
                    self.assert_run(self.run_launcher(["--hermes-native"], env), 0,
                                    self.turn_lines(own_python, ["--hermes-native"]), "")
                    self.assertEqual(self.received(own_python)["VIBE_HOME"], None)
                    self.assert_run(self.run_launcher(["--doctor"], env), 0,
                                    f"check uv-tool-dir: {own} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
                                    f"check vibe-home: ~/.vibe (Vibe default)\n" + self.doctor_lines(own_python), "")
        self.assertEqual(cases, 24)

    def test_plugin_python_not_executable(self):
        """A5 (B2): a plugin folder whose python is not executable is refused; nothing falls through to uv."""
        self.fake_python(self.data + "/tools", mode=0o644)
        uvt = self.tmp + "/uvt"
        self.fake_python(uvt)
        for args in TURN_MODES:
            with self.subTest(args=args):
                self.assert_run(self.run_launcher(args, self.env(UV_TOOL_DIR=uvt)), 78, "",
                                f"Vibe not found at {self.data}/tools/mistral-vibe/bin/python (plugin default)\n")
                self.assertEqual(self.ran(), [])
                self.assertFalse(self.uv_called())

    def test_sign_in_flow(self):
        """A6: --sign-in gives Vibe VIBE_CLI_OIDC_FLOW=device unless set; --doctor and turns never set it."""
        default_python = self.fake_python(self.data + "/tools")
        with self.subTest(python="plugin default"):
            result = self.run_launcher(["--sign-in"], self.env())
            self.assertEqual((result.returncode, result.stderr), (0, ""))
            self.assertEqual(self.received(default_python)["VIBE_CLI_OIDC_FLOW"], "device")
        os.remove(default_python)
        uvt = self.tmp + "/uvt"
        python = self.fake_python(uvt)
        cases = [
            ({}, ["--sign-in"], "device"),
            ({"VIBE_CLI_OIDC_FLOW": ""}, ["--sign-in"], "device"),
            ({"VIBE_CLI_OIDC_FLOW": "browser"}, ["--sign-in"], "browser"),
            ({"VIBE_CLI_OIDC_FLOW": "auto"}, ["--sign-in"], "auto"),
            ({"VIBE_CLI_OIDC_FLOW": " "}, ["--sign-in"], " "),
            ({"VIBE_CLI_OIDC_FLOW": "device"}, ["--sign-in"], "device"),
            ({}, ["--sign-in", "--extra"], "device"),
            ({}, ["--doctor"], None),
            ({"VIBE_CLI_OIDC_FLOW": ""}, ["--doctor"], ""),
            ({}, [], None),
            ({}, ["--hermes-native"], None),
            ({}, ["--hermes-native", "--sign-in"], None),
            ({"VIBE_CLI_OIDC_FLOW": ""}, ["--hermes-native"], ""),
            ({"VIBE_CLI_OIDC_FLOW": "browser"}, ["--hermes-native"], "browser"),
        ]
        self.assertEqual(len(cases), 14)
        for extra, args, expected in cases:
            with self.subTest(extra=extra, args=args):
                result = self.run_launcher(args, self.env(**{TOOL_VAR: uvt}, **extra))
                self.assertEqual((result.returncode, result.stderr), (0, ""))
                self.assertEqual(self.received(python)["VIBE_CLI_OIDC_FLOW"], expected)

    def test_user_flow_passes(self):
        """A6 (control): a flow the user set reaches Vibe unchanged, with a Vibe that MISTRAL_ACP_VIBE_TOOL_DIR names too."""
        uvt = self.tmp + "/uvt"
        python = self.fake_python(uvt)
        for value in ("browser", "auto", "device"):
            for args in (["--sign-in"], ["--doctor"], ["--hermes-native"]):
                with self.subTest(value=value, args=args):
                    result = self.run_launcher(args, self.env(VIBE_CLI_OIDC_FLOW=value, **{TOOL_VAR: uvt}))
                    self.assertEqual((result.returncode, result.stderr), (0, ""))
                    self.assertEqual(self.received(python)["VIBE_CLI_OIDC_FLOW"], value)


class MigrationTest(OwnHomeCase):
    """A7: the installs measured by the preparation (MR:migration S1 to S7, plus S8), with fake Pythons: the two
    `check` lines of --doctor and the VIBE_HOME Vibe gets in a turn. S6, a uv tool Vibe, uses the two variables the
    README gives it (B2). The real wheel's sign-in answer for the same installs is in
    tests_contract/test_contract_own_home.py."""

    def layout(self):
        return {"versioned_tools": self.data + "/vibe-3.2.7-tools", "readme_tools": self.data + "/tools",
                "plugin_home": self.data + "/vibe-home", "readme_home": self.data + "/tools/vibe-home",
                "uv_tools": self.home + "/.local/share/uv/tools", "dot_vibe": self.home + "/.vibe"}

    def cases(self):
        p = self.layout()
        return [
            ("S1", "versioned_tools", {TOOL_VAR: p["versioned_tools"], "VIBE_HOME": p["plugin_home"],
                                    "VIBE_CLI_OIDC_FLOW": "device"},
             f"{p['versioned_tools']} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{p['plugin_home']} (VIBE_HOME)", p["plugin_home"]),
            ("S2", "versioned_tools", {TOOL_VAR: p["versioned_tools"]},
             f"{p['versioned_tools']} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{p['plugin_home']} (plugin default)",
             p["plugin_home"]),
            ("S3", "versioned_tools", {TOOL_VAR: p["versioned_tools"], HOME_VAR: p["plugin_home"]},
             f"{p['versioned_tools']} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{p['plugin_home']} (MISTRAL_ACP_VIBE_HOME)",
             p["plugin_home"]),
            ("S4", "readme_tools", {TOOL_VAR: p["readme_tools"], "VIBE_HOME": p["readme_home"]},
             f"{p['readme_tools']} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{p['readme_home']} (VIBE_HOME)", p["readme_home"]),
            ("S5", "readme_tools", {"VIBE_HOME": p["readme_home"]},
             f"{p['readme_tools']} (plugin default)", f"{p['readme_home']} (VIBE_HOME)", p["readme_home"]),
            ("S6", "uv_tools", {TOOL_VAR: p["uv_tools"], HOME_VAR: p["dot_vibe"]},
             f"{p['uv_tools']} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{p['dot_vibe']} (MISTRAL_ACP_VIBE_HOME)", p["dot_vibe"]),
            ("S8", "readme_tools", {TOOL_VAR: p["readme_tools"]},
             f"{p['readme_tools']} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{p['plugin_home']} (plugin default)",
             p["plugin_home"]),
        ]

    def test_installs_keep_their_home(self):
        cases = self.cases()
        self.assertEqual([case[0] for case in cases], ["S1", "S2", "S3", "S4", "S5", "S6", "S8"])
        for name, folder, extra, tools, shown, vibe_home in cases:
            python = self.fake_python(self.layout()[folder])
            env = self.env(PATH="/usr/bin:/bin", **extra)
            with self.subTest(case=name, args=["--doctor"]):
                self.assert_run(self.run_launcher(["--doctor"], env), 0,
                                f"check uv-tool-dir: {tools}\ncheck vibe-home: {shown}\n" + self.doctor_lines(python),
                                "")
            with self.subTest(case=name, args=["--hermes-native"]):
                self.assert_run(self.run_launcher(["--hermes-native"], env), 0,
                                self.turn_lines(python, ["--hermes-native"]), "")
                self.assertEqual(self.received(python)["VIBE_HOME"], vibe_home)
            shutil.rmtree(self.home + "/.local")

    def test_nothing_installed(self):
        """S7: no Vibe anywhere, no variable: both report modes and a turn refuse, naming the plugin's default folder."""
        env = self.env(PATH="/usr/bin:/bin")
        tools = self.data + "/tools"
        for args in REPORT_MODES:
            with self.subTest(args=args):
                self.assert_run(self.run_launcher(args, env), 1,
                                f"check uv-tool-dir: {tools} (plugin default)\n"
                                f"check vibe-home: {self.data}/vibe-home (plugin default)\n"
                                f"FAIL vibe-python: not found at {tools}/mistral-vibe/bin/python\n", "")
        for args in TURN_MODES:
            with self.subTest(args=args):
                self.assert_run(self.run_launcher(args, env), 78, "",
                                f"Vibe not found at {tools}/mistral-vibe/bin/python (plugin default)\n")
        self.assertEqual(sorted(os.listdir(self.home)), [])


INSTALL_PARAGRAPH = (
    "The block installs the plugin first: `ci/requirements-vibe.txt` is a file of the installed plugin's folder "
    "(`~/.hermes/plugins/mistral-acp/` for the default Hermes home). It then installs Vibe 3.2.8 in a virtual "
    "environment of its own, which leaves any `mistral-vibe` uv tool alone, in the folder where the launcher looks "
    "for Vibe, so that no variable is needed. When `XDG_DATA_HOME` is set to an absolute path, "
    "the launcher looks in `$XDG_DATA_HOME/hermes-mistral-acp/tools` instead: set `VIBE_TOOLS` to that folder in "
    "the block. To keep Vibe in another folder, set `MISTRAL_ACP_VIBE_TOOL_DIR` to it (the absolute path, the "
    "folder that contains `mistral-vibe/bin/python`) in the environment Hermes runs in and in the shell you sign in "
    "from: the launcher reads it before Vibe starts, and Vibe itself does not receive it. Sign in with "
    "`./vibe-acp-local --sign-in` from the plugin's folder (see `## Machine without a screen`), rather than `vibe "
    "--setup`. Vibe keeps its sign-in, settings and caches in `~/.local/share/hermes-mistral-acp/vibe-home` "
    "(`$XDG_DATA_HOME/hermes-mistral-acp/vibe-home` when `XDG_DATA_HOME` is set to an absolute path), which the "
    "launcher gives to this Vibe as `VIBE_HOME`, and to no other program started by Hermes. To keep it in another "
    "folder, set `MISTRAL_ACP_VIBE_HOME` to it (an absolute path), in both places. An install that set `VIBE_HOME` "
    "for this plugin keeps its sign-in: without `MISTRAL_ACP_VIBE_HOME` the launcher still uses `VIBE_HOME`. To "
    "stop other Vibe processes started from Hermes from receiving that folder, rename `VIBE_HOME` to "
    "`MISTRAL_ACP_VIBE_HOME`, or remove it when it names the default folder above, and restart Hermes. An install "
    "that set `MISTRAL_ACP_VIBE_TOOL_DIR` without `VIBE_HOME` kept its sign-in in `~/.vibe`; it now uses the "
    "default folder above: sign in again, or set `MISTRAL_ACP_VIBE_HOME` to the absolute path of that `~/.vibe`. "
    "The launcher looks for Vibe in `MISTRAL_ACP_VIBE_TOOL_DIR` when it is set, else in "
    "`~/.local/share/hermes-mistral-acp/tools` (or its `XDG_DATA_HOME` form above), and nowhere else, uv tools "
    "included: when Vibe is not there, or cannot start, the turn stops at once and Hermes shows a message that names "
    "`vibe-acp-local --doctor` (see `## Errors`)."
)
SIGN_IN_FLOW = (
    "`--sign-in` uses Vibe's device-code sign-in (`VIBE_CLI_OIDC_FLOW=device`) unless `VIBE_CLI_OIDC_FLOW` is set "
    "in that shell (the launcher lets that variable through to Vibe). With `VIBE_CLI_OIDC_FLOW=browser`, Vibe 3.2.8 "
    "signs in with its browser flow: the URL sends the browser back to `http://127.0.0.1:8766` on the Mac that runs "
    "Vibe, so it only works with a browser on that same Mac, and Vibe cannot tell that you came in over SSH (the "
    "launcher passes no `SSH_*` variable to Vibe). With `device`, Vibe gives a URL and a code that any browser, on "
    "any device, can use."
)


class ReadmeOwnHomeTest(unittest.TestCase):
    """A2: the README's Install paragraph and the sign-in flow sentence, exactly (the About bullet, the Diagnose
    section and the Billing section have their own exact tests)."""

    def setUp(self):
        self.lines = (ROOT / "README.md").read_text(encoding="utf-8").split("\n")

    def section(self, heading):
        start = self.lines.index(heading)
        end = next(i for i in range(start + 1, len(self.lines)) if self.lines[i].startswith("## "))
        return self.lines[start:end]

    def test_install_paragraph(self):
        self.assertEqual(self.lines.count(INSTALL_PARAGRAPH), 1)
        self.assertIn(INSTALL_PARAGRAPH, self.section("## Install"))
        self.assertEqual([line for line in self.lines if line.startswith("The block installs the plugin first:")],
                         [INSTALL_PARAGRAPH])

    def test_sign_in_flow_sentence(self):
        self.assertEqual(self.lines.count(SIGN_IN_FLOW), 1)
        self.assertIn(SIGN_IN_FLOW, self.section("## Machine without a screen"))
        for line in self.lines:
            self.assertFalse(line.startswith("Set `VIBE_CLI_OIDC_FLOW=device` in that shell first"))


if __name__ == "__main__":
    unittest.main()
