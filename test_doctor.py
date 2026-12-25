import ast
from importlib.metadata import PackageNotFoundError
import importlib.util
import os
import select
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT / "vibe-acp-local"
KEY = "KEYMARK-not-a-real-provider-key"
OLD_MESSAGE = "Install Vibe with: uv tool install mistral-vibe==2.24.5\n"
FAKE_PYTHON = "#!/bin/sh\nprintf '%s\\n' \"$@\"\n"
FAKE_UV = (
    "#!/bin/sh\n"
    "if [ \"$#\" -eq 2 ] && [ \"$1\" = tool ] && [ \"$2\" = dir ]; then\n"
    "    printf '%s\\n' \"$FAKE_UV_DIR\"\n"
    "    exit 0\n"
    "fi\n"
    "exit 2\n"
)
FAILING_UV = "#!/bin/sh\nexit 1\n"
OK_RESULTS = [
    ("OK", "vibe-python", "/path/to/python"),
    ("OK", "vibe-version", "2.24.5 (validated)"),
    ("OK", "internals", "24 of 24 present"),
    ("OK", "sign-in", "authenticated (vibe_home_env_file)"),
]
OK_TEXT = (
    "OK   vibe-python: /path/to/python\n"
    "OK   vibe-version: 2.24.5 (validated)\n"
    "OK   internals: 24 of 24 present\n"
    "OK   sign-in: authenticated (vibe_home_env_file)"
)


class OddError(Exception):
    pass


def load_doctor():
    spec = importlib.util.spec_from_file_location("doctor_under_test", ROOT / "doctor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


class LauncherDoctorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.tool = self.tmp / "tools"
        self.tool.mkdir()

    def run_launcher(self, args, env):
        return subprocess.run(
            [str(LAUNCHER), *args],
            env=env,
            cwd=self.tmp,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_doctor_without_vibe_python(self):
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.home), "MISTRAL_ACP_VIBE_TOOL_DIR": str(self.tool)}
        result = self.run_launcher(["--doctor"], env)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stdout,
            f"check uv-tool-dir: {self.tool} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
            f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n"
            f"FAIL vibe-python: not found at {self.tool}/mistral-vibe/bin/python\n",
        )
        self.assertEqual(result.stderr, "")

    def test_doctor_tool_dir_from_uv(self):
        write_script(self.tmp / "bin" / "uv", FAKE_UV)
        env = {
            "PATH": f"{self.tmp}/bin:/usr/bin:/bin",
            "HOME": str(self.home),
            "FAKE_UV_DIR": str(self.tool),
        }
        data = f"{self.home}/.local/share/hermes-mistral-acp"
        result = self.run_launcher(["--doctor"], env)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stdout,
            f"check uv-tool-dir: {data}/tools (plugin default)\n"
            f"check vibe-home: {data}/vibe-home (plugin default)\n"
            f"FAIL vibe-python: not found at {data}/tools/mistral-vibe/bin/python\n",
        )
        self.assertEqual(result.stderr, "")

    def test_doctor_tool_dir_default(self):
        self.assertIsNone(shutil.which("uv", path="/usr/bin:/bin"))
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.home),
            "XDG_DATA_HOME": str(self.tmp / "xdg"),
        }
        tool_root = f"{self.tmp}/xdg/hermes-mistral-acp/tools"
        result = self.run_launcher(["--doctor"], env)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stdout,
            f"check uv-tool-dir: {tool_root} (plugin default)\n"
            f"check vibe-home: {self.tmp}/xdg/hermes-mistral-acp/vibe-home (plugin default)\n"
            f"FAIL vibe-python: not found at {tool_root}/mistral-vibe/bin/python\n",
        )

    def test_doctor_tool_dir_default_when_uv_fails(self):
        write_script(self.tmp / "bin" / "uv", FAILING_UV)
        env = {"PATH": f"{self.tmp}/bin:/usr/bin:/bin", "HOME": str(self.home)}
        tool_root = f"{self.home}/.local/share/hermes-mistral-acp/tools"
        result = self.run_launcher(["--doctor"], env)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stdout,
            f"check uv-tool-dir: {tool_root} (plugin default)\n"
            f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n"
            f"FAIL vibe-python: not found at {tool_root}/mistral-vibe/bin/python\n",
        )

    def test_doctor_empty_uv_tool_dir_counts_as_unset(self):
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.home),
            "UV_TOOL_DIR": "",
            "XDG_DATA_HOME": str(self.tmp / "xdg"),
        }
        tool_root = f"{self.tmp}/xdg/hermes-mistral-acp/tools"
        result = self.run_launcher(["--doctor"], env)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stdout,
            f"check uv-tool-dir: {tool_root} (plugin default)\n"
            f"check vibe-home: {self.tmp}/xdg/hermes-mistral-acp/vibe-home (plugin default)\n"
            f"FAIL vibe-python: not found at {tool_root}/mistral-vibe/bin/python\n",
        )

    def test_without_doctor_unchanged(self):
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.home), "MISTRAL_ACP_VIBE_TOOL_DIR": str(self.tool)}
        for args in ([], ["--hermes-native"], ["--hermes-native", "--doctor"], ["--help"]):
            with self.subTest(args=args):
                result = self.run_launcher(args, env)
                self.assertEqual(result.returncode, 78)
                self.assertEqual(result.stdout, "")
                self.assertEqual(result.stderr,
                                 f"Vibe not found at {self.tool}/mistral-vibe/bin/python (MISTRAL_ACP_VIBE_TOOL_DIR)\n")

    def test_exec_lines(self):
        write_script(self.tool / "mistral-vibe" / "bin" / "python", FAKE_PYTHON)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.home), "MISTRAL_ACP_VIBE_TOOL_DIR": str(self.tool)}
        doctor_stdout = (f"check uv-tool-dir: {self.tool} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
                         f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n"
                         f"-I\n{ROOT}/doctor.py\n")
        cases = [
            (["--doctor"], doctor_stdout),
            (["--doctor", "--extra", "x"], doctor_stdout),
            (
                ["--hermes-native", "--trace"],
                f"-I\n{ROOT}/vibe_session_model.py\n--hermes-native\n--trace\n",
            ),
            ([], f"-I\n{ROOT}/vibe_session_model.py\n"),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                result = self.run_launcher(args, env)
                self.assertEqual(result.returncode, 0)
                self.assertEqual(result.stdout, expected)
                self.assertEqual(result.stderr, "")


class DoctorFunctionsTest(unittest.TestCase):
    def setUp(self):
        self.doctor = load_doctor()

    def test_report_format(self):
        self.assertEqual(self.doctor.format_report(OK_RESULTS), (OK_TEXT, 0))
        mixed = [
            ("OK", "vibe-python", "/p"),
            ("FAIL", "vibe-version", "3.2.7 (validated: 2.24.5)"),
            ("FAIL", "internals", "missing a:b, c:d"),
            ("SKIP", "sign-in", "Vibe is not usable"),
        ]
        self.assertEqual(
            self.doctor.format_report(mixed),
            (
                "OK   vibe-python: /p\n"
                "FAIL vibe-version: 3.2.7 (validated: 2.24.5)\n"
                "FAIL internals: missing a:b, c:d\n"
                "SKIP sign-in: Vibe is not usable",
                1,
            ),
        )
        result = self.doctor.format_report(OK_RESULTS[:3] + [("FAIL", "sign-in", "no answer")])
        self.assertEqual(result[1], 1)
        self.assertTrue(result[0].endswith("\nFAIL sign-in: no answer"))
        result = self.doctor.format_report(
            OK_RESULTS[:3] + [("SKIP", "sign-in", "Vibe is not usable")]
        )
        self.assertEqual(result[1], 0)

    def test_check_python(self):
        self.assertEqual(self.doctor.check_python(), ("OK", "vibe-python", sys.executable))

    def test_check_version(self):
        version_of = Mock(return_value="3.2.8")
        self.assertEqual(
            self.doctor.check_version(version_of),
            ("OK", "vibe-version", "3.2.8 (validated)"),
        )
        version_of.assert_called_once_with("mistral-vibe")
        self.assertEqual(
            self.doctor.check_version(Mock(return_value="3.2.9")),
            ("OK", "vibe-version", "3.2.9 (validated)"),
        )
        self.assertEqual(
            self.doctor.check_version(Mock(return_value="2.24.5")),
            ("FAIL", "vibe-version", "2.24.5 (validated: 3.2.8, 3.2.9)"),
        )
        for near in ("3.2.7", "3.2.80", "3.2.8.post1", "3.2", "3.2.8 "):
            with self.subTest(installed=near):
                self.assertEqual(
                    self.doctor.check_version(Mock(return_value=near)),
                    ("FAIL", "vibe-version", f"{near} (validated: 3.2.8, 3.2.9)"),
                )
        self.assertEqual(
            self.doctor.check_version(Mock(side_effect=PackageNotFoundError("mistral-vibe"))),
            ("FAIL", "vibe-version", "not installed"),
        )

    def test_check_internals(self):
        probe = Mock(return_value=[])
        self.assertEqual(
            self.doctor.check_internals(probe),
            ("OK", "internals", "42 of 42 present"),
        )
        probe.assert_called_once_with()
        missing = ["mistralai.client.errors:MistralError", "httpx2:TransportError"]
        self.assertEqual(
            self.doctor.check_internals(Mock(return_value=missing)),
            ("FAIL", "internals", "missing mistralai.client.errors:MistralError, httpx2:TransportError"),
        )

    def test_sign_in_answers(self):
        state40 = "a" * 40
        cases = [
            (
                {"authenticated": True, "authState": "vibe_home_env_file"},
                "OK",
                "authenticated (vibe_home_env_file)",
            ),
            ({"authenticated": True, "authState": "os_keyring"}, "OK", "authenticated (os_keyring)"),
            ({"authenticated": True, "authState": state40}, "OK", "authenticated (" + state40 + ")"),
            ({"authenticated": True, "authState": "a" * 41}, "OK", "authenticated (other)"),
            ({"authenticated": True, "authState": "x\u001b[31m"}, "OK", "authenticated (other)"),
            ({"authenticated": True, "authState": "abc\n"}, "OK", "authenticated (other)"),
            ({"authenticated": True, "authState": ""}, "OK", "authenticated (other)"),
            ({"authenticated": True, "authState": "Vibe"}, "OK", "authenticated (other)"),
            ({"authenticated": True, "authState": "env-file"}, "OK", "authenticated (other)"),
            ({"authenticated": True, "authState": 7}, "OK", "authenticated (other)"),
            ({"authenticated": True}, "OK", "authenticated (other)"),
            ({"authenticated": False}, "FAIL", "not authenticated"),
            ({"authenticated": False, "authState": "signed_out"}, "FAIL", "not authenticated"),
            ({"authenticated": "yes"}, "FAIL", "unreadable answer"),
            ({"authenticated": 1}, "FAIL", "unreadable answer"),
            ({"authenticated": 0}, "FAIL", "unreadable answer"),
            ({"authenticated": None}, "FAIL", "unreadable answer"),
            ({}, "FAIL", "unreadable answer"),
            ([], "FAIL", "unreadable answer"),
            (None, "FAIL", "unreadable answer"),
            ("authenticated", "FAIL", "unreadable answer"),
        ]
        for answer, status, detail in cases:
            with self.subTest(answer=answer):
                ask = Mock(return_value=answer)
                self.assertEqual(self.doctor.check_sign_in(ask), (status, "sign-in", detail))
                ask.assert_called_once_with()
        self.assertEqual(
            self.doctor.check_sign_in(Mock(side_effect=TimeoutError())),
            ("FAIL", "sign-in", "no answer"),
        )

    def test_check_raising_becomes_internal_error(self):
        checks = [
            (self.doctor.check_version, "vibe-version"),
            (self.doctor.check_internals, "internals"),
            (self.doctor.check_sign_in, "sign-in"),
        ]
        for check, name in checks:
            with self.subTest(name=name):
                result = check(Mock(side_effect=ValueError(KEY)))
                self.assertEqual(result, ("FAIL", name, "internal error (ValueError)"))
                self.assertNotIn(KEY, str(result))
        with self.subTest(name="sign-in OddError"):
            result = self.doctor.check_sign_in(Mock(side_effect=OddError(KEY)))
            self.assertEqual(result, ("FAIL", "sign-in", "internal error (OddError)"))
            self.assertNotIn(KEY, str(result))


class DoctorFilesTest(unittest.TestCase):
    def test_doctor_imports_standard_library_only(self):
        tree = ast.parse((ROOT / "doctor.py").read_text(encoding="utf-8"))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    names.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                names.append(node.module)
        self.assertTrue(names)
        for name in names:
            self.assertIn(name.split(".")[0], sys.stdlib_module_names)

    def test_no_select_import_and_wait_fd_uses_default_selector(self):
        tree = ast.parse((ROOT / "doctor.py").read_text(encoding="utf-8"))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module.split(".")[0])
        self.assertNotIn("select", names)
        self.assertIn("selectors", names)
        doctor = load_doctor()
        rfd, wfd = os.pipe()
        self.addCleanup(os.close, rfd)
        self.addCleanup(os.close, wfd)
        os.write(wfd, b'{"id": 1, "result": {"ok": true}}\n')
        with patch.object(select, "select", side_effect=ValueError("fd out of range")):
            self.assertFalse(doctor._wait_fd(rfd, selectors.EVENT_READ, 0))
            self.assertTrue(doctor._wait_fd(rfd, selectors.EVENT_READ, 1.0))
            msg = next(doctor._messages(rfd, time.monotonic() + 2.0))
        self.assertEqual(msg, {"id": 1, "result": {"ok": True}})

    def test_readme_diagnose_and_install(self):
        lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        headings = [line for line in lines if line.startswith("## ")]
        self.assertEqual(headings.count("## Diagnose"), 1)
        self.assertEqual(headings.count("## Install"), 1)

        def section(heading):
            start = lines.index(heading)
            end = len(lines)
            for index in range(start + 1, len(lines)):
                if lines[index].startswith("## "):
                    end = index
                    break
            return "\n".join(lines[start:end])

        diagnose = section("## Diagnose")
        for needle in (
            "vibe-acp-local --doctor",
            "check uv-tool-dir:",
            "vibe-python",
            "OK   vibe-version: 3.2.8 (validated)",
            "OK   internals: 42 of 42 present",
            "OK   sign-in: authenticated",
            "FAIL",
            "SKIP",
        ):
            with self.subTest(section="Diagnose", needle=needle):
                self.assertIn(needle, diagnose)
        install = section("## Install")
        for needle in (
            "3.2.8",
            "MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1",
            "uv tool install mistral-vibe==3.2.8",
            "enable_update_checks = false",
        ):
            with self.subTest(section="Install", needle=needle):
                self.assertIn(needle, install)


if __name__ == "__main__":
    unittest.main()
