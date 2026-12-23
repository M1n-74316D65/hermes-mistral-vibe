"""Tests S1 to S9, L1 to L4 and R1 (brief criteria D1 to D3): `vibe-acp-local --sign-out` and the doctor's --sign-out
mode against a fake ACP agent, the launcher with a fake Vibe Python, and the README's `## Sign out` section.

The doctor runs from a copy beside a fake `vibe_session_model.py` that answers from a plan and records every request,
the way test_doctor_sign_in.py runs it; the launcher runs from a copy of the plugin folder with a fake
`mistral-vibe/bin/python` that records its arguments and the variables it got. Every run passes its whole environment
with a throwaway HOME. No test starts the real Vibe (tests_contract/test_contract_sign_out.py does).
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import warm_session

ROOT = Path(__file__).resolve().parent
KEY = "KEYMARK-not-a-real-provider-key"
STATUS_IN = {"result": {"authenticated": True, "authState": "os_keyring", "signOutAvailable": True,
                        "customDomain": None, "customDomainLocked": False, "configError": None}}
STATUS_OUT = {"result": {"authenticated": False, "authState": "signed_out", "signOutAvailable": False,
                         "customDomain": None, "customDomainLocked": False, "configError": None}}
STATUS_KEPT = {"result": {"authenticated": True, "authState": "unsupported_provider", "signOutAvailable": False,
                          "customDomain": None, "customDomainLocked": False, "configError": None}}
SIGNED_OUT = {"result": {}}
FLOW = {"initialize": {"result": {"protocolVersion": 1}}, "status": [STATUS_IN, STATUS_OUT], "signout": SIGNED_OUT}
OK_LINE = "OK   sign-out: signed out"
METHODS_FULL = ["initialize", "_auth/status", "_auth/signOut", "_auth/status"]
# sha256 of the `## Sign out` section of README.md (heading to the line before the next `## `, joined by "\n").
SIGN_OUT_SHA256 = "730c2966de2f56e5b09e09ac07deb1c8656d10bf931970da49c29678a54ac30d"
ABOUT_LINE = ("- Starts Vibe with an allowlist of environment variables, validates `VIBE_CLI_OIDC_FLOW` (`auto`, "
              "`browser`, or `device`) without echoing invalid values, so that other providers' keys and Hermes' own "
              "variables do not reach it, and adds `./vibe-acp-local --doctor`, `./vibe-acp-local --sign-in` (which "
              "can use a device code on a machine without a screen) and `./vibe-acp-local --sign-out`.")
FAKE_AGENT = r'''import atexit
import json
import logging
import os
import signal
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
MARK = "KEYMARK-not-a-real-provider-key"
SUPPORTED_VERSION = "2.24.5"
VALIDATED_VERSIONS = (SUPPORTED_VERSION,)
REQUIRED_SYMBOLS = ("fake.one:A", "fake.two:B.c", "fake.three:D")


def shout(where):
    if not PLAN.get("noisy_module"):
        return
    print(f"{MARK} print stdout {where}")
    print(f"{MARK} print stderr {where}", file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os.write(1, f"{MARK} fd 1 {where}\n".encode())
    os.write(2, f"{MARK} fd 2 {where}\n".encode())
    warnings.warn(f"{MARK} warning {where}")
    logging.getLogger("fake.vibe").error("%s logging %s", MARK, where)


def probe_symbols():
    shout("probe")
    return ["fake.two:B.c"] if PLAN.get("missing") else []


def save(record):
    temp = HERE / "record.json.tmp"
    temp.write_text(json.dumps(record), encoding="utf-8")
    os.replace(temp, HERE / "record.json")


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def noise(request_id):
    sys.stdout.write(f"Vibe banner, not JSON {MARK}\n")
    sys.stdout.write("[1, 2]\n")
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"text": MARK}})
    send({"jsonrpc": "2.0", "id": 99, "result": {"authenticated": False, "signOutAvailable": False}})
    send({"jsonrpc": "2.0", "id": str(request_id), "result": {"authenticated": False, "signOutAvailable": False}})
    send({"jsonrpc": "2.0", "id": float(request_id), "result": {"authenticated": False, "signOutAvailable": False}})
    send({"jsonrpc": "2.0", "id": request_id})


def record_sigterm(signum, frame):
    (HERE / "terminated").write_text("SIGTERM\n", encoding="utf-8")
    os._exit(0)


def linger(parent):
    """Stay alive once stdin is closed, so that only the doctor's _end() ends this process at once.

    Once orphaned (the doctor gone without ending it), exit 5 seconds later; never stay longer than 120 seconds.
    """
    end = time.monotonic() + 120
    orphaned = None
    while time.monotonic() < end:
        if os.getppid() != parent:
            if orphaned is None:
                orphaned = time.monotonic()
            elif time.monotonic() - orphaned > 5:
                return
        time.sleep(0.1)


def serve():
    parent = os.getppid()
    record = {"argv": sys.argv[1:], "isolated": sys.flags.isolated, "executable": sys.executable,
              "marker": os.environ.get("FAKE_MARKER"), "pid": os.getpid(), "requests": [], "report_at": {}}
    save(record)
    signal.signal(signal.SIGTERM, signal.SIG_IGN if PLAN.get("stubborn") else record_sigterm)
    sys.stderr.write(f"{MARK} in the child's stderr\n")
    sys.stderr.flush()
    statuses = 0
    for line in sys.stdin:
        message = json.loads(line)
        record["requests"].append(message)
        method = message.get("method")
        if PLAN.get("report"):
            path = Path(PLAN["report"])
            record["report_at"][method] = path.read_text(encoding="utf-8") if path.exists() else None
        save(record)
        key = {"initialize": "initialize", "_auth/status": "status", "_auth/signOut": "signout"}.get(method)
        answer = PLAN["answers"].get(key, "none")
        if key == "status":
            answer = answer[min(statuses, len(answer) - 1)]
            statuses += 1
        if answer == "exit":
            os._exit(0)
        if answer == "none":
            continue
        if PLAN.get("noise"):
            noise(message["id"])
        send({"jsonrpc": "2.0", "id": message["id"], **answer})
    if PLAN.get("linger"):
        linger(parent)


shout("load")
atexit.register(shout, "exit")
if __name__ == "__main__":
    serve()
'''
FRONT = r'''import importlib.metadata
import importlib.util
import runpy
import sys


def version(name):
    if name == "mistral-vibe":
        return "2.24.5"
    raise importlib.metadata.PackageNotFoundError(name)


importlib.metadata.version = version
mode, doctor, timeout = sys.argv[1:4]
sys.argv = [doctor] + sys.argv[4:]
if mode == "main":
    runpy.run_path(doctor, run_name="__main__")
else:
    spec = importlib.util.spec_from_file_location("doctor_front", doctor)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SIGN_IN_TIMEOUT = float(timeout)
    sys.exit(module.main())
'''
FAKE_PYTHON = """#!/bin/sh
{
  for arg in "$@"; do printf 'arg=%s\\n' "$arg"; done
  printf 'VIBE_HOME=%s\\n' "${VIBE_HOME-<unset>}"
  printf 'VIBE_CLI_OIDC_FLOW=%s\\n' "${VIBE_CLI_OIDC_FLOW-<unset>}"
} > "$0.ran"
exit 0
"""


def readme_section(heading):
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    start = lines.index(heading)
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break
    return "\n".join(lines[start:end])


class SignOutCase(unittest.TestCase):
    """A copy of doctor.py beside the fake agent, started through FRONT. No tests here."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.plugin = self.tmp / "plugin"
        self.plugin.mkdir()
        shutil.copyfile(ROOT / "doctor.py", self.plugin / "doctor.py")
        (self.plugin / "vibe_session_model.py").write_text(FAKE_AGENT, encoding="utf-8")
        (self.tmp / "front.py").write_text(FRONT, encoding="utf-8")
        for name in ("home", "vibe-home", "cwd"):
            (self.tmp / name).mkdir()
        self.report = self.tmp / "report.txt"
        self.errors = self.tmp / "stderr.txt"
        self.addCleanup(self.kill_child)

    def plan(self, answers, **options):
        (self.plugin / "plan.json").write_text(json.dumps({"answers": answers, "report": str(self.report),
                                                           **options}), encoding="utf-8")

    def command(self, args, mode, timeout):
        return [sys.executable, "-I", str(self.tmp / "front.py"), mode, str(self.plugin / "doctor.py"), str(timeout),
                *args]

    def env(self):
        return {"PATH": "/usr/bin:/bin", "HOME": str(self.tmp / "home"), "VIBE_HOME": str(self.tmp / "vibe-home"),
                "VIBE_TEST_DISABLE_KEYRING": "1", "FAKE_MARKER": "doctor-env-marker"}

    def run_doctor(self, args, mode="main", timeout=30.0, limit=60.0):
        """Run the doctor to its end within `limit` seconds; return (returncode, stdout text, stderr text)."""
        with open(self.report, "wb") as out, open(self.errors, "wb") as err:
            result = subprocess.run(self.command(args, mode, timeout), stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=err, cwd=self.tmp / "cwd", env=self.env(), timeout=limit)
        return (result.returncode, self.report.read_text(encoding="utf-8"),
                self.errors.read_text(encoding="utf-8"))

    def start_doctor(self, args):
        """Start the doctor (mode main) without waiting; it is killed in cleanup if still running."""
        out = open(self.report, "wb")
        self.addCleanup(out.close)
        err = open(self.errors, "wb")
        self.addCleanup(err.close)
        proc = subprocess.Popen(self.command(args, "main", 30.0), stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                cwd=self.tmp / "cwd", env=self.env())
        self.addCleanup(self.end_process, proc)
        return proc

    def end_process(self, proc):
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)

    def record(self):
        path = self.plugin / "record.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def wait_for_method(self, method, limit=20.0):
        """Wait until the fake has received a request of this method; return the record."""
        end = time.monotonic() + limit
        while time.monotonic() < end:
            record = self.record()
            if record and any(request.get("method") == method for request in record["requests"]):
                return record
            time.sleep(0.05)
        self.fail(f"the fake never received {method}")

    def kill_child(self):
        record = self.record()
        if record:
            try:
                os.kill(record["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass

    def assert_gone(self, pid):
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def checks(self):
        return [f"OK   vibe-python: {sys.executable}", "OK   vibe-version: 2.24.5 (validated)",
                "OK   internals: 3 of 3 present"]

    def methods(self, record):
        return [request.get("method") for request in record["requests"]]

    def assert_clean_run(self, out, err):
        """Every run: empty stderr, no key marker in either stream, the child gone."""
        self.assertEqual(err, "")
        self.assertNotIn("KEYMARK", out)
        self.assertNotIn("KEYMARK", err)
        record = self.record()
        if record is not None:
            self.assert_gone(record["pid"])


class DoctorSignOutTest(SignOutCase):
    """The doctor's --sign-out mode against the fake ACP agent (brief D2)."""

    def test_signs_out(self):
        """S1: status, sign-out, status; the check lines are written before the sign-out is asked; exit 0."""
        self.plan(FLOW, linger=True)
        code, out, err = self.run_doctor(["--sign-out"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "\n".join(self.checks() + [OK_LINE]) + "\n")
        record = self.record()
        self.assertEqual(record["argv"], [])
        self.assertEqual(record["isolated"], 1)
        self.assertEqual(record["executable"], sys.executable)
        self.assertEqual(record["marker"], "doctor-env-marker")
        self.assertEqual(self.methods(record), METHODS_FULL)
        self.assertEqual([request["params"] for request in record["requests"]], [warm_session._INIT, {}, {}, {}])
        ids = []
        for request in record["requests"]:
            self.assertEqual(request["jsonrpc"], "2.0")
            self.assertIs(type(request["id"]), int)
            ids.append(request["id"])
        self.assertEqual(len(set(ids)), 4)
        self.assertEqual(record["report_at"]["_auth/signOut"], "\n".join(self.checks()) + "\n")
        self.assert_clean_run(out, err)

    def test_outcomes(self):
        """S2: each final line, its exit status, and how far the requests went."""
        two = METHODS_FULL[:2]
        three = METHODS_FULL[:3]
        bad_error = {"error": {"code": -32603, "message": KEY, "data": {"details": KEY}}}
        not_available = {"error": {"code": -32602, "message": "Sign out is not available for auth state: signed_out"}}

        def status(**fields):
            return {"result": {**STATUS_IN["result"], **fields}}

        cases = [
            ("not signed in", [STATUS_OUT], SIGNED_OUT, "SKIP sign-out: not signed in", 3, two),
            ("not signed in, nothing else", [{"result": {"authenticated": False, "signOutAvailable": False}}],
             SIGNED_OUT, "SKIP sign-out: not signed in", 3, two),
            ("sign-in Vibe does not remove", [STATUS_KEPT], SIGNED_OUT,
             "FAIL sign-out: not available for this sign-in", 1, two),
            ("status error", [bad_error], SIGNED_OUT, "FAIL sign-out: unreadable answer", 1, two),
            ("status result null", [{"result": None}], SIGNED_OUT, "FAIL sign-out: unreadable answer", 1, two),
            ("status result list", [{"result": [True, True]}], SIGNED_OUT, "FAIL sign-out: unreadable answer", 1,
             two),
            ("authenticated missing", [{"result": {"signOutAvailable": True}}], SIGNED_OUT,
             "FAIL sign-out: unreadable answer", 1, two),
            ("authenticated a string", [status(authenticated="true")], SIGNED_OUT,
             "FAIL sign-out: unreadable answer", 1, two),
            ("authenticated one", [status(authenticated=1)], SIGNED_OUT, "FAIL sign-out: unreadable answer", 1, two),
            ("available missing", [{"result": {"authenticated": True}}], SIGNED_OUT,
             "FAIL sign-out: unreadable answer", 1, two),
            ("available null", [status(signOutAvailable=None)], SIGNED_OUT, "FAIL sign-out: unreadable answer", 1,
             two),
            ("available zero", [status(signOutAvailable=0)], SIGNED_OUT, "FAIL sign-out: unreadable answer", 1, two),
            ("status result and error", [{**STATUS_IN, "error": {"code": -32603, "message": "x"}}], SIGNED_OUT,
             "FAIL sign-out: unreadable answer", 1, two),
            ("sign-out refused", [STATUS_IN, STATUS_OUT], not_available, "FAIL sign-out: not completed", 1, three),
            ("sign-out error with key", [STATUS_IN, STATUS_OUT], bad_error, "FAIL sign-out: not completed", 1,
             three),
            ("sign-out error null", [STATUS_IN, STATUS_OUT], {"error": None}, "FAIL sign-out: not completed", 1,
             three),
            ("sign-out result and error", [STATUS_IN, STATUS_OUT], {"result": {}, "error": {"code": 1}},
             "FAIL sign-out: not completed", 1, three),
            ("sign-out result null", [STATUS_IN, STATUS_OUT], {"result": None}, OK_LINE, 0, METHODS_FULL),
            ("still signed in", [STATUS_IN, STATUS_IN], SIGNED_OUT, "FAIL sign-out: still signed in", 1,
             METHODS_FULL),
            ("still signed in, kept", [STATUS_IN, STATUS_KEPT], SIGNED_OUT, "FAIL sign-out: still signed in", 1,
             METHODS_FULL),
            ("status after, error", [STATUS_IN, bad_error], SIGNED_OUT, "FAIL sign-out: unreadable answer", 1,
             METHODS_FULL),
            ("status after, not a boolean", [STATUS_IN, status(authenticated=0)], SIGNED_OUT,
             "FAIL sign-out: unreadable answer", 1, METHODS_FULL),
            ("status after, out but available", [STATUS_IN, status(authenticated=False)], SIGNED_OUT, OK_LINE, 0,
             METHODS_FULL),
            ("sign-out, process exit", [STATUS_IN, STATUS_OUT], "exit", "FAIL sign-out: no answer", 1, three),
            ("status after, process exit", [STATUS_IN, "exit"], SIGNED_OUT, "FAIL sign-out: no answer", 1,
             METHODS_FULL),
        ]
        self.assertEqual(len(cases), 25)
        for name, statuses, signout, last_line, expected_code, methods in cases:
            with self.subTest(name):
                self.plan({**FLOW, "status": statuses, "signout": signout}, linger=True)
                code, out, err = self.run_doctor(["--sign-out"], mode="patched", timeout=30.0, limit=40.0)
                self.assertEqual(code, expected_code)
                self.assertEqual(out, "\n".join(self.checks() + [last_line]) + "\n")
                self.assertEqual(self.methods(self.record()), methods)
                self.assert_clean_run(out, err)

    def test_no_answer_bounds(self):
        """S3: no answer within the bound at each step ends `no answer`, exit 1."""
        cases = [
            ("initialize none", {**FLOW, "initialize": "none"}, ["initialize"]),
            ("initialize exit", {**FLOW, "initialize": "exit"}, ["initialize"]),
            ("status none", {**FLOW, "status": ["none"]}, METHODS_FULL[:2]),
            ("sign-out none", {**FLOW, "signout": "none"}, METHODS_FULL[:3]),
            ("status after none", {**FLOW, "status": [STATUS_IN, "none"]}, METHODS_FULL),
        ]
        self.assertEqual(len(cases), 5)
        for name, answers, methods in cases:
            with self.subTest(name):
                self.plan(answers, linger=True)
                start = time.monotonic()
                code, out, err = self.run_doctor(["--sign-out"], mode="patched", timeout=3.0, limit=30.0)
                self.assertLess(time.monotonic() - start, 20.0)
                self.assertEqual(code, 1)
                self.assertEqual(out, "\n".join(self.checks() + ["FAIL sign-out: no answer"]) + "\n")
                self.assertEqual(self.methods(self.record()), methods)
                self.assert_clean_run(out, err)

    def test_output_is_only_the_report(self):
        """S4: what the fake prints, logs or warns, and its stray JSON lines, never reach the output."""
        self.plan(FLOW, noisy_module=True, noise=True, linger=True)
        code, out, err = self.run_doctor(["--sign-out"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "\n".join(self.checks() + [OK_LINE]) + "\n")
        self.assertEqual(err, "")
        self.assert_clean_run(out, err)

    def test_checks_failing_skip(self):
        """S5: a failed check: no Vibe process, `SKIP sign-out: Vibe is not usable`, exit 1."""
        self.plan(FLOW, missing=True)
        code, out, err = self.run_doctor(["--sign-out"])
        self.assertEqual(code, 1)
        self.assertEqual(out, "\n".join([f"OK   vibe-python: {sys.executable}",
                                         "OK   vibe-version: 2.24.5 (validated)",
                                         "FAIL internals: missing fake.two:B.c",
                                         "SKIP sign-out: Vibe is not usable"]) + "\n")
        self.assertEqual(err, "")
        self.assertIsNone(self.record())

    def test_other_arguments_are_the_doctor(self):
        """S6: only `--sign-out` alone selects the mode; any other form runs the doctor's report."""
        self.plan({**FLOW, "status": [STATUS_IN]}, linger=True)
        for args in (["--sign-out", "x"], ["x", "--sign-out"], ["--sign-out="], ["--SIGN-OUT"], ["--sign-out "],
                     ["-sign-out"], ["--signout"], ["--sign-in", "--sign-out"]):
            with self.subTest(args):
                code, out, err = self.run_doctor(args)
                self.assertEqual(code, 0)
                self.assertEqual(out, "\n".join(self.checks() + ["OK   sign-in: authenticated (os_keyring)"]) + "\n")
                record = self.record()
                self.assertEqual(self.methods(record), ["initialize", "_auth/status"])
                self.assert_clean_run(out, err)

    def test_stop_signals_end_the_child(self):
        """S7: SIGTERM and SIGHUP while Vibe signs out end the child and exit 128 + the signal; Ctrl-C exits 130."""
        for signum, code in ((signal.SIGTERM, 128 + signal.SIGTERM), (signal.SIGHUP, 128 + signal.SIGHUP),
                             (signal.SIGINT, 130)):
            with self.subTest(signum):
                (self.plugin / "record.json").unlink(missing_ok=True)
                (self.plugin / "terminated").unlink(missing_ok=True)
                self.plan({**FLOW, "signout": "none"}, linger=True)
                proc = self.start_doctor(["--sign-out"])
                record = self.wait_for_method("_auth/signOut")
                os.kill(proc.pid, signum)
                proc.wait(30)
                self.assertEqual(proc.returncode, code)
                report = self.report.read_text(encoding="utf-8")
                errors = self.errors.read_text(encoding="utf-8")
                self.assertEqual(report, "\n".join(self.checks()) + "\n")
                self.assertEqual(errors, "")
                self.assert_gone(record["pid"])
                self.assertEqual((self.plugin / "terminated").read_text(encoding="utf-8"), "SIGTERM\n")

    def test_ignored_sighup_stays_ignored(self):
        """S8: a SIGHUP the doctor inherited as ignored stays ignored during the sign-out."""
        self.plan({**FLOW, "signout": "none"}, linger=True)
        previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            proc = self.start_doctor(["--sign-out"])
        finally:
            signal.signal(signal.SIGHUP, previous)
        record = self.wait_for_method("_auth/signOut")
        os.kill(proc.pid, signal.SIGHUP)
        with self.assertRaises(subprocess.TimeoutExpired):
            proc.wait(2)
        self.assertFalse((self.plugin / "terminated").exists())
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(30)
        self.assertEqual(proc.returncode, 128 + signal.SIGTERM)
        self.assertEqual(self.report.read_text(encoding="utf-8"), "\n".join(self.checks()) + "\n")
        self.assertEqual(self.errors.read_text(encoding="utf-8"), "")
        self.assert_gone(record["pid"])

    def test_stubborn_child_is_killed(self):
        """S9: a child that ignores SIGTERM is killed; the run ends `no answer`."""
        self.plan({**FLOW, "signout": "none"}, linger=True, stubborn=True)
        code, out, err = self.run_doctor(["--sign-out"], mode="patched", timeout=2.0, limit=30.0)
        self.assertEqual(code, 1)
        self.assertEqual(out, "\n".join(self.checks() + ["FAIL sign-out: no answer"]) + "\n")
        self.assert_clean_run(out, err)


class LauncherSignOutTest(unittest.TestCase):
    """The launcher's --sign-out report mode, with a fake Vibe Python (brief D1)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.plugin = self.tmp + "/plugin"
        os.makedirs(self.plugin)
        for name in ("vibe-acp-local", "doctor.py", "vibe_session_model.py"):
            shutil.copy2(ROOT / name, self.plugin + "/" + name)
        self.home = self.tmp + "/home"
        self.cwd = self.tmp + "/cwd"
        os.makedirs(self.home)
        os.makedirs(self.cwd)
        self.data = self.home + "/.local/share/hermes-mistral-acp"
        self.python = self.fake_python(self.data + "/tools")

    def fake_python(self, tools):
        path = tools + "/mistral-vibe/bin/python"
        os.makedirs(os.path.dirname(path))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(FAKE_PYTHON)
        os.chmod(path, 0o755)
        return path

    def env(self, **extra):
        env = {"PATH": "/usr/bin:/bin", "HOME": self.home}
        env.update(extra)
        return {name: value for name, value in env.items() if value is not None}

    def run_launcher(self, args, env):
        return subprocess.run([self.plugin + "/vibe-acp-local", *args], cwd=self.cwd, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)

    def ran(self, python=None):
        path = (python or self.python) + ".ran"
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as handle:
            return handle.read().splitlines()

    def test_sign_out_runs_the_doctor(self):
        """L1: the check lines, then Vibe's Python runs `-I doctor.py --sign-out`, with the Vibe home of --doctor
        and no sign-in flow."""
        tool_line = f"check uv-tool-dir: {self.data}/tools (plugin default)\n"
        cases = [
            ("plugin default", {}, f"{self.data}/vibe-home", "plugin default"),
            ("MISTRAL_ACP_VIBE_HOME", {"MISTRAL_ACP_VIBE_HOME": self.tmp + "/mine", "VIBE_HOME": self.tmp + "/inh"},
             self.tmp + "/mine", "MISTRAL_ACP_VIBE_HOME"),
            ("inherited VIBE_HOME", {"VIBE_HOME": self.tmp + "/inh"}, self.tmp + "/inh", "VIBE_HOME"),
        ]
        self.assertEqual(len(cases), 3)
        for name, extra, home, source in cases:
            with self.subTest(name):
                if os.path.exists(self.python + ".ran"):
                    os.remove(self.python + ".ran")
                result = self.run_launcher(["--sign-out"], self.env(**extra))
                expected = tool_line + f"check vibe-home: {home} ({source})\n"
                self.assertEqual((result.returncode, result.stdout, result.stderr), (0, expected, ""))
                self.assertEqual(self.ran(), ["arg=-I", f"arg={self.plugin}/doctor.py", "arg=--sign-out",
                                              f"VIBE_HOME={home}", "VIBE_CLI_OIDC_FLOW=<unset>"])
                doctor = self.run_launcher(["--doctor"], self.env(**extra))
                self.assertEqual(doctor.stdout, expected)

    def test_refusals_are_those_of_the_doctor(self):
        """L2: each refusal of the report modes: same stdout as --doctor, exit 1, nothing on stderr, no Vibe run."""
        cases = [
            ("tool dir relative", {"MISTRAL_ACP_VIBE_TOOL_DIR": "rel/tools"}),
            ("vibe home relative", {"MISTRAL_ACP_VIBE_HOME": "rel/home"}),
            ("no default folder", {"HOME": "rel-home"}),
            ("no default folder, HOME unset", {"HOME": None}),
            ("no Vibe in the named folder", {"MISTRAL_ACP_VIBE_TOOL_DIR": self.tmp + "/empty"}),
        ]
        self.assertEqual(len(cases), 5)
        for name, extra in cases:
            with self.subTest(name):
                doctor = self.run_launcher(["--doctor"], self.env(**extra))
                result = self.run_launcher(["--sign-out"], self.env(**extra))
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stderr, "")
                self.assertEqual(result.stdout, doctor.stdout)
                self.assertTrue(result.stdout.splitlines()[-1].startswith("FAIL "))
                self.assertIsNone(self.ran())

    def test_turn_mode_is_unchanged(self):
        """L3: `--sign-out` after another argument stays a turn-mode argument, as before."""
        result = self.run_launcher(["--hermes-native", "--sign-out"], self.env())
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
        self.assertEqual(self.ran()[:4], ["arg=-I", f"arg={self.plugin}/vibe_session_model.py",
                                          "arg=--hermes-native", "arg=--sign-out"])

    def test_launcher_text(self):
        """L4: the four report-mode tests of the launcher name --sign-out, and one exec runs `doctor.py --sign-out`."""
        text = (ROOT / "vibe-acp-local").read_text(encoding="utf-8")
        self.assertEqual(text.count('[ "${1:-}" = "--doctor" ] || [ "${1:-}" = "--sign-in" ] || '
                                    '[ "${1:-}" = "--sign-out" ]'), 4)
        self.assertEqual(text.count('[ "${1:-}" = "--doctor" ] || [ "${1:-}" = "--sign-in" ]'), 4)
        self.assertEqual(text.count('exec "$vibe_python" -I "$(dirname "$0")/doctor.py" --sign-out\n'), 1)
        self.assertEqual(text.count("exit 78"), 4)


class ReadmeSignOutTest(unittest.TestCase):
    """R1 (brief D3): the README's `## Sign out` section and the About bullet."""

    def test_section(self):
        lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines.count("## Sign out"), 1)
        heads = [line for line in lines if line.startswith("## ")]
        position = heads.index("## Sign out")
        self.assertEqual(heads[position - 1:position + 2],
                         ["## Machine without a screen", "## Sign out", "## Security, privacy and compatibility"])
        section = readme_section("## Sign out")
        self.assertEqual(hashlib.sha256(section.encode("utf-8")).hexdigest(), SIGN_OUT_SHA256)
        for text in ("./vibe-acp-local --sign-out", "check vibe-home", "OK   sign-out: signed out",
                     "SKIP sign-out: not signed in", "exit 3", "not available for this sign-in", "not completed",
                     "still signed in", "no answer", "unreadable answer", "promises nothing more",
                     "`oidc_tokens.json`", "`auth_mechanism.json`", "`.env`"):
            with self.subTest(text):
                self.assertIn(text, section)
        for text in ("revokes", "revoked by", "logs you out of Mistral", "everywhere"):
            with self.subTest(text):
                self.assertNotIn(text, section)

    def test_about_bullet(self):
        lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines.count(ABOUT_LINE), 1)


if __name__ == "__main__":
    unittest.main()
