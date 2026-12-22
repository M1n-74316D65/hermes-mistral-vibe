"""r7: the doctor's --sign-in mode against a fake ACP agent (brief criteria 5 to 10, tests V6 to V9)."""
import hashlib
import importlib.util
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
DELEGATED = "browser-auth-delegated"
URL = "https://auth.example.test/vibe/sign-in/attempt-7?challenge=abc&x=%41"
EXPIRES = "2026-12-19T14:15:47.556727Z"
ATTEMPT = "att-91c2e5"
INIT_SIGN_IN = {"protocolVersion": 1, "clientCapabilities": {"_meta": {"browser-auth-delegated": True}},
                "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"}}
START_PARAMS = {"methodId": "browser-auth-delegated", "_meta": {"action": "start"}}
COMPLETE_PARAMS = {"methodId": "browser-auth-delegated", "_meta": {"action": "complete", "attemptId": ATTEMPT}}
INIT_OK = {"result": {"protocolVersion": 1, "authMethods": [{"id": "browser-auth"}, {"id": DELEGATED}]}}
START_OK = {"result": {"_meta": {DELEGATED: {"attemptId": ATTEMPT, "expiresAt": EXPIRES, "signInUrl": URL}}}}
COMPLETED = {"result": {"_meta": {DELEGATED: {"attemptId": ATTEMPT, "persistResult": KEY, "status": "completed"}}}}
STATUS_OK = {"result": {"authenticated": True, "authState": "vibe_home_env_file", "signOutAvailable": True,
                        "customDomain": None}}
DENIED = {"error": {"code": -32602, "message": "Browser sign-in was denied.", "data": None}}
EXPIRED = {"error": {"code": -32602, "message": "Browser sign-in expired.", "data": None}}
SIGNED_IN = "OK   sign-in: authenticated (vibe_home_env_file)"
INFO = [f"INFO sign-in-url: {URL}", f"INFO sign-in-expires: {EXPIRES}"]
FLOW = {"initialize": INIT_OK, "start": START_OK, "complete": COMPLETED, "status": STATUS_OK}
# sha256 of the `## Diagnose` section of README.md (heading to the line before the next `## `, joined by "\n"):
# r7's criterion 10 kept it unchanged; r10's criterion 5 changes its `check uv-tool-dir` and `vibe-python` lines;
# r11's criterion N12 changes its version, internals and sign-in lines (Vibe 3.2.7); r14 adds the `check vibe-home`
# line and its explanation, and names `plugin default` among the sources.
DIAGNOSE_SHA256 = "8d58d6c481d5ca5133d43544a5eac5a0e307b4efb49281d246f350312b089cbd"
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
WRONG = {"_meta": {"browser-auth-delegated": {"attemptId": "wrong", "expiresAt": "2000-01-01T00:00:00Z",
                                              "signInUrl": "https://wrong.example.test/"}}}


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
    send({"jsonrpc": "2.0", "id": 99, "result": WRONG})
    send({"jsonrpc": "2.0", "id": str(request_id), "result": WRONG})
    send({"jsonrpc": "2.0", "id": float(request_id), "result": WRONG})
    send({"jsonrpc": "2.0", "id": request_id})


def report_ready():
    target = PLAN.get("wait_for")
    if not target:
        return True
    end = time.monotonic() + 20
    while time.monotonic() < end:
        path = Path(target["path"])
        if path.exists() and target["text"] in path.read_text(encoding="utf-8", errors="replace"):
            return True
        time.sleep(0.05)
    return False


def record_sigterm(signum, frame):
    (HERE / "terminated").write_text("SIGTERM\n", encoding="utf-8")
    os._exit(0)


def key_of(message):
    method = message.get("method")
    if method == "authenticate":
        return ((message.get("params") or {}).get("_meta") or {}).get("action")
    return {"initialize": "initialize", "_auth/status": "status"}.get(method)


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
              "marker": os.environ.get("FAKE_MARKER"), "pid": os.getpid(), "requests": [], "late": False}
    save(record)
    signal.signal(signal.SIGTERM, signal.SIG_IGN if PLAN.get("stubborn") else record_sigterm)
    sys.stderr.write(f"{MARK} in the child's stderr\n")
    sys.stderr.flush()
    for line in sys.stdin:
        message = json.loads(line)
        record["requests"].append(message)
        save(record)
        key = key_of(message)
        answer = PLAN["answers"].get(key, "none")
        if answer == "exit":
            os._exit(0)
        if answer == "none":
            continue
        if key == "complete" and not report_ready():
            record["late"] = True
            save(record)
            answer = {"error": {"code": -32603, "message": "late"}}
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
mode, doctor, wait, timeout = sys.argv[1:5]
sys.argv = [doctor] + sys.argv[5:]
if mode == "main":
    runpy.run_path(doctor, run_name="__main__")
else:
    spec = importlib.util.spec_from_file_location("doctor_front", doctor)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SIGN_IN_WAIT = float(wait)
    module.SIGN_IN_TIMEOUT = float(timeout)
    sys.exit(module.main())
'''


def load_doctor(path):
    spec = importlib.util.spec_from_file_location("doctor_sign_in_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def readme_section(heading):
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    start = lines.index(heading)
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break
    return "\n".join(lines[start:end])


class SignInCase(unittest.TestCase):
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
        (self.plugin / "plan.json").write_text(json.dumps({"answers": answers, **options}), encoding="utf-8")

    def command(self, args, mode, wait, timeout):
        return [sys.executable, "-I", str(self.tmp / "front.py"), mode, str(self.plugin / "doctor.py"), str(wait),
                str(timeout), *args]

    def env(self):
        return {"PATH": "/usr/bin:/bin", "HOME": str(self.tmp / "home"), "VIBE_HOME": str(self.tmp / "vibe-home"),
                "VIBE_TEST_DISABLE_KEYRING": "1", "FAKE_MARKER": "doctor-env-marker"}

    def run_doctor(self, args, mode="main", wait=900.0, timeout=30.0, limit=60.0):
        """Run the doctor to its end within `limit` seconds; return (returncode, stdout text, stderr text)."""
        with open(self.report, "wb") as out, open(self.errors, "wb") as err:
            result = subprocess.run(self.command(args, mode, wait, timeout), stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=err, cwd=self.tmp / "cwd", env=self.env(), timeout=limit)
        return (result.returncode, self.report.read_text(encoding="utf-8"),
                self.errors.read_text(encoding="utf-8"))

    def start_doctor(self, args):
        """Start the doctor (mode main) without waiting; it is killed in cleanup if still running."""
        out = open(self.report, "wb")
        self.addCleanup(out.close)
        err = open(self.errors, "wb")
        self.addCleanup(err.close)
        proc = subprocess.Popen(self.command(args, "main", 900.0, 30.0), stdin=subprocess.DEVNULL, stdout=out,
                                stderr=err, cwd=self.tmp / "cwd", env=self.env())
        self.addCleanup(self.end_process, proc)
        return proc

    def end_process(self, proc):
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)

    def record(self):
        path = self.plugin / "record.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def wait_for_action(self, action, limit=20.0):
        """Wait until the fake has received the authenticate request with this action; return the record."""
        end = time.monotonic() + limit
        while time.monotonic() < end:
            record = self.record()
            if record and any(((request.get("params") or {}).get("_meta") or {}).get("action") == action
                              for request in record["requests"]):
                return record
            time.sleep(0.05)
        self.fail(f"the fake never received the {action} request")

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


class DoctorSignInTest(SignInCase):
    """The doctor's --sign-in mode against the fake ACP agent (brief criteria 5 to 10)."""

    def assert_clean_run(self, out, err):
        """Every run: empty stderr, no key in either stream, the child gone, no late answer."""
        self.assertEqual(err, "")
        self.assertNotIn(KEY, out)
        self.assertNotIn(KEY, err)
        record = self.record()
        if record is not None:
            self.assertFalse(record["late"])
            self.assert_gone(record["pid"])

    def test_prints_url_then_state(self):
        self.plan(FLOW, wait_for={"path": str(self.report), "text": "INFO sign-in-expires: "}, linger=True)
        code, out, err = self.run_doctor(["--sign-in"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "\n".join(self.checks() + INFO + [SIGNED_IN]) + "\n")
        self.assertNotIn(ATTEMPT, out)
        record = self.record()
        self.assertEqual(record["argv"], [])
        self.assertEqual(record["isolated"], 1)
        self.assertEqual(record["executable"], sys.executable)
        self.assertEqual(record["marker"], "doctor-env-marker")
        self.assertEqual(self.methods(record),
                         ["initialize", "authenticate", "authenticate", "_auth/status"])
        self.assertEqual([request["params"] for request in record["requests"]],
                         [INIT_SIGN_IN, START_PARAMS, COMPLETE_PARAMS, {}])
        ids = []
        for request in record["requests"]:
            self.assertEqual(request["jsonrpc"], "2.0")
            self.assertIs(type(request["id"]), int)
            ids.append(request["id"])
        self.assertEqual(len(set(ids)), 4)
        self.assertEqual(INIT_SIGN_IN, {**warm_session._INIT,
                                        "clientCapabilities": {"_meta": {"browser-auth-delegated": True}}})
        self.assert_clean_run(out, err)

    def test_outcomes(self):
        cases = [
            ("denied", DENIED, STATUS_OK, "FAIL sign-in: denied", 1, False),
            ("expired", EXPIRED, STATUS_OK, "FAIL sign-in: expired", 1, False),
            ("other error",
             {"error": {"code": -32603, "message": "Internal error", "data": {"details": KEY}}},
             STATUS_OK, "FAIL sign-in: not completed", 1, False),
            ("error text is the key", {"error": {"code": -32602, "message": KEY}}, STATUS_OK,
             "FAIL sign-in: not completed", 1, False),
            ("denied without dot", {"error": {"code": -32602, "message": "Browser sign-in was denied"}},
             STATUS_OK, "FAIL sign-in: not completed", 1, False),
            ("denied lower case", {"error": {"code": -32602, "message": "browser sign-in was denied."}},
             STATUS_OK, "FAIL sign-in: not completed", 1, False),
            ("expired with space", {"error": {"code": -32602, "message": " Browser sign-in expired."}},
             STATUS_OK, "FAIL sign-in: not completed", 1, False),
            ("error not a dict", {"error": "Browser sign-in was denied."}, STATUS_OK,
             "FAIL sign-in: not completed", 1, False),
            ("error null", {"error": None}, STATUS_OK, "FAIL sign-in: not completed", 1, False),
            ("no answer", "none", STATUS_OK, "FAIL sign-in: no answer", 1, False),
            ("process exit", "exit", STATUS_OK, "FAIL sign-in: no answer", 1, False),
            ("other status",
             {"result": {"_meta": {DELEGATED: {"attemptId": ATTEMPT, "status": "pending"}}}},
             STATUS_OK, "FAIL sign-in: unreadable answer", 1, False),
            ("status in capitals",
             {"result": {"_meta": {DELEGATED: {"attemptId": ATTEMPT, "status": "COMPLETED"}}}},
             STATUS_OK, "FAIL sign-in: unreadable answer", 1, False),
            ("other method key", {"result": {"_meta": {"browser-auth": {"status": "completed"}}}},
             STATUS_OK, "FAIL sign-in: unreadable answer", 1, False),
            ("no meta", {"result": {"status": "completed"}}, STATUS_OK,
             "FAIL sign-in: unreadable answer", 1, False),
            ("result null", {"result": None}, STATUS_OK, "FAIL sign-in: unreadable answer", 1, False),
            ("meta not a dict", {"result": {"_meta": [DELEGATED]}}, STATUS_OK,
             "FAIL sign-in: unreadable answer", 1, False),
            ("completed, signed out", COMPLETED,
             {"result": {"authenticated": False, "authState": "signed_out"}},
             "FAIL sign-in: not authenticated", 1, True),
            ("completed, status error", COMPLETED, {"error": {"code": -32601, "message": KEY}},
             "FAIL sign-in: unreadable answer", 1, True),
            ("completed, process exit at status", COMPLETED, "exit", "FAIL sign-in: no answer", 1, True),
            ("completed, odd state", COMPLETED, {"result": {"authenticated": True, "authState": KEY}},
             "OK   sign-in: authenticated (other)", 0, True),
        ]
        for name, complete, status, last_line, expected_code, asked in cases:
            with self.subTest(name):
                self.plan({**FLOW, "complete": complete, "status": status}, linger=True)
                code, out, err = self.run_doctor(["--sign-in"], mode="patched", wait=1.0, timeout=30.0, limit=20.0)
                self.assertEqual(code, expected_code)
                self.assertEqual(out, "\n".join(self.checks() + INFO + [last_line]) + "\n")
                expected_methods = ["initialize", "authenticate", "authenticate"]
                if asked:
                    expected_methods.append("_auth/status")
                self.assertEqual(self.methods(self.record()), expected_methods)
                self.assert_clean_run(out, err)

    def test_bad_start_answers(self):
        def start(**changes):
            return {"result": {"_meta": {DELEGATED: {**{"attemptId": ATTEMPT, "expiresAt": EXPIRES,
                                                          "signInUrl": URL}, **changes}}}}

        no_attempt = {"result": {"_meta": {DELEGATED: {"expiresAt": EXPIRES, "signInUrl": URL}}}}
        no_url = {"result": {"_meta": {DELEGATED: {"attemptId": ATTEMPT, "expiresAt": EXPIRES}}}}
        no_expires = {"result": {"_meta": {DELEGATED: {"attemptId": ATTEMPT, "signInUrl": URL}}}}
        cases = [
            ("url space", start(signInUrl="https://auth.example.test/a b")),
            ("url escape", start(signInUrl="https://auth.example.test/\x1b[31mred")),
            ("url javascript", start(signInUrl="javascript:x")),
            ("url too long", start(signInUrl="https://" + "a" * 2049)),
            ("url newline", start(signInUrl="https://auth.example.test/a\n")),
            ("url non ascii", start(signInUrl="https://auth.example.test/caf\u00e9")),
            ("url delete", start(signInUrl="https://auth.example.test/\x7f")),
            ("url tab", start(signInUrl="https://auth.example.test/\t")),
            ("url capital scheme", start(signInUrl="HTTPS://auth.example.test/x")),
            ("url ftp", start(signInUrl="ftp://auth.example.test/x")),
            ("url one slash", start(signInUrl="https:/auth.example.test/x")),
            ("url empty", start(signInUrl="https://")),
            ("url no scheme", start(signInUrl="//auth.example.test/x")),
            ("url leading space", start(signInUrl=" https://auth.example.test/x")),
            ("url int", start(signInUrl=7)),
            ("url null", start(signInUrl=None)),
            ("url list", start(signInUrl=["https://auth.example.test/x"])),
            ("expires letter", start(expiresAt="2026-12-19T14:15:47.5Q")),
            ("expires empty", start(expiresAt="")),
            ("expires too long", start(expiresAt="2" * 41)),
            ("expires newline", start(expiresAt="2026-12-19T14:15:47Z\n")),
            ("expires space", start(expiresAt="2026-12-19 14:15:47Z")),
            ("expires other digits", start(expiresAt="\u0662\u0660\u0662\u0666")),
            ("expires int", start(expiresAt=1766153747)),
            ("expires null", start(expiresAt=None)),
            ("attempt empty", start(attemptId="")),
            ("attempt too long", start(attemptId="a" * 201)),
            ("attempt int", start(attemptId=7)),
            ("attempt null", start(attemptId=None)),
            ("attempt list", start(attemptId=["p1"])),
            ("attempt bool", start(attemptId=True)),
            ("attempt missing", no_attempt),
            ("url missing", no_url),
            ("expires missing", no_expires),
            ("result null", {"result": None}),
            ("result empty", {"result": {}}),
            ("meta null", {"result": {"_meta": None}}),
            ("delegated not a dict", {"result": {"_meta": {DELEGATED: "https://auth.example.test/x"}}}),
            ("other method key",
             {"result": {"_meta": {"browser-auth": START_OK["result"]["_meta"][DELEGATED]}}}),
            ("error answer", {"error": {"code": -32603, "message": "Internal error",
                                        "data": {"details": KEY}}}),
            ("error answer with meta", {"error": {"code": -32603, "message": "Internal error",
                                                  "_meta": START_OK["result"]["_meta"]}}),
            ("result and error", {"result": START_OK["result"],
                                  "error": {"code": -32603, "message": "Internal error"}}),
        ]
        for name, answer in cases:
            with self.subTest(name):
                self.plan({**FLOW, "start": answer}, linger=True)
                code, out, err = self.run_doctor(["--sign-in"])
                self.assertEqual(code, 1)
                self.assertEqual(out, "\n".join(self.checks() + ["FAIL sign-in: unreadable answer"]) + "\n")
                self.assertEqual(self.methods(self.record()), ["initialize", "authenticate"])
                self.assert_clean_run(out, err)

    def test_start_answer_bounds_accepted(self):
        cases = [
            ("url http 2048", "signInUrl", "http://" + "a" * 2048),
            ("url printable ascii", "signInUrl",
             "https://" + "".join(chr(code) for code in range(0x21, 0x7F))),
            ("expires punctuation", "expiresAt", "0123456789TZ:.+-"),
            ("expires forty chars", "expiresAt", "1" * 40),
            ("attempt two hundred", "attemptId", "a" * 200),
            ("attempt with key", "attemptId", "caf\u00e9 " + KEY),
        ]
        for name, field, value in cases:
            with self.subTest(name):
                fields = {"attemptId": ATTEMPT, "expiresAt": EXPIRES, "signInUrl": URL}
                fields[field] = value
                self.plan({**FLOW, "start": {"result": {"_meta": {DELEGATED: fields}}},
                           "complete": COMPLETED}, linger=True)
                code, out, err = self.run_doctor(["--sign-in"])
                self.assertEqual(code, 0)
                self.assertEqual(out, "\n".join(self.checks() + [
                    f"INFO sign-in-url: {fields['signInUrl']}",
                    f"INFO sign-in-expires: {fields['expiresAt']}",
                    SIGNED_IN]) + "\n")
                record = self.record()
                self.assertEqual(record["requests"][2]["params"],
                                 {"methodId": DELEGATED,
                                  "_meta": {"action": "complete", "attemptId": fields["attemptId"]}})
                self.assert_clean_run(out, err)

    def test_sign_in_output_is_only_the_report(self):
        self.plan(FLOW, noisy_module=True, noise=True, linger=True)
        code, out, err = self.run_doctor(["--sign-in"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "\n".join(self.checks() + INFO + [SIGNED_IN]) + "\n")
        self.assertEqual(err, "")
        self.assertNotIn("KEYMARK", out + err)
        self.assertNotIn("wrong.example.test", out)
        doctor = load_doctor(ROOT / "doctor.py")
        self.assertEqual(doctor.INIT, warm_session._INIT)
        self.assertEqual(doctor.INIT_SIGN_IN, INIT_SIGN_IN)
        self.assert_clean_run(out, err)

    def test_no_answer_bounds(self):
        cases = [
            ("start none", {**FLOW, "start": "none"}, 3.0),
            ("start exit", {**FLOW, "start": "exit"}, 30.0),
            ("initialize none", {**FLOW, "initialize": "none"}, 3.0),
            ("initialize exit", {**FLOW, "initialize": "exit"}, 30.0),
        ]
        for name, answers, timeout in cases:
            with self.subTest(name):
                self.plan(answers, linger=True)
                code, out, err = self.run_doctor(["--sign-in"], mode="patched", wait=900.0,
                                                 timeout=timeout)
                self.assertEqual(code, 1)
                self.assertEqual(out, "\n".join(self.checks() + ["FAIL sign-in: no answer"]) + "\n")
                record = self.record()
                self.assertEqual(record["requests"][0]["params"], INIT_SIGN_IN)
                if name.startswith("start"):
                    self.assertEqual(record["requests"][1]["params"], START_PARAMS)
                actions = [((request.get("params") or {}).get("_meta") or {}).get("action")
                           for request in record["requests"]]
                self.assertNotIn("complete", actions)
                self.assert_clean_run(out, err)
        with self.subTest("status none"):
            self.plan({**FLOW, "status": "none"}, linger=True)
            code, out, err = self.run_doctor(["--sign-in"], mode="patched", wait=900.0, timeout=3.0)
            self.assertEqual(code, 1)
            self.assertEqual(out, "\n".join(self.checks() + INFO + ["FAIL sign-in: no answer"]) + "\n")
            self.assertEqual(self.methods(self.record()),
                             ["initialize", "authenticate", "authenticate", "_auth/status"])
            self.assert_clean_run(out, err)

    def test_report_mode_is_unchanged(self):
        self.plan(FLOW, linger=True)
        for args in ([], ["--doctor"], ["--sign-in", "x"], ["x", "--sign-in"], ["--sign-in="],
                     ["--SIGN-IN"], ["--sign-in "], ["-sign-in"]):
            with self.subTest(args):
                code, out, err = self.run_doctor(args)
                self.assertEqual(code, 0)
                self.assertEqual(out, "\n".join(self.checks() + [SIGNED_IN]) + "\n")
                record = self.record()
                self.assertEqual(self.methods(record), ["initialize", "_auth/status"])
                self.assertEqual([request["params"] for request in record["requests"]],
                                 [warm_session._INIT, {}])
                self.assert_clean_run(out, err)

    def test_checks_failing_skip_as_today(self):
        self.plan(FLOW, missing=True)
        code, out, err = self.run_doctor(["--sign-in"])
        self.assertEqual(code, 1)
        self.assertEqual(out, "\n".join([f"OK   vibe-python: {sys.executable}",
                                         "OK   vibe-version: 2.24.5 (validated)",
                                         "FAIL internals: missing fake.two:B.c",
                                         "SKIP sign-in: Vibe is not usable"]) + "\n")
        self.assertEqual(err, "")
        self.assertNotIn(KEY, out + err)
        self.assertIsNone(self.record())

    def test_ctrl_c_ends_the_child(self):
        self.plan({**FLOW, "complete": "none"}, linger=True)
        proc = self.start_doctor(["--sign-in"])
        record = self.wait_for_action("complete")
        os.kill(proc.pid, signal.SIGINT)
        proc.wait(30)
        self.assertEqual(proc.returncode, 130)
        report = self.report.read_text(encoding="utf-8")
        errors = self.errors.read_text(encoding="utf-8")
        self.assertEqual(report, "\n".join(self.checks() + INFO) + "\n")
        self.assertEqual(errors, "")
        self.assertNotIn(KEY, report + errors)
        self.assertFalse(self.record()["late"])
        self.assert_gone(record["pid"])
        self.assertEqual((self.plugin / "terminated").read_text(encoding="utf-8"), "SIGTERM\n")

    def test_sigterm_and_sighup_end_the_child(self):
        for signum in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signum):
                (self.plugin / "record.json").unlink(missing_ok=True)
                (self.plugin / "terminated").unlink(missing_ok=True)
                self.plan({**FLOW, "complete": "none"}, linger=True)
                proc = self.start_doctor(["--sign-in"])
                record = self.wait_for_action("complete")
                os.kill(proc.pid, signum)
                proc.wait(30)
                self.assertEqual(proc.returncode, 128 + signum)
                report = self.report.read_text(encoding="utf-8")
                errors = self.errors.read_text(encoding="utf-8")
                self.assertEqual(report, "\n".join(self.checks() + INFO) + "\n")
                self.assertEqual(errors, "")
                self.assertNotIn(KEY, report + errors)
                self.assertFalse(self.record()["late"])
                self.assert_gone(record["pid"])
                self.assertEqual((self.plugin / "terminated").read_text(encoding="utf-8"), "SIGTERM\n")

    def test_ignored_sighup_stays_ignored(self):
        self.plan({**FLOW, "complete": "none"}, linger=True)
        previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            proc = self.start_doctor(["--sign-in"])
        finally:
            signal.signal(signal.SIGHUP, previous)
        record = self.wait_for_action("complete")
        os.kill(proc.pid, signal.SIGHUP)
        with self.assertRaises(subprocess.TimeoutExpired):
            proc.wait(2)
        self.assertFalse((self.plugin / "terminated").exists())
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(30)
        self.assertEqual(proc.returncode, 128 + signal.SIGTERM)
        self.assertEqual(self.report.read_text(encoding="utf-8"), "\n".join(self.checks() + INFO) + "\n")
        self.assertEqual(self.errors.read_text(encoding="utf-8"), "")
        self.assert_gone(record["pid"])
        self.assertEqual((self.plugin / "terminated").read_text(encoding="utf-8"), "SIGTERM\n")

    def test_stubborn_child_is_killed(self):
        self.plan({**FLOW, "complete": "none"}, linger=True, stubborn=True)
        code, out, err = self.run_doctor(["--sign-in"], mode="patched", wait=1.0, timeout=30.0)
        self.assertEqual(code, 1)
        self.assertEqual(out.splitlines()[-1], "FAIL sign-in: no answer")
        self.assert_clean_run(out, err)

    def test_readme_machine_without_a_screen(self):
        lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines.count("## Machine without a screen"), 1)
        start = lines.index("## Diagnose")
        heads = [line for line in lines[start + 1:] if line.startswith("## ")]
        self.assertEqual(heads[:1], ["## Machine without a screen"])
        self.assertEqual(hashlib.sha256(readme_section("## Diagnose").encode("utf-8")).hexdigest(),
                         DIAGNOSE_SHA256)
        section = readme_section("## Machine without a screen")
        for text in ("./vibe-acp-local --sign-in", "SSH", "URL", "15 minutes", "keychain",
                     "`oidc_tokens.json`", "0600", "`VIBE_TOKEN_STORE=file`", "`VIBE_CLI_OIDC_FLOW=device`",
                     "http://127.0.0.1:8766", "./vibe-acp-local --doctor", "os_keyring", "vibe_home_env_file",
                     "INFO sign-in-url:", "INFO sign-in-code:", "INFO sign-in-expires:",
                     "OK   sign-in: authenticated"):
            with self.subTest(text):
                self.assertIn(text, section)


if __name__ == "__main__":
    unittest.main()
