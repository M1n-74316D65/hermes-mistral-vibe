"""Diagnose the Mistral Vibe install this plugin launches: `vibe-acp-local --doctor`.

Standard library only; run by Vibe's own Python (`-I`). It prints one line per check and nothing else: no
environment value, no file content, no key, no stderr of Vibe, no traceback, and nothing Vibe's modules print
while they are imported.

`vibe-acp-local --sign-in` runs the same checks, then Vibe's delegated browser sign-in: it prints the sign-in URL and
its expiry (INFO lines, only when the URL is printable ASCII without spaces), waits for the sign-in, and ends with the
report's sign-in line. Vibe stores the key itself; this process never receives it.

`vibe-acp-local --sign-out` runs the same checks, then Vibe's own sign-out (`_auth/signOut`) on the launcher's Vibe
process, when Vibe reports a sign-in it can sign out, and ends with one `sign-out` line: exit 0 when Vibe then reports
no sign-in, 3 when it had none (nothing is changed), 1 otherwise. This process removes no file itself.
"""
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import runpy
import selectors
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SESSION_MODEL = HERE / "vibe_session_model.py"
SIGN_IN_TIMEOUT = 30.0
SIGN_IN_WAIT = 900.0
END_GRACE = 2.0
MAX_LINE = 1 << 20
# Same initialize params as warm_session._INIT (the live tests compare the two).
INIT = {"protocolVersion": 1, "clientCapabilities": {},
        "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"}}
DELEGATED = "browser-auth-delegated"
# initialize for --sign-in: INIT with the client capability that makes Vibe offer its delegated browser sign-in.
INIT_SIGN_IN = {**INIT, "clientCapabilities": {"_meta": {DELEGATED: True}}}
DENIED = "Browser sign-in was denied."
EXPIRED = "Browser sign-in expired."
MAX_ATTEMPT_ID = 200
# A sign-in URL is printed only when it is printable ASCII without spaces; the expiry only in ISO 8601 characters.
_SIGN_IN_URL = re.compile(r"https?://[!-~]{1,2048}")
_EXPIRES_AT = re.compile(r"[0-9TZ:.+-]{1,40}")
# A device code is printed only when it is 1 to 64 printable ASCII characters without space.
_USER_CODE = re.compile(r"[!-~]{1,64}")
# A stop request while the sign-in waits (an SSH session that drops sends SIGHUP) unwinds so that the child is ended;
# a stop signal the doctor inherited as ignored (nohup) stays ignored. While the child is ended, these and Ctrl-C are
# held.
STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP)
HELD_SIGNALS = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
_AUTH_STATE = re.compile(r"[a-z_]{1,40}")
# Exit status of --sign-out by the status of its final line: signed out, nothing to sign out; anything else is 1.
SIGN_OUT_EXIT = {"OK": 0, "SKIP": 3}
_session_model_cache = {}


def _session_model():
    """The launcher's own module, loaded by path from this folder: one list of internals, two users."""
    if "names" not in _session_model_cache:
        _session_model_cache["names"] = runpy.run_path(str(SESSION_MODEL))
    return _session_model_cache["names"]


def _internal_error(name, exc):
    return ("FAIL", name, f"internal error ({type(exc).__name__})")


def check_python():
    return ("OK", "vibe-python", sys.executable)


def check_version(version_of):
    try:
        validated = tuple(_session_model()["VALIDATED_VERSIONS"])
        try:
            installed = version_of("mistral-vibe")
        except PackageNotFoundError:
            return ("FAIL", "vibe-version", "not installed")
        if installed in validated:
            return ("OK", "vibe-version", f"{installed} (validated)")
        return ("FAIL", "vibe-version", f"{installed} (validated: {', '.join(validated)})")
    except Exception as exc:
        return _internal_error("vibe-version", exc)


def check_internals(probe):
    try:
        total = len(_session_model()["REQUIRED_SYMBOLS"])
        missing = list(probe())
        if missing:
            return ("FAIL", "internals", "missing " + ", ".join(missing))
        return ("OK", "internals", f"{total} of {total} present")
    except Exception as exc:
        return _internal_error("internals", exc)


def check_sign_in(ask):
    try:
        try:
            answer = ask()
        except TimeoutError:
            return ("FAIL", "sign-in", "no answer")
        if not isinstance(answer, dict):
            return ("FAIL", "sign-in", "unreadable answer")
        authenticated = answer.get("authenticated")
        if authenticated is True:
            state = answer.get("authState")
            shown = state if isinstance(state, str) and _AUTH_STATE.fullmatch(state) else "other"
            return ("OK", "sign-in", f"authenticated ({shown})")
        if authenticated is False:
            return ("FAIL", "sign-in", "not authenticated")
        return ("FAIL", "sign-in", "unreadable answer")
    except Exception as exc:
        return _internal_error("sign-in", exc)


def format_report(results):
    lines = [f"{status:<4} {name}: {detail}" for status, name, detail in results]
    code = 1 if any(status == "FAIL" for status, _, _ in results) else 0
    return "\n".join(lines), code


def _send(child, request_id, method, params):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
    # A child that already exited reads nothing: its missing answer is reported, not the write error.
    with suppress(OSError):
        child.stdin.write((json.dumps(message) + "\n").encode())
        child.stdin.flush()


def _wait_fd(fd, events, timeout):
    if timeout <= 0:
        return False
    with selectors.DefaultSelector() as selector:
        selector.register(fd, events)
        return bool(selector.select(timeout))


def _messages(fd, deadline):
    """JSON objects read from fd, one per line; other lines are skipped. TimeoutError at the deadline or EOF."""
    buffer = b""
    while True:
        remaining = deadline - time.monotonic()
        if not _wait_fd(fd, selectors.EVENT_READ, remaining):
            raise TimeoutError("no answer")
        chunk = os.read(fd, 65536)
        if not chunk:
            raise TimeoutError("no answer")
        buffer += chunk
        *lines, buffer = buffer.split(b"\n")
        if len(buffer) > MAX_LINE:
            buffer = b""
        for line in lines:
            try:
                message = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(message, dict):
                yield message


def _answer(messages, request_id):
    for message in messages:
        if type(message.get("id")) is int and message["id"] == request_id and (
                "result" in message or "error" in message):
            return message


def _end(child):
    with suppress(Exception):
        child.stdin.close()
    with suppress(Exception):
        child.terminate()
    try:
        child.wait(timeout=END_GRACE)
    except Exception:
        with suppress(Exception):
            child.kill()
        with suppress(Exception):
            child.wait(timeout=END_GRACE)
    with suppress(Exception):
        child.stdout.close()


def ask_auth_status(timeout=SIGN_IN_TIMEOUT):
    """Start the launcher's Vibe process the way Hermes does (stock mode), ask `_auth/status`, return its result.

    The child gets this process's environment; vibe_session_model.main() removes MISTRAL_API_KEY itself.
    Its stderr is discarded. TimeoutError when no answer comes within the bound.
    """
    deadline = time.monotonic() + timeout
    child = subprocess.Popen([sys.executable, "-I", str(SESSION_MODEL)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        messages = _messages(child.stdout.fileno(), deadline)
        _send(child, 1, "initialize", INIT)
        _answer(messages, 1)
        _send(child, 2, "_auth/status", {})
        return _answer(messages, 2).get("result")
    finally:
        _end(child)


def _delegated(answer):
    """result._meta["browser-auth-delegated"] of a result answer when it is a dict, else None."""
    if "error" in answer:
        return None
    result = answer.get("result")
    meta = result.get("_meta") if isinstance(result, dict) else None
    info = meta.get(DELEGATED) if isinstance(meta, dict) else None
    return info if isinstance(info, dict) else None


def read_start(answer):
    """(attemptId, signInUrl, expiresAt, userCode) of an acceptable start answer, else None (criterion 7, r11 N11).

    userCode is None when the answer has none (Vibe sends one only in its device flow).
    """
    info = _delegated(answer)
    if info is None:
        return None
    attempt, url, expires = info.get("attemptId"), info.get("signInUrl"), info.get("expiresAt")
    code = info.get("userCode")
    if not (isinstance(attempt, str) and 0 < len(attempt) <= MAX_ATTEMPT_ID):
        return None
    if not (isinstance(url, str) and _SIGN_IN_URL.fullmatch(url)):
        return None
    if not (isinstance(expires, str) and _EXPIRES_AT.fullmatch(expires)):
        return None
    if not (code is None or (isinstance(code, str) and _USER_CODE.fullmatch(code))):
        return None
    return attempt, url, expires, code


def read_complete(answer):
    """The final result for a complete answer, or None when the sign-in completed (criterion 8).

    Vibe's error texts are compared, never printed.
    """
    if "error" in answer:
        error = answer["error"]
        message = error.get("message") if isinstance(error, dict) else None
        if message == DENIED:
            return ("FAIL", "sign-in", "denied")
        if message == EXPIRED:
            return ("FAIL", "sign-in", "expired")
        return ("FAIL", "sign-in", "not completed")
    info = _delegated(answer)
    if info is not None and info.get("status") == "completed":
        return None
    return ("FAIL", "sign-in", "unreadable answer")


def _stop(signum, frame):
    raise SystemExit(128 + signum)


def sign_in(report):
    """Run Vibe's delegated browser sign-in on the launcher's Vibe process; return the final result.

    The child is started like ask_auth_status() starts it (stock mode, this process's environment, stderr
    discarded), so vibe_session_model.main() applies the allowlist and the child-only overrides. The two INFO lines
    are written on `report` as soon as the start answer is accepted. The child is ended with _end() on every path,
    with the stop signals held meanwhile.
    """
    child = None
    try:
        child = subprocess.Popen([sys.executable, "-I", str(SESSION_MODEL)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        fd = child.stdout.fileno()
        try:
            messages = _messages(fd, time.monotonic() + SIGN_IN_TIMEOUT)
            _send(child, 1, "initialize", INIT_SIGN_IN)
            _answer(messages, 1)
            _send(child, 2, "authenticate", {"methodId": DELEGATED, "_meta": {"action": "start"}})
            start = read_start(_answer(messages, 2))
            if start is None:
                return ("FAIL", "sign-in", "unreadable answer")
            attempt, url, expires, code = start
            lines = f"INFO sign-in-url: {url}\n"
            if code is not None:
                lines += f"INFO sign-in-code: {code}\n"
            lines += f"INFO sign-in-expires: {expires}\n"
            _write_all(report, lines.encode("ascii"))
            messages = _messages(fd, time.monotonic() + SIGN_IN_WAIT)
            _send(child, 3, "authenticate",
                  {"methodId": DELEGATED, "_meta": {"action": "complete", "attemptId": attempt}})
            final = read_complete(_answer(messages, 3))
        except TimeoutError:
            return ("FAIL", "sign-in", "no answer")
        if final is not None:
            return final

        def ask():
            status = _messages(fd, time.monotonic() + SIGN_IN_TIMEOUT)
            _send(child, 4, "_auth/status", {})
            return _answer(status, 4).get("result")

        return check_sign_in(ask)
    except Exception as exc:
        return _internal_error("sign-in", exc)
    finally:
        if child is not None:
            held = signal.pthread_sigmask(signal.SIG_BLOCK, HELD_SIGNALS)
            try:
                _end(child)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, held)


def sign_in_mode(report, results):
    """--sign-in once the checks passed: the check lines at once, the sign-in, its final line; 0 only when OK."""
    text, _ = format_report(results)
    _write_all(report, (text + "\n").encode("utf-8", "backslashreplace"))
    previous = {signum: signal.signal(signum, _stop) for signum in STOP_SIGNALS
                if signal.getsignal(signum) == signal.SIG_DFL}
    try:
        final = sign_in(report)
    finally:
        for signum, handler in previous.items():
            if handler is not None:
                signal.signal(signum, handler)
    text, _ = format_report([final])
    _write_all(report, (text + "\n").encode("utf-8", "backslashreplace"))
    return 0 if final[0] == "OK" else 1


def read_status(answer):
    """(authenticated, signOutAvailable) of an `_auth/status` answer when both are booleans, else None."""
    result = None if "error" in answer else answer.get("result")
    if not isinstance(result, dict):
        return None
    authenticated, available = result.get("authenticated"), result.get("signOutAvailable")
    if type(authenticated) is not bool or type(available) is not bool:
        return None
    return authenticated, available


def sign_out():
    """Sign out through Vibe's own `_auth/signOut` on the launcher's Vibe process; return the final result.

    The child is started like ask_auth_status() starts it (stock mode, this process's environment, stderr
    discarded). Vibe's `_auth/status` comes first: without a sign-in nothing is asked (SKIP), and a sign-in Vibe
    cannot sign out is left as it is; otherwise `_auth/signOut`, then `_auth/status` again, which must report no
    sign-in. Vibe's answers are compared, never printed. The child is ended with _end() on every path, with the stop
    signals held meanwhile.
    """
    child = None
    try:
        child = subprocess.Popen([sys.executable, "-I", str(SESSION_MODEL)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            messages = _messages(child.stdout.fileno(), time.monotonic() + SIGN_IN_TIMEOUT)
            _send(child, 1, "initialize", INIT)
            _answer(messages, 1)
            _send(child, 2, "_auth/status", {})
            before = read_status(_answer(messages, 2))
            if before is None:
                return ("FAIL", "sign-out", "unreadable answer")
            authenticated, available = before
            if not available:
                if authenticated:
                    return ("FAIL", "sign-out", "not available for this sign-in")
                return ("SKIP", "sign-out", "not signed in")
            _send(child, 3, "_auth/signOut", {})
            if "error" in _answer(messages, 3):
                return ("FAIL", "sign-out", "not completed")
            _send(child, 4, "_auth/status", {})
            after = read_status(_answer(messages, 4))
        except TimeoutError:
            return ("FAIL", "sign-out", "no answer")
        if after is None:
            return ("FAIL", "sign-out", "unreadable answer")
        if after[0]:
            return ("FAIL", "sign-out", "still signed in")
        return ("OK", "sign-out", "signed out")
    except Exception as exc:
        return _internal_error("sign-out", exc)
    finally:
        if child is not None:
            held = signal.pthread_sigmask(signal.SIG_BLOCK, HELD_SIGNALS)
            try:
                _end(child)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, held)


def sign_out_mode(report, results):
    """--sign-out once the checks passed: the check lines at once, the sign-out, its final line."""
    text, _ = format_report(results)
    _write_all(report, (text + "\n").encode("utf-8", "backslashreplace"))
    previous = {signum: signal.signal(signum, _stop) for signum in STOP_SIGNALS
                if signal.getsignal(signum) == signal.SIG_DFL}
    try:
        final = sign_out()
    finally:
        for signum, handler in previous.items():
            if handler is not None:
                signal.signal(signum, handler)
    text, _ = format_report([final])
    _write_all(report, (text + "\n").encode("utf-8", "backslashreplace"))
    return SIGN_OUT_EXIT.get(final[0], 1)


def _write_all(fd, data):
    while data:
        data = data[os.write(fd, data):]


def main():
    # The report is the only output (criterion 12). Keep a private copy of stdout for it, then point file
    # descriptors 1 and 2 at /dev/null for the rest of the process: whatever Vibe's modules print, log or warn
    # while the checks import them, or at exit, and any traceback, is discarded.
    report = os.dup(1)
    sink = os.open(os.devnull, os.O_WRONLY)
    os.dup2(sink, 1)
    os.dup2(sink, 2)
    os.close(sink)
    try:
        results = [
            check_python(),
            check_version(version),
            check_internals(lambda: _session_model()["probe_symbols"]()),
        ]
        if results[1][0] == "OK" and results[2][0] == "OK":
            if sys.argv[1:] == ["--sign-in"]:
                return sign_in_mode(report, results)
            if sys.argv[1:] == ["--sign-out"]:
                return sign_out_mode(report, results)
            results.append(check_sign_in(ask_auth_status))
        elif sys.argv[1:] == ["--sign-out"]:
            results.append(("SKIP", "sign-out", "Vibe is not usable"))
        else:
            results.append(("SKIP", "sign-in", "Vibe is not usable"))
        text, code = format_report(results)
        _write_all(report, (text + "\n").encode("utf-8", "backslashreplace"))
        return code
    finally:
        os.close(report)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        # Ctrl-C: the child was already ended by ask_auth_status(), sign_in() or sign_out(); exit quietly, no
        # traceback.
        sys.exit(130)
