"""Diagnose the Mistral Vibe install this plugin launches: `vibe-acp-local --doctor`.

Standard library only; run by Vibe's own Python (`-I`). It prints one line per check and nothing else: no
environment value, no file content, no key, no stderr of Vibe, no traceback, and nothing Vibe's modules print
while they are imported.
"""
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import runpy
import select
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SESSION_MODEL = HERE / "vibe_session_model.py"
SIGN_IN_TIMEOUT = 30.0
END_GRACE = 2.0
MAX_LINE = 1 << 20
# Same initialize params as warm_session._INIT (the live tests compare the two).
INIT = {"protocolVersion": 1, "clientCapabilities": {},
        "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"}}
_AUTH_STATE = re.compile(r"[a-z_]{1,40}")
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


def _messages(fd, deadline):
    """JSON objects read from fd, one per line; other lines are skipped. TimeoutError at the deadline or EOF."""
    buffer = b""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("no answer")
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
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
            results.append(check_sign_in(ask_auth_status))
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
        # Ctrl-C: the child was already ended by ask_auth_status(); exit quietly, no traceback.
        sys.exit(130)
