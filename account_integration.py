"""Native Hermes account usage (/usage), account status, in-app device-code login/disconnect, and CLI auth handler.

Never reads or stats Vibe credential files or the system keychain. All auth checks and mutations go through the
local Vibe ACP launcher over stdio JSON-RPC (with selectors.DefaultSelector) or the warm worker's
`_hermes/v1/status` RPC. Every entrypoint enforces the fail-closed local launch profile guard.
"""
import atexit
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
import re
import secrets
import selectors
import subprocess
import threading
import time
from time import monotonic
import unicodedata

STATUS_METHOD = "_hermes/v1/status"
LOCAL_PROFILE_ERROR = "Mistral Vibe ACP is available only in the local launch profile"
AUTH_DOCS_URL = "https://console.mistral.ai/"
AUTH_SOURCE = "vibe_acp"
AUTH_SOURCE_LABEL = "Mistral Vibe ACP"
CARD_NAME = "Mistral Vibe (subscription)"
USAGE_TITLE = "Mistral Vibe allowance"
SIGNED_OUT_REASON = "Not signed in — run vibe-acp-local --sign-in or sign in from Accounts"
BILLING_UNAVAILABLE_REASON = "Billing unavailable for this account"

SIGN_IN_TIMEOUT = 30.0
DEFAULT_SIGN_IN_WAIT = 900
MIN_SIGN_IN_WAIT = 30
MAX_SIGN_IN_WAIT = 900
POLL_INTERVAL = 2
END_GRACE = 2.0
MAX_LINE = 1 << 20
MAX_ACTIVE_SESSIONS = 4
MAX_ATTEMPT_ID = 200

DELEGATED = "browser-auth-delegated"
INIT = {
    "protocolVersion": 1,
    "clientCapabilities": {},
    "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
}
INIT_SIGN_IN = {**INIT, "clientCapabilities": {"_meta": {DELEGATED: True}}}
DENIED = "Browser sign-in was denied."
EXPIRED = "Browser sign-in expired."

_SIGN_IN_URL = re.compile(r"https?://[!-~]{1,2048}")
_EXPIRES_AT = re.compile(r"[0-9TZ:.+-]{1,40}")
_USER_CODE = re.compile(r"[!-~]{1,64}")
_AUTH_ACTION_FLAGS = {
    "add": "--sign-in",
    "status": "--doctor",
    "logout": "--sign-out",
    "disconnect": "--sign-out",
}

_AUTH_LOCK = threading.Lock()
_AUTH_CACHE: dict[str, bool] = {}


def set_auth_cached(home: str | None, value: bool) -> None:
    if home is None:
        return
    with _AUTH_LOCK:
        _AUTH_CACHE[home] = bool(value)


def get_auth_cached(home: str | None) -> bool:
    if home is None:
        return False
    with _AUTH_LOCK:
        return _AUTH_CACHE.get(home, False)


def _safe_pool_home(native) -> str | None:
    try:
        home = native._pool_home()
    except Exception:
        return None
    return home if isinstance(home, str) and home else None


def _require_pool_home(native) -> str:
    home = _safe_pool_home(native)
    if home is None:
        raise RuntimeError(LOCAL_PROFILE_ERROR)
    return home


def _single_line(value) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = "".join(" " if unicodedata.category(ch) in {"Cc", "Cf"} else ch for ch in value)
    cleaned = " ".join(cleaned.split())
    return cleaned or None


def _parse_reset_at(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text[-1] in ("Z", "z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _valid_percent(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        parsed = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(parsed) or not (0.0 <= parsed <= 1000.0):
        return None
    return parsed


def fetch_account_usage(profile, native, *, base_url=None, api_key=None):
    """Fetch subscription allowance and plan metadata over the warm native worker's `_hermes/v1/status` RPC."""
    home = _safe_pool_home(native)
    if home is None:
        return None
    now = datetime.now(timezone.utc)
    deadline = monotonic() + 10.0
    with profile.lease_shared_worker(deadline=deadline) as worker:
        result = worker.request(
            STATUS_METHOD,
            {"sessionId": worker.session["sessionId"], "includeBilling": True, "timeout": 9.0},
            deadline=deadline,
        )
    from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

    signed_in = isinstance(result, dict) and result.get("signedIn") is True
    set_auth_cached(home, signed_in)
    if not signed_in:
        return AccountUsageSnapshot(
            provider="mistral-acp",
            source=AUTH_SOURCE,
            fetched_at=now,
            title=USAGE_TITLE,
            unavailable_reason=SIGNED_OUT_REASON,
        )

    subscription = result.get("subscription") if isinstance(result.get("subscription"), dict) else None
    plan_name = _single_line(subscription.get("planName")) if subscription is not None else None
    budget = result.get("budget") if isinstance(result.get("budget"), dict) else None

    windows = []
    details = []
    payg_value = None
    if budget is not None:
        raw_windows = budget.get("windows")
        if isinstance(raw_windows, list) and raw_windows:
            for item in raw_windows:
                if not isinstance(item, dict):
                    continue
                wpct = _valid_percent(item.get("usagePercentage"))
                if wpct is None:
                    continue
                windows.append(AccountUsageWindow(
                    label=_single_line(item.get("name")) or "Window",
                    used_percent=wpct,
                    reset_at=_parse_reset_at(item.get("resetsAt")),
                ))
        else:
            pct = _valid_percent(budget.get("usagePercentage"))
            if pct is not None:
                windows.append(AccountUsageWindow(
                    label="Allowance",
                    used_percent=pct,
                    reset_at=_parse_reset_at(budget.get("resetAt")),
                ))
        if isinstance(budget.get("paygEnabled"), bool):
            payg_value = budget["paygEnabled"]
    if payg_value is None and subscription is not None and isinstance(subscription.get("vibePaygEnabled"), bool):
        payg_value = subscription["vibePaygEnabled"]
    if payg_value is True:
        details.append("Pay-as-you-go: enabled")
    elif payg_value is False:
        details.append("Pay-as-you-go: disabled")
    if budget is not None and budget.get("hasAllowance") is False:
        details.append("No allowance reported")

    unavailable_reason = BILLING_UNAVAILABLE_REASON if not windows and not details and not plan_name else None
    return AccountUsageSnapshot(
        provider="mistral-acp",
        source=AUTH_SOURCE,
        fetched_at=now,
        title=USAGE_TITLE,
        plan=plan_name,
        windows=tuple(windows),
        details=tuple(details),
        unavailable_reason=unavailable_reason,
        usage_window=bool(windows),
    )


def build_account_card(launcher_path: str) -> dict:
    return {
        "name": CARD_NAME,
        "flow": "device_code",
        "cli_command": f"{launcher_path} --sign-in",
        "docs_url": AUTH_DOCS_URL,
    }


def account_status(native) -> dict:
    """Subprocess- and network-free cached auth state for the local launch profile."""
    home = _safe_pool_home(native)
    return {
        "logged_in": get_auth_cached(home),
        "source": AUTH_SOURCE,
        "source_label": AUTH_SOURCE_LABEL,
    }


def _wait_fd(fd, events, timeout):
    if timeout <= 0:
        return False
    with selectors.DefaultSelector() as selector:
        selector.register(fd, events)
        return bool(selector.select(timeout))


def _send(child, request_id, method, params):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
    with suppress(OSError):
        child.stdin.write((json.dumps(message) + "\n").encode())
        child.stdin.flush()


class _MessageReader:
    """Buffered line-oriented JSON-RPC reader over a pipe fd using selectors.DefaultSelector."""

    def __init__(self, fd):
        self._fd = fd
        self._buffer = b""

    def read_answer(self, request_id, deadline):
        while True:
            *lines, self._buffer = self._buffer.split(b"\n")
            if len(self._buffer) > MAX_LINE:
                self._buffer = b""
            for line in lines:
                try:
                    message = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if (isinstance(message, dict)
                        and type(message.get("id")) is int
                        and message["id"] == request_id
                        and ("result" in message or "error" in message)):
                    return message
            remaining = deadline - monotonic()
            if not _wait_fd(self._fd, selectors.EVENT_READ, remaining):
                raise TimeoutError("no answer")
            chunk = os.read(self._fd, 65536)
            if not chunk:
                raise TimeoutError("no answer")
            self._buffer += chunk


def _end_child(child):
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


def _delegated(answer):
    if "error" in answer:
        return None
    result = answer.get("result")
    meta = result.get("_meta") if isinstance(result, dict) else None
    info = meta.get(DELEGATED) if isinstance(meta, dict) else None
    return info if isinstance(info, dict) else None


def read_start(answer):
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
    if "error" in answer:
        error = answer["error"]
        message = error.get("message") if isinstance(error, dict) else None
        if message == DENIED:
            return ("denied", "Sign-in was denied.")
        if message == EXPIRED:
            return ("expired", "Sign-in expired.")
        return ("error", "Sign-in did not complete.")
    info = _delegated(answer)
    if info is not None and info.get("status") == "completed":
        return None
    return ("error", "Sign-in did not complete.")


def read_status(answer):
    result = None if "error" in answer else answer.get("result")
    if not isinstance(result, dict):
        return None
    authenticated, available = result.get("authenticated"), result.get("signOutAvailable")
    if type(authenticated) is not bool or type(available) is not bool:
        return None
    return authenticated, available


def _expires_in_seconds(expires_at_str) -> int:
    dt = _parse_reset_at(expires_at_str)
    if dt is None:
        return DEFAULT_SIGN_IN_WAIT
    delta = int(dt.timestamp() - time.time())
    return max(MIN_SIGN_IN_WAIT, min(MAX_SIGN_IN_WAIT, delta))


@dataclass
class _DeviceLoginSession:
    handle_id: str
    home: str
    child: object
    deadline: float
    done: bool = False
    status: str = "pending"
    message: str = ""
    ended: bool = False
    end_lock: threading.Lock = field(default_factory=threading.Lock)


_LOGIN_LOCK = threading.Lock()
_LOGIN_SESSIONS: dict[str, _DeviceLoginSession] = {}


def _end_session_child(session: _DeviceLoginSession) -> None:
    with session.end_lock:
        if session.ended:
            return
        session.ended = True
    _end_child(session.child)


def _reap_login_sessions_locked(now: float, *, include_done: bool = False) -> list[_DeviceLoginSession]:
    stale = []
    for handle_id, session in list(_LOGIN_SESSIONS.items()):
        if now >= session.deadline or (include_done and session.done):
            stale.append(_LOGIN_SESSIONS.pop(handle_id))
    return stale


def _cleanup_login_sessions() -> None:
    with _LOGIN_LOCK:
        sessions = list(_LOGIN_SESSIONS.values())
        _LOGIN_SESSIONS.clear()
    for session in sessions:
        _end_session_child(session)


atexit.register(_cleanup_login_sessions)


def _complete_login_worker(session: _DeviceLoginSession, reader: _MessageReader, attempt_id: str) -> None:
    status = "error"
    message = "Sign-in did not complete."
    try:
        _send(session.child, 3, "authenticate", {
            "methodId": DELEGATED,
            "_meta": {"action": "complete", "attemptId": attempt_id},
        })
        failure = read_complete(reader.read_answer(3, session.deadline))
        if failure is not None:
            status, message = failure
        else:
            _send(session.child, 4, "_auth/status", {})
            auth_answer = reader.read_answer(4, monotonic() + SIGN_IN_TIMEOUT)
            result = None if "error" in auth_answer else auth_answer.get("result")
            if isinstance(result, dict) and result.get("authenticated") is True:
                status, message = "approved", ""
            else:
                status, message = "error", "Sign-in did not authenticate."
    except TimeoutError:
        status, message = "expired", "Sign-in expired."
    except Exception:
        status, message = "error", "Sign-in did not complete."
    finally:
        with _LOGIN_LOCK:
            session.status = status
            session.message = message
            session.done = True
        _end_session_child(session)


def _require_launcher(launcher_path) -> str:
    if not isinstance(launcher_path, str) or not launcher_path:
        raise RuntimeError("Mistral Vibe launcher is not available")
    return launcher_path


def start_device_login(launcher_path, native) -> dict:
    """Start Vibe's delegated device-code login flow and return the UI display fields."""
    home = _require_pool_home(native)
    launcher = _require_launcher(launcher_path)

    with _LOGIN_LOCK:
        stale = _reap_login_sessions_locked(monotonic())
        if len(_LOGIN_SESSIONS) >= MAX_ACTIVE_SESSIONS:
            stale.extend(_reap_login_sessions_locked(monotonic(), include_done=True))
        if len(_LOGIN_SESSIONS) >= MAX_ACTIVE_SESSIONS:
            full = True
        else:
            full = False
    for session in stale:
        _end_session_child(session)
    if full:
        raise RuntimeError("Too many active sign-in sessions")

    env = {**os.environ, "VIBE_CLI_OIDC_FLOW": "device"}
    try:
        child = subprocess.Popen(
            [launcher],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    except OSError:
        raise RuntimeError("Mistral Vibe sign-in could not start") from None

    handed_off = False
    try:
        reader = _MessageReader(child.stdout.fileno())
        start_deadline = monotonic() + SIGN_IN_TIMEOUT
        _send(child, 1, "initialize", INIT_SIGN_IN)
        reader.read_answer(1, start_deadline)
        _send(child, 2, "authenticate", {"methodId": DELEGATED, "_meta": {"action": "start"}})
        start = read_start(reader.read_answer(2, start_deadline))
        if start is None:
            raise RuntimeError("Mistral Vibe returned an invalid sign-in response")
        attempt, url, expires, code = start
        expires_in = _expires_in_seconds(expires)
        handle_id = secrets.token_urlsafe(24)
        session = _DeviceLoginSession(
            handle_id=handle_id,
            home=home,
            child=child,
            deadline=monotonic() + expires_in,
        )
        with _LOGIN_LOCK:
            extra_stale = _reap_login_sessions_locked(monotonic())
            if len(_LOGIN_SESSIONS) >= MAX_ACTIVE_SESSIONS:
                extra_stale.extend(_reap_login_sessions_locked(monotonic(), include_done=True))
            if len(_LOGIN_SESSIONS) >= MAX_ACTIVE_SESSIONS:
                raise RuntimeError("Too many active sign-in sessions")
            _LOGIN_SESSIONS[handle_id] = session
        handed_off = True
        for old in extra_stale:
            _end_session_child(old)
        worker = threading.Thread(
            target=_complete_login_worker,
            args=(session, reader, attempt),
            daemon=True,
            name=f"vibe-device-login-{handle_id[:6]}",
        )
        worker.start()
        return {
            "user_code": code or "",
            "verification_url": url,
            "expires_in": expires_in,
            "interval": POLL_INTERVAL,
            "state": handle_id,
        }
    except TimeoutError:
        raise RuntimeError("Mistral Vibe sign-in timed out") from None
    except RuntimeError:
        raise
    except Exception:
        raise RuntimeError("Mistral Vibe sign-in could not start") from None
    finally:
        if not handed_off:
            _end_child(child)


def poll_device_login(state, native) -> dict:
    """Poll one active device-code sign-in handle scoped to the local launch profile."""
    home = _require_pool_home(native)
    if not isinstance(state, str) or not state:
        return {"status": "expired", "message": "Sign-in session not found or expired."}
    now = monotonic()
    to_end = None
    with _LOGIN_LOCK:
        session = _LOGIN_SESSIONS.get(state)
        if session is None or session.home != home:
            return {"status": "expired", "message": "Sign-in session not found or expired."}
        if session.done:
            _LOGIN_SESSIONS.pop(state, None)
            to_end = session
            outcome = (
                {"status": "approved", "credential": {"authenticated": True}}
                if session.status == "approved"
                else {"status": session.status, "message": session.message}
            )
        elif now >= session.deadline:
            _LOGIN_SESSIONS.pop(state, None)
            to_end = session
            outcome = {"status": "expired", "message": "Sign-in expired."}
        else:
            outcome = {"status": "pending", "interval": POLL_INTERVAL, "state": state}
    if to_end is not None:
        _end_session_child(to_end)
    return outcome


def save_device_login(profile, credential, native, warm) -> None:
    """Finalize an approved in-app device-code login without storing tokens in Hermes."""
    home = _require_pool_home(native)
    set_auth_cached(home, True)
    profile.invalidate_catalog_cache()
    warm.POOL.close()


def disconnect_account(profile, launcher_path, native, warm, *, mode="disconnect", sub=None) -> dict:
    """Sign out through Vibe's own `_auth/signOut` RPC when supported."""
    home = _require_pool_home(native)
    launcher = _require_launcher(launcher_path)
    action_mode = str(mode or "disconnect")
    try:
        child = subprocess.Popen(
            [launcher],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        raise RuntimeError("Mistral Vibe sign-out could not start") from None

    did_sign_out = False
    try:
        reader = _MessageReader(child.stdout.fileno())
        _send(child, 1, "initialize", INIT)
        reader.read_answer(1, monotonic() + SIGN_IN_TIMEOUT)
        _send(child, 2, "_auth/status", {})
        before = read_status(reader.read_answer(2, monotonic() + SIGN_IN_TIMEOUT))
        if before is None:
            raise RuntimeError("Mistral Vibe sign-out could not read auth status")
        authenticated, sign_out_available = before
        if authenticated and not sign_out_available:
            raise RuntimeError("Sign-out is not available for an environment/file API key")
        if sign_out_available:
            _send(child, 3, "_auth/signOut", {})
            sign_out_answer = reader.read_answer(3, monotonic() + SIGN_IN_TIMEOUT)
            if "error" in sign_out_answer:
                raise RuntimeError("Mistral Vibe sign-out did not complete")
            _send(child, 4, "_auth/status", {})
            after = read_status(reader.read_answer(4, monotonic() + SIGN_IN_TIMEOUT))
            if after is None or after[0]:
                raise RuntimeError("Mistral Vibe sign-out did not complete")
            did_sign_out = True
    except TimeoutError:
        raise RuntimeError("Mistral Vibe sign-out timed out") from None
    except RuntimeError:
        raise
    except Exception:
        raise RuntimeError("Mistral Vibe sign-out did not complete") from None
    finally:
        _end_child(child)

    set_auth_cached(home, False)
    profile.invalidate_catalog_cache()
    warm.POOL.close()
    # removed_pool_entries satisfies Hermes v1.0.8's disconnect_refusal() gate when Vibe signed out.
    return {
        "mode": action_mode,
        "revoked": did_sign_out,
        "removed_subs": [],
        "removed_pool_entries": 1 if did_sign_out else 0,
    }


def auth_handler(profile, launcher_path, native, warm, action, args) -> bool:
    """Delegate `hermes auth add|status|logout|disconnect mistral-acp` to `vibe-acp-local`."""
    home = _require_pool_home(native)
    flag = _AUTH_ACTION_FLAGS.get(action)
    if flag is None:
        return False
    launcher = _require_launcher(launcher_path)
    result = subprocess.run([launcher, flag], check=False)
    if action == "add" and result.returncode == 0:
        set_auth_cached(home, True)
        profile.invalidate_catalog_cache()
        warm.POOL.close()
    elif action in ("logout", "disconnect") and result.returncode in (0, 3):
        set_auth_cached(home, False)
        profile.invalidate_catalog_cache()
        warm.POOL.close()
    elif action == "status" and result.returncode == 0:
        set_auth_cached(home, True)
    return True
