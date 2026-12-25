"""Pooled HTTP client borrowing and SDK/HTTP request runners for vibe_ext."""
import dataclasses
from contextlib import asynccontextmanager

from .common import (
    _AuthRequired,
    _Unauthorized401,
    _cut,
    _failure,
    _sanitize_error_text,
    backend_failure,
)


@asynccontextmanager
async def borrow_http_client(
    config,
    *,
    timeout_s,
    follow_redirects,
    headers=None,
    httpx2_mod,
    vibe_client_cls,
    build_ssl_context_fn,
    unused_sync_client,
):
    """Borrow an async HTTP client from Vibe's pool when available, else build VibeAsyncHTTPClient."""
    pool = getattr(config, "http_transport_pool", None)
    if pool is not None and callable(getattr(pool, "borrow_client", None)):
        async with pool.borrow_client(
            pool_class="completion",
            timeout=httpx2_mod.Timeout(timeout_s),
            use_system_trust_store=bool(getattr(config, "enable_system_trust_store", False)),
            client_certificate=getattr(config, "client_certificate", None),
            follow_redirects=follow_redirects,
            headers=headers,
        ) as http_client:
            yield http_client, unused_sync_client
    else:
        async with vibe_client_cls(
            verify=build_ssl_context_fn(),
            follow_redirects=follow_redirects,
            timeout=httpx2_mod.Timeout(timeout_s),
        ) as http_client:
            yield http_client, None


def _resolve_adapter_config(agent, params, *, adapters, attr_fn, invalid_exc, runtime_error, backend_error=None):
    session = agent._get_session(params.get("sessionId"))
    adapter = adapters.get(session.id)
    if adapter is None:
        raise invalid_exc(runtime_error)
    config = attr_fn(adapter, "_adapter_config")
    if not (dataclasses.is_dataclass(config) and not isinstance(config, type)):
        raise invalid_exc(runtime_error)
    if backend_error is not None and attr_fn(config, "backend") != "mistral":
        raise invalid_exc(backend_error)
    return session, config


resolve_adapter_config = _resolve_adapter_config


def make_sdk_runner(deps):
    """Return the _run_mistral_sdk coroutine using dynamic get_timeout() and pooled HTTP clients."""
    adapters = deps["adapters"]
    attr_fn = deps["attr_fn"]
    get_timeout = deps["get_timeout"]
    invalid_exc = deps["invalid_exc"]
    request_error = deps["request_error"]
    runtime_error = deps["runtime_error"]
    httpx2_mod = deps["httpx2"]
    mistral_cls = deps["mistral_cls"]
    mistral_error = deps["mistral_error"]
    backoff_strategy = deps["backoff_strategy"]
    retry_config = deps["retry_config"]
    provider_auth_required = deps["provider_auth_required"]
    vibe_client_cls = deps["vibe_client_cls"]
    build_ssl_context_fn = deps["build_ssl_context"]
    get_user_agent_fn = deps["get_user_agent"]
    unused_sync_client = deps["unused_sync_client"]

    async def _run_mistral_sdk(
        agent, params, timeout, call_fn, *, server_url_fn, backend_error, timeout_label,
        sanitize_secrets=None, static_401=False, pass_watchdog=False,
    ):
        session, config = _resolve_adapter_config(
            agent, params, adapters=adapters, attr_fn=attr_fn,
            invalid_exc=invalid_exc, runtime_error=runtime_error, backend_error=backend_error,
        )
        server_url = server_url_fn(config, session)
        no_retry = retry_config(
            strategy="none",
            backoff=backoff_strategy(0, 0, 0, 0),
            retry_connection_errors=False,
        )

        async def invoke_once(snapshot, watchdog=None):
            headers = {"user-agent": get_user_agent_fn("mistral"), **dict(attr_fn(snapshot, "headers"))}
            follow_redirects = attr_fn(snapshot, "follow_redirects")
            async with borrow_http_client(
                config,
                timeout_s=timeout,
                follow_redirects=follow_redirects,
                headers=headers,
                httpx2_mod=httpx2_mod,
                vibe_client_cls=vibe_client_cls,
                build_ssl_context_fn=build_ssl_context_fn,
                unused_sync_client=unused_sync_client,
            ) as (http_client, sync_client):
                client_kwargs = {
                    "api_key": "",
                    "server_url": server_url,
                    "async_client": http_client,
                    "retry_config": no_retry,
                    "timeout_ms": int(timeout * 1000),
                }
                if sync_client is not None:
                    client_kwargs["client"] = sync_client
                client = mistral_cls(**client_kwargs)
                if pass_watchdog:
                    return await call_fn(client, headers, session, config, watchdog)
                return await call_fn(client, headers, session, config)

        async def attempt(watchdog):
            credentials = attr_fn(config, "credentials")
            credential = await attr_fn(credentials, "resolve")()
            if isinstance(credential, provider_auth_required):
                raise _AuthRequired(credential)
            try:
                return await invoke_once(credential, watchdog)
            except mistral_error as exc:
                if getattr(exc, "status_code", None) != 401:
                    raise
                await attr_fn(credentials, "reject")(
                    observed_revision=attr_fn(credential, "revision"), reason="http_unauthorized")
                second = await attr_fn(credentials, "resolve")()
                if isinstance(second, provider_auth_required):
                    raise exc
                if attr_fn(second, "revision") == attr_fn(credential, "revision"):
                    raise exc
                return await invoke_once(second, watchdog)

        try:
            async with get_timeout()(timeout) as watchdog:
                return await attempt(watchdog)
        except httpx2_mod.TransportError as exc:
            raise request_error.internal_error(
                {"details": "Network error",
                 "backend": {"status": None, "message": "Network error", "type": None, "code": None}}
            ) from exc
        except TimeoutError as exc:
            if not watchdog.expired():
                raise
            error = invalid_exc(f"Mistral Vibe sent no {timeout_label} response for {timeout:g} seconds")
            error.data = {"timeout": "total", "seconds": timeout}
            raise error from exc
        except _AuthRequired as exc:
            raise request_error.internal_error(
                {"details": "Mistral Vibe sign-in required",
                 "backend": {"status": 401, "message": "Mistral Vibe sign-in required",
                             "type": "vibe_auth_required",
                             "code": _cut(getattr(exc.required, "reason", None))}})
        except mistral_error as exc:
            status = getattr(exc, "status_code", None)
            if not (isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599):
                raise
            if static_401 and status == 401:
                backend = {
                    "status": 401,
                    "message": "Mistral API error (HTTP 401)",
                    "type": None,
                    "code": None,
                }
            elif sanitize_secrets is not None:
                backend = _failure(
                    status, getattr(exc, "body", None),
                    sanitize=lambda v: _sanitize_error_text(v, sanitize_secrets),
                )
            else:
                backend = backend_failure(exc, mistral_error)
            raise request_error.internal_error(
                {"details": "Mistral API error", "backend": backend}
            ) from exc

    return _run_mistral_sdk


def make_http_runner(deps):
    """Return the _run_mistral_http coroutine using dynamic get_timeout() and pooled HTTP clients."""
    adapters = deps["adapters"]
    attr_fn = deps["attr_fn"]
    get_timeout = deps["get_timeout"]
    invalid_exc = deps["invalid_exc"]
    request_error = deps["request_error"]
    runtime_error = deps["runtime_error"]
    httpx2_mod = deps["httpx2"]
    provider_auth_required = deps["provider_auth_required"]
    vibe_client_cls = deps["vibe_client_cls"]
    build_ssl_context_fn = deps["build_ssl_context"]
    get_user_agent_fn = deps["get_user_agent"]
    unused_sync_client = deps["unused_sync_client"]

    async def _run_mistral_http(
        agent, params, timeout, call_fn, *, backend_error, timeout_label,
        auth_required_fn=None, unauthorized_fn=None,
    ):
        session, config = _resolve_adapter_config(
            agent, params, adapters=adapters, attr_fn=attr_fn,
            invalid_exc=invalid_exc, runtime_error=runtime_error, backend_error=backend_error,
        )

        async def invoke_once(snapshot):
            headers = {"user-agent": get_user_agent_fn("mistral"), **dict(attr_fn(snapshot, "headers"))}
            async with borrow_http_client(
                config,
                timeout_s=timeout,
                follow_redirects=False,
                headers=headers,
                httpx2_mod=httpx2_mod,
                vibe_client_cls=vibe_client_cls,
                build_ssl_context_fn=build_ssl_context_fn,
                unused_sync_client=unused_sync_client,
            ) as (http_client, _):
                return await call_fn(http_client, headers, session, config)

        async def attempt():
            credentials = attr_fn(config, "credentials")
            credential = await attr_fn(credentials, "resolve")()
            if isinstance(credential, provider_auth_required):
                raise _AuthRequired(credential)
            try:
                return await invoke_once(credential)
            except _Unauthorized401:
                await attr_fn(credentials, "reject")(
                    observed_revision=attr_fn(credential, "revision"), reason="http_unauthorized")
                second = await attr_fn(credentials, "resolve")()
                if isinstance(second, provider_auth_required):
                    raise _Unauthorized401() from None
                if attr_fn(second, "revision") == attr_fn(credential, "revision"):
                    raise _Unauthorized401() from None
                return await invoke_once(second)

        try:
            async with get_timeout()(timeout) as watchdog:
                return await attempt()
        except httpx2_mod.TransportError as exc:
            raise request_error.internal_error(
                {"details": "Network error",
                 "backend": {"status": None, "message": "Network error", "type": None, "code": None}}
            ) from exc
        except TimeoutError as exc:
            if not watchdog.expired():
                raise
            error = invalid_exc(f"Mistral Vibe sent no {timeout_label} response for {timeout:g} seconds")
            error.data = {"timeout": "total", "seconds": timeout}
            raise error from exc
        except _AuthRequired as exc:
            if auth_required_fn is not None:
                return auth_required_fn(exc.required)
            raise request_error.internal_error(
                {"details": "Mistral Vibe sign-in required",
                 "backend": {"status": 401, "message": "Mistral Vibe sign-in required",
                             "type": "vibe_auth_required",
                             "code": _cut(getattr(exc.required, "reason", None))}})
        except _Unauthorized401:
            if unauthorized_fn is not None:
                return unauthorized_fn()
            raise request_error.internal_error(
                {"details": "Mistral API error",
                 "backend": {"status": 401, "message": "Mistral API error (HTTP 401)",
                             "type": None, "code": None}}) from None

    return _run_mistral_http
