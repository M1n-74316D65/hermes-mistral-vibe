"""Web search, OCR, and status/billing validation and RPC handlers for vibe_ext."""
import asyncio
import base64
import binascii
import importlib.metadata
import ipaddress
import math
import re
import unicodedata
from urllib.parse import urlsplit

from .common import (
    ALLOWED_IMAGE_MIMES,
    ALLOWED_OCR_DOC_MIMES,
    DEFAULT_OCR_MODEL,
    DEFAULT_STATUS_TIMEOUT,
    DEFAULT_WEB_FETCH_MAX_CHARS,
    DEFAULT_WEB_FETCH_TIMEOUT,
    DEFAULT_WEB_SEARCH_LIMIT,
    DEFAULT_WEB_SEARCH_MODEL,
    MAX_OCR_DOCUMENT_B64_BYTES,
    MAX_OCR_DOCUMENT_BYTES,
    MAX_WEB_FETCH_MAX_CHARS,
    MAX_WEB_FETCH_URLS,
    MAX_WEB_SEARCH_LIMIT,
    MAX_WEB_SEARCH_QUERY_CHARS,
    VALID_OCR_TABLE_FORMATS,
    _ASCII_WS,
    _AUDIO_FILE_NAME_RE,
    _AUDIO_ID_RE,
    _OCR_MIME_DEFAULT_NAMES,
    _OCR_PAGES_STR_RE,
    _WS_OR_CTRL_RE,
    _Unauthorized401,
    _cut,
    _endpoint_host,
    _failure,
    _is_numeric_host_literal,
    _safe_chain,
    _sanitize_error_text,
    _validate_audio_timeout,
    _validate_optional_audio_id,
    platform_server_url,
)
from .http_pool import _resolve_adapter_config

_ORIGIN_HTTP_STATUS_RE = re.compile(r"\b(?:HTTP|status)\s+([45]\d{2})\b", re.IGNORECASE)
_MD_H1_RE = re.compile(r"^#\s+(.+)$")
_WEB_FETCH_BLOCKED_MARKERS = (
    "ssrf",
    "loopback",
    "private",
    "internal",
    "metadata",
    "link-local",
    "blocked",
    "allowed",
    "dns",
    "resolve",
    "denied_domains",
)


def validate_web_search_params(params):
    """Validate hermes/v1/web_search request params without echoing untrusted payloads."""
    if not isinstance(params, dict):
        raise ValueError("Invalid web search request parameters")
    query = params.get("query")
    if not isinstance(query, str):
        raise ValueError("Invalid web search query")
    if "\x00" in query:
        raise ValueError("Invalid web search query")
    stripped = query.strip()
    if not stripped:
        raise ValueError("Web search query must not be empty")
    if len(query) > MAX_WEB_SEARCH_QUERY_CHARS:
        raise ValueError("Web search query exceeds maximum length")
    raw_limit = params.get("limit")
    if raw_limit is None:
        limit = DEFAULT_WEB_SEARCH_LIMIT
    elif isinstance(raw_limit, int) and not isinstance(raw_limit, bool) and 1 <= raw_limit <= 100:
        limit = min(raw_limit, MAX_WEB_SEARCH_LIMIT)
    else:
        raise ValueError("Invalid web search limit")
    return {
        "query": stripped,
        "limit": limit,
        "model": _validate_optional_audio_id(params.get("model"), "web search model"),
        "timeout": _validate_audio_timeout(params.get("timeout"), label="web search"),
    }


def _validate_ocr_url(raw_url):
    """Validate a public https:// document URL without echoing it in errors."""
    if not isinstance(raw_url, str):
        raise ValueError("Invalid OCR document URL")
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in raw_url):
        raise ValueError("Invalid OCR document URL")
    url = raw_url.strip()
    if not url or len(url) > 2048 or _WS_OR_CTRL_RE.search(url):
        raise ValueError("Invalid OCR document URL")
    try:
        parsed = urlsplit(url)
    except ValueError:
        raise ValueError("Invalid OCR document URL") from None
    if parsed.scheme.lower() != "https":
        raise ValueError("OCR document URL must use https")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("OCR document URL must not include credentials")
    try:
        _ = parsed.port
    except ValueError:
        raise ValueError("Invalid OCR document URL") from None
    hostname = parsed.hostname
    if not hostname or "%" in hostname:
        raise ValueError("Invalid OCR document URL")
    host_cmp = hostname.lower().rstrip(".")
    if host_cmp == "localhost" or host_cmp.endswith(".localhost"):
        raise ValueError("OCR document URL host is not allowed")
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        if _is_numeric_host_literal(host_cmp):
            raise ValueError("OCR document URL host is not allowed") from None
        addr = None
    if addr is not None:
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        if (not addr.is_global or addr.is_loopback or addr.is_private or addr.is_link_local
                or addr.is_multicast or addr.is_reserved or addr.is_unspecified):
            raise ValueError("OCR document URL host is not allowed")
    return url


def _validate_ocr_pages(raw_pages):
    """Validate optional OCR pages selector (range string or list of ints)."""
    if raw_pages is None:
        return None
    if isinstance(raw_pages, str):
        if len(raw_pages) <= 100 and _OCR_PAGES_STR_RE.fullmatch(raw_pages):
            return raw_pages
        raise ValueError("Invalid OCR pages parameter")
    if isinstance(raw_pages, list):
        if not (1 <= len(raw_pages) <= 200):
            raise ValueError("Invalid OCR pages parameter")
        for item in raw_pages:
            if not (isinstance(item, int) and not isinstance(item, bool) and 0 <= item <= 10_000):
                raise ValueError("Invalid OCR pages parameter")
        return list(raw_pages)
    raise ValueError("Invalid OCR pages parameter")


def validate_ocr_params(params):
    """Validate hermes/v1/ocr request params without echoing documents, URLs, or filenames."""
    if not isinstance(params, dict):
        raise ValueError("Invalid OCR request parameters")
    raw_b64 = params.get("documentBase64")
    raw_url = params.get("documentUrl")
    has_b64 = raw_b64 is not None
    has_url = raw_url is not None
    if has_b64 and has_url:
        raise ValueError("Provide either documentBase64 or documentUrl, not both")
    if not has_b64 and not has_url:
        raise ValueError("Either documentBase64 or documentUrl is required")

    cleaned_b64 = None
    doc_url = None
    mime = None
    file_name = None
    is_image = False

    if has_b64:
        if not isinstance(raw_b64, str):
            raise ValueError("Invalid OCR document data")
        # Check raw base64 size BEFORE stripping ASCII whitespace.
        if len(raw_b64) > MAX_OCR_DOCUMENT_B64_BYTES:
            raise ValueError("OCR document data exceeds maximum size")
        cleaned_b64 = raw_b64.translate(_ASCII_WS)
        if not cleaned_b64:
            raise ValueError("Empty OCR document data")
        try:
            doc_bytes = base64.b64decode(cleaned_b64, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("Invalid base64 OCR document data") from None
        if not doc_bytes:
            raise ValueError("Empty OCR document data")
        if len(doc_bytes) > MAX_OCR_DOCUMENT_BYTES:
            raise ValueError("OCR document exceeds maximum size")
        raw_mime = params.get("mimeType")
        if not isinstance(raw_mime, str):
            raise ValueError("OCR mimeType is required")
        mime = raw_mime.strip().lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        if mime not in (ALLOWED_OCR_DOC_MIMES | ALLOWED_IMAGE_MIMES):
            raise ValueError("Unsupported OCR document media type")
        is_image = mime in ALLOWED_IMAGE_MIMES
        file_name = _OCR_MIME_DEFAULT_NAMES.get(mime, "document.pdf")
        raw_name = params.get("fileName")
        if isinstance(raw_name, str):
            base = raw_name.replace("\\", "/").rsplit("/", 1)[-1]
            if base not in (".", "..") and _AUDIO_FILE_NAME_RE.fullmatch(base):
                file_name = base
    else:
        doc_url = _validate_ocr_url(raw_url)
        raw_is_image = params.get("isImage")
        if raw_is_image is None:
            is_image = False
        elif isinstance(raw_is_image, bool):
            is_image = raw_is_image
        else:
            raise ValueError("Invalid OCR isImage flag")

    raw_tf = params.get("tableFormat")
    if raw_tf is None:
        table_format = None
    elif isinstance(raw_tf, str) and raw_tf.lower() in VALID_OCR_TABLE_FORMATS:
        table_format = raw_tf.lower()
    else:
        raise ValueError("Invalid OCR table format")

    raw_header = params.get("extractHeader")
    if raw_header is None:
        extract_header = False
    elif isinstance(raw_header, bool):
        extract_header = raw_header
    else:
        raise ValueError("Invalid OCR extractHeader flag")

    raw_footer = params.get("extractFooter")
    if raw_footer is None:
        extract_footer = False
    elif isinstance(raw_footer, bool):
        extract_footer = raw_footer
    else:
        raise ValueError("Invalid OCR extractFooter flag")

    return {
        "document_base64": cleaned_b64,
        "document_url": doc_url,
        "mime_type": mime,
        "file_name": file_name,
        "is_image": is_image,
        "pages": _validate_ocr_pages(params.get("pages")),
        "table_format": table_format,
        "extract_header": extract_header,
        "extract_footer": extract_footer,
        "model": _validate_optional_audio_id(params.get("model"), "OCR model"),
        "timeout": _validate_audio_timeout(params.get("timeout"), label="OCR"),
    }


def validate_status_params(params):
    """Validate hermes/v1/status request params."""
    if not isinstance(params, dict):
        raise ValueError("Invalid status request parameters")
    raw_billing = params.get("includeBilling")
    if raw_billing is None:
        include_billing = True
    elif isinstance(raw_billing, bool):
        include_billing = raw_billing
    else:
        raise ValueError("Invalid status includeBilling flag")
    raw_timeout = params.get("timeout")
    if raw_timeout is None:
        timeout = DEFAULT_STATUS_TIMEOUT
    elif (isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool)
          and 1 <= raw_timeout <= 120 and math.isfinite(raw_timeout)):
        timeout = float(raw_timeout)
    else:
        raise ValueError("Invalid status timeout")
    return {"include_billing": include_billing, "timeout": timeout}


def validate_web_fetch_url(raw_url):
    """Validate a public http(s):// web fetch URL without echoing it in errors."""
    if not isinstance(raw_url, str):
        raise ValueError("Invalid web fetch URL")
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in raw_url):
        raise ValueError("Invalid web fetch URL")
    url = raw_url.strip()
    if not url or len(url) > 2048 or _WS_OR_CTRL_RE.search(url):
        raise ValueError("Invalid web fetch URL")
    try:
        parsed = urlsplit(url)
    except ValueError:
        raise ValueError("Invalid web fetch URL") from None
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Invalid web fetch URL")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Invalid web fetch URL")
    try:
        _ = parsed.port
    except ValueError:
        raise ValueError("Invalid web fetch URL") from None
    hostname = parsed.hostname
    if not hostname or "%" in hostname:
        raise ValueError("Invalid web fetch URL")
    host_cmp = hostname.lower().rstrip(".")
    if host_cmp == "localhost" or host_cmp.endswith(".localhost"):
        raise ValueError("Web fetch URL host is not allowed")
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        if _is_numeric_host_literal(host_cmp):
            raise ValueError("Web fetch URL host is not allowed") from None
        addr = None
    if addr is not None:
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        if (not addr.is_global or addr.is_loopback or addr.is_private or addr.is_link_local
                or addr.is_multicast or addr.is_reserved or addr.is_unspecified):
            raise ValueError("Web fetch URL host is not allowed")
    return url


def validate_web_fetch_params(params):
    """Validate hermes/v1/web_fetch request params without echoing untrusted URLs."""
    if not isinstance(params, dict):
        raise ValueError("Invalid web fetch request parameters")
    raw_urls = params.get("urls")
    if not isinstance(raw_urls, list) or not (1 <= len(raw_urls) <= MAX_WEB_FETCH_URLS):
        raise ValueError("Invalid web fetch request parameters")
    validated_urls = [validate_web_fetch_url(u) for u in raw_urls]
    raw_max = params.get("maxChars")
    if raw_max is None:
        max_chars = DEFAULT_WEB_FETCH_MAX_CHARS
    elif isinstance(raw_max, int) and not isinstance(raw_max, bool) and 100 <= raw_max <= MAX_WEB_FETCH_MAX_CHARS:
        max_chars = raw_max
    else:
        raise ValueError("Invalid web fetch maxChars")
    raw_timeout = params.get("timeout")
    if raw_timeout is None:
        timeout = DEFAULT_WEB_FETCH_TIMEOUT
    elif (isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool)
          and 1 <= raw_timeout <= 120 and math.isfinite(raw_timeout)):
        timeout = float(raw_timeout)
    else:
        raise ValueError("Invalid web fetch timeout")
    return {"urls": validated_urls, "max_chars": max_chars, "timeout": timeout}


def _extract_markdown_title(content):
    """Extract sanitized leading '# Heading' line (skipping Vibe's untrusted wrapper line if present)."""
    if not isinstance(content, str):
        return ""
    skipped_wrapper = False
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not skipped_wrapper and stripped.startswith("<untrusted_web_content ") and stripped.endswith(">"):
            skipped_wrapper = True
            continue
        match = _MD_H1_RE.match(stripped)
        if not match:
            return ""
        cleaned = "".join(" " if unicodedata.category(ch) in {"Cc", "Cf"} else ch for ch in match.group(1))
        cleaned = " ".join(cleaned.split())
        return cleaned[:200]
    return ""


def _format_web_fetch_error(raw_msg):
    """Map Vibe WebFetchError text to origin HTTP status or sanitized error without host/DNS leaks."""
    text = raw_msg if isinstance(raw_msg, str) else ""
    lowered = text.lower()
    if "proxy error" in lowered:
        return "Web fetch network error"
    if "request timed out" in lowered:
        return "Web fetch timed out"
    if "redirect target rejected:" in lowered:
        return "Web fetch URL host is not allowed"
    match = _ORIGIN_HTTP_STATUS_RE.search(text)
    if match is not None:
        return f"HTTP {match.group(1)} from origin"
    if any(marker in lowered for marker in _WEB_FETCH_BLOCKED_MARKERS):
        return "Web fetch URL host is not allowed"
    return _sanitize_error_text(text) or "Web fetch failed"


def make_extras_handlers(deps):
    """Return (run_web_search_rpc, process_ocr_rpc, vibe_status_rpc, run_web_fetch_rpc)."""
    adapters = deps["adapters"]
    attr_fn = deps["attr_fn"]
    get_timeout = deps["get_timeout"]
    invalid_exc = deps["invalid_exc"]
    request_error = deps["request_error"]
    runtime_error = deps["runtime_error"]
    httpx2_mod = deps["httpx2"]
    pydantic_mod = deps["pydantic"]
    provider_auth_required = deps["provider_auth_required"]
    build_ssl_context = deps["build_ssl_context"]
    web_search_instructions = deps["web_search_instructions"]
    web_search_error = deps["web_search_error"]
    parse_web_search_response = deps["parse_web_search_response"]
    web_fetch_args = deps["web_fetch_args"]
    web_fetch_error = deps["web_fetch_error"]
    resolved_web_fetch_config = deps["resolved_web_fetch_config"]
    run_web_fetch = deps["run_web_fetch"]
    subscription_result = deps["subscription_result"]
    budget_result = deps["budget_result"]
    run_mistral_http = deps["run_mistral_http"]
    run_mistral_sdk = deps["run_mistral_sdk"]

    async def run_web_search_rpc(agent, params):
        try:
            req = validate_web_search_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None

        async def call_search(http_client, headers, session, config):
            cfg_model = _safe_chain(
                session, "app_server", "resources", "config", "current", "tools", "web_search", "model")
            fallback_model = (
                cfg_model if isinstance(cfg_model, str) and _AUDIO_ID_RE.fullmatch(cfg_model)
                else DEFAULT_WEB_SEARCH_MODEL
            )
            model = req["model"] or fallback_model
            url = f"{platform_server_url(config)}/v1/conversations"
            payload = {
                "model": model,
                "instructions": web_search_instructions,
                "tools": [{"type": "web_search"}],
                "inputs": req["query"],
                "store": False,
            }
            response = await http_client.post(url, json=payload, headers=headers)
            status = response.status_code
            if status == 401:
                raise _Unauthorized401()
            if not (200 <= status < 300):
                raw_text = getattr(response, "text", None)
                info = _failure(
                    status, raw_text if isinstance(raw_text, str) else "",
                    sanitize=lambda v: _sanitize_error_text(v, (req["query"],)),
                )
                raise request_error.internal_error({"details": "Mistral API error", "backend": info})
            try:
                body = response.json()
            except (ValueError, RecursionError):
                raise invalid_exc("Mistral web search returned an unusable response") from None
            try:
                result = parse_web_search_response(body, query=req["query"])
            except web_search_error:
                raise invalid_exc("Mistral web search returned an unusable response") from None
            return {
                "query": result.query,
                "answer": result.answer,
                "sources": [{"title": s.title, "url": s.url} for s in result.sources[:req["limit"]]],
                "model": model,
            }

        return await run_mistral_http(
            agent, params, req["timeout"], call_search,
            backend_error="Hermes web search requires Vibe's Mistral backend",
            timeout_label="web search",
        )

    async def process_ocr_rpc(agent, params):
        try:
            req = validate_ocr_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None

        async def call_ocr(client, headers, session, config):
            model = req["model"] or DEFAULT_OCR_MODEL
            if req["document_base64"] is not None:
                data_uri = f"data:{req['mime_type']};base64,{req['document_base64']}"
                if req["is_image"]:
                    document = {"type": "image_url", "image_url": data_uri}
                else:
                    document = {"type": "document_url", "document_url": data_uri}
                    if req["file_name"]:
                        document["document_name"] = req["file_name"]
            else:
                if req["is_image"]:
                    document = {"type": "image_url", "image_url": req["document_url"]}
                else:
                    document = {"type": "document_url", "document_url": req["document_url"]}
            kwargs = {
                "model": model,
                "document": document,
                "include_image_base64": False,
            }
            if req["pages"] is not None:
                kwargs["pages"] = req["pages"]
            if req["table_format"] is not None:
                kwargs["table_format"] = req["table_format"]
            if req["extract_header"]:
                kwargs["extract_header"] = True
            if req["extract_footer"]:
                kwargs["extract_footer"] = True
            response = await client.ocr.process_async(
                **kwargs,
                http_headers=headers,
                timeout_ms=int(req["timeout"] * 1000),
            )
            raw_pages = getattr(response, "pages", None)
            if not isinstance(raw_pages, list):
                raise RuntimeError("Invalid OCR response")
            pages = []
            for fallback_idx, page in enumerate(raw_pages):
                idx = getattr(page, "index", None)
                if not (isinstance(idx, int) and not isinstance(idx, bool)):
                    idx = fallback_idx
                md = getattr(page, "markdown", None)
                if not isinstance(md, str):
                    raise RuntimeError("Invalid OCR page response")
                hdr = getattr(page, "header", None)
                ftr = getattr(page, "footer", None)
                pages.append({
                    "index": idx,
                    "markdown": md,
                    "header": hdr if isinstance(hdr, str) else None,
                    "footer": ftr if isinstance(ftr, str) else None,
                })
            if not pages:
                joined = ""
            elif len(pages) == 1:
                joined = pages[0]["markdown"]
            else:
                joined = "\n\n".join(f"<!-- page {p['index']} -->\n\n{p['markdown']}" for p in pages)
            resp_model = getattr(response, "model", None)
            usage = getattr(response, "usage_info", None)
            pp = getattr(usage, "pages_processed", None)
            return {
                "model": resp_model if isinstance(resp_model, str) and resp_model else model,
                "pageCount": len(pages),
                "pages": pages,
                "markdown": joined,
                "pagesProcessed": pp if isinstance(pp, int) and not isinstance(pp, bool) else None,
            }

        ocr_secrets = tuple(s for s in (req["document_url"], req["file_name"]) if s)
        return await run_mistral_sdk(
            agent, params, req["timeout"], call_ocr,
            server_url_fn=lambda cfg, sess: platform_server_url(cfg),
            backend_error="Hermes OCR requires Vibe's Mistral backend",
            timeout_label="OCR",
            sanitize_secrets=ocr_secrets,
            static_401=True,
        )

    async def vibe_status_rpc(agent, params):
        try:
            req = validate_status_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None
        session, config = _resolve_adapter_config(
            agent, params, adapters=adapters, attr_fn=attr_fn,
            invalid_exc=invalid_exc, runtime_error=runtime_error, backend_error=None,
        )
        try:
            vibe_version = importlib.metadata.version("mistral-vibe")
        except importlib.metadata.PackageNotFoundError:
            vibe_version = "unknown"
        backend = getattr(config, "backend", None)
        backend_str = backend if isinstance(backend, str) else None
        active_model = getattr(config, "active_model_alias", None)
        active_model_str = active_model if isinstance(active_model, str) else None
        models_list = _safe_chain(session, "app_server", "resources", "config", "current", "models")
        models_count = 0
        if isinstance(models_list, (list, tuple)):
            for entry in models_list:
                if getattr(entry, "requires", None) is not None:
                    continue
                alias = getattr(entry, "alias", None)
                if isinstance(alias, str) and alias:
                    models_count += 1
        server_url = platform_server_url(config)
        base = {
            "vibeVersion": vibe_version,
            "backend": backend_str,
            "activeModel": active_model_str,
            "modelsCount": models_count,
            "endpointHost": _endpoint_host(server_url),
        }

        def signed_out(reason):
            return {
                **base,
                "signedIn": False,
                "authReason": _cut(reason),
                "billingAvailable": False,
                "subscription": None,
                "budget": None,
            }

        if not req["include_billing"] or backend_str != "mistral":
            credentials = attr_fn(config, "credentials")
            try:
                async with get_timeout()(req["timeout"]) as watchdog:
                    credential = await attr_fn(credentials, "resolve")()
            except TimeoutError as exc:
                if not watchdog.expired():
                    raise
                error = invalid_exc(f"Mistral Vibe sent no status response for {req['timeout']:g} seconds")
                error.data = {"timeout": "total", "seconds": req["timeout"]}
                raise error from exc
            if isinstance(credential, provider_auth_required):
                return signed_out(getattr(credential, "reason", None))
            return {
                **base,
                "signedIn": True,
                "authReason": None,
                "billingAvailable": False,
                "subscription": None,
                "budget": None,
            }

        async def call_billing(http_client, headers, sess, cfg):
            async def fetch_endpoint(path):
                try:
                    resp = await http_client.get(f"{server_url}{path}", headers=headers)
                except httpx2_mod.TransportError:
                    return None, False
                if resp.status_code == 401:
                    return None, True
                if not (200 <= resp.status_code < 300):
                    return None, False
                try:
                    return resp.json(), False
                except (ValueError, RecursionError):
                    return None, False

            (sub_body, sub_401), (bud_body, bud_401) = await asyncio.gather(
                fetch_endpoint("/v1/billing/subscription"),
                fetch_endpoint("/v1/billing/budget"),
            )
            if sub_401 or bud_401:
                raise _Unauthorized401()

            subscription = None
            if sub_body is not None:
                try:
                    sub = subscription_result.model_validate(sub_body)
                    subscription = {
                        "planName": sub.plan_name,
                        "vibePaygEnabled": sub.vibe_payg_enabled,
                    }
                except pydantic_mod.ValidationError:
                    subscription = None

            budget = None
            if bud_body is not None:
                try:
                    budget_res = budget_result.model_validate(bud_body)
                    det = budget_res.vibe_budget
                    if det is not None:
                        pct = float(det.usage_percentage)
                        if math.isfinite(pct):
                            windows = []
                            for w in det.windows:
                                wpct = float(w.usage_percentage)
                                if math.isfinite(wpct):
                                    windows.append({
                                        "name": w.name,
                                        "usagePercentage": wpct,
                                        "resetsAt": w.resets_at,
                                    })
                            budget = {
                                "hasAllowance": det.has_allowance,
                                "usagePercentage": pct,
                                "resetAt": det.reset_at,
                                "paygEnabled": det.payg_enabled,
                                "windows": windows,
                            }
                except pydantic_mod.ValidationError:
                    budget = None

            return {
                **base,
                "signedIn": True,
                "authReason": None,
                "billingAvailable": bool(subscription is not None or budget is not None),
                "subscription": subscription,
                "budget": budget,
            }

        return await run_mistral_http(
            agent, params, req["timeout"], call_billing,
            backend_error=None,
            timeout_label="status",
            auth_required_fn=lambda required: signed_out(getattr(required, "reason", None)),
            unauthorized_fn=lambda: signed_out("http_unauthorized"),
        )

    async def run_web_fetch_rpc(agent, params):
        try:
            req = validate_web_fetch_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None
        attr_fn(agent, "_get_session")(params.get("sessionId"))
        fetch_cfg = resolved_web_fetch_config({
            "allow_loopback": False,
            "private_hosts": [],
            "allowed_ports": [80, 443],
            "timeout_seconds": max(1, min(120, int(req["timeout"]))),
        })
        ssl_ctx = build_ssl_context(include_client_cert=False)
        sem = asyncio.Semaphore(4)
        results_by_idx = {}

        async def fetch_one(idx, url):
            async with sem:
                try:
                    res = await run_web_fetch(
                        web_fetch_args(url=url, timeout=fetch_cfg.timeout_seconds),
                        config=fetch_cfg,
                        ssl_context=ssl_ctx,
                    )
                except web_fetch_error as exc:
                    results_by_idx[idx] = {
                        "url": url,
                        "title": "",
                        "content": "",
                        "error": _format_web_fetch_error(str(exc)),
                    }
                    return
                except httpx2_mod.TransportError:
                    results_by_idx[idx] = {
                        "url": url,
                        "title": "",
                        "content": "",
                        "error": "Web fetch network error",
                    }
                    return
                except TimeoutError:
                    results_by_idx[idx] = {
                        "url": url,
                        "title": "",
                        "content": "",
                        "error": "Web fetch timed out",
                    }
                    return
                raw_content = getattr(res, "content", None)
                content_str = raw_content if isinstance(raw_content, str) else ""
                content_type = str(getattr(res, "content_type", "") or "").lower()
                title = (
                    _extract_markdown_title(content_str)
                    if ("html" in content_type or "markdown" in content_type)
                    else ""
                )
                results_by_idx[idx] = {
                    "url": url,
                    "title": title,
                    "content": content_str[:req["max_chars"]],
                }

        try:
            async with get_timeout()(req["timeout"]):
                await asyncio.gather(*(fetch_one(i, u) for i, u in enumerate(req["urls"])))
        except TimeoutError:
            pass

        results = [
            results_by_idx.get(
                i,
                {"url": u, "title": "", "content": "", "error": "Web fetch timed out"},
            )
            for i, u in enumerate(req["urls"])
        ]
        return {"results": results}

    return run_web_search_rpc, process_ocr_rpc, vibe_status_rpc, run_web_fetch_rpc
