"""Standalone Hermes extras plugin (web search, OCR, and Vibe status/quota via local Vibe ACP)."""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import unicodedata
from urllib.parse import urlsplit

from agent.web_search_provider import WebSearchProvider


def _load_sibling(name):
    spec = importlib.util.spec_from_file_location(f"{__name__}.{name}", Path(__file__).with_name(f"{name}.py"))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Mistral ACP extras component: {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_extras = _load_sibling("acp_extras")

_LOCAL_PROFILE_ERROR = "Mistral Vibe extras are available only in the local launch profile"
_NOT_STARTED_ERROR = (
    "Mistral Vibe could not start. Run vibe-acp-local --doctor to diagnose the installation."
)
_VIBE_STATUS_USAGE = "Usage: /vibe-status [quota|models|doctor]"
_HTTP_ERROR_MESSAGES = {
    401: "Mistral Vibe sign-in required (HTTP 401)",
    402: "Mistral API budget exhausted (HTTP 402)",
    429: "Mistral API rate limit exceeded (HTTP 429)",
}
_SAFE_VALUE_ERRORS = frozenset({
    "Invalid web search model",
    "Invalid OCR model",
    "Invalid extras timeout",
    "Invalid web search timeout",
    "Invalid OCR timeout",
    "Invalid status timeout",
    "Invalid models timeout",
    "Invalid doctor timeout",
    "Invalid OCR document URL",
    "OCR document URL must use https",
    "OCR document URL must not include credentials",
    "OCR document URL host is not allowed",
    "Invalid OCR pages parameter",
    "Invalid web search query",
    "Web search query must not be empty",
    "Web search query exceeds maximum length",
    "Invalid web search limit",
    "Provide either document_bytes or document_url, not both",
    "Either document_bytes or document_url is required",
    "Invalid OCR document data",
    "OCR document data is empty",
    "OCR document exceeds maximum size",
    "OCR mime_type is required",
    "Unsupported OCR document media type",
    "OCR document data exceeds maximum size",
    "Invalid OCR is_image flag",
    "Invalid OCR table format",
    "Invalid OCR extract_header flag",
    "Invalid OCR extract_footer flag",
    "Invalid include_billing flag",
    "Invalid web fetch request parameters",
    "Invalid web fetch URL",
    "Web fetch URL host is not allowed",
    "Invalid web fetch maxChars",
    "Invalid web fetch timeout",
})
_EXTENSION_MIME_MAP = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})

MISTRAL_OCR_SCHEMA = {
    "name": "mistral_ocr",
    "description": (
        "Extract clean Markdown, tables, headers, and footers from PDFs and images "
        "using Mistral OCR via the local Vibe session."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Local path to a PDF or image (png, jpeg, webp, gif), up to 25 MiB.",
            },
            "url": {
                "type": "string",
                "description": "Public https:// URL of a PDF or image (mutually exclusive with file_path).",
            },
            "pages": {
                "type": "string",
                "description": 'Optional page selection (e.g. "0,2-4").',
            },
            "table_format": {
                "type": "string",
                "enum": ["markdown", "html"],
                "description": "Optional table format.",
            },
            "extract_header": {
                "type": "boolean",
                "description": "Extract page headers.",
            },
            "extract_footer": {
                "type": "boolean",
                "description": "Extract page footers.",
            },
            "model": {
                "type": "string",
                "description": "Optional Mistral OCR model override (default mistral-ocr-latest).",
            },
        },
        "additionalProperties": False,
    },
}


def _is_available():
    try:
        return bool(_extras.pool_home() is not None and _extras.resolve_launcher() is not None)
    except Exception:
        return False


def _format_exception(exc, action):
    if isinstance(exc, _extras.ExtrasNotStarted):
        return _NOT_STARTED_ERROR
    if isinstance(exc, _extras.ExtrasBackendError):
        return _HTTP_ERROR_MESSAGES.get(exc.status_code, f"Mistral API error (HTTP {exc.status_code})")
    if isinstance(exc, _extras.ExtrasConnectionError):
        return "Mistral Vibe network error"
    if isinstance(exc, TimeoutError):
        return "Mistral Vibe request timed out"
    if isinstance(exc, ValueError):
        text = str(exc)
        if text in _SAFE_VALUE_ERRORS:
            return text
        return f"Mistral Vibe {action} failed (ValueError)"
    return f"Mistral Vibe {action} failed ({type(exc).__name__})"


def _ocr_error(error_message):
    return json.dumps({"success": False, "error": error_message}, ensure_ascii=False)


def _detect_mime(path, data):
    """Detect supported OCR MIME type from magic bytes first, then safe file extension."""
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return _EXTENSION_MIME_MAP.get(path.suffix.lower())


class MistralACPWebSearchProvider(WebSearchProvider):
    """Mistral web search and extract backed by the local authenticated Mistral Vibe ACP session."""

    def __init__(self, *, search_enabled=True, extract_enabled=True):
        self._search_enabled = bool(search_enabled)
        self._extract_enabled = bool(extract_enabled)

    @property
    def name(self):
        return _extras.PROVIDER_NAME

    @property
    def display_name(self):
        return "Mistral Vibe ACP (Web Search)"

    def is_available(self):
        return _is_available()

    def supports_search(self):
        return self._search_enabled

    def supports_extract(self):
        return self._extract_enabled

    def is_keyless_available(self):
        return False

    def search(self, query, limit=5):
        try:
            if _extras.pool_home() is None:
                return {"success": False, "error": _LOCAL_PROFILE_ERROR}
            if not isinstance(query, str) or "\x00" in query:
                return {"success": False, "error": "Invalid web search query"}
            if not query.strip():
                return {"success": False, "error": "Web search query must not be empty"}
            if not (isinstance(limit, int) and not isinstance(limit, bool) and 1 <= limit <= 100):
                return {"success": False, "error": "Invalid web search limit"}
            clamped_limit = min(limit, _extras.MAX_WEB_SEARCH_LIMIT)
            result = _extras.call_web_search(query, limit=clamped_limit)
            return {
                "success": True,
                "data": {
                    "web": [
                        {"title": s["title"], "url": s["url"], "description": "", "position": i}
                        for i, s in enumerate(result["sources"], start=1)
                    ],
                    "answer": result["answer"],
                },
            }
        except Exception as exc:
            return {"success": False, "error": _format_exception(exc, "web search")}

    def extract(self, urls, **kwargs):
        if not isinstance(urls, list) or not urls:
            return []
        if _extras.pool_home() is None:
            return [
                {"url": u if isinstance(u, str) else "", "title": "", "content": "", "error": _LOCAL_PROFILE_ERROR}
                for u in urls
            ]
        raw_max = kwargs.get("max_chars")
        if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max >= 100:
            max_chars = min(raw_max, _extras.MAX_WEB_FETCH_MAX_CHARS)
        else:
            max_chars = _extras.DEFAULT_WEB_FETCH_MAX_CHARS

        out = [None] * len(urls)
        valid_items = []
        for idx, raw_url in enumerate(urls):
            safe_u = raw_url if isinstance(raw_url, str) else ""
            try:
                clean_u = _extras.validate_web_fetch_url(raw_url)
            except ValueError as exc:
                out[idx] = {
                    "url": safe_u,
                    "title": "",
                    "content": "",
                    "error": _format_exception(exc, "web fetch"),
                }
                continue
            valid_items.append((idx, clean_u))

        chunk_size = _extras.MAX_WEB_FETCH_URLS
        for start in range(0, len(valid_items), chunk_size):
            chunk = valid_items[start:start + chunk_size]
            chunk_urls = [u for _, u in chunk]
            try:
                fetched = _extras.call_web_fetch(chunk_urls, max_chars=max_chars)
            except Exception as exc:
                err = _format_exception(exc, "web fetch")
                for idx, u in chunk:
                    out[idx] = {"url": u, "title": "", "content": "", "error": err}
                continue
            for pos, (idx, u) in enumerate(chunk):
                entry = fetched[pos] if pos < len(fetched) and isinstance(fetched[pos], dict) else None
                if entry is None:
                    out[idx] = {"url": u, "title": "", "content": "", "error": "Mistral Vibe web fetch failed"}
                    continue
                err = entry.get("error")
                item_url = entry.get("url") if isinstance(entry.get("url"), str) and entry.get("url") else u
                if isinstance(err, str) and err:
                    out[idx] = {"url": item_url, "title": "", "content": "", "error": err}
                else:
                    content = entry.get("content") if isinstance(entry.get("content"), str) else ""
                    title = entry.get("title") if isinstance(entry.get("title"), str) else ""
                    out[idx] = {
                        "url": item_url,
                        "title": title,
                        "content": content,
                        "raw_content": content,
                        "metadata": {"sourceURL": item_url, "title": title},
                    }
        return out


def _handle_mistral_ocr(args, **kwargs):
    try:
        if _extras.pool_home() is None:
            return _ocr_error(_LOCAL_PROFILE_ERROR)
        if not isinstance(args, dict):
            return _ocr_error("Invalid OCR arguments")
        file_path = args.get("file_path")
        url = args.get("url")
        has_file = file_path is not None and (not isinstance(file_path, str) or bool(file_path.strip()))
        has_url = url is not None and (not isinstance(url, str) or bool(url.strip()))
        if has_file and has_url:
            return _ocr_error("Provide either file_path or url, not both")
        if not has_file and not has_url:
            return _ocr_error("Either file_path or url is required")

        common_kwargs = {
            "pages": args.get("pages"),
            "table_format": args.get("table_format"),
            "extract_header": args.get("extract_header", False),
            "extract_footer": args.get("extract_footer", False),
            "model": args.get("model"),
        }

        if has_file:
            if not isinstance(file_path, (str, os.PathLike)):
                return _ocr_error("Invalid OCR file path")
            path = Path(os.fspath(file_path))
            try:
                from agent.file_safety import get_read_block_error
            except ImportError:
                get_read_block_error = None
            if get_read_block_error is not None and get_read_block_error(str(path)):
                return _ocr_error("Access to OCR file path is denied")
            if not path.is_file():
                return _ocr_error("OCR file not found")
            size = path.stat().st_size
            if size <= 0:
                return _ocr_error("OCR file is empty")
            if size > _extras.MAX_OCR_DOCUMENT_BYTES:
                return _ocr_error("OCR document exceeds maximum size")
            with open(path, "rb") as handle:
                data = handle.read(_extras.MAX_OCR_DOCUMENT_BYTES + 1)
            if not data:
                return _ocr_error("OCR file is empty")
            if len(data) > _extras.MAX_OCR_DOCUMENT_BYTES:
                return _ocr_error("OCR document exceeds maximum size")
            mime = _detect_mime(path, data)
            if mime is None:
                return _ocr_error("Unsupported OCR document media type")
            result = _extras.call_ocr(
                document_bytes=data,
                mime_type=mime,
                file_name=path.name,
                **common_kwargs,
            )
        else:
            if not isinstance(url, str):
                return _ocr_error("Invalid OCR document URL")
            try:
                url_ext = Path(urlsplit(url.strip()).path).suffix.lower()
            except ValueError:
                return _ocr_error("Invalid OCR document URL")
            is_image = url_ext in _IMAGE_EXTENSIONS
            result = _extras.call_ocr(
                document_url=url,
                is_image=is_image,
                **common_kwargs,
            )

        return json.dumps(
            {
                "success": True,
                "model": result["model"],
                "page_count": result["pageCount"],
                "pages_processed": result["pagesProcessed"],
                "pages": result["pages"],
                "markdown": result["markdown"],
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return _ocr_error(_format_exception(exc, "OCR"))


def _finite_number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _single_line(value):
    if not isinstance(value, str):
        return None
    cleaned = "".join(" " if unicodedata.category(ch) in {"Cc", "Cf"} else ch for ch in value)
    cleaned = " ".join(cleaned.split())
    return cleaned if cleaned else None


def _sanitize_status_payload(payload):
    if not isinstance(payload, dict):
        payload = {}
    raw_sub = payload.get("subscription")
    subscription = None
    if isinstance(raw_sub, dict):
        subscription = {
            "planName": _single_line(raw_sub.get("planName")),
            "vibePaygEnabled": raw_sub["vibePaygEnabled"] if isinstance(raw_sub.get("vibePaygEnabled"), bool) else None,
        }
    raw_budget = payload.get("budget")
    budget = None
    if isinstance(raw_budget, dict):
        windows = []
        raw_windows = raw_budget.get("windows")
        if isinstance(raw_windows, list):
            for item in raw_windows:
                if not isinstance(item, dict):
                    continue
                wpct = _finite_number(item.get("usagePercentage"))
                if wpct is None:
                    continue
                windows.append({
                    "name": _single_line(item.get("name")),
                    "usagePercentage": wpct,
                    "resetsAt": _single_line(item.get("resetsAt")),
                })
        budget = {
            "hasAllowance": raw_budget["hasAllowance"] if isinstance(raw_budget.get("hasAllowance"), bool) else None,
            "usagePercentage": _finite_number(raw_budget.get("usagePercentage")),
            "resetAt": _single_line(raw_budget.get("resetAt")),
            "paygEnabled": raw_budget["paygEnabled"] if isinstance(raw_budget.get("paygEnabled"), bool) else None,
            "windows": windows,
        }
    models_count = payload.get("modelsCount")
    return {
        "vibeVersion": _single_line(payload.get("vibeVersion")) or "unknown",
        "backend": _single_line(payload.get("backend")),
        "activeModel": _single_line(payload.get("activeModel")),
        "modelsCount": (
            models_count
            if isinstance(models_count, int) and not isinstance(models_count, bool) and models_count >= 0
            else 0
        ),
        "endpointHost": _single_line(payload.get("endpointHost")),
        "signedIn": payload.get("signedIn") is True,
        "authReason": _single_line(payload.get("authReason")),
        "billingAvailable": payload.get("billingAvailable") is True,
        "subscription": subscription,
        "budget": budget,
    }


def _payg_label(enabled):
    if enabled is True:
        return "enabled"
    if enabled is False:
        return "disabled"
    return None


def format_status_report(payload):
    """Render an allowlisted Mistral Vibe status/quota report with zero credential fields."""
    info = _sanitize_status_payload(payload)
    lines = ["Mistral Vibe status", f"- Version: {info['vibeVersion']}"]
    if info["backend"]:
        lines.append(f"- Backend: {info['backend']}")
    if info["activeModel"]:
        lines.append(f"- Active model: {info['activeModel']}")
    lines.append(f"- Models: {info['modelsCount']}")
    if info["endpointHost"]:
        lines.append(f"- Endpoint: {info['endpointHost']}")

    if info["signedIn"]:
        lines.append("- Auth: Signed in")
    else:
        reason = info["authReason"]
        lines.append(f"- Auth: Not signed in ({reason})" if reason else "- Auth: Not signed in")
        lines.append("Run vibe-acp-local --sign-in to authenticate.")

    sub = info["subscription"]
    if isinstance(sub, dict):
        plan_name = sub.get("planName")
        sub_payg = _payg_label(sub.get("vibePaygEnabled"))
        if plan_name and sub_payg is not None:
            lines.append(f"- Plan: {plan_name} (PAYG: {sub_payg})")
        elif plan_name:
            lines.append(f"- Plan: {plan_name}")
        elif sub_payg is not None:
            lines.append(f"- PAYG: {sub_payg}")

    if info["signedIn"]:
        budget = info["budget"]
        if not info["billingAvailable"]:
            lines.append("- Budget: Billing unavailable (skipped or not permitted).")
        elif not isinstance(budget, dict):
            lines.append("- Budget: No allowance reported.")
        else:
            budget_payg = _payg_label(budget.get("paygEnabled"))
            pct = budget.get("usagePercentage")
            if budget.get("hasAllowance") is False:
                suffix = f" (PAYG: {budget_payg})" if budget_payg is not None else ""
                lines.append(f"- Budget: No allowance{suffix}")
            elif pct is not None:
                details = []
                if budget.get("resetAt"):
                    details.append(f"resets {budget['resetAt']}")
                if budget_payg is not None:
                    details.append(f"PAYG: {budget_payg}")
                suffix = f" ({'; '.join(details)})" if details else ""
                lines.append(f"- Budget: {pct:.1f}% used{suffix}")
            else:
                suffix = f" (PAYG: {budget_payg})" if budget_payg is not None else ""
                label = "No usage reported" if budget.get("hasAllowance") is True else "No allowance reported"
                lines.append(f"- Budget: {label}{suffix}")

            for item in budget.get("windows") or []:
                window_name = item.get("name") or "window"
                wpct = item.get("usagePercentage")
                resets_at = item.get("resetsAt")
                suffix = f" (resets {resets_at})" if resets_at else ""
                lines.append(f"- Window ({window_name}): {wpct:.1f}% used{suffix}")

    return "\n".join(lines)


def _sanitize_models_payload(models):
    if not isinstance(models, list):
        return []
    cleaned = []
    for entry in models:
        if not isinstance(entry, dict):
            continue
        model_id = _single_line(entry.get("id"))
        if not model_id:
            continue
        ctx = entry.get("contextLength")
        cleaned.append({
            "id": model_id,
            "contextLength": ctx if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0 else None,
            "supportsImages": entry.get("supportsImages") is True,
        })
    return cleaned


def format_models_report(models):
    """Render a concise list of Vibe models with context windows and vision badge."""
    cleaned = _sanitize_models_payload(models)
    if not cleaned:
        return "No models reported."
    lines = ["Mistral Vibe models"]
    for entry in cleaned:
        parts = [f"- {entry['id']}"]
        if entry["contextLength"] is not None:
            parts.append(f"({entry['contextLength']} ctx)")
        if entry["supportsImages"]:
            parts.append("[images]")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def _handle_vibe_status_slash(raw_args="", **kwargs):
    action = "status"
    try:
        if _extras.pool_home() is None:
            return _LOCAL_PROFILE_ERROR
        if raw_args is None:
            sub = ""
        elif isinstance(raw_args, str):
            sub = raw_args.strip().lower()
        else:
            return _VIBE_STATUS_USAGE

        if sub in ("", "quota", "status"):
            action = "status"
            return format_status_report(_extras.call_status(include_billing=True))
        if sub == "models":
            action = "models"
            return format_models_report(_extras.call_models())
        if sub == "doctor":
            action = "doctor"
            code, output = _extras.run_doctor()
            header = f"Mistral Vibe doctor exited with status {code}"
            return f"{header}\n{output}" if output else header
        return _VIBE_STATUS_USAGE
    except Exception as exc:
        return _format_exception(exc, action)


def _setup_vibe_status_cli(parser):
    parser.add_argument("--json", action="store_true", help="Output result as JSON.")
    parser.add_argument("--no-billing", action="store_true", help="Skip billing and quota queries.")
    parser.add_argument("--models", action="store_true", help="List available Mistral Vibe models.")
    parser.add_argument("--doctor", action="store_true", help="Run vibe-acp-local --doctor.")


def _run_vibe_status_cli(args):
    action = "status"
    try:
        if _extras.pool_home() is None:
            sys.stderr.write(_LOCAL_PROFILE_ERROR + "\n")
            return 1
        as_json = bool(getattr(args, "json", False))
        if bool(getattr(args, "doctor", False)):
            action = "doctor"
            code, output = _extras.run_doctor()
            safe_code = int(code) if isinstance(code, int) and not isinstance(code, bool) else 1
            if as_json:
                sys.stdout.write(json.dumps({"exitCode": safe_code, "output": output}, ensure_ascii=False) + "\n")
            else:
                header = f"Mistral Vibe doctor exited with status {safe_code}"
                text = f"{header}\n{output}" if output else header
                sys.stdout.write(text.rstrip("\n") + "\n")
            return safe_code
        if bool(getattr(args, "models", False)):
            action = "models"
            models = _sanitize_models_payload(_extras.call_models())
            if as_json:
                sys.stdout.write(json.dumps({"models": models}, ensure_ascii=False) + "\n")
            else:
                sys.stdout.write(format_models_report(models) + "\n")
            return 0
        include_billing = not bool(getattr(args, "no_billing", False))
        status = _sanitize_status_payload(_extras.call_status(include_billing=include_billing))
        if as_json:
            sys.stdout.write(json.dumps(status, ensure_ascii=False) + "\n")
        else:
            sys.stdout.write(format_status_report(status) + "\n")
        return 0
    except Exception as exc:
        sys.stderr.write(_format_exception(exc, action) + "\n")
        return 1


def _config_enabled(ctx, key):
    value = ctx.get_config(key, True)
    if value is None:
        return True
    return bool(value)


def register(ctx):
    search_on = _config_enabled(ctx, "enable_web_search")
    extract_on = _config_enabled(ctx, "enable_web_extract")
    if search_on or extract_on:
        ctx.register_web_search_provider(
            MistralACPWebSearchProvider(search_enabled=search_on, extract_enabled=extract_on)
        )
    if _config_enabled(ctx, "enable_ocr"):
        ctx.register_tool(
            name="mistral_ocr",
            toolset="mistral_ocr",
            schema=MISTRAL_OCR_SCHEMA,
            handler=_handle_mistral_ocr,
            check_fn=_is_available,
            requires_env=[],
            is_async=False,
            description=(
                "Extract clean Markdown, tables, headers, and footers from PDFs and images "
                "using Mistral OCR via the local Vibe session."
            ),
            emoji="📄",
        )
    if _config_enabled(ctx, "enable_status"):
        ctx.register_command(
            "vibe-status",
            handler=_handle_vibe_status_slash,
            description="Show Mistral Vibe sign-in, plan, quota usage, models, or run doctor.",
            args_hint="[quota|models|doctor]",
            argument_mode="options",
            busy_policy="dispatch",
        )
        ctx.register_cli_command(
            name="vibe-status",
            help="Show Mistral Vibe status, quota, models, or run doctor",
            setup_fn=_setup_vibe_status_cli,
            handler_fn=_run_vibe_status_cli,
        )
