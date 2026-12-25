#!/usr/bin/env python3
"""Render a declarative SHA-pinned hermes-pack.yaml for the mistral-acp suite."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_REPO = "M1n-74316D65/hermes-mistral-vibe"
PACK_NAME = "mistral-acp-suite"
PACK_VERSION = "2.0.0"
PACK_DESCRIPTION = (
    "Mistral Vibe ACP provider, Voxtral streaming voice, and web search/extract/OCR/status extras."
)

_EXACT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}\Z")
_OWNER_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\Z")
_YAML_UNSAFE_URL_CHARS = frozenset('"\'\\{}[],')
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _validate_commit(commit: str) -> str:
    if not isinstance(commit, str) or not _EXACT_SHA_RE.fullmatch(commit):
        raise ValueError(
            f"Invalid commit SHA {commit!r}: expected an exact 40-character hexadecimal commit SHA."
        )
    return commit.lower()


def _validate_repo(repo: str) -> str:
    if not isinstance(repo, str) or not repo:
        raise ValueError(f"Invalid repo {repo!r}: expected 'owner/repo' or a clean https git URL.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in repo):
        raise ValueError(f"Invalid repo {repo!r}: whitespace and control characters are not allowed.")
    if _OWNER_REPO_RE.fullmatch(repo):
        owner, name = repo.split("/", 1)
        if owner in {".", ".."} or name in {".", ".."}:
            raise ValueError(f"Invalid repo {repo!r}: '.' and '..' are not valid path segments.")
        return repo
    if repo.startswith("https://"):
        if any(ch in _YAML_UNSAFE_URL_CHARS for ch in repo):
            raise ValueError(f"Invalid repo URL {repo!r}: contains disallowed punctuation.")
        parsed = urlsplit(repo)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or "@" in parsed.netloc
            or parsed.query
            or parsed.fragment
            or not parsed.path.strip("/")
            or ":" in parsed.path
            or any(seg in {".", ".."} for seg in parsed.path.split("/"))
        ):
            raise ValueError(
                f"Invalid repo URL {repo!r}: expected a clean https git URL without userinfo, query, or fragment."
            )
        # Validate port if present (raises ValueError on non-numeric/out-of-range port).
        _ = parsed.port
        return repo
    raise ValueError(f"Invalid repo {repo!r}: expected 'owner/repo' or a clean https git URL.")


def _yaml_repo_scalar(repo: str) -> str:
    if repo.startswith("https://"):
        return json.dumps(repo)
    return repo


def render_pack(commit: str, repo: str = DEFAULT_REPO) -> str:
    """Return hermes-pack.yaml text pinning all three suite plugins to *commit*."""
    sha = _validate_commit(commit)
    clean_repo = _validate_repo(repo)
    repo_scalar = _yaml_repo_scalar(clean_repo)
    lines = [
        f"name: {PACK_NAME}",
        f"version: {json.dumps(PACK_VERSION)}",
        f"description: {json.dumps(PACK_DESCRIPTION)}",
        "plugins:",
        "  - name: mistral-acp",
        f"    repo: {repo_scalar}",
        f"    ref: {sha}",
        "  - name: mistral-acp-voice",
        f"    repo: {repo_scalar}",
        "    subdir: voice",
        f"    ref: {sha}",
        "  - name: mistral-acp-extras",
        f"    repo: {repo_scalar}",
        "    subdir: extras",
        f"    ref: {sha}",
        "config:",
        "  mistral-acp-voice:",
        "    enable_pcm_streaming: true",
        "    pcm_sample_rate: 24000",
        "    enable_realtime_stt: true",
        "  mistral-acp-extras:",
        "    enable_web_search: true",
        "    enable_web_extract: true",
        "    enable_ocr: true",
        "    enable_status: true",
    ]
    return "\n".join(lines) + "\n"


def _resolve_head_commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"Could not determine HEAD commit via git rev-parse HEAD: {detail}")
    return proc.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render a SHA-pinned hermes-pack.yaml for the mistral-acp plugin suite."
    )
    parser.add_argument(
        "--commit",
        default=None,
        help="Exact 40-character commit SHA to pin (defaults to git rev-parse HEAD).",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub owner/repo or clean https git URL (default: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output file path (writes to stdout when omitted).",
    )
    args = parser.parse_args(argv)

    try:
        commit = args.commit if args.commit is not None else _resolve_head_commit()
        rendered = render_pack(commit, repo=args.repo)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"render_pack: error: {exc}", file=sys.stderr)
        return 1

    if args.output:
        try:
            Path(args.output).write_text(rendered, encoding="utf-8")
        except OSError as exc:
            print(f"render_pack: error: could not write {args.output}: {exc}", file=sys.stderr)
            return 1
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
