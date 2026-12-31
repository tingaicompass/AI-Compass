#!/usr/bin/env python3
"""Enrich active AI-Compass projects lacking preview images via a three-tier pipeline.

Tier 1 (GitHub): Parse top real images from the default branch README (filtering badges,
shields, star charts, avatars, and tiny icons), validate reachability and content-type,
and fall back to ``https://opengraph.githubassets.com/1/<owner>/<repo>``.

Tier 2 (Non-GitHub): Extract ``og:image`` / ``twitter:image`` from official pages or top
real images from HuggingFace READMEs (with automatic default-branch detection). Direct
stable links <= 1.5 MB are hotlinked; hotlink-protected or oversized images can be resized
to <= 800px, <= 60 KB WebP in ``picture/projects/`` when ``--online-only`` is not set and
total directory size remains within ``--max-local-mb``.

Tier 3 (Offline manifest): Export remaining missing active entries via
``--export-missing-manifest`` and apply externally rendered local images via
``--apply-local-manifest`` (converted to <= 800px, <= 60 KB WebP with strict slug validation).

Orphan GC: Inspect or remove unreferenced local files under ``picture/projects/`` via
``--gc-orphans`` (dry-run by default; pass ``--apply`` to delete or ``--check`` for CI).

Writes idempotent ``<!-- ai-compass:cover start/end -->`` blocks into Markdown (always
preserving ``meta -> badge -> status-note -> cover`` ordering) and updates ``has_image``,
``image_url``, ``image_source``, and ``summary.with_image`` in
``content-meta/projects_index.json``.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime as dt
import hashlib
import html
import http.client
import io
import json
import os
import posixpath
import re
import shutil
import socket
import ssl
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional when only --online-only is used
    Image = None  # type: ignore[assignment]

try:
    import _markdown_contract as _mc
except ImportError:  # pragma: no cover - fallback when imported as package
    from tools import _markdown_contract as _mc  # type: ignore[no-redef]

try:
    import audit_projects_health as _aph
except ImportError:  # pragma: no cover - fallback when imported as package
    from tools import audit_projects_health as _aph  # type: ignore[no-redef]

try:
    import apply_project_annotations as _apa
except ImportError:  # pragma: no cover - fallback when imported as package
    from tools import apply_project_annotations as _apa  # type: ignore[no-redef]

DEFAULT_REPO_ROOT = _aph.DEFAULT_REPO_ROOT
DEFAULT_INDEX_PATH = _aph.DEFAULT_INDEX_PATH
LOCAL_MEDIA_REL_DIR = "picture/projects"
MAX_REMOTE_IMAGE_BYTES = int(1.5 * 1024 * 1024)
MIN_IMAGE_BYTES = 2048
MAX_DOWNLOAD_BYTES = 12 * 1024 * 1024
MAX_HTML_BYTES = 256 * 1024
MAX_IMAGE_WIDTH = 800
MAX_WEBP_BYTES = 60 * 1024
DEFAULT_MAX_LOCAL_MB = 50.0
EXISTING_IMAGE_DEFAULT_TIMEOUT = 8.0
EXISTING_IMAGE_GET_BYTES = 4096

SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,120}$")
LOCAL_MEDIA_REF_RE = re.compile(r"picture/projects/([A-Za-z0-9._-]+)")
GC_SKIP_DIRS = frozenset({".git", "site", "node_modules", ".audit-cache", "__pycache__"})

COVER_START_MARKER = _mc.COVER_START_MARKER
COVER_END_MARKER = _mc.COVER_END_MARKER
COVER_BLOCK_RE = _mc.COVER_BLOCK_RE
META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
ATTR_RE = re.compile(r"""([a-zA-Z0-9_:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""")
GITHUB_BLOB_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$",
    re.IGNORECASE,
)
GITHUB_ORG_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([A-Za-z0-9._-]+)/?(?:\?.*|#.*)?$",
    re.IGNORECASE,
)
LINKED_MD_IMAGE_RE = re.compile(
    r"\[!\[(?P<alt>[^\]]*)\]\((?P<url>[^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)\]\((?P<link>[^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)"
)
STOP_TITLE_TOKENS = frozenset(
    {
        "ai",
        "api",
        "app",
        "and",
        "chat",
        "curated",
        "dev",
        "for",
        "item",
        "llm",
        "mcp",
        "open",
        "oss",
        "source",
        "the",
        "tool",
        "weekly",
        "with",
    }
)

HttpRequestFn = Callable[..., tuple[int, dict[str, str], bytes]]


def _norm_headers(headers: dict[str, str] | None) -> dict[str, str]:
    if not headers:
        return {}
    return {str(k).lower(): str(v) for k, v in headers.items()}


def _parse_html_attrs(tag: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for m in ATTR_RE.finditer(tag):
        key = m.group(1).lower()
        val = (
            m.group(2)
            if m.group(2) is not None
            else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
        )
        attrs[key] = html.unescape(val.strip())
    return attrs


def extract_meta_og_images(html_text: str, page_url: str) -> list[str]:
    """Extract ordered og:image and twitter:image candidate URLs from HTML."""
    og_urls: list[str] = []
    twitter_urls: list[str] = []
    for m in META_TAG_RE.finditer(html_text):
        attrs = _parse_html_attrs(m.group(0))
        prop = attrs.get("property", "").lower()
        name = attrs.get("name", "").lower()
        content = attrs.get("content", "").strip()
        if not content:
            continue
        try:
            abs_url = urllib.parse.urljoin(page_url, content)
        except ValueError:
            continue
        if not abs_url.startswith(("http://", "https://")):
            continue
        if _aph.is_badge_or_noise_image(abs_url, ""):
            continue
        if prop in ("og:image", "og:image:secure_url") or name == "og:image":
            if abs_url not in og_urls:
                og_urls.append(abs_url)
        elif name in ("twitter:image", "twitter:image:src") or prop == "twitter:image":
            if abs_url not in twitter_urls:
                twitter_urls.append(abs_url)
    return og_urls + [u for u in twitter_urls if u not in og_urls]


def normalize_github_image_url(raw_url: str, owner_repo: str, branch: str, readme_dir: str) -> str:
    """Resolve relative or GitHub blob image links into raw.githubusercontent.com URLs."""
    url = html.unescape(raw_url.strip())
    if url.startswith(("http://", "https://")):
        bm = GITHUB_BLOB_RE.match(url)
        if bm:
            owner, repo, ref, path = bm.groups()
            clean_path = path.split("?", 1)[0].split("#", 1)[0]
            return f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{clean_path}"
        return url
    rel = url.split("?", 1)[0].split("#", 1)[0].lstrip("/")
    if url.startswith("/"):
        joined = posixpath.normpath(rel).lstrip("/")
    else:
        joined = posixpath.normpath(posixpath.join(readme_dir, rel)).lstrip("/")
    if joined.startswith("../"):
        joined = joined.replace("../", "")
    return f"https://raw.githubusercontent.com/{owner_repo}/{branch}/{joined}"


def extract_readme_image_candidates(
    readme_text: str,
    *,
    resolver: Callable[[str], str],
    max_lines: int = 120,
    max_candidates: int = 6,
) -> list[str]:
    """Extract top real (non-badge) image candidates from README Markdown/HTML."""
    head = "\n".join(readme_text.splitlines()[:max_lines])
    head = _mc.strip_fenced_code_blocks(head)
    raw_pairs: list[tuple[int, str, str]] = []

    for m in _aph.MD_IMAGE_RE.finditer(head):
        raw_pairs.append((m.start(), m.group("url").strip(), m.group("alt").strip()))
    for m in _aph.HTML_IMG_RE.finditer(head):
        attrs = _parse_html_attrs(m.group(0))
        src = attrs.get("src", "").strip()
        if src:
            raw_pairs.append((m.start(), src, attrs.get("alt", "").strip()))

    raw_pairs.sort(key=lambda item: item[0])
    results: list[str] = []
    seen: set[str] = set()
    for _, raw_url, alt in raw_pairs:
        resolved = resolver(raw_url)
        if not resolved.startswith(("http://", "https://")) or resolved in seen:
            continue
        if _aph.is_badge_or_noise_image(resolved, alt):
            continue
        seen.add(resolved)
        results.append(resolved)
        if len(results) >= max_candidates:
            break
    return results


def dir_size_bytes(directory: Path) -> int:
    """Return total byte size of all regular files inside directory."""
    if not directory.is_dir():
        return 0
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def convert_image_bytes_to_webp(
    raw_bytes: bytes,
    dest_path: Path,
    *,
    max_width: int = MAX_IMAGE_WIDTH,
    max_bytes: int = MAX_WEBP_BYTES,
) -> int:
    """Resize image bytes to <= max_width and save as WebP <= max_bytes.

    Raises ``ValueError`` (without writing to disk) if even the smallest/lowest-quality
    encoding still exceeds ``max_bytes``.
    """
    if Image is None:
        raise RuntimeError("Pillow is required to convert images to WebP")
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")

    with Image.open(io.BytesIO(raw_bytes)) as img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.mode else "RGB")
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            working = bg
        else:
            working = img.copy()

        width_steps = [min(working.width, max_width)]
        for w in (720, 640, 560, 480, 400, 360, 320):
            if w < width_steps[0]:
                width_steps.append(w)

        quality_steps = (82, 74, 66, 58, 50, 42, 34, 26, 20)
        best_size: int | None = None
        for target_w in width_steps:
            if target_w < working.width:
                target_h = max(1, int(round(working.height * (target_w / working.width))))
                resized = working.resize((target_w, target_h), Image.Resampling.LANCZOS)
            else:
                resized = working
            for q in quality_steps:
                buf = io.BytesIO()
                resized.save(buf, format="WEBP", quality=q, method=6)
                blob = buf.getvalue()
                if best_size is None or len(blob) < best_size:
                    best_size = len(blob)
                if len(blob) <= max_bytes:
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    dest_path.write_bytes(blob)
                    return len(blob)

        raise ValueError(
            f"Converted WebP exceeds max_bytes limit ({best_size or 0} > {max_bytes}) for {dest_path.name}"
        )


def convert_local_asset_to_webp(
    source_path: Path,
    dest_path: Path,
    *,
    max_width: int = MAX_IMAGE_WIDTH,
    max_bytes: int = MAX_WEBP_BYTES,
) -> int:
    """Convert a local PNG/JPG/WebP/SVG file to <= max_width, <= max_bytes WebP."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source image not found: {source_path}")
    if source_path.suffix.lower() == ".svg":
        rsvg = shutil.which("rsvg-convert")
        if rsvg:
            proc = subprocess.run(
                [rsvg, "-w", str(max_width), "-f", "png", str(source_path)],
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout:
                raise RuntimeError(f"rsvg-convert failed for {source_path}")
            return convert_image_bytes_to_webp(proc.stdout, dest_path, max_width=max_width, max_bytes=max_bytes)
        try:
            import cairosvg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot rasterize SVG {source_path.name}: install rsvg-convert or cairosvg, or provide PNG/WebP."
            ) from exc
        png_bytes = cairosvg.svg2png(url=str(source_path), output_width=max_width)
        return convert_image_bytes_to_webp(png_bytes, dest_path, max_width=max_width, max_bytes=max_bytes)

    return convert_image_bytes_to_webp(source_path.read_bytes(), dest_path, max_width=max_width, max_bytes=max_bytes)


def _probe_image_url(
    url: str,
    *,
    timeout: float,
    referer: str | None = None,
    http_fn: HttpRequestFn = _aph._default_http_request,
    fetch_body: bool = False,
    max_body_bytes: int | None = None,
) -> tuple[bool, str, int | None, bytes]:
    """Verify an image URL returns HTTP 200 with image/* content type.

    Performs case-insensitive header lookup and enforces hard byte read caps when
    ``Content-Length`` is absent.

    Returns ``(ok, content_type, content_length, body_bytes)``.
    """
    headers: dict[str, str] = {"Accept": "image/*,*/*;q=0.8"}
    if referer:
        headers["Referer"] = referer

    if not fetch_body:
        try:
            status, raw_headers, _ = http_fn(url, method="HEAD", headers=headers, timeout=timeout, max_read_bytes=0)
            resp_headers = _norm_headers(raw_headers)
            ct = resp_headers.get("content-type", "").split(";", 1)[0].strip().lower()
            cl_raw = resp_headers.get("content-length", "").strip()
            cl = int(cl_raw) if cl_raw.isdigit() else None
            if status == 200 and ct.startswith("image/") and ct != "image/x-icon":
                if cl is not None and cl < MIN_IMAGE_BYTES and ct != "image/svg+xml":
                    return False, ct, cl, b""
                return True, ct, cl, b""
            if status in (403, 405, 406, 501):
                pass  # Retry with GET below.
            elif status != 200:
                return False, ct, cl, b""
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            UnicodeError,
            ValueError,
        ):
            pass

    try:
        hard_cap = max_body_bytes if max_body_bytes is not None else (MAX_DOWNLOAD_BYTES if fetch_body else MIN_IMAGE_BYTES * 2)
        read_limit = hard_cap + 1 if fetch_body else hard_cap
        status, raw_headers, body = http_fn(url, method="GET", headers=headers, timeout=timeout, max_read_bytes=read_limit)
        resp_headers = _norm_headers(raw_headers)
        ct = resp_headers.get("content-type", "").split(";", 1)[0].strip().lower()
        cl_raw = resp_headers.get("content-length", "").strip()
        cl = int(cl_raw) if cl_raw.isdigit() else (len(body) if fetch_body else None)
        if fetch_body and len(body) > hard_cap:
            return False, ct, len(body), b""
        if status == 200 and ct.startswith("image/") and ct != "image/x-icon":
            if ct != "image/svg+xml" and (
                (cl is not None and cl < MIN_IMAGE_BYTES)
                or (body and len(body) < MIN_IMAGE_BYTES and (cl is None or cl < MIN_IMAGE_BYTES))
            ):
                return False, ct, cl, b""
            return True, ct, cl, body
        return False, ct, cl, b""
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        UnicodeError,
        ValueError,
    ):
        return False, "", None, b""


def _fetch_github_readme(
    owner_repo: str,
    *,
    github_token: str | None,
    timeout: float,
    http_fn: HttpRequestFn,
) -> tuple[str, str, str] | None:
    """Return ``(readme_text, branch, readme_dir)`` for a GitHub repo."""
    api_url = f"https://api.github.com/repos/{urllib.parse.quote(owner_repo, safe='/')}/readme"
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    try:
        status, _, raw = http_fn(api_url, method="GET", headers=headers, timeout=timeout, max_read_bytes=512 * 1024)
        if status == 200:
            data = json.loads(raw.decode("utf-8", errors="replace"))
            content_b64 = data.get("content", "")
            encoding = data.get("encoding", "")
            text = (
                base64.b64decode(content_b64).decode("utf-8", errors="replace")
                if encoding == "base64" and content_b64
                else str(content_b64)
            )
            dl_url = str(data.get("download_url") or "")
            branch = "HEAD"
            readme_dir = ""
            m = re.match(r"^https?://raw\.githubusercontent\.com/[^/]+/[^/]+/([^/]+)/(.*)$", dl_url)
            if m:
                branch = m.group(1)
                readme_dir = posixpath.dirname(m.group(2))
            if text:
                return text, branch, readme_dir
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        UnicodeError,
        ValueError,
    ):
        pass

    raw_url = f"https://raw.githubusercontent.com/{owner_repo}/HEAD/README.md"
    try:
        status, _, raw = http_fn(raw_url, method="GET", headers={}, timeout=timeout, max_read_bytes=512 * 1024)
        if status == 200 and raw:
            return raw.decode("utf-8", errors="replace"), "HEAD", ""
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        UnicodeError,
        ValueError,
    ):
        pass
    return None


def _fetch_hf_readme(
    hf_repo: str,
    kind: str,
    *,
    timeout: float,
    http_fn: HttpRequestFn,
) -> tuple[str, str, str] | None:
    """Fetch a HuggingFace README with automatic default-branch detection (main/master/custom).

    Returns ``(readme_text, branch, base_prefix)`` or ``None``.
    """
    base_prefix = f"https://huggingface.co/{'' if kind == 'models' else kind + '/'}{hf_repo}"
    branches: list[str] = []

    # Probe HF Hub API first for explicit default branch if present.
    api_url = f"https://huggingface.co/api/{kind}/{urllib.parse.quote(hf_repo, safe='/')}"
    try:
        status, _, raw = http_fn(
            api_url,
            method="GET",
            headers={"Accept": "application/json"},
            timeout=timeout,
            max_read_bytes=64 * 1024,
        )
        if status == 200 and raw:
            meta = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(meta, dict):
                for key in ("defaultBranch", "default_branch", "branch"):
                    b = str(meta.get(key) or "").strip()
                    if b and b not in branches:
                        branches.append(b)
    except Exception:
        pass

    for fallback_branch in ("main", "master"):
        if fallback_branch not in branches:
            branches.append(fallback_branch)

    for branch in branches:
        for readme_name in ("README.md", "readme.md"):
            hf_readme_url = f"{base_prefix}/raw/{urllib.parse.quote(branch, safe='')}/{readme_name}"
            try:
                status, _, raw = http_fn(
                    hf_readme_url,
                    method="GET",
                    headers={},
                    timeout=timeout,
                    max_read_bytes=256 * 1024,
                )
                if status == 200 and raw:
                    return raw.decode("utf-8", errors="replace"), branch, base_prefix
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
                UnicodeError,
                ValueError,
            ):
                continue
    return None


def _try_accept_or_cache_image(
    candidate_url: str,
    *,
    slug: str,
    remote_source: str,
    referer: str | None,
    repo_root: Path,
    online_only: bool,
    max_local_bytes: int,
    timeout: float,
    http_fn: HttpRequestFn,
) -> tuple[bool, str, str]:
    """Validate candidate_url; hotlink if clean <=1.5MB, else optionally cache as local WebP."""
    ok, ct, cl, _ = _probe_image_url(candidate_url, timeout=timeout, referer=None, http_fn=http_fn, fetch_body=False)
    if ok and ct != "image/svg+xml":
        if cl is not None:
            if cl <= MAX_REMOTE_IMAGE_BYTES:
                return True, candidate_url, remote_source
        else:
            # Missing Content-Length: enforce bounded read so arbitrarily huge images cannot slip through.
            sized_ok, sized_ct, sized_len, sized_body = _probe_image_url(
                candidate_url,
                timeout=timeout,
                referer=None,
                http_fn=http_fn,
                fetch_body=True,
                max_body_bytes=MAX_REMOTE_IMAGE_BYTES,
            )
            if sized_ok and sized_ct != "image/svg+xml" and (sized_len is None or sized_len <= MAX_REMOTE_IMAGE_BYTES):
                if len(sized_body) <= MAX_REMOTE_IMAGE_BYTES:
                    return True, candidate_url, remote_source

    if online_only or Image is None:
        return False, "", "none"

    media_dir = repo_root / LOCAL_MEDIA_REL_DIR
    current_size = dir_size_bytes(media_dir)
    if current_size >= max_local_bytes:
        return False, "", "none"

    dl_ok, dl_ct, _, body = _probe_image_url(
        candidate_url,
        timeout=timeout,
        referer=None if ok else referer,
        http_fn=http_fn,
        fetch_body=True,
        max_body_bytes=MAX_DOWNLOAD_BYTES,
    )
    if not dl_ok or not body or dl_ct == "image/svg+xml":
        return False, "", "none"

    dest_path = media_dir / f"{slug}.webp"
    try:
        written = convert_image_bytes_to_webp(body, dest_path)
    except Exception:
        dest_path.unlink(missing_ok=True)
        return False, "", "none"
    if current_size + written > max_local_bytes:
        dest_path.unlink(missing_ok=True)
        return False, "", "none"
    return True, f"{LOCAL_MEDIA_REL_DIR}/{slug}.webp", "local_webp"


def make_project_slug(project: dict[str, Any]) -> str:
    """Produce a stable unique safe slug for local image filenames under picture/projects/."""
    topic_part = re.sub(r"[^a-zA-Z0-9-]+", "-", str(project.get("topic_id") or "t").lower()).strip("-")
    anchor_raw = str(project.get("anchor") or "item")
    anchor_ascii = re.sub(r"[^a-zA-Z0-9-]+", "-", anchor_raw.lower()).strip("-")
    if len(anchor_ascii) < 3:
        digest = hashlib.sha1(anchor_raw.encode("utf-8")).hexdigest()[:8]
        anchor_ascii = f"{anchor_ascii}-{digest}" if anchor_ascii else f"item-{digest}"
    raw = f"{topic_part}-{anchor_ascii}" if topic_part else anchor_ascii
    cleaned = re.sub(r"-{2,}", "-", raw).strip("-")
    cleaned = cleaned[:64].rstrip("-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"p-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"
    return cleaned


def parse_github_org(url: str) -> str | None:
    """Extract organization/user login from a single-segment GitHub homepage URL."""
    m = GITHUB_ORG_RE.match(url.strip())
    if not m:
        return None
    org = m.group(1)
    if org.lower() in _aph.GITHUB_RESERVED_OWNERS:
        return None
    return org


def _is_default_github_org_image(url: str) -> bool:
    """Return True for generic GitHub brand logos, identicons, or user avatars."""
    low = url.lower().strip()
    if not low:
        return True
    blocked = (
        "github.githubassets.com",
        "github-logo",
        "github-mark",
        "github-octocat",
        "identicons",
        "avatars.githubusercontent.com",
    )
    if any(tok in low for tok in blocked):
        return True
    parsed = urllib.parse.urlparse(low)
    if parsed.netloc.endswith("opengraph.githubassets.com"):
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 3:
            return True
    return False


def _rank_org_repos(repos: list[dict[str, Any]], project: dict[str, Any]) -> list[str]:
    """Rank representative non-.github repos from a GitHub org/user repo list."""
    raw_text = f"{project.get('title') or ''} {project.get('anchor') or ''}".lower()
    title_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9][a-z0-9_-]{2,}", raw_text)
        if tok not in STOP_TITLE_TOKENS
    }
    scored: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for repo in repos:
        if not isinstance(repo, dict):
            continue
        full_name = str(repo.get("full_name") or "").strip()
        if not full_name or "/" not in full_name:
            continue
        repo_name = full_name.split("/", 1)[1].strip()
        if not repo_name or repo_name.lower() == ".github":
            continue
        if full_name.lower() in _aph.SELF_GITHUB_REPOS or full_name.lower() in seen:
            continue
        if repo.get("archived") or repo.get("disabled") or repo.get("fork"):
            continue
        seen.add(full_name.lower())
        stars = repo.get("stargazers_count")
        star_val = int(stars) if isinstance(stars, int) and not isinstance(stars, bool) else 0
        exact_match = 1 if repo_name.lower() in title_tokens else 0
        scored.append((-exact_match, -star_val, full_name))
    scored.sort()
    return [full_name for _, _, full_name in scored]


def _fetch_github_org_repos(
    org: str,
    *,
    github_token: str | None,
    timeout: float,
    http_fn: HttpRequestFn,
) -> list[dict[str, Any]]:
    """Query top recently updated repos for a GitHub org (falling back to /users/<org>)."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    quoted = urllib.parse.quote(org, safe="")
    endpoints = (
        f"https://api.github.com/orgs/{quoted}/repos?sort=updated&per_page=5",
        f"https://api.github.com/users/{quoted}/repos?sort=updated&per_page=5",
    )
    for idx, api_url in enumerate(endpoints):
        try:
            status, _, raw = http_fn(api_url, method="GET", headers=headers, timeout=timeout, max_read_bytes=512 * 1024)
            if status == 200 and raw:
                data = json.loads(raw.decode("utf-8", errors="replace"))
                return data if isinstance(data, list) else []
            if idx == 0 and status == 404:
                continue
            return []
        except urllib.error.HTTPError as exc:
            if idx == 0 and exc.code == 404:
                continue
            return []
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            UnicodeError,
            ValueError,
        ):
            return []
    return []


def _resolve_github_repo_image(
    gh_repo: str,
    *,
    slug: str,
    repo_root: Path,
    online_only: bool,
    max_local_bytes: int,
    github_token: str | None,
    timeout: float,
    http_fn: HttpRequestFn,
) -> tuple[bool, str, str]:
    """Resolve image from a GitHub repo README, falling back to opengraph.githubassets.com."""
    readme_info = _fetch_github_readme(gh_repo, github_token=github_token, timeout=timeout, http_fn=http_fn)
    if readme_info is not None:
        readme_text, branch, readme_dir = readme_info
        candidates = extract_readme_image_candidates(
            readme_text,
            resolver=lambda u: normalize_github_image_url(u, gh_repo, branch, readme_dir),
        )
        for cand in candidates:
            ok, final_url, src = _try_accept_or_cache_image(
                cand,
                slug=slug,
                remote_source="github_readme",
                referer=f"https://github.com/{gh_repo}",
                repo_root=repo_root,
                online_only=online_only,
                max_local_bytes=max_local_bytes,
                timeout=timeout,
                http_fn=http_fn,
            )
            if ok:
                return True, final_url, src

    og_url = f"https://opengraph.githubassets.com/1/{gh_repo}"
    ok, _, _, _ = _probe_image_url(og_url, timeout=timeout, http_fn=http_fn, fetch_body=False)
    if ok:
        return True, og_url, "github_og"
    return False, "", "none"


def resolve_image_for_project(
    project: dict[str, Any],
    *,
    repo_root: Path,
    online_only: bool = False,
    max_local_bytes: int = int(DEFAULT_MAX_LOCAL_MB * 1024 * 1024),
    github_token: str | None = None,
    timeout: float = 10.0,
    http_fn: HttpRequestFn = _aph._default_http_request,
) -> tuple[bool, str, str]:
    """Run Tier 1 (GitHub repo/org) and Tier 2 (HF/site OG) enrichment for a single project."""
    slug = make_project_slug(project)
    gh_repo = project.get("github_repo")
    hf_repo = project.get("hf_repo")
    primary_url = str(project.get("primary_url") or "")

    # Tier 1: GitHub README top image -> fallback opengraph.githubassets.com
    if isinstance(gh_repo, str) and gh_repo:
        ok, final_url, src = _resolve_github_repo_image(
            gh_repo,
            slug=slug,
            repo_root=repo_root,
            online_only=online_only,
            max_local_bytes=max_local_bytes,
            github_token=github_token,
            timeout=timeout,
            http_fn=http_fn,
        )
        if ok:
            return True, final_url, src

    # Tier 1b: GitHub org/user homepage -> top representative repo, else non-default org og:image
    gh_org = parse_github_org(primary_url) if not (isinstance(gh_repo, str) and gh_repo) else None
    if gh_org:
        org_repos = _fetch_github_org_repos(
            gh_org,
            github_token=github_token,
            timeout=timeout,
            http_fn=http_fn,
        )
        for rep_repo in _rank_org_repos(org_repos, project):
            ok, final_url, src = _resolve_github_repo_image(
                rep_repo,
                slug=slug,
                repo_root=repo_root,
                online_only=online_only,
                max_local_bytes=max_local_bytes,
                github_token=github_token,
                timeout=timeout,
                http_fn=http_fn,
            )
            if ok:
                return True, final_url, src
        try:
            status, raw_headers, raw = http_fn(
                primary_url,
                method="GET",
                headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"},
                timeout=timeout,
                max_read_bytes=MAX_HTML_BYTES,
            )
            resp_headers = _norm_headers(raw_headers)
            ct = resp_headers.get("content-type", "").lower()
            if status == 200 and raw and ("html" in ct or not ct):
                page_html = raw.decode("utf-8", errors="replace")
                for cand in extract_meta_og_images(page_html, primary_url):
                    if _is_default_github_org_image(cand):
                        continue
                    ok, final_url, src = _try_accept_or_cache_image(
                        cand,
                        slug=slug,
                        remote_source="site_og",
                        referer=primary_url,
                        repo_root=repo_root,
                        online_only=online_only,
                        max_local_bytes=max_local_bytes,
                        timeout=timeout,
                        http_fn=http_fn,
                    )
                    if ok:
                        return True, final_url, src
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            UnicodeError,
            ValueError,
        ):
            pass

    # Tier 2a: HuggingFace README top image (auto-detecting default branch)
    if isinstance(hf_repo, str) and hf_repo:
        kind = "models"
        m = re.search(r"huggingface\.co/(models|datasets|spaces)/", primary_url, re.IGNORECASE)
        if m:
            kind = m.group(1).lower()
        hf_info = _fetch_hf_readme(hf_repo, kind, timeout=timeout, http_fn=http_fn)
        if hf_info is not None:
            text, branch, base_prefix = hf_info
            candidates = extract_readme_image_candidates(
                text,
                resolver=lambda u: (
                    u
                    if u.startswith(("http://", "https://"))
                    else f"{base_prefix}/resolve/{urllib.parse.quote(branch, safe='')}/{u.lstrip('./')}"
                ),
            )
            for cand in candidates:
                ok, final_url, src = _try_accept_or_cache_image(
                    cand,
                    slug=slug,
                    remote_source="site_og",
                    referer=base_prefix,
                    repo_root=repo_root,
                    online_only=online_only,
                    max_local_bytes=max_local_bytes,
                    timeout=timeout,
                    http_fn=http_fn,
                )
                if ok:
                    return True, final_url, src

    # Tier 2b: Official site og:image / twitter:image
    if primary_url.startswith(("http://", "https://")) and "github.com/" not in primary_url.lower():
        try:
            status, raw_headers, raw = http_fn(
                primary_url,
                method="GET",
                headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"},
                timeout=timeout,
                max_read_bytes=MAX_HTML_BYTES,
            )
            resp_headers = _norm_headers(raw_headers)
            ct = resp_headers.get("content-type", "").lower()
            if status == 200 and raw and ("html" in ct or not ct):
                page_html = raw.decode("utf-8", errors="replace")
                for cand in extract_meta_og_images(page_html, primary_url):
                    ok, final_url, src = _try_accept_or_cache_image(
                        cand,
                        slug=slug,
                        remote_source="site_og",
                        referer=primary_url,
                        repo_root=repo_root,
                        online_only=online_only,
                        max_local_bytes=max_local_bytes,
                        timeout=timeout,
                        http_fn=http_fn,
                    )
                    if ok:
                        return True, final_url, src
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            UnicodeError,
            ValueError,
        ):
            pass

    return False, "", "none"


def format_cover_block(img_src: str, project_title: str) -> str:
    """Format the idempotent ai-compass:cover HTML block."""
    safe_src = html.escape(img_src, quote=True)
    safe_alt = html.escape(f"{project_title} 预览", quote=True)
    return (
        f"{COVER_START_MARKER}\n"
        '<p align="center">\n'
        f'  <img src="{safe_src}" alt="{safe_alt}" width="760" loading="lazy" />\n'
        "</p>\n"
        f"{COVER_END_MARKER}"
    )


def _markdown_img_src(image_url: str, md_path: Path, repo_root: Path) -> str:
    if image_url.startswith(("http://", "https://")):
        return image_url
    target = (repo_root / image_url).resolve()
    return os.path.relpath(target, md_path.parent.resolve()).replace(os.sep, "/")


def insert_cover_into_text(
    text: str,
    project: dict[str, Any],
    img_src: str,
) -> tuple[str, bool]:
    """Idempotently insert or update ai-compass:cover inside the matching H2 section.

    Always places the cover block after ``meta``, ``badge``, and ``status-note`` blocks
    (enforcing ``meta -> badge -> status-note -> cover`` ordering) so subsequent
    ``apply_project_annotations`` runs never duplicate ``badge`` or ``status-note``.
    """
    newline = "\r\n" if "\r\n" in text and text.count("\r\n") >= text.count("\n") // 2 else "\n"
    trailing_newline = text.endswith(("\n", "\r\n"))
    lines = text.splitlines()
    target_anchor = str(project.get("anchor") or "").strip()
    target_title_key = _apa._normalize_title_key(str(project.get("title") or ""))

    doc_headings = _mc.scan_document_heading_slugs(lines)
    boundary_lines = [(idx, lvl, title, slug) for idx, lvl, title, slug in doc_headings if lvl in (1, 2)]
    footer_line: int | None = None
    for idx, line in _mc.iter_non_fenced_lines(lines):
        if _aph.FOOTER_START_RE.match(line):
            footer_line = idx
            break

    cover_block = format_cover_block(img_src, str(project.get("title") or ""))
    cover_lines = cover_block.splitlines()
    seen_final_anchors: set[str] = set()

    # Pass 1: collect all non-chrome H2 sections with boundaries & anchors matching audit_projects_health.
    sections: list[tuple[int, int, str, str, str]] = []
    for pos, (h_idx, level, title, gh_slug) in enumerate(boundary_lines):
        if level != 2 or title in _aph.PAGE_CHROME_H2:
            continue
        if footer_line is not None and h_idx >= footer_line:
            break
        next_boundary = boundary_lines[pos + 1][0] if pos + 1 < len(boundary_lines) else len(lines)
        if footer_line is not None and footer_line < next_boundary:
            raw_end = footer_line
            has_next = False
        else:
            raw_end = next_boundary
            has_next = pos + 1 < len(boundary_lines)
        sec_end = _aph._trim_section_end(lines, h_idx + 1, raw_end) if has_next else raw_end

        _, pre_anchor = _aph._collect_pre_context(lines, h_idx)
        sec_anchor = pre_anchor
        if not sec_anchor:
            post_check = "\n".join(lines[h_idx + 1 : min(sec_end, h_idx + 6)])
            am = _aph.ANCHOR_TAG_RE.search(post_check)
            if am:
                sec_anchor = am.group(1).strip()
        if not sec_anchor:
            sec_anchor = gh_slug

        base_anchor = sec_anchor
        suffix = 2
        while sec_anchor in seen_final_anchors:
            sec_anchor = f"{base_anchor}-{suffix}"
            suffix += 1
        seen_final_anchors.add(sec_anchor)
        sections.append((h_idx, sec_end, title, sec_anchor, gh_slug))

    # Pass 2: strictly prefer exact anchor match; fall back to gh_slug / legacy ASCII slug / title.
    target = next((s for s in sections if target_anchor and s[3] == target_anchor), None)
    if target is None and target_anchor:
        target = next((s for s in sections if s[4] == target_anchor or _aph.slugify_title(s[2]) == target_anchor), None)
    if target is None and target_title_key:
        target = next((s for s in sections if _apa._normalize_title_key(s[2]) == target_title_key), None)
    if target is None:
        return text, False

    h_idx, sec_end, _, _, _ = target
    sec_text = "\n".join(lines[h_idx:sec_end])
    if COVER_BLOCK_RE.search(sec_text):
        new_sec_text = COVER_BLOCK_RE.sub(cover_block, sec_text, count=1)
        if new_sec_text == sec_text:
            return text, False
        lines[h_idx:sec_end] = new_sec_text.splitlines()
    else:
        # Place after H2 + anchor comments + ai-compass:meta + ai-compass:badge + ai-compass:status-note.
        managed_starts = (
            _mc.BADGE_START_MARKER,
            _mc.STATUS_START_MARKER,
        )
        managed_ends = {
            _mc.BADGE_START_MARKER: _mc.BADGE_END_MARKER,
            _mc.STATUS_START_MARKER: _mc.STATUS_END_MARKER,
        }
        insert_at = _aph.find_header_insert_offset(lines, h_idx + 1, sec_end)
        while insert_at < sec_end:
            s = lines[insert_at].strip()
            if not s:
                look = insert_at + 1
                while look < sec_end and not lines[look].strip():
                    look += 1
                if look < sec_end and (
                    _mc.META_LINE_RE.match(lines[look])
                    or lines[look].strip() in managed_starts
                ):
                    insert_at = look
                    continue
                break
            if _mc.META_LINE_RE.match(lines[insert_at]):
                insert_at += 1
                continue
            if s in managed_ends:
                end_marker = managed_ends[s]
                end_marker_idx = insert_at + 1
                while end_marker_idx < sec_end and lines[end_marker_idx].strip() != end_marker:
                    end_marker_idx += 1
                insert_at = min(end_marker_idx + 1, sec_end)
                continue
            break

        before = lines[:insert_at]
        after = lines[insert_at:]
        while before and not before[-1].strip():
            before.pop()
        while after and not after[0].strip():
            after.pop(0)
        lines = before + [""] + cover_lines + ([""] + after if after else [])

    result = newline.join(lines)
    if trailing_newline:
        result += newline
    return result, True


def export_missing_manifest(index_data: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Export active projects that still lack images for Tier 3 offline generation."""
    items = [
        {
            "id": p["id"],
            "title": p["title"],
            "topic_id": p["topic_id"],
            "repo_path": p["repo_path"],
            "anchor": p["anchor"],
            "primary_url": p.get("primary_url", ""),
            "github_repo": p.get("github_repo"),
            "hf_repo": p.get("hf_repo"),
            "summary": p.get("summary", ""),
            "suggested_slug": make_project_slug(p),
        }
        for p in index_data.get("projects", [])
        if p.get("lifecycle") == "active" and (not p.get("has_image") or p.get("image_source") == "none")
    ]
    payload = {
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "count": len(items),
        "items": items,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _validate_safe_slug(slug: str, media_dir: Path) -> Path | None:
    """Validate slug matches ``^[a-z0-9][a-z0-9-]{0,120}$`` and stays within media_dir."""
    if not SAFE_SLUG_RE.fullmatch(slug):
        return None
    resolved_media = media_dir.resolve()
    dest_path = (resolved_media / f"{slug}.webp").resolve()
    if not dest_path.is_relative_to(resolved_media):
        return None
    return dest_path


def apply_local_manifest(
    repo_root: Path,
    index_data: dict[str, Any],
    manifest_path: Path,
    *,
    max_local_mb: float = DEFAULT_MAX_LOCAL_MB,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Convert local images listed in manifest to <=800px <=60KB WebP and write back."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw.get("items", raw) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError(f"Invalid manifest format: {manifest_path}")

    max_local_bytes = int(max_local_mb * 1024 * 1024)
    media_dir = (repo_root / LOCAL_MEDIA_REL_DIR).resolve()
    projects_by_id = {p["id"]: p for p in index_data.get("projects", []) if "id" in p}
    projects_by_ref = {
        (p.get("repo_path"), p.get("anchor")): p for p in index_data.get("projects", [])
    }

    applied = 0
    skipped = 0
    errors: list[dict[str, str]] = []
    md_cache: dict[str, str] = {}
    md_dirty: set[str] = set()

    for entry in entries:
        if not isinstance(entry, dict):
            skipped += 1
            continue
        proj = projects_by_id.get(entry.get("id"))
        if proj is None:
            proj = projects_by_ref.get((entry.get("repo_path"), entry.get("anchor")))
        if proj is None:
            errors.append({"id": str(entry.get("id", "")), "error": "project_not_found_in_index"})
            continue

        src_raw = entry.get("source_path") or entry.get("image_path")
        if not src_raw:
            errors.append({"id": proj["id"], "error": "missing_source_path"})
            continue
        src_path = Path(str(src_raw))
        if not src_path.is_absolute():
            src_path = (manifest_path.parent / src_path).resolve()

        slug = str(entry.get("slug") or make_project_slug(proj)).strip()
        dest_path = _validate_safe_slug(slug, media_dir)
        if dest_path is None:
            errors.append({"id": proj["id"], "error": f"invalid_slug:{slug}"})
            continue
        dest_rel = f"{LOCAL_MEDIA_REL_DIR}/{slug}.webp"

        if not dry_run:
            before_size = dir_size_bytes(media_dir)
            old_file_size = dest_path.stat().st_size if dest_path.is_file() else 0
            if before_size - old_file_size >= max_local_bytes:
                errors.append({"id": proj["id"], "error": "max_local_mb_exceeded"})
                continue
            try:
                written = convert_local_asset_to_webp(src_path, dest_path)
            except Exception as exc:
                errors.append({"id": proj["id"], "error": str(exc)})
                continue
            if before_size - old_file_size + written > max_local_bytes:
                dest_path.unlink(missing_ok=True)
                errors.append({"id": proj["id"], "error": "max_local_mb_exceeded"})
                continue

        rp = proj["repo_path"]
        md_path = repo_root / rp
        if md_path.is_file():
            if rp not in md_cache:
                md_cache[rp] = md_path.read_bytes().decode("utf-8")
            img_src = _markdown_img_src(dest_rel, md_path, repo_root)
            updated_text, changed = insert_cover_into_text(md_cache[rp], proj, img_src)
            if changed:
                md_cache[rp] = updated_text
                md_dirty.add(rp)

        proj["has_image"] = True
        proj["image_url"] = dest_rel
        proj["image_source"] = "local_webp"
        applied += 1

    if not dry_run:
        for rp in sorted(md_dirty):
            (repo_root / rp).write_bytes(md_cache[rp].encode("utf-8"))

    index_data.setdefault("summary", {})["with_image"] = sum(
        1 for p in index_data.get("projects", []) if p.get("has_image")
    )
    return {
        "applied": applied,
        "skipped": skipped,
        "updated_markdown_files": len(md_dirty),
        "errors": errors,
    }


def gc_orphan_images(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    index_path: Path | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Find (and optionally delete with ``apply=True``) unreferenced files in ``picture/projects/``."""
    resolved_root = repo_root.expanduser().resolve()
    media_dir = (resolved_root / LOCAL_MEDIA_REL_DIR).resolve()
    resolved_index = (index_path or (resolved_root / DEFAULT_INDEX_PATH)).resolve()

    local_files = (
        sorted(p for p in media_dir.iterdir() if p.is_file())
        if media_dir.is_dir()
        else []
    )
    referenced: set[str] = set()

    if resolved_index.is_file():
        try:
            index_data = json.loads(resolved_index.read_text(encoding="utf-8"))
            for proj in index_data.get("projects", []):
                if not isinstance(proj, dict):
                    continue
                img_url = str(proj.get("image_url") or "")
                m = LOCAL_MEDIA_REF_RE.search(img_url)
                if m:
                    referenced.add(m.group(1))
        except (OSError, json.JSONDecodeError):
            pass

    for path in resolved_root.rglob("*.md"):
        if not path.is_file() or path.is_symlink():
            continue
        rel_parts = path.relative_to(resolved_root).parts
        if any(part in GC_SKIP_DIRS for part in rel_parts):
            continue
        try:
            txt = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in LOCAL_MEDIA_REF_RE.finditer(txt):
            referenced.add(m.group(1))

    orphan_paths = [p for p in local_files if p.name not in referenced]
    orphan_bytes = sum(p.stat().st_size for p in orphan_paths)
    deleted_count = 0
    if apply:
        for p in orphan_paths:
            p.unlink(missing_ok=True)
            deleted_count += 1

    return {
        "repo_root": str(resolved_root),
        "media_dir": LOCAL_MEDIA_REL_DIR,
        "dry_run": not apply,
        "apply": apply,
        "total_local_files": len(local_files),
        "referenced_files": len([p for p in local_files if p.name in referenced]),
        "orphan_count": len(orphan_paths),
        "orphan_bytes": orphan_bytes,
        "deleted_count": deleted_count,
        "orphans": [p.name for p in orphan_paths],
    }


def detect_image_magic(data: bytes) -> str | None:
    """Detect common raster/vector image MIME type from leading file bytes."""
    if not data:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in (b"avif", b"avis", b"heic", b"heix", b"mif1"):
        return "image/avif"
    if len(data) >= 14 and data[:2] == b"BM" and not data.lstrip().startswith(b"<"):
        return "image/bmp"
    head_low = data.lstrip()[:1024].lower()
    if head_low.startswith(b"<svg") or (head_low.startswith(b"<?xml") and b"<svg" in head_low):
        return "image/svg+xml"
    return None


def _looks_like_html(data: bytes) -> bool:
    head = data.lstrip()[:64].lower()
    return head.startswith((b"<!doctype", b"<html", b"<head", b"<body", b"<script"))


def _classify_request_exception(exc: BaseException) -> tuple[str, str]:
    """Classify request errors conservatively: only confirmed 404/410 are ``broken``.

    HTTP 400/451 and transient DNS failures degrade to ``unreachable`` so
    ``--prune-broken-existing`` does not delete valid historical images.
    """
    if isinstance(exc, urllib.error.HTTPError):
        code = int(exc.code)
        if code in (404, 410):
            return "broken", f"http_{code}"
        return "unreachable", f"http_{code}"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "unreachable", "timeout"
    if isinstance(exc, ssl.SSLError):
        return "unreachable", f"ssl_error:{exc}"
    if isinstance(exc, socket.gaierror):
        return "unreachable", f"dns_error:{exc}"
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, socket.gaierror):
            return "unreachable", f"dns_error:{reason}"
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "unreachable", "timeout"
        if isinstance(reason, ssl.SSLError):
            return "unreachable", f"ssl_error:{reason}"
        return "unreachable", f"url_error:{reason}"
    return "unreachable", f"{type(exc).__name__}:{exc}"


def check_existing_image_url(
    url: str,
    *,
    timeout: float = EXISTING_IMAGE_DEFAULT_TIMEOUT,
    http_fn: HttpRequestFn = _aph._default_http_request,
) -> dict[str, Any]:
    """Check whether a historical external image URL is truly accessible as an image.

    Attempts HEAD first, then automatically falls back to GET (reading up to 4 KB)
    to validate ``Content-Type: image/*`` or leading image magic bytes.
    """
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    headers = {"Accept": "image/*,*/*;q=0.8"}
    try:
        status, raw_headers, _ = http_fn(url, method="HEAD", headers=headers, timeout=timeout, max_read_bytes=0)
        norm_headers = _norm_headers(raw_headers)
        ct = norm_headers.get("content-type", "").split(";", 1)[0].strip().lower()
        cl_raw = norm_headers.get("content-length", "").strip()
        cl = int(cl_raw) if cl_raw.isdigit() else None
        if status == 200 and ct.startswith("image/") and ct != "image/x-icon" and (cl is None or cl >= 100):
            return {
                "url": url,
                "host": host,
                "status": "alive",
                "method": "HEAD",
                "http_status": 200,
                "content_type": ct,
                "magic_type": None,
                "content_length": cl,
                "reason": "ok",
            }
    except Exception:
        pass

    try:
        status, raw_headers, body = http_fn(
            url,
            method="GET",
            headers=headers,
            timeout=timeout,
            max_read_bytes=EXISTING_IMAGE_GET_BYTES,
        )
    except Exception as exc:
        verdict, reason = _classify_request_exception(exc)
        http_code = int(exc.code) if isinstance(exc, urllib.error.HTTPError) else None
        return {
            "url": url,
            "host": host,
            "status": verdict,
            "method": "HEAD+GET",
            "http_status": http_code,
            "content_type": "",
            "magic_type": None,
            "content_length": None,
            "reason": reason,
        }

    norm_headers = _norm_headers(raw_headers)
    ct = norm_headers.get("content-type", "").split(";", 1)[0].strip().lower()
    cl_raw = norm_headers.get("content-length", "").strip()
    cl = int(cl_raw) if cl_raw.isdigit() else None

    if status in (200, 206):
        magic = detect_image_magic(body)
        if magic:
            reason = "ok" if ct.startswith("image/") else f"ok_magic:{magic}"
            return {
                "url": url,
                "host": host,
                "status": "alive",
                "method": "HEAD+GET",
                "http_status": int(status),
                "content_type": ct,
                "magic_type": magic,
                "content_length": cl,
                "reason": reason,
            }
        if not body:
            return {
                "url": url,
                "host": host,
                "status": "broken",
                "method": "HEAD+GET",
                "http_status": int(status),
                "content_type": ct,
                "magic_type": None,
                "content_length": cl,
                "reason": "empty_body",
            }
        if _looks_like_html(body):
            return {
                "url": url,
                "host": host,
                "status": "broken",
                "method": "HEAD+GET",
                "http_status": int(status),
                "content_type": ct,
                "magic_type": None,
                "content_length": cl,
                "reason": "html_instead_of_image",
            }
        if ct.startswith("image/") and ct != "image/x-icon" and len(body) >= 16:
            return {
                "url": url,
                "host": host,
                "status": "alive",
                "method": "HEAD+GET",
                "http_status": int(status),
                "content_type": ct,
                "magic_type": None,
                "content_length": cl,
                "reason": "ok_content_type",
            }
        return {
            "url": url,
            "host": host,
            "status": "broken",
            "method": "HEAD+GET",
            "http_status": int(status),
            "content_type": ct,
            "magic_type": None,
            "content_length": cl,
            "reason": f"non_image_content_type:{ct or 'unknown'}",
        }

    # Only confirmed 404/410 are marked broken; 400/451/403/5xx degrade to unreachable.
    verdict = "broken" if status in (404, 410) else "unreachable"
    return {
        "url": url,
        "host": host,
        "status": verdict,
        "method": "HEAD+GET",
        "http_status": int(status),
        "content_type": ct,
        "magic_type": None,
        "content_length": cl,
        "reason": f"http_{status}",
    }


def _mask_html_comments_in_line(line: str, in_comment: bool) -> tuple[str, bool]:
    """Replace HTML comment segments with spaces (preserving string length/offsets)."""
    out: list[str] = []
    pos = 0
    length = len(line)
    while pos < length:
        if in_comment:
            end_idx = line.find("-->", pos)
            if end_idx == -1:
                out.append(" " * (length - pos))
                return "".join(out), True
            out.append(" " * (end_idx + 3 - pos))
            pos = end_idx + 3
            in_comment = False
        else:
            start_idx = line.find("<!--", pos)
            if start_idx == -1:
                out.append(line[pos:])
                break
            out.append(line[pos:start_idx])
            pos = start_idx
            end_idx = line.find("-->", pos + 4)
            if end_idx == -1:
                out.append(" " * (length - pos))
                return "".join(out), True
            out.append(" " * (end_idx + 3 - pos))
            pos = end_idx + 3
    return "".join(out), in_comment


def _iter_line_external_images(masked_line: str) -> list[tuple[int, int, str, str, str]]:
    """Return ``(start, end, raw_url, alt, syntax)`` for external images on one line."""
    occupied: list[tuple[int, int]] = []
    matches: list[tuple[int, int, str, str, str]] = []

    def overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for m in LINKED_MD_IMAGE_RE.finditer(masked_line):
        matches.append((m.start(), m.end(), m.group("url").strip(), m.group("alt").strip(), "md_linked"))
        occupied.append((m.start(), m.end()))
    for m in _aph.MD_IMAGE_RE.finditer(masked_line):
        if overlaps(m.start(), m.end()):
            continue
        matches.append((m.start(), m.end(), m.group("url").strip(), m.group("alt").strip(), "md"))
        occupied.append((m.start(), m.end()))
    for m in _aph.HTML_IMG_RE.finditer(masked_line):
        if overlaps(m.start(), m.end()):
            continue
        attrs = _parse_html_attrs(m.group(0))
        src = attrs.get("src", "").strip()
        if src:
            matches.append((m.start(), m.end(), src, attrs.get("alt", "").strip(), "html"))
            occupied.append((m.start(), m.end()))

    matches.sort(key=lambda item: item[0])
    return matches


def scan_existing_images(
    repo_root: Path,
    index_data: dict[str, Any],
    *,
    topic_filter: set[str] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Scan core topic Markdown files for historical external images outside cover blocks."""
    projects = index_data.get("projects", [])
    projects_by_ref = {
        (p.get("repo_path"), p.get("anchor")): p
        for p in projects
        if isinstance(p, dict)
    }
    topics = _aph.discover_core_topics(repo_root)
    if topic_filter:
        topics = [t for t in topics if t.topic_id in topic_filter]

    occurrences: list[dict[str, Any]] = []
    seen_index_refs: set[tuple[str, str]] = set()

    for topic in topics:
        md_path = repo_root / topic.repo_path
        if not md_path.is_file():
            continue
        sections = _aph.parse_topic_sections(topic, repo_root)
        lines = md_path.read_text(encoding="utf-8", errors="ignore").splitlines()

        in_fence = False
        fence_char = ""
        fence_len = 0
        in_cover = False
        in_comment = False
        current_h1 = ""

        for idx, line in enumerate(lines):
            if not in_comment:
                is_f, in_fence, fence_char, fence_len = _mc.fence_transition(
                    line, in_fence, fence_char, fence_len
                )
                if is_f or in_fence:
                    continue
            elif in_fence:
                continue

            line_for_scan = line
            if in_cover:
                end_pos = line_for_scan.find(COVER_END_MARKER)
                if end_pos == -1:
                    continue
                cut = end_pos + len(COVER_END_MARKER)
                line_for_scan = (" " * cut) + line_for_scan[cut:]
                in_cover = False
            while COVER_START_MARKER in line_for_scan:
                s_pos = line_for_scan.find(COVER_START_MARKER)
                e_pos = line_for_scan.find(COVER_END_MARKER, s_pos + len(COVER_START_MARKER))
                if e_pos == -1:
                    line_for_scan = line_for_scan[:s_pos] + (" " * (len(line_for_scan) - s_pos))
                    in_cover = True
                    break
                span_end = e_pos + len(COVER_END_MARKER)
                line_for_scan = line_for_scan[:s_pos] + (" " * (span_end - s_pos)) + line_for_scan[span_end:]

            masked, in_comment = _mask_html_comments_in_line(line_for_scan, in_comment)
            hm1 = _aph.H1_RE.match(masked)
            if hm1:
                current_h1 = hm1.group(1).strip()

            img_hits = _iter_line_external_images(masked)
            if not img_hits:
                continue

            sec = next((s for s in sections if s.heading_line <= idx < s.body_end), None)
            proj = projects_by_ref.get((topic.repo_path, sec.anchor)) if sec is not None else None

            for start, end, raw_url, alt, syntax in img_hits:
                url = html.unescape(raw_url.strip())
                if not url.startswith(("http://", "https://")):
                    continue
                if _aph.is_badge_or_noise_image(url, alt):
                    continue
                raw_match = line_for_scan[start:end]
                seen_index_refs.add((topic.repo_path, url))
                occurrences.append(
                    {
                        "repo_path": topic.repo_path,
                        "topic_id": topic.topic_id,
                        "line_no": idx + 1,
                        "col_start": start,
                        "col_end": end,
                        "url": url,
                        "host": (urllib.parse.urlparse(url).hostname or "").lower(),
                        "alt": alt,
                        "syntax": syntax,
                        "raw_match": raw_match,
                        "in_h2_section": sec is not None,
                        "project_id": proj.get("id") if proj else None,
                        "anchor": sec.anchor if sec is not None else None,
                        "title": (proj.get("title") if proj else (sec.title if sec else current_h1)) or None,
                        "image_source": proj.get("image_source") if proj else None,
                        "lifecycle": proj.get("lifecycle") if proj else None,
                    }
                )

    for proj in projects:
        if not isinstance(proj, dict) or proj.get("image_source") != "existing":
            continue
        if topic_filter and proj.get("topic_id") not in topic_filter:
            continue
        url = str(proj.get("image_url") or "").strip()
        rp = str(proj.get("repo_path") or "")
        if not url.startswith(("http://", "https://")) or (rp, url) in seen_index_refs:
            continue
        occurrences.append(
            {
                "repo_path": rp,
                "topic_id": str(proj.get("topic_id") or ""),
                "line_no": 0,
                "col_start": None,
                "col_end": None,
                "url": url,
                "host": (urllib.parse.urlparse(url).hostname or "").lower(),
                "alt": "",
                "syntax": "index_only",
                "raw_match": "",
                "in_h2_section": True,
                "project_id": proj.get("id"),
                "anchor": proj.get("anchor"),
                "title": proj.get("title"),
                "image_source": "existing",
                "lifecycle": proj.get("lifecycle"),
                "synthetic": True,
            }
        )

    return len(topics), occurrences


def _remove_broken_matches_from_file(
    text: str,
    broken_occs: list[dict[str, Any]],
) -> tuple[str, int]:
    """Remove specific broken external image spans by reverse column-offset slicing."""
    newline = "\r\n" if "\r\n" in text and text.count("\r\n") >= text.count("\n") // 2 else "\n"
    trailing_newline = text.endswith(("\n", "\r\n"))
    lines = text.splitlines()

    by_line: dict[int, list[dict[str, Any]]] = {}
    for occ in broken_occs:
        line_no = int(occ.get("line_no") or 0)
        raw_match = str(occ.get("raw_match") or "")
        if line_no <= 0 or not raw_match:
            continue
        by_line.setdefault(line_no - 1, []).append(occ)

    removed = 0
    new_lines: list[str] = []
    for idx, line in enumerate(lines):
        targets = by_line.get(idx)
        if not targets:
            new_lines.append(line)
            continue

        updated = line
        line_removed = 0

        indexed_spans = [
            (int(o["col_start"]), int(o["col_end"]), str(o["raw_match"]))
            for o in targets
            if isinstance(o.get("col_start"), int) and isinstance(o.get("col_end"), int)
        ]
        fallback_matches = [
            str(o["raw_match"])
            for o in targets
            if not (isinstance(o.get("col_start"), int) and isinstance(o.get("col_end"), int))
        ]

        # Delete exact offset spans in reverse order so earlier column offsets remain valid.
        for start, end, raw_match in sorted(indexed_spans, key=lambda item: item[0], reverse=True):
            if 0 <= start < end <= len(updated) and updated[start:end] == raw_match:
                updated = updated[:start] + updated[end:]
                line_removed += 1
            elif raw_match in updated:
                updated = updated.replace(raw_match, "", 1)
                line_removed += 1

        for raw_match in fallback_matches:
            if raw_match in updated:
                updated = updated.replace(raw_match, "", 1)
                line_removed += 1

        removed += line_removed
        if line_removed and not updated.strip():
            continue
        if line_removed:
            updated = re.sub(r"[ \t]{2,}", " ", updated).rstrip()
        new_lines.append(updated)

    result = newline.join(new_lines)
    if trailing_newline and new_lines:
        result += newline
    return result, removed


def prune_broken_existing_images(
    repo_root: Path,
    index_data: dict[str, Any],
    occurrences: list[dict[str, Any]],
    check_results: dict[str, dict[str, Any]],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove confirmed-broken external images and reset affected index entries."""
    broken_occs = [
        occ for occ in occurrences if check_results.get(occ["url"], {}).get("status") == "broken"
    ]
    by_file: dict[str, list[dict[str, Any]]] = {}
    for occ in broken_occs:
        if occ.get("synthetic"):
            continue
        by_file.setdefault(occ["repo_path"], []).append(occ)

    removed_refs = 0
    updated_files: list[str] = []
    for rp, file_occs in sorted(by_file.items()):
        md_path = repo_root / rp
        if not md_path.is_file():
            continue
        orig = md_path.read_bytes().decode("utf-8")
        updated, count = _remove_broken_matches_from_file(orig, file_occs)
        if count > 0 and updated != orig:
            removed_refs += count
            updated_files.append(rp)
            if not dry_run:
                md_path.write_bytes(updated.encode("utf-8"))

    remaining_by_pid: dict[str, list[str]] = {}
    for occ in occurrences:
        pid = occ.get("project_id")
        if not pid:
            continue
        if check_results.get(occ["url"], {}).get("status") != "broken":
            remaining_by_pid.setdefault(str(pid), []).append(occ["url"])

    broken_pids = {str(occ["project_id"]) for occ in broken_occs if occ.get("project_id")}
    reset_project_ids: list[str] = []
    promoted_project_ids: list[str] = []

    for proj in index_data.get("projects", []):
        if not isinstance(proj, dict) or proj.get("image_source") != "existing":
            continue
        pid = str(proj.get("id") or "")
        cur_url = str(proj.get("image_url") or "")
        cur_broken = check_results.get(cur_url, {}).get("status") == "broken"
        if pid not in broken_pids and not cur_broken:
            continue
        remaining = remaining_by_pid.get(pid, [])
        if remaining:
            if cur_broken and remaining[0] != cur_url:
                if not dry_run:
                    proj["image_url"] = remaining[0]
                promoted_project_ids.append(pid)
        else:
            if not dry_run:
                proj["has_image"] = False
                proj["image_source"] = "none"
                proj["image_url"] = None
            reset_project_ids.append(pid)

    if not dry_run:
        index_data.setdefault("summary", {})["with_image"] = sum(
            1 for p in index_data.get("projects", []) if p.get("has_image")
        )

    return {
        "dry_run": dry_run,
        "broken_references_found": len(broken_occs),
        "removed_references": removed_refs,
        "updated_markdown_files": len(updated_files),
        "updated_files": updated_files,
        "reset_projects": len(reset_project_ids),
        "reset_project_ids": sorted(reset_project_ids),
        "promoted_projects": len(promoted_project_ids),
        "promoted_project_ids": sorted(promoted_project_ids),
        "pruned_unindexed_references": sum(1 for occ in broken_occs if not occ.get("project_id")),
    }


def audit_existing_images(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    index_path: Path | None = None,
    dry_run: bool = True,
    prune_broken: bool = False,
    topic_filter: set[str] | None = None,
    workers: int = 8,
    timeout: float = EXISTING_IMAGE_DEFAULT_TIMEOUT,
    http_fn: HttpRequestFn = _aph._default_http_request,
) -> dict[str, Any]:
    """Audit historical external image liveness and optionally prune broken ones."""
    resolved_root = repo_root.expanduser().resolve()
    resolved_index = (index_path or (resolved_root / DEFAULT_INDEX_PATH)).resolve()
    if not resolved_index.is_file():
        raise FileNotFoundError(f"Projects index not found: {resolved_index}")

    index_data = json.loads(resolved_index.read_text(encoding="utf-8"))
    scanned_files, occurrences = scan_existing_images(resolved_root, index_data, topic_filter=topic_filter)
    unique_urls = sorted({occ["url"] for occ in occurrences})

    check_results: dict[str, dict[str, Any]] = {}
    if unique_urls:
        max_workers = max(1, min(workers, 16))
        if max_workers == 1 or len(unique_urls) <= 1:
            for url in unique_urls:
                check_results[url] = check_existing_image_url(url, timeout=timeout, http_fn=http_fn)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                fut_map = {
                    pool.submit(check_existing_image_url, url, timeout=timeout, http_fn=http_fn): url
                    for url in unique_urls
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    url = fut_map[fut]
                    try:
                        check_results[url] = fut.result()
                    except Exception as exc:
                        verdict, reason = _classify_request_exception(exc)
                        check_results[url] = {
                            "url": url,
                            "host": (urllib.parse.urlparse(url).hostname or "").lower(),
                            "status": verdict,
                            "method": "HEAD+GET",
                            "http_status": None,
                            "content_type": "",
                            "magic_type": None,
                            "content_length": None,
                            "reason": reason,
                        }

    by_domain: dict[str, dict[str, Any]] = {}
    seen_url_per_domain: dict[str, set[str]] = {}
    alive_refs = 0
    broken_refs = 0
    unreachable_refs = 0
    broken_entries: list[dict[str, Any]] = []
    unreachable_entries: list[dict[str, Any]] = []

    for occ in occurrences:
        url = occ["url"]
        res = check_results[url]
        host = res["host"] or occ["host"]
        bucket = by_domain.setdefault(
            host,
            {
                "total_references": 0,
                "unique_urls": 0,
                "alive_urls": 0,
                "broken_urls": 0,
                "unreachable_urls": 0,
                "alive_references": 0,
                "broken_references": 0,
                "unreachable_references": 0,
                "reasons": {},
            },
        )
        seen_set = seen_url_per_domain.setdefault(host, set())
        bucket["total_references"] += 1
        st = res["status"]
        if st == "alive":
            bucket["alive_references"] += 1
            alive_refs += 1
        elif st == "broken":
            bucket["broken_references"] += 1
            broken_refs += 1
        else:
            bucket["unreachable_references"] += 1
            unreachable_refs += 1
        if url not in seen_set:
            seen_set.add(url)
            bucket["unique_urls"] += 1
            if st == "alive":
                bucket["alive_urls"] += 1
            elif st == "broken":
                bucket["broken_urls"] += 1
            else:
                bucket["unreachable_urls"] += 1
        if st != "alive":
            rkey = res["reason"]
            bucket["reasons"][rkey] = bucket["reasons"].get(rkey, 0) + 1
            entry = {
                "repo_path": occ["repo_path"],
                "line_no": occ["line_no"],
                "anchor": occ["anchor"],
                "title": occ["title"],
                "project_id": occ["project_id"],
                "in_h2_section": occ["in_h2_section"],
                "url": url,
                "host": host,
                "status": st,
                "http_status": res["http_status"],
                "method": res["method"],
                "content_type": res["content_type"],
                "reason": res["reason"],
            }
            if st == "broken":
                broken_entries.append(entry)
            else:
                unreachable_entries.append(entry)

    sorted_domains = dict(sorted(by_domain.items(), key=lambda kv: (-kv[1]["total_references"], kv[0])))
    report: dict[str, Any] = {
        "repo_root": str(resolved_root),
        "index_path": str(resolved_index),
        "dry_run": dry_run,
        "prune_broken": prune_broken,
        "scanned_files": scanned_files,
        "total_references": len(occurrences),
        "h2_references": sum(1 for occ in occurrences if occ["in_h2_section"]),
        "legacy_outside_h2_references": sum(1 for occ in occurrences if not occ["in_h2_section"]),
        "unique_urls": len(unique_urls),
        "alive_urls": sum(1 for r in check_results.values() if r["status"] == "alive"),
        "broken_urls": sum(1 for r in check_results.values() if r["status"] == "broken"),
        "unreachable_urls": sum(1 for r in check_results.values() if r["status"] == "unreachable"),
        "alive_references": alive_refs,
        "broken_references": broken_refs,
        "unreachable_references": unreachable_refs,
        "by_domain": sorted_domains,
        "broken_entries": broken_entries,
        "unreachable_entries": unreachable_entries,
    }

    if prune_broken:
        prune_report = prune_broken_existing_images(
            resolved_root,
            index_data,
            occurrences,
            check_results,
            dry_run=dry_run,
        )
        report["pruned"] = prune_report
        if not dry_run and (
            prune_report["removed_references"] > 0
            or prune_report["reset_projects"] > 0
            or prune_report["promoted_projects"] > 0
        ):
            _aph._atomic_write_text(resolved_index, json.dumps(index_data, ensure_ascii=False, indent=2) + "\n")
            report["report_refreshed"] = _refresh_dead_links_report(resolved_root, index_data)

    return report


def _refresh_dead_links_report(repo_root: Path, index_data: dict[str, Any]) -> bool:
    """Refresh docs/dead-links-audit.md when it exists so with_image stats stay in sync."""
    report_path = (repo_root / _aph.DEFAULT_REPORT_PATH).resolve()
    if not report_path.is_file():
        return False
    _aph._atomic_write_text(report_path, _aph.render_dead_links_report(index_data))
    return True


def enrich_images(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    index_path: Path | None = None,
    dry_run: bool = False,
    online_only: bool = False,
    max_local_mb: float = DEFAULT_MAX_LOCAL_MB,
    limit: int | None = None,
    topic_filter: set[str] | None = None,
    workers: int = 6,
    timeout: float = 10.0,
    export_manifest: Path | None = None,
    apply_manifest: Path | None = None,
    http_fn: HttpRequestFn = _aph._default_http_request,
) -> dict[str, Any]:
    """Run image enrichment pipeline and persist updated index and Markdown files."""
    resolved_root = repo_root.expanduser().resolve()
    resolved_index = (index_path or (resolved_root / DEFAULT_INDEX_PATH)).resolve()
    if not resolved_index.is_file():
        raise FileNotFoundError(f"Projects index not found: {resolved_index}")

    index_data = json.loads(resolved_index.read_text(encoding="utf-8"))
    projects: list[dict[str, Any]] = index_data.get("projects", [])
    report: dict[str, Any] = {
        "repo_root": str(resolved_root),
        "index_path": str(resolved_index),
        "dry_run": dry_run,
        "online_only": online_only,
        "enriched": 0,
        "failed": 0,
        "updated_markdown_files": 0,
        "by_source": {},
    }

    if apply_manifest is not None:
        manifest_report = apply_local_manifest(
            resolved_root,
            index_data,
            apply_manifest.resolve(),
            max_local_mb=max_local_mb,
            dry_run=dry_run,
        )
        report["apply_manifest"] = manifest_report
        report["enriched"] += manifest_report["applied"]
        report["updated_markdown_files"] += manifest_report["updated_markdown_files"]
        if not dry_run:
            _aph._atomic_write_text(resolved_index, json.dumps(index_data, ensure_ascii=False, indent=2) + "\n")
            report["report_refreshed"] = _refresh_dead_links_report(resolved_root, index_data)
        if export_manifest is not None:
            exp = export_missing_manifest(index_data, export_manifest.resolve())
            report["exported_missing"] = exp["count"]
        return report

    targets = [
        p
        for p in projects
        if p.get("lifecycle") == "active"
        and (not p.get("has_image") or p.get("image_source") == "none")
        and (not topic_filter or p.get("topic_id") in topic_filter)
    ]
    if limit is not None and limit >= 0:
        targets = targets[:limit]

    github_token = os.environ.get("GITHUB_TOKEN") or None
    max_local_bytes = int(max_local_mb * 1024 * 1024)
    results: dict[str, tuple[bool, str, str]] = {}

    errors: list[dict[str, str]] = []
    if not dry_run and targets:
        max_workers = max(1, min(workers, 12))
        if max_workers == 1 or len(targets) <= 1 or not online_only:
            for proj in targets:
                try:
                    results[proj["id"]] = resolve_image_for_project(
                        proj,
                        repo_root=resolved_root,
                        online_only=online_only,
                        max_local_bytes=max_local_bytes,
                        github_token=github_token,
                        timeout=timeout,
                        http_fn=http_fn,
                    )
                except Exception as exc:
                    errors.append({"id": str(proj.get("id", "")), "error": str(exc)})
                    results[proj["id"]] = (False, "", "none")
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                fut_map = {
                    pool.submit(
                        resolve_image_for_project,
                        proj,
                        repo_root=resolved_root,
                        online_only=online_only,
                        max_local_bytes=max_local_bytes,
                        github_token=github_token,
                        timeout=timeout,
                        http_fn=http_fn,
                    ): proj["id"]
                    for proj in targets
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    pid = fut_map[fut]
                    try:
                        results[pid] = fut.result()
                    except Exception as exc:
                        errors.append({"id": str(pid), "error": str(exc)})
                        results[pid] = (False, "", "none")
    if errors:
        report["errors"] = errors

    md_cache: dict[str, str] = {}
    md_dirty: set[str] = set()
    by_source: dict[str, int] = {}

    for proj in targets:
        if dry_run:
            continue
        ok, img_url, img_src = results.get(proj["id"], (False, "", "none"))
        if not ok:
            report["failed"] += 1
            continue
        proj["has_image"] = True
        proj["image_url"] = img_url
        proj["image_source"] = img_src
        by_source[img_src] = by_source.get(img_src, 0) + 1
        report["enriched"] += 1

        rp = proj["repo_path"]
        md_path = resolved_root / rp
        if md_path.is_file():
            if rp not in md_cache:
                md_cache[rp] = md_path.read_bytes().decode("utf-8")
            md_src = _markdown_img_src(img_url, md_path, resolved_root)
            updated_text, changed = insert_cover_into_text(md_cache[rp], proj, md_src)
            if changed:
                md_cache[rp] = updated_text
                md_dirty.add(rp)

    report["by_source"] = by_source
    report["candidates"] = len(targets)
    report["updated_markdown_files"] = len(md_dirty)
    index_data.setdefault("summary", {})["with_image"] = sum(
        1 for p in projects if p.get("has_image")
    )

    if not dry_run:
        for rp in sorted(md_dirty):
            (resolved_root / rp).write_bytes(md_cache[rp].encode("utf-8"))
        _aph._atomic_write_text(resolved_index, json.dumps(index_data, ensure_ascii=False, indent=2) + "\n")
        report["report_refreshed"] = _refresh_dead_links_report(resolved_root, index_data)

    if export_manifest is not None:
        exp = export_missing_manifest(index_data, export_manifest.resolve())
        report["exported_missing"] = exp["count"]

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrich active AI-Compass projects lacking preview images."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--index", type=Path, default=None, help="Override path to projects_index.json.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect targets without network calls or writes.")
    parser.add_argument("--apply", action="store_true", help="Apply destructive operations such as --gc-orphans.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verification mode for --gc-orphans: exit with code 1 if any orphan media file exists.",
    )
    parser.add_argument(
        "--gc-orphans",
        action="store_true",
        help="Inspect or remove unreferenced files in picture/projects/ (dry-run by default; pass --apply to delete).",
    )
    parser.add_argument(
        "--online-only",
        action="store_true",
        help="Do not download local WebPs; use verified remote URLs and GitHub OpenGraph only.",
    )
    parser.add_argument(
        "--max-local-mb",
        type=float,
        default=DEFAULT_MAX_LOCAL_MB,
        help="Hard cap on total size of picture/projects/ in MB (default: 50).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of candidate projects.")
    parser.add_argument("--topic", type=str, default=None, help="Comma-separated topic_id filter.")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent workers for --online-only or image checks.")
    parser.add_argument("--timeout", type=float, default=10.0, help="HTTP timeout in seconds.")
    parser.add_argument(
        "--check-existing-images",
        action="store_true",
        help="Check liveness of historical external images outside ai-compass:cover blocks (read-only by default).",
    )
    parser.add_argument(
        "--prune-broken-existing",
        action="store_true",
        help="Remove confirmed-broken historical external image references and reset affected index entries (honors --dry-run).",
    )
    parser.add_argument("--export-missing-manifest", type=Path, default=None)
    parser.add_argument("--apply-local-manifest", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    topic_filter = (
        {tok.strip() for tok in args.topic.split(",") if tok.strip()} if args.topic else None
    )
    try:
        if args.gc_orphans:
            do_apply = bool(args.apply and not args.dry_run and not args.check)
            report = gc_orphan_images(
                repo_root=args.repo_root,
                index_path=args.index,
                apply=do_apply,
            )
            if args.check:
                report["check"] = True
                report["passed"] = report["orphan_count"] == 0
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if args.check and report["orphan_count"] > 0:
                return 1
            return 0
        if args.check_existing_images or args.prune_broken_existing:
            effective_dry_run = bool(args.dry_run or not args.prune_broken_existing)
            effective_timeout = (
                min(args.timeout, EXISTING_IMAGE_DEFAULT_TIMEOUT)
                if args.timeout == 10.0
                else args.timeout
            )
            report = audit_existing_images(
                repo_root=args.repo_root,
                index_path=args.index,
                dry_run=effective_dry_run,
                prune_broken=args.prune_broken_existing,
                topic_filter=topic_filter,
                workers=args.workers,
                timeout=effective_timeout,
            )
        else:
            report = enrich_images(
                repo_root=args.repo_root,
                index_path=args.index,
                dry_run=args.dry_run,
                online_only=args.online_only,
                max_local_mb=args.max_local_mb,
                limit=args.limit,
                topic_filter=topic_filter,
                workers=args.workers,
                timeout=args.timeout,
                export_manifest=args.export_missing_manifest,
                apply_manifest=args.apply_local_manifest,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
