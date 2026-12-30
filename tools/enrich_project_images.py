#!/usr/bin/env python3
"""Enrich active AI-Compass projects lacking preview images via a three-tier pipeline.

Tier 1 (GitHub): Parse top real images from the default branch README (filtering badges,
shields, star charts, avatars, and tiny icons), validate reachability and content-type,
and fall back to ``https://opengraph.githubassets.com/1/<owner>/<repo>``.

Tier 2 (Non-GitHub): Extract ``og:image`` / ``twitter:image`` from official pages or top
real images from HuggingFace READMEs. Direct stable links <= 1.5 MB are hotlinked; hotlink-
protected or oversized images can be resized to <= 800px, <= 60 KB WebP in ``picture/projects/``
when ``--online-only`` is not set and total directory size remains within ``--max-local-mb``.

Tier 3 (Offline manifest): Export remaining missing active entries via
``--export-missing-manifest`` and apply externally rendered local images via
``--apply-local-manifest`` (converted to <= 800px, <= 60 KB WebP).

Writes idempotent ``<!-- ai-compass:cover start/end -->`` blocks into Markdown and updates
``has_image``, ``image_url``, ``image_source``, and ``summary.with_image`` in
``content-meta/projects_index.json``.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime as dt
import html
import http.client
import io
import json
import os
import posixpath
import re
import shutil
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

COVER_START_MARKER = "<!-- ai-compass:cover start -->"
COVER_END_MARKER = "<!-- ai-compass:cover end -->"
COVER_BLOCK_RE = re.compile(
    r"<!--\s*ai-compass:cover\s+start\s*-->.*?<!--\s*ai-compass:cover\s+end\s*-->",
    re.DOTALL,
)
META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
ATTR_RE = re.compile(r"""([a-zA-Z0-9_:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""")
GITHUB_BLOB_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$",
    re.IGNORECASE,
)

HttpRequestFn = Callable[..., tuple[int, dict[str, str], bytes]]


def _parse_html_attrs(tag: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for m in ATTR_RE.finditer(tag):
        key = m.group(1).lower()
        val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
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
    # Strip fenced code blocks.
    head = re.sub(r"(?ms)^(`{3,}|~{3,}).*?^\1\s*$", "", head)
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
    """Resize image bytes to <= max_width and save as WebP <= max_bytes."""
    if Image is None:
        raise RuntimeError("Pillow is required to convert images to WebP")
    with Image.open(io.BytesIO(raw_bytes)) as img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.mode else "RGB")
        # Composite alpha onto clean white background for compact predictable WebP.
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            working = bg
        else:
            working = img.copy()

        width_steps = [min(working.width, max_width)]
        for w in (720, 640, 560, 480, 400):
            if w < width_steps[0]:
                width_steps.append(w)

        quality_steps = (82, 74, 66, 58, 50, 42, 34, 26)
        best_blob = b""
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
                if not best_blob or len(blob) < len(best_blob):
                    best_blob = blob
                if len(blob) <= max_bytes:
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    dest_path.write_bytes(blob)
                    return len(blob)

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(best_blob)
        return len(best_blob)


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
) -> tuple[bool, str, int | None, bytes]:
    """Verify an image URL returns HTTP 200 with image/* content type.

    Returns ``(ok, content_type, content_length, body_bytes)``.
    """
    headers: dict[str, str] = {"Accept": "image/*,*/*;q=0.8"}
    if referer:
        headers["Referer"] = referer

    if not fetch_body:
        try:
            status, resp_headers, _ = http_fn(url, method="HEAD", headers=headers, timeout=timeout, max_read_bytes=0)
            ct = resp_headers.get("content-type", "").split(";", 1)[0].strip().lower()
            cl_raw = resp_headers.get("content-length", "")
            cl = int(cl_raw) if cl_raw.isdigit() else None
            if status == 200 and ct.startswith("image/") and ct != "image/x-icon":
                if cl is not None and cl < MIN_IMAGE_BYTES and ct != "image/svg+xml":
                    return False, ct, cl, b""
                return True, ct, cl, b""
            if status in (403, 405, 406, 501):
                pass  # Retry with GET below.
            elif status != 200:
                return False, ct, cl, b""
        except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, UnicodeError, ValueError):
            pass

    try:
        limit = MAX_DOWNLOAD_BYTES if fetch_body else MIN_IMAGE_BYTES * 2
        status, resp_headers, body = http_fn(url, method="GET", headers=headers, timeout=timeout, max_read_bytes=limit)
        ct = resp_headers.get("content-type", "").split(";", 1)[0].strip().lower()
        cl_raw = resp_headers.get("content-length", "")
        cl = int(cl_raw) if cl_raw.isdigit() else (len(body) if fetch_body else None)
        if status == 200 and ct.startswith("image/") and ct != "image/x-icon":
            if ct != "image/svg+xml" and (cl is not None and cl < MIN_IMAGE_BYTES or (body and len(body) < MIN_IMAGE_BYTES and (cl is None or cl < MIN_IMAGE_BYTES))):
                return False, ct, cl, b""
            return True, ct, cl, body
        return False, ct, cl, b""
    except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, UnicodeError, ValueError):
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
    except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, UnicodeError, ValueError):
        pass

    raw_url = f"https://raw.githubusercontent.com/{owner_repo}/HEAD/README.md"
    try:
        status, _, raw = http_fn(raw_url, method="GET", headers={}, timeout=timeout, max_read_bytes=512 * 1024)
        if status == 200 and raw:
            return raw.decode("utf-8", errors="replace"), "HEAD", ""
    except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, UnicodeError, ValueError):
        pass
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
        if cl is None or cl <= MAX_REMOTE_IMAGE_BYTES:
            return True, candidate_url, remote_source

    if online_only or Image is None:
        return False, "", "none"

    media_dir = repo_root / LOCAL_MEDIA_REL_DIR
    current_size = dir_size_bytes(media_dir)
    if current_size >= max_local_bytes:
        return False, "", "none"

    # Attempt download (with Referer fallback for hotlink-protected assets).
    dl_ok, dl_ct, _, body = _probe_image_url(
        candidate_url,
        timeout=timeout,
        referer=None if ok else referer,
        http_fn=http_fn,
        fetch_body=True,
    )
    if not dl_ok or not body or dl_ct == "image/svg+xml":
        return False, "", "none"

    dest_path = media_dir / f"{slug}.webp"
    try:
        written = convert_image_bytes_to_webp(body, dest_path)
    except Exception:
        return False, "", "none"
    if current_size + written > max_local_bytes:
        dest_path.unlink(missing_ok=True)
        return False, "", "none"
    return True, f"{LOCAL_MEDIA_REL_DIR}/{slug}.webp", "local_webp"


def make_project_slug(project: dict[str, Any]) -> str:
    """Produce a stable unique slug for local image filenames under picture/projects/."""
    raw = f"{project.get('topic_id', 't')}-{project.get('anchor', 'item')}"
    cleaned = re.sub(r"[^a-zA-Z0-9-]+", "-", raw.lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return (cleaned[:64].rstrip("-") or "project")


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
    """Run Tier 1 (GitHub) and Tier 2 (HF/site OG) enrichment for a single project."""
    slug = make_project_slug(project)
    gh_repo = project.get("github_repo")
    hf_repo = project.get("hf_repo")
    primary_url = str(project.get("primary_url") or "")

    # Tier 1: GitHub README top image -> fallback opengraph.githubassets.com
    if isinstance(gh_repo, str) and gh_repo:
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

    # Tier 2a: HuggingFace README top image
    if isinstance(hf_repo, str) and hf_repo:
        kind = "models"
        m = re.search(r"huggingface\.co/(models|datasets|spaces)/", primary_url, re.IGNORECASE)
        if m:
            kind = m.group(1).lower()
        base_prefix = f"https://huggingface.co/{'' if kind == 'models' else kind + '/'}{hf_repo}"
        hf_readme_url = f"{base_prefix}/raw/main/README.md"
        try:
            status, _, raw = http_fn(hf_readme_url, method="GET", headers={}, timeout=timeout, max_read_bytes=256 * 1024)
            if status == 200 and raw:
                text = raw.decode("utf-8", errors="replace")
                candidates = extract_readme_image_candidates(
                    text,
                    resolver=lambda u: u if u.startswith(("http://", "https://")) else f"{base_prefix}/resolve/main/{u.lstrip('./')}",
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
        except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, UnicodeError, ValueError):
            pass

    # Tier 2b: Official site og:image / twitter:image
    if primary_url.startswith(("http://", "https://")) and "github.com/" not in primary_url.lower():
        try:
            status, resp_headers, raw = http_fn(
                primary_url,
                method="GET",
                headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"},
                timeout=timeout,
                max_read_bytes=MAX_HTML_BYTES,
            )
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
        except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, UnicodeError, ValueError):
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
    """Idempotently insert or update ai-compass:cover inside the matching H2 section."""
    newline = "\r\n" if "\r\n" in text and text.count("\r\n") >= text.count("\n") // 2 else "\n"
    trailing_newline = text.endswith(("\n", "\r\n"))
    lines = text.splitlines()
    target_anchor = str(project.get("anchor") or "").strip()
    target_title_key = _apa._normalize_title_key(str(project.get("title") or ""))

    headings: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(lines):
        fm = _aph.FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue
        if in_fence:
            continue
        hm = _aph.H2_RE.match(line)
        if hm:
            headings.append((idx, hm.group(1).strip()))

    cover_block = format_cover_block(img_src, str(project.get("title") or ""))
    cover_lines = cover_block.splitlines()
    used_anchors: dict[str, int] = {}

    # Pass 1: collect all non-chrome sections with deduplicated anchors matching audit_projects_health.
    sections: list[tuple[int, int, str, str]] = []
    for pos, (h_idx, title) in enumerate(headings):
        if title in _aph.PAGE_CHROME_H2:
            continue
        end_idx = headings[pos + 1][0] if pos + 1 < len(headings) else len(lines)
        sec_end = end_idx
        if pos + 1 < len(headings):
            trim = end_idx - 1
            while trim > h_idx:
                s = lines[trim].strip()
                if not s or _aph.HRULE_RE.match(s) or _aph.ANCHOR_TAG_RE.fullmatch(s) or (
                    s.startswith("<!--")
                    and s.endswith("-->")
                    and ("github-issue-resource" in s or "ai-compass-weekly-highlight-sync" in s)
                ):
                    trim -= 1
                    continue
                break
            sec_end = trim + 1

        _, pre_anchor = _aph._collect_pre_context(lines, h_idx)
        sec_anchor = pre_anchor
        if not sec_anchor:
            post_check = "\n".join(lines[h_idx + 1 : min(sec_end, h_idx + 6)])
            am = _aph.ANCHOR_TAG_RE.search(post_check)
            if am:
                sec_anchor = am.group(1).strip()
        if not sec_anchor:
            sec_anchor = _aph.slugify_title(title)

        count = used_anchors.get(sec_anchor, 0) + 1
        used_anchors[sec_anchor] = count
        if count > 1:
            sec_anchor = f"{sec_anchor}-{count}"
        sections.append((h_idx, sec_end, title, sec_anchor))

    # Pass 2: strictly prefer exact anchor match; only fall back to title if anchor is absent.
    target = next((s for s in sections if target_anchor and s[3] == target_anchor), None)
    if target is None and target_title_key:
        target = next((s for s in sections if _apa._normalize_title_key(s[2]) == target_title_key), None)
    if target is None:
        return text, False

    h_idx, sec_end, _, _ = target
    sec_text = "\n".join(lines[h_idx:sec_end])
    if COVER_BLOCK_RE.search(sec_text):
        new_sec_text = COVER_BLOCK_RE.sub(cover_block, sec_text, count=1)
        if new_sec_text == sec_text:
            return text, False
        lines[h_idx:sec_end] = new_sec_text.splitlines()
    else:
        # Place after H2 + anchor comments + ai-compass:meta + status-note block.
        insert_at = _aph.find_header_insert_offset(lines, h_idx + 1, sec_end)
        while insert_at < sec_end:
            s = lines[insert_at].strip()
            if not s:
                look = insert_at + 1
                while look < sec_end and not lines[look].strip():
                    look += 1
                if look < sec_end and (
                    _apa.META_LINE_RE.match(lines[look])
                    or lines[look].strip() == _apa.STATUS_START_MARKER
                ):
                    insert_at = look
                    continue
                break
            if _apa.META_LINE_RE.match(lines[insert_at]):
                insert_at += 1
                continue
            if s == _apa.STATUS_START_MARKER:
                end_marker_idx = insert_at + 1
                while end_marker_idx < sec_end and lines[end_marker_idx].strip() != _apa.STATUS_END_MARKER:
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
    media_dir = repo_root / LOCAL_MEDIA_REL_DIR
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

        slug = str(entry.get("slug") or make_project_slug(proj))
        dest_rel = f"{LOCAL_MEDIA_REL_DIR}/{slug}.webp"
        dest_path = repo_root / dest_rel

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
                md_cache[rp] = md_path.read_text(encoding="utf-8")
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
            (repo_root / rp).write_text(md_cache[rp], encoding="utf-8", newline="")

    index_data.setdefault("summary", {})["with_image"] = sum(
        1 for p in index_data.get("projects", []) if p.get("has_image")
    )
    return {
        "applied": applied,
        "skipped": skipped,
        "updated_markdown_files": len(md_dirty),
        "errors": errors,
    }


def _refresh_dead_links_report(repo_root: Path, index_data: dict[str, Any]) -> bool:
    """Refresh docs/dead-links-audit.md when it exists so with_image stats stay in sync."""
    report_path = (repo_root / _aph.DEFAULT_REPORT_PATH).resolve()
    if not report_path.is_file():
        return False
    report_path.write_text(_aph.render_dead_links_report(index_data), encoding="utf-8")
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
            resolved_index.write_text(json.dumps(index_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
            # Serialize when writing local WebPs so --max-local-mb accounting is exact.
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
                md_cache[rp] = md_path.read_text(encoding="utf-8")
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
            (resolved_root / rp).write_text(md_cache[rp], encoding="utf-8", newline="")
        resolved_index.write_text(json.dumps(index_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
    parser.add_argument("--workers", type=int, default=6, help="Concurrent workers for --online-only mode.")
    parser.add_argument("--timeout", type=float, default=10.0, help="HTTP timeout in seconds.")
    parser.add_argument("--export-missing-manifest", type=Path, default=None)
    parser.add_argument("--apply-local-manifest", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    topic_filter = (
        {tok.strip() for tok in args.topic.split(",") if tok.strip()} if args.topic else None
    )
    try:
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
