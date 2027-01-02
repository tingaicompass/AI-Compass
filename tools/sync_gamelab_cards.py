#!/usr/bin/env python3
"""Sync formally tested & live Game Lab showcase cards into the public AI-Compass repo.

Design invariants:
1. Only formally verified, deployed live games (`status == "live"` with a valid
   public `https://` `live_url`) are written under ``12.AI游戏开发/games/<slug>/``.
2. Unpublished drafts are NEVER written inside the public repository. When
   ``--include-drafts`` is enabled, draft summaries may only be exported to an
   explicit ``--drafts-out-dir`` that resolves outside ``--repo-root``.
3. External project directories (``--projects-root``, ``--gamelab-dir``) are
   strictly read-only and must be passed via CLI flags or environment variables
   (``GAMELAB_PROJECTS_ROOT``, ``GAMELAB_DIR``) — never hardcoded.
4. Fail-closed privacy guard: every rendered buffer is scanned through
   ``tools/privacy_guard.py`` BEFORE any file is written to disk. Any violation
   aborts the entire sync with zero files written.
5. Never modifies sibling topic docs such as ``12.1 主流游戏引擎与3D基建.md`` or
   ``AI游戏开发.md``.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

try:
    import privacy_guard as _privacy_guard
except ImportError:  # pragma: no cover
    from tools import privacy_guard as _privacy_guard  # type: ignore[no-redef]

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
GAMES_REL_DIR = Path("12.AI游戏开发") / "games"
SHOWCASE_README_REL = GAMES_REL_DIR / "README.md"
SHOWCASE_HEADING = "## 已上线作品展厅"
MARKER_START = "<!-- GAMELAB_SHOWCASE_TABLE:START -->"
MARKER_END = "<!-- GAMELAB_SHOWCASE_TABLE:END -->"
PLACEHOLDER_ROW = (
    "| — | *首批自研 3D 互动作品已完成本地打磨，上线公开试玩后第一时间发布于此* "
    "| Three.js / Godot 4 / Phaser | 即将上线 | 即将开放 |"
)
TABLE_HEADER_LINES = (
    "| 编号 | 作品名 | 类型与引擎 | 在线试玩 | 源码与技术复盘 |",
    "| --- | --- | --- | --- | --- |",
)

MAX_COVER_BYTES = 300 * 1024  # 300 KB hard ceiling for public repo covers
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")
PROJECT_GLOB = "ai-compass-*-3d"
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
URL_RE = re.compile(r"https?://[^\s<>)\"'\]\[]+")

DIRTY_QUERY_PARAMS = frozenset(
    {
        "xsec_token",
        "xsec_source",
        "share_token",
        "share_id",
        "spm",
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "tt_from",
        "apptime",
    }
)

KNOWN_LICENSES = (
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "MIT",
    "Apache-2.0",
    "BSD-3-Clause",
    "GPL-3.0",
)

MISSING_ATTRIBUTION_LABEL = "待补证（缺失 ATTRIBUTION.md）"
UNIDENTIFIED_LICENSE_LABEL = "待补证（ATTRIBUTION.md 未识别明确许可证）"


class PrivacyGuardError(ValueError):
    """Raised when generated public content fails privacy_guard scanning."""


@dataclass
class AttributionSummary:
    exists: bool = False
    licenses: list[str] = field(default_factory=list)
    upstream_sources: list[tuple[str, str]] = field(default_factory=list)
    upstream_entries: list[tuple[str, str, str]] = field(default_factory=list)
    asset_count: int = 0
    has_original_3d: bool = False


@dataclass
class ScannedProject:
    slug: str
    project_dir: Path | None = None
    version: str = "v0.1.0"
    inferred_title_zh: str = ""
    inferred_summary_zh: str = ""
    inferred_tech_stack: list[str] = field(default_factory=list)
    inferred_track: str = ""
    git_remote_url: str = ""
    attribution: AttributionSummary = field(default_factory=AttributionSummary)


@dataclass
class GameRecord:
    slug: str
    status: str
    live_url: str
    repo_url: str
    title_zh: str
    title_en: str
    genre: str
    summary_zh: str
    summary_en: str
    tech_stack: list[str]
    track: str
    version: str
    verified_at: str
    highlights: list[str]
    controls: list[str]
    video_links: dict[str, str]
    attribution: AttributionSummary
    cover_source: Path | None = None
    cover_bytes: bytes | None = None
    skip_reason: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def is_live(self) -> bool:
        return self.status == "live" and bool(self.live_url) and not self.skip_reason


# ---------------------------------------------------------------------------
# Validation & privacy helpers
# ---------------------------------------------------------------------------


def assert_privacy_clean(rel_path: str, text: str) -> None:
    """Fail-closed privacy check via tools/privacy_guard.py."""
    if not text:
        return
    violations = _privacy_guard.scan_text(rel_path, text)
    if violations:
        details = "; ".join(f"L{v['line']}:{v['rule']}" for v in violations[:5])
        raise PrivacyGuardError(
            f"{rel_path}: privacy_guard blocked write ({len(violations)} violation(s): {details})"
        )


def validate_slug(slug: str) -> str:
    cleaned = str(slug or "").strip()
    if not cleaned or cleaned.startswith("_") or not SLUG_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid game slug: {slug!r}")
    return cleaned


def normalize_public_https_url(raw_url: Any, *, field_name: str = "url") -> str:
    """Validate and clean a public https:// URL; reject local/LAN/private URLs."""
    text = str(raw_url or "").strip().rstrip(".,;。，；）)]")
    if not text:
        return ""
    try:
        parsed = urlparse(text)
    except ValueError:
        return ""
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        return ""
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".internal", ".lan", ".home")):
        return ""
    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_global:
            return ""
    except ValueError:
        # Hostname, must contain at least one dot for a public domain
        if "." not in host:
            return ""

    if parsed.query:
        qs = parse_qs(parsed.query, keep_blank_values=False)
        filtered = {k: v for k, v in qs.items() if k.lower() not in DIRTY_QUERY_PARAMS}
        cleaned = urlunparse(parsed._replace(query=urlencode(filtered, doseq=True)))
    else:
        cleaned = text

    if _privacy_guard.scan_text(field_name, cleaned):
        return ""
    return cleaned


def validate_cover_webp(cover_path: Path) -> bytes:
    """Validate a WebP cover image against format, magic bytes, decode, and <= 300 KB limit."""
    resolved = cover_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Cover image not found: {cover_path.name}")
    if resolved.suffix.lower() != ".webp":
        raise ValueError(f"Cover image must be a .webp file, got: {resolved.name}")
    raw = resolved.read_bytes()
    if not raw:
        raise ValueError(f"Cover image is empty: {resolved.name}")
    if len(raw) > MAX_COVER_BYTES:
        raise ValueError(
            f"Cover image exceeds 300 KB limit ({len(raw)} bytes > {MAX_COVER_BYTES} bytes): {resolved.name}"
        )
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        raise ValueError(f"Cover image is not a valid WebP container: {resolved.name}")
    try:
        from PIL import Image

        with Image.open(resolved, formats=["WEBP"]) as img:
            img.load()
    except ImportError:
        print(f"WARNING: Pillow not installed; skipped pixel decode check for {resolved.name}", file=sys.stderr)
    except Exception as exc:
        raise ValueError(f"Cover image failed WebP decode verification ({resolved.name}): {exc}") from exc
    return raw


def _is_inside_directory(candidate: Path, parent: Path) -> bool:
    try:
        candidate.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _escape_md_cell(value: str) -> str:
    return re.sub(r"\s+", " ", value).replace("|", "\\|").strip()


def _slug_to_english_title(slug: str) -> str:
    core = slug
    if core.startswith("ai-compass-"):
        core = core[len("ai-compass-") :]
    parts = [p.upper() if p.lower() in {"3d", "2d", "ai", "vr"} else p.capitalize() for p in core.split("-") if p]
    return " ".join(parts) or slug


# ---------------------------------------------------------------------------
# Read-only project & metadata inspection
# ---------------------------------------------------------------------------


def _infer_stack_from_package(pkg: dict[str, Any], project_dir: Path) -> tuple[list[str], str, str]:
    deps: dict[str, str] = {}
    for key in ("dependencies", "devDependencies"):
        val = pkg.get(key)
        if isinstance(val, dict):
            deps.update({str(k).lower(): str(v) for k, v in val.items()})

    stack: list[str] = []
    track = ""

    if (project_dir / "project.godot").is_file():
        stack.append("Godot 4")
        stack.append("GDScript")
        track = "主力轨（Godot 4 · GDScript）"
    if "three" in deps:
        ver = deps["three"].lstrip("^~")
        minor = ver.split(".")[1] if len(ver.split(".")) >= 2 else ""
        stack.append(f"Three.js r{minor}" if minor.isdigit() else "Three.js")
        track = track or "3D 轻量网页轨（Three.js · TypeScript · Vite）"
    if "phaser" in deps:
        stack.append("Phaser 3")
        track = track or "2D 轻量网页轨（Phaser · TypeScript · Vite）"
    if "typescript" in deps:
        stack.append("TypeScript")
    if "vite" in deps:
        stack.append("Vite")
    if "vitest" in deps:
        stack.append("Vitest")

    raw_ver = str(pkg.get("version") or "0.1.0").strip()
    version = raw_ver if raw_ver.startswith("v") else f"v{raw_ver}"
    return stack, track or "轻量网页轨（Web · TypeScript）", version


def _parse_repo_readme_hints(readme_path: Path, slug: str) -> tuple[str, str]:
    """Read-only extraction of H1 title and opening paragraph (ignoring private leaks)."""
    if not readme_path.is_file():
        return "", ""
    text = readme_path.read_text(encoding="utf-8", errors="ignore")
    title = ""
    summary_lines: list[str] = []
    in_code = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if not title and line.startswith("# "):
            cand = line[2:].strip()
            cand = re.sub(rf"\s*[·—–-]\s*{re.escape(slug)}\s*$", "", cand, flags=re.IGNORECASE).strip()
            if cand and not _privacy_guard.scan_text("readme_title", cand):
                title = cand
            continue
        if title and line.startswith("## "):
            break
        if title and line and not line.startswith(("![", ">", "|", "-", "*")):
            if not _privacy_guard.scan_text("readme_summary", line):
                summary_lines.append(line)
                if len(" ".join(summary_lines)) >= 140:
                    break

    summary = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", " ".join(summary_lines))
    summary = re.sub(r"[`*_]+", "", summary).strip()
    return title, summary[:240]


def _extract_licenses_from_text(text: str) -> list[str]:
    """Extract canonical known open-source licenses mentioned in a single line or section."""
    found: list[str] = []
    for lic in KNOWN_LICENSES:
        if re.search(rf"(?<![A-Za-z0-9-]){re.escape(lic)}(?![A-Za-z0-9-])", text, re.IGNORECASE):
            found.append(lic)
    if "CC0-1.0" not in found and re.search(r"\bCC0\b", text, re.IGNORECASE):
        found.append("CC0-1.0")
    return found


def _detect_git_remote_https_url(project_dir: Path) -> str:
    """Read-only lookup of a repository's public HTTPS `origin` remote URL."""
    if not (project_dir / ".git").exists():
        return ""
    proc = subprocess.run(
        ["git", "-C", str(project_dir), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return ""
    raw = proc.stdout.strip()
    if not raw:
        return ""
    m_ssh = re.match(r"^(?:ssh://)?git@([^:/]+)[:/](.+?)(?:\.git)?/?$", raw)
    if m_ssh:
        candidate = f"https://{m_ssh.group(1)}/{m_ssh.group(2)}"
    else:
        candidate = re.sub(r"\.git/?$", "", raw)
    return normalize_public_https_url(candidate, field_name="git_remote_origin")


def _parse_attribution_summary(attr_path: Path) -> AttributionSummary:
    """Extract per-row / per-item license bindings & public upstream links without copying raw local prose."""
    if not attr_path.is_file():
        return AttributionSummary(exists=False)

    summary = AttributionSummary(exists=True)
    text = attr_path.read_text(encoding="utf-8", errors="ignore")

    if "原创" in text or "程序化自产" in text or "Blender" in text:
        summary.has_original_3d = True

    all_licenses: list[str] = []
    # Split into heading-scoped sections so table/list rows bind strictly to their own licenses,
    # and section-intro links only fall back to licenses within the same section (never file-wide).
    sections: list[list[str]] = [[]]
    for line in text.splitlines():
        if re.match(r"^\s*#{1,6}\s+", line) and sections[-1]:
            sections.append([line])
        else:
            sections[-1].append(line)

    # key -> [label, url, bound_licenses, is_exact_row_binding]
    entries_by_key: dict[str, tuple[str, str, list[str], bool]] = {}
    ordered_keys: list[str] = []

    for sec_lines in sections:
        sec_licenses: list[str] = []
        pending_sec_keys: list[str] = []

        for line in sec_lines:
            stripped = line.strip()
            line_lics = _extract_licenses_from_text(line)
            for lic in line_lics:
                if lic not in all_licenses:
                    all_licenses.append(lic)
                if lic not in sec_licenses:
                    sec_licenses.append(lic)

            raw_urls = URL_RE.findall(line)
            if not raw_urls:
                continue

            is_structured_item = stripped.startswith("|") or bool(re.match(r"^[-*+]\s+", stripped))
            for raw_url in raw_urls:
                cleaned = normalize_public_https_url(raw_url, field_name="attribution_url")
                if not cleaned:
                    continue
                parsed = urlparse(cleaned)
                host = (parsed.hostname or "").lower()
                if host in {"tingaicompass.github.io"}:
                    continue
                path_parts = [seg for seg in parsed.path.split("/") if seg]
                key = f"{host}/{path_parts[0]}" if path_parts else host
                label = host.removeprefix("www.")

                if key not in entries_by_key:
                    if len(ordered_keys) >= 8:
                        continue
                    ordered_keys.append(key)
                    entries_by_key[key] = (label, cleaned, list(line_lics), bool(line_lics))
                    if not line_lics and not is_structured_item:
                        pending_sec_keys.append(key)
                    elif not line_lics:
                        pending_sec_keys.append(key)
                else:
                    prev_label, prev_url, prev_lics, prev_exact = entries_by_key[key]
                    if line_lics:
                        if prev_exact:
                            merged = list(dict.fromkeys([*prev_lics, *line_lics]))
                        else:
                            merged = list(line_lics)
                        entries_by_key[key] = (prev_label, prev_url, merged, True)

        # Backfill section-scoped licenses ONLY for links in this section that had no inline license.
        if sec_licenses:
            for key in pending_sec_keys:
                prev_label, prev_url, prev_lics, prev_exact = entries_by_key[key]
                if not prev_exact and not prev_lics:
                    entries_by_key[key] = (prev_label, prev_url, list(sec_licenses), False)

    summary.licenses = all_licenses
    upstream_entries: list[tuple[str, str, str]] = []
    for key in ordered_keys:
        label, url, bound_lics, _ = entries_by_key[key]
        lic_label = " / ".join(bound_lics) if bound_lics else "见独立仓 ATTRIBUTION.md"
        upstream_entries.append((label, url, lic_label))
    summary.upstream_entries = upstream_entries
    summary.upstream_sources = [(label, url) for label, url, _ in upstream_entries]

    # Count table asset rows referencing .hdr / .glb / .webp / .ogg / .wav
    asset_rows = sum(
        1
        for line in text.splitlines()
        if line.strip().startswith("|")
        and re.search(r"\.(?:glb|gltf|hdr|webp|png|ogg|wav|mp3)\b", line, re.IGNORECASE)
    )
    summary.asset_count = asset_rows
    return summary


def scan_game_projects(projects_root: Path) -> dict[str, ScannedProject]:
    """Read-only scan of `<projects_root>/ai-compass-*-3d` directories."""
    resolved = projects_root.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Projects root directory does not exist: {resolved}")

    scanned: dict[str, ScannedProject] = {}
    for entry in sorted(resolved.glob(PROJECT_GLOB)):
        if not entry.is_dir():
            continue
        slug = entry.name.strip()
        if not SLUG_RE.fullmatch(slug):
            continue

        pkg_data: dict[str, Any] = {}
        pkg_path = entry / "package.json"
        if pkg_path.is_file():
            try:
                loaded = json.loads(pkg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    pkg_data = loaded
            except (OSError, json.JSONDecodeError):
                pkg_data = {}

        stack, track, version = _infer_stack_from_package(pkg_data, entry)
        title_zh, summary_zh = _parse_repo_readme_hints(entry / "README.md", slug)
        if not summary_zh and isinstance(pkg_data.get("description"), str):
            desc = pkg_data["description"].strip()
            if desc and not _privacy_guard.scan_text("pkg_desc", desc):
                summary_zh = desc
        attr_path = entry / "ATTRIBUTION.md"
        if not attr_path.is_file():
            legacy_attr = entry / "public" / "models" / "ATTRIBUTION.md"
            if legacy_attr.is_file():
                attr_path = legacy_attr
        attribution = _parse_attribution_summary(attr_path)

        git_remote_url = _detect_git_remote_https_url(entry)

        scanned[slug] = ScannedProject(
            slug=slug,
            project_dir=entry,
            version=version,
            inferred_title_zh=title_zh,
            inferred_summary_zh=summary_zh,
            inferred_tech_stack=stack,
            inferred_track=track,
            git_remote_url=git_remote_url,
            attribution=attribution,
        )
    return scanned


def load_optional_gamelab_metadata(gamelab_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Optional read-only metadata lookup from an external metadata directory."""
    if gamelab_dir is None:
        return {}
    resolved = gamelab_dir.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Metadata directory does not exist: {resolved}")

    hints: dict[str, dict[str, Any]] = {}
    for candidate in (resolved / "catalog.json", resolved / "games.json", resolved / "docs" / "catalog.json"):
        if candidate.is_file():
            try:
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            mapping = loaded.get("games") if isinstance(loaded, dict) and isinstance(loaded.get("games"), dict) else loaded
            if isinstance(mapping, dict):
                for slug, rec in mapping.items():
                    if isinstance(rec, dict) and SLUG_RE.fullmatch(str(slug)):
                        hints[str(slug)] = dict(rec)
    return hints


def load_live_manifest(manifest_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load optional live manifest JSON mapping slug -> metadata dict."""
    if manifest_path is None:
        return {}
    resolved = manifest_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Live manifest not found: {resolved}")
    loaded = json.loads(resolved.read_text(encoding="utf-8"))
    if isinstance(loaded, dict) and isinstance(loaded.get("games"), dict):
        raw_map = loaded["games"]
    elif isinstance(loaded, dict) and isinstance(loaded.get("games"), list):
        raw_map = {}
        for item in loaded["games"]:
            if isinstance(item, dict) and item.get("slug"):
                raw_map[str(item["slug"])] = item
    elif isinstance(loaded, dict):
        raw_map = loaded
    else:
        raise ValueError("Live manifest must be a JSON object mapping slug -> metadata")

    normalized: dict[str, dict[str, Any]] = {}
    for raw_slug, rec in raw_map.items():
        slug = validate_slug(raw_slug)
        if not isinstance(rec, dict):
            raise ValueError(f"Manifest entry for {slug!r} must be an object")
        normalized[slug] = dict(rec)
    return normalized


def _normalize_str_list(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        return [seg.strip() for seg in re.split(r"[·,/、]+", raw) if seg.strip()]
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    return []


def _resolve_cover_path(
    raw_cover: Any,
    *,
    manifest_dir: Path | None,
    project_dir: Path | None,
) -> Path | None:
    text = str(raw_cover or "").strip()
    if not text:
        return None
    candidate = Path(text).expanduser()
    if candidate.is_absolute():
        return candidate
    if manifest_dir is not None and (manifest_dir / candidate).is_file():
        return manifest_dir / candidate
    if project_dir is not None and (project_dir / candidate).is_file():
        return project_dir / candidate
    return (manifest_dir / candidate) if manifest_dir is not None else candidate


def build_game_records(
    *,
    scanned: dict[str, ScannedProject],
    manifest: dict[str, dict[str, Any]],
    gamelab_hints: dict[str, dict[str, Any]],
    manifest_dir: Path | None = None,
) -> list[GameRecord]:
    """Merge read-only scanned projects, optional external hints, and live manifest."""
    all_slugs = sorted(set(scanned.keys()) | set(manifest.keys()))
    records: list[GameRecord] = []

    for slug in all_slugs:
        validate_slug(slug)
        proj = scanned.get(slug)
        hint = gamelab_hints.get(slug, {})
        meta = {**hint, **manifest.get(slug, {})}

        raw_status = str(meta.get("status") or "draft").strip().lower()
        raw_live_url = str(meta.get("live_url") or "").strip()
        if raw_status == "live" and raw_live_url:
            assert_privacy_clean(f"{slug}.live_url", raw_live_url)
        clean_live_url = normalize_public_https_url(raw_live_url, field_name=f"{slug}.live_url")

        skip_reason = ""
        if raw_status != "live":
            skip_reason = f"status={raw_status}"
        elif not clean_live_url:
            skip_reason = "missing_or_invalid_live_url"

        warnings: list[str] = []
        raw_repo_url = str(meta.get("repo_url") or "").strip()
        if raw_status == "live" and raw_repo_url:
            assert_privacy_clean(f"{slug}.repo_url", raw_repo_url)
        explicit_repo_url = (
            normalize_public_https_url(raw_repo_url, field_name=f"{slug}.repo_url")
            if raw_repo_url
            else ""
        )
        detected_remote_url = proj.git_remote_url if proj else ""
        repo_url = explicit_repo_url or detected_remote_url
        if not repo_url:
            warnings.append(
                f"{slug}: 未检测到公开 Git remote (origin) 且 manifest 未指定 repo_url，已留空源码仓库链接以避免 404"
            )

        title_zh = str(meta.get("title_zh") or (proj.inferred_title_zh if proj else "") or slug).strip()
        raw_title_en = str(meta.get("title_en") or "").strip()
        title_en = raw_title_en if (raw_title_en and not CJK_RE.search(raw_title_en)) else _slug_to_english_title(slug)

        genre = str(meta.get("genre") or "3D 互动游戏").strip()
        summary_zh = str(
            meta.get("summary_zh")
            or (proj.inferred_summary_zh if proj else "")
            or f"基于开源 Web 3D 工具链打造的互动体验《{title_zh}》。"
        ).strip()
        raw_summary_en = str(meta.get("summary_en") or "").strip()
        summary_en = (
            raw_summary_en
            if (raw_summary_en and not CJK_RE.search(raw_summary_en))
            else f"Playable browser 3D interactive game built with open-source web graphics ({title_en})."
        )

        manifest_stack = _normalize_str_list(meta.get("tech_stack"))
        tech_stack = manifest_stack or (list(proj.inferred_tech_stack) if proj else ["Three.js", "TypeScript", "Vite"])
        track = str(meta.get("track") or (proj.inferred_track if proj else "") or "3D 轻量网页轨（Three.js · TypeScript · Vite）").strip()
        version = str(meta.get("version") or (proj.version if proj else "v0.1.0")).strip()
        if version and not version.startswith("v"):
            version = f"v{version}"
        verified_at = str(meta.get("verified_at") or "").strip()
        highlights = _normalize_str_list(meta.get("highlights"))
        controls = _normalize_str_list(meta.get("controls"))

        raw_videos = meta.get("video_links") if isinstance(meta.get("video_links"), dict) else {}
        video_links: dict[str, str] = {}
        for k, v in raw_videos.items():
            cleaned_v = normalize_public_https_url(v, field_name=f"{slug}.video_links.{k}")
            if cleaned_v:
                video_links[str(k)] = cleaned_v

        attribution = proj.attribution if proj else AttributionSummary(exists=False)
        if not attribution.exists:
            warnings.append(f"{slug}: 缺失 ATTRIBUTION.md，许可清单已标为「{MISSING_ATTRIBUTION_LABEL}」")
        elif not attribution.licenses:
            warnings.append(f"{slug}: ATTRIBUTION.md 未识别明确开源许可证，已标为「{UNIDENTIFIED_LICENSE_LABEL}」")

        cover_source: Path | None = None
        cover_bytes: bytes | None = None
        if raw_status == "live" and not skip_reason:
            cover_source = _resolve_cover_path(
                meta.get("cover_path"),
                manifest_dir=manifest_dir,
                project_dir=proj.project_dir if proj else None,
            )
            if cover_source is not None:
                cover_bytes = validate_cover_webp(cover_source)

        records.append(
            GameRecord(
                slug=slug,
                status=raw_status,
                live_url=clean_live_url,
                repo_url=repo_url,
                title_zh=title_zh,
                title_en=title_en,
                genre=genre,
                summary_zh=summary_zh,
                summary_en=summary_en,
                tech_stack=tech_stack,
                track=track,
                version=version,
                verified_at=verified_at,
                highlights=highlights,
                controls=controls,
                video_links=video_links,
                attribution=attribution,
                cover_source=cover_source,
                cover_bytes=cover_bytes,
                skip_reason=skip_reason,
                warnings=warnings,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Markdown rendering (template-aligned & idempotent showcase table)
# ---------------------------------------------------------------------------


def render_game_card_markdown(game: GameRecord) -> str:
    """Render `12.AI游戏开发/games/<slug>/README.md` aligned with `_template/README.md`."""
    tech_line = " · ".join(game.tech_stack) if game.tech_stack else "Three.js · TypeScript · Vite"
    verified_label = game.verified_at or datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    has_cover = game.cover_bytes is not None

    lines: list[str] = [
        f"# {game.title_zh}（`{game.slug}`）",
        "",
        f"> **一句话定位**：{game.summary_zh}",
        f"> **English Tagline**: {game.summary_en}",
        "",
        f"- **英文名称**：`{game.title_en}`",
        f"- **作品类型**：`{game.genre}`",
        f"- **所属轨道**：`{game.track}`",
        f"- **技术栈**：`{tech_line}`",
        "- **当前状态**：`released`",
        f"- **在线试玩**：{game.live_url}",
        f"- **独立源码仓库**：{game.repo_url if game.repo_url else '待发布（未确认公开 Git 远端仓库）'}",
        f"- **当前版本**：`{game.version}`",
        f"- **真机验收日期**：`{verified_label}`",
    ]
    if has_cover:
        lines.append("- **封面预览**：`./cover.webp`")

    lines.extend(
        [
            "",
            "## 1. 成品演示视频与画面预览（外链规范）",
            "",
            "> **体积红线**：严禁将原始 `.mp4` / `.mov` 视频文件直接提交到 `AI-Compass` 仓库。封面图保持 `<= 300 KB`（WebP），成品演示视频统一填写外部平台链接或对应独立游戏仓的 GitHub Release 资产直链。",
            "",
            f"- **封面 / 实机预览图**：{'`./cover.webp`' if has_cover else '待补充（<= 300 KB WebP）'}",
            f"- **B 站实机演示 / Devlog**：{game.video_links.get('bilibili', '待补充')}",
            f"- **YouTube 实机演示**：{game.video_links.get('youtube', '待补充')}",
            f"- **小红书 / 抖音短视频**：{game.video_links.get('short_video', '待补充')}",
            f"- **高清直链（GitHub Release）**：{game.video_links.get('release', '待补充')}",
            "",
            "## 2. 核心玩法与操作说明",
            "",
            f"- **核心循环与目标**：{game.summary_zh}",
        ]
    )

    if game.highlights:
        lines.append("- **亮点机制**：")
        for hl in game.highlights:
            lines.append(f"  - {hl}")
    else:
        lines.append("- **亮点机制**：浏览器零安装即开即玩，兼顾桌面端与移动端触控体验。")

    if game.controls:
        lines.append("- **操作方式**：")
        for ctrl in game.controls:
            lines.append(f"  - {ctrl}")
    else:
        lines.extend(
            [
                "- **操作方式**：",
                "  - 视角 / 移动：鼠标拖拽或 `WASD` / 方向键",
                "  - 交互 / 触发：鼠标左键或 `Space`",
                "  - 暂停 / 重开：`P` / `R`（切标签页自动暂停）",
            ]
        )

    lines.extend(
        [
            "",
            "## 3. 技术栈与运行方式",
            "",
            f"- **游戏引擎 / 框架**：{tech_line}",
            f"- **目标发布平台**：Web（独立 GitHub Pages：{game.live_url}）",
            "",
            "```bash",
            "# Web 轻量轨道本地运行与校验",
            "npm ci && npm run dev",
            "npm run typecheck && npm test && npm run build",
            "```",
            "",
            "## 4. 素材来源与许可证合规清单",
            "",
            "> 本表汇总已核验的公开协议与上游开源资产来源；完整文件级清单以独立游戏仓库 `ATTRIBUTION.md` 为准。",
            "",
            "| 资产 / 依赖 | 来源 | 许可证 | 说明 |",
            "| --- | --- | --- | --- |",
            (
                f"| 游戏源码 | [独立游戏仓库]({game.repo_url}) | MIT | 独立构建与 GitHub Pages 部署 |"
                if game.repo_url
                else "| 游戏源码 | 独立游戏仓库（待发布确认） | MIT | 独立构建与 GitHub Pages 部署 |"
            ),
        ]
    )

    if not game.attribution.exists:
        lines.append(
            f"| 场景 / 3D / 音频资产 | 独立游戏仓 `ATTRIBUTION.md`（缺失） | {MISSING_ATTRIBUTION_LABEL} | 请补齐独立仓 `ATTRIBUTION.md` 并核验商用许可后重新同步 |"
        )
    elif game.attribution.upstream_entries:
        for label, url, bound_license in game.attribution.upstream_entries[:6]:
            lines.append(
                f"| 外部开源 / CC0 资产 | [{_escape_md_cell(label)}]({url}) | {_escape_md_cell(bound_license)} | 完整溯源见独立仓 `ATTRIBUTION.md` |"
            )
    elif game.attribution.upstream_sources:
        fallback_lic = " / ".join(game.attribution.licenses) if game.attribution.licenses else UNIDENTIFIED_LICENSE_LABEL
        for label, url in game.attribution.upstream_sources[:6]:
            lines.append(
                f"| 外部开源 / CC0 资产 | [{_escape_md_cell(label)}]({url}) | {_escape_md_cell(fallback_lic)} | 完整溯源见独立仓 `ATTRIBUTION.md` |"
            )
    else:
        fallback_lic = " / ".join(game.attribution.licenses) if game.attribution.licenses else UNIDENTIFIED_LICENSE_LABEL
        lines.append(
            f"| 场景 / 3D / 音频资产 | 独立游戏仓 `ATTRIBUTION.md` | {_escape_md_cell(fallback_lic)} | 仅引入经核验的可商用开源/CC0 或自产资产 |"
        )
    if game.attribution.has_original_3d:
        lines.append("| 原创 3D 英雄资产 | 独立游戏仓 Blender 脚本生成 | 项目原创 | glTF 2.0 自包含 `.glb`（`external_uris=0`） |")

    lines.extend(
        [
            "",
            "## 5. 上线与闭环核对",
            "",
            f"- [x] 已通过真机实测并部署公开试玩地址：{game.live_url}",
            f"- [x] 已同步登记至 [已上线作品展厅](../README.md#已上线作品展厅)",
            "",
            "## 6. 版本日志（Changelog）",
            "",
            f"- **`{game.version}`（{verified_label}）**：通过自动化测试与真机实测验收，正式开放浏览器在线试玩。",
            "",
        ]
    )
    return "\n".join(lines)


def render_showcase_table(live_games: list[GameRecord]) -> str:
    """Render the Markdown table for `## 已上线作品展厅`."""
    rows = list(TABLE_HEADER_LINES)
    if not live_games:
        rows.append(PLACEHOLDER_ROW)
        return "\n".join(rows)

    for idx, game in enumerate(live_games, start=1):
        num = f"{idx:02d}"
        name_cell = f"**{_escape_md_cell(game.title_zh)}**"
        if game.title_en and game.title_en.lower() != game.title_zh.lower():
            name_cell = f"{name_cell}（{_escape_md_cell(game.title_en)}）"
        primary_engine = game.tech_stack[0] if game.tech_stack else "Three.js"
        genre_cell = f"{_escape_md_cell(game.genre)} · {_escape_md_cell(primary_engine)}"
        play_cell = f"[在线试玩]({game.live_url})"
        archive_cell = f"[作品档案](./{game.slug}/README.md)"
        if game.repo_url:
            archive_cell = f"{archive_cell} · [独立源码]({game.repo_url})"
        rows.append(f"| {num} | {name_cell} | {genre_cell} | {play_cell} | {archive_cell} |")
    return "\n".join(rows)


def update_showcase_readme(readme_text: str, live_games: list[GameRecord]) -> str:
    """Idempotently update ONLY the showcase table section inside `12.AI游戏开发/games/README.md`."""
    table_block = render_showcase_table(live_games)

    # Mode 1: explicit HTML markers if present
    start_idx = readme_text.find(MARKER_START)
    end_idx = readme_text.find(MARKER_END)
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        before = readme_text[: start_idx + len(MARKER_START)]
        after = readme_text[end_idx:]
        return f"{before}\n{table_block}\n{after}"

    # Mode 2: locate the Markdown table immediately under `## 已上线作品展厅`
    lines = readme_text.splitlines()
    heading_idx: int | None = None
    for i, line in enumerate(lines):
        if line.strip() == SHOWCASE_HEADING:
            heading_idx = i
            break
    if heading_idx is None:
        raise ValueError(f"Showcase section heading {SHOWCASE_HEADING!r} not found in games/README.md")

    table_start: int | None = None
    table_end: int | None = None
    for i in range(heading_idx + 1, len(lines)):
        stripped = lines[i].strip()
        if table_start is None:
            if stripped.startswith("## ") or re.fullmatch(r"-{3,}", stripped):
                break
            if stripped.startswith("|") and stripped.endswith("|"):
                table_start = i
        else:
            if stripped.startswith("|") and stripped.endswith("|"):
                table_end = i + 1
            else:
                table_end = i
                break

    if table_start is None:
        raise ValueError("Showcase Markdown table not found under '## 已上线作品展厅'")
    if table_end is None:
        table_end = len(lines)

    new_lines = lines[:table_start] + table_block.splitlines() + lines[table_end:]
    trailing_newline = "\n" if readme_text.endswith("\n") else ""
    return "\n".join(new_lines) + trailing_newline


# ---------------------------------------------------------------------------
# Sync orchestrator
# ---------------------------------------------------------------------------


def sync_gamelab_cards(
    *,
    projects_root: Path,
    repo_root: Path = DEFAULT_REPO_ROOT,
    gamelab_dir: Path | None = None,
    live_manifest: Path | None = None,
    only_live: bool = True,
    include_drafts: bool = False,
    drafts_out_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run deterministic, privacy-guarded sync of formally live Game Lab cards."""
    resolved_repo = repo_root.expanduser().resolve()
    games_dir = resolved_repo / GAMES_REL_DIR
    showcase_readme_path = resolved_repo / SHOWCASE_README_REL

    if not showcase_readme_path.is_file():
        raise FileNotFoundError(f"Showcase README not found: {showcase_readme_path}")

    if include_drafts:
        if drafts_out_dir is None:
            raise ValueError("--include-drafts requires --drafts-out-dir outside the public repository")
        if _is_inside_directory(drafts_out_dir, resolved_repo):
            raise ValueError(
                "--drafts-out-dir must resolve strictly outside the public repository root"
            )
    elif drafts_out_dir is not None and _is_inside_directory(drafts_out_dir, resolved_repo):
        raise ValueError("--drafts-out-dir must resolve strictly outside the public repository root")

    # Stage 1: read-only scan & merge
    scanned = scan_game_projects(projects_root)
    gamelab_hints = load_optional_gamelab_metadata(gamelab_dir)
    manifest_data = load_live_manifest(live_manifest)
    manifest_dir = live_manifest.expanduser().resolve().parent if live_manifest is not None else None

    records = build_game_records(
        scanned=scanned,
        manifest=manifest_data,
        gamelab_hints=gamelab_hints,
        manifest_dir=manifest_dir,
    )

    live_games = [rec for rec in records if rec.is_live]
    draft_games = [rec for rec in records if not rec.is_live]

    # Stage 2: render ALL public buffers in memory & run fail-closed privacy checks BEFORE any write
    planned_text_writes: list[tuple[Path, str, str]] = []
    planned_binary_writes: list[tuple[Path, str, bytes]] = []

    for game in live_games:
        card_rel = (GAMES_REL_DIR / game.slug / "README.md").as_posix()
        card_md = render_game_card_markdown(game)
        assert_privacy_clean(card_rel, card_md)
        planned_text_writes.append((games_dir / game.slug / "README.md", card_rel, card_md))

        if game.cover_bytes is not None:
            cover_rel = (GAMES_REL_DIR / game.slug / "cover.webp").as_posix()
            planned_binary_writes.append((games_dir / game.slug / "cover.webp", cover_rel, game.cover_bytes))

    current_readme = showcase_readme_path.read_text(encoding="utf-8")
    updated_readme = update_showcase_readme(current_readme, live_games)
    assert_privacy_clean(SHOWCASE_README_REL.as_posix(), updated_readme)
    readme_changed = updated_readme != current_readme
    if readme_changed:
        planned_text_writes.append((showcase_readme_path, SHOWCASE_README_REL.as_posix(), updated_readme))

    # Optional external draft summary export (strictly outside public repo)
    draft_payload: dict[str, Any] | None = None
    draft_summary_path: Path | None = None
    if include_drafts and drafts_out_dir is not None:
        draft_payload = {
            "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "draft_count": len(draft_games),
            "drafts": [
                {
                    "slug": g.slug,
                    "title_zh": g.title_zh,
                    "title_en": g.title_en,
                    "status": g.status,
                    "skip_reason": g.skip_reason,
                    "genre": g.genre,
                    "tech_stack": g.tech_stack,
                    "summary_zh": g.summary_zh,
                }
                for g in draft_games
            ],
        }
        draft_summary_path = drafts_out_dir.expanduser().resolve() / "drafts_summary.json"

    planned_paths = [rel for _, rel, _ in planned_text_writes] + [rel for _, rel, _ in planned_binary_writes]
    written_paths: list[str] = []
    drafts_exported: list[str] = []

    # Stage 3: commit validated writes only when not dry_run
    if not dry_run:
        for dest_path, rel_path, content in planned_text_writes:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_text(content, encoding="utf-8")
            written_paths.append(rel_path)

        for dest_path, rel_path, raw_bytes in planned_binary_writes:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(raw_bytes)
            written_paths.append(rel_path)

        if draft_payload is not None and draft_summary_path is not None:
            draft_summary_path.parent.mkdir(parents=True, exist_ok=True)
            draft_summary_path.write_text(
                json.dumps(draft_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            drafts_exported.append(draft_summary_path.name)

    all_warnings: list[str] = []
    for rec in records:
        all_warnings.extend(rec.warnings)

    return {
        "dry_run": dry_run,
        "only_live": only_live and not include_drafts,
        "projects_scanned": len(scanned),
        "live_count": len(live_games),
        "draft_count": len(draft_games),
        "live_slugs": [g.slug for g in live_games],
        "draft_slugs": [g.slug for g in draft_games],
        "readme_updated": readme_changed,
        "planned_writes": planned_paths,
        "written_files": written_paths,
        "drafts_exported": drafts_exported,
        "warnings": all_warnings,
        "privacy_passed": True,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sync formally tested & deployed Game Lab cards into 12.AI游戏开发/games/ "
            "with fail-closed privacy verification."
        )
    )
    parser.add_argument(
        "--projects-root",
        type=Path,
        default=Path(os.environ["GAMELAB_PROJECTS_ROOT"]) if os.environ.get("GAMELAB_PROJECTS_ROOT") else None,
        help="Directory containing ai-compass-*-3d game repositories (read-only; or set GAMELAB_PROJECTS_ROOT).",
    )
    parser.add_argument(
        "--gamelab-dir",
        type=Path,
        default=Path(os.environ["GAMELAB_DIR"]) if os.environ.get("GAMELAB_DIR") else None,
        help="Optional read-only external metadata directory (or set GAMELAB_DIR).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Target public AI-Compass repository root (defaults to repository inferred from __file__).",
    )
    parser.add_argument(
        "--live-manifest",
        type=Path,
        default=None,
        help="Optional JSON file mapping slug -> live game metadata.",
    )
    parser.add_argument(
        "--only-live",
        action="store_true",
        default=True,
        help="Publish only formally live games (default: True; public repo never receives drafts).",
    )
    parser.add_argument(
        "--include-drafts",
        action="store_true",
        default=False,
        help="Also export unpublished draft summaries to --drafts-out-dir outside the public repo.",
    )
    parser.add_argument(
        "--drafts-out-dir",
        type=Path,
        default=None,
        help="External directory (outside --repo-root) for optional unpublished draft summaries.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print structured JSON sync report without writing any files.",
    )
    args = parser.parse_args(argv)
    if args.projects_root is None:
        parser.error("--projects-root is required (or set environment variable GAMELAB_PROJECTS_ROOT)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = sync_gamelab_cards(
        projects_root=args.projects_root,
        repo_root=args.repo_root,
        gamelab_dir=args.gamelab_dir,
        live_manifest=args.live_manifest,
        only_live=args.only_live,
        include_drafts=args.include_drafts,
        drafts_out_dir=args.drafts_out_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
