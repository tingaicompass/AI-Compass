#!/usr/bin/env python3
"""Idempotently register or update a published video companion in content-meta/videos/catalog.yaml.

Accepts real post-publish platform identifiers (Bilibili BVID, YouTube ID, or public
watch URLs in list or dict form) via CLI flags or JSON payload (``--payload-file`` /
``--from-json``), merges cleanly into ``companions:`` (or updates an existing slug in
``videos:`` / ``companions:``), strips any creator-backend admin URLs, guards against
CJK leakage in English metadata, preserves rich curated fields on update, validates
the resulting catalog through ``prepare_video_pages_from_catalog`` before writing
atomically, and never fabricates missing platform IDs or dead cross-locale links.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import prepare_site_content as psc  # noqa: E402

DEFAULT_REPO_ROOT = TOOLS_DIR.parent
DEFAULT_CATALOG_PATH = DEFAULT_REPO_ROOT / "content-meta" / "videos" / "catalog.yaml"
CANONICAL_SITE_BASE = "https://tingaicompass.github.io/AI-Compass"

ZH_PLATFORM_MAP: dict[str, tuple[str, str]] = {
    "bilibili": ("Bilibili", "在 B 站观看"),
    "bilibili_video": ("Bilibili", "在 B 站观看"),
    "bili": ("Bilibili", "在 B 站观看"),
    "douyin": ("抖音", "在抖音观看"),
    "douyin_video": ("抖音", "在抖音观看"),
    "kuaishou": ("快手", "在快手观看"),
    "kuaishou_video": ("快手", "在快手观看"),
    "sohu": ("搜狐", "在搜狐观看"),
    "sohu_video": ("搜狐", "在搜狐观看"),
    "weibo": ("微博", "在微博观看"),
    "weibo_video": ("微博", "在微博观看"),
    "zhihu": ("知乎", "在知乎观看"),
    "zhihu_video": ("知乎", "在知乎观看"),
    "zhihu_pin": ("知乎", "在知乎观看"),
    "xiaohongshu": ("小红书", "在小红书观看"),
    "xhs": ("小红书", "在小红书观看"),
    "xhs_video": ("小红书", "在小红书观看"),
    "toutiao": ("今日头条", "在今日头条观看"),
    "toutiao_video": ("今日头条", "在今日头条观看"),
    "baijiahao": ("百家号", "在百家号观看"),
    "baijiahao_video": ("百家号", "在百家号观看"),
    "dayu": ("大鱼号", "在大鱼号观看"),
    "dayu_video": ("大鱼号", "在大鱼号观看"),
    "dayu_minivideo": ("大鱼号", "在大鱼号观看"),
    "qq_om": ("企鹅号", "在企鹅号观看"),
    "qq_om_video": ("企鹅号", "在企鹅号观看"),
    "channels": ("视频号", "在微信视频号观看"),
    "channels_video": ("视频号", "在微信视频号观看"),
}

EN_PLATFORM_MAP: dict[str, tuple[str, str]] = {
    "youtube": ("YouTube", "Watch on YouTube"),
    "youtube_video": ("YouTube", "Watch on YouTube"),
    "youtube_shorts": ("YouTube Shorts", "Watch on YouTube Shorts"),
    "shorts": ("YouTube Shorts", "Watch on YouTube Shorts"),
    "tiktok": ("TikTok", "Watch on TikTok"),
    "tiktok_video": ("TikTok", "Watch on TikTok"),
    "x": ("X (Twitter)", "Watch on X"),
    "x_twitter": ("X (Twitter)", "Watch on X"),
    "twitter": ("X (Twitter)", "Watch on X"),
    "x_video": ("X (Twitter)", "Watch on X"),
}

_BILI_URL_RE = re.compile(r"bilibili\.com/video/(BV[0-9A-Za-z]{8,14})", re.IGNORECASE)
_YT_SHORTS_RE = re.compile(r"youtube\.com/shorts/([A-Za-z0-9_-]{6,20})", re.IGNORECASE)


def load_companion_json(source: str) -> dict[str, Any]:
    """Load companion registration payload from a JSON file path or '-' (stdin)."""
    raw = sys.stdin.read() if source == "-" else Path(source).expanduser().read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Companion JSON payload must be a JSON object")
    return data


def _parse_link_arg(raw_spec: str) -> dict[str, str]:
    """Parse ``Platform|Label|URL`` or ``Platform|URL`` CLI link specification."""
    parts = [p.strip() for p in raw_spec.split("|")]
    if len(parts) == 3:
        platform, label, url = parts
    elif len(parts) == 2:
        platform, url = parts
        label = platform
    else:
        raise ValueError(f"Invalid --link format (expected 'Platform|Label|URL'): {raw_spec!r}")
    if not url:
        raise ValueError(f"Empty URL in --link: {raw_spec!r}")
    return {"platform": platform or "Watch", "label": label or platform or "Watch", "url": url}


def _parse_bool(raw_val: Any, *, field_name: str) -> bool:
    """Parse strict boolean or string boolean values without treating 'false' as True."""
    if isinstance(raw_val, bool):
        return raw_val
    if isinstance(raw_val, (int, float)):
        if raw_val in (0, 1):
            return bool(raw_val)
        raise ValueError(f"Invalid boolean value for {field_name}: {raw_val!r}")
    if isinstance(raw_val, str):
        norm = raw_val.strip().lower()
        if norm in {"true", "1", "yes", "on"}:
            return True
        if norm in {"false", "0", "no", "off", ""}:
            return False
    raise ValueError(f"Invalid boolean value for {field_name}: {raw_val!r}")


def _parse_duration_sec(raw_val: Any) -> int | None:
    """Coerce scalar or aspect-ratio dict duration into a positive integer seconds value."""
    if raw_val is None or raw_val == "":
        return None
    if isinstance(raw_val, bool):
        raise ValueError(f"Invalid duration_sec value: {raw_val!r}")
    if isinstance(raw_val, dict):
        for key in ("16:9", "9:16"):
            candidate = raw_val.get(key)
            if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and candidate > 0:
                return int(round(float(candidate)))
        for candidate in raw_val.values():
            if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and candidate > 0:
                return int(round(float(candidate)))
        return None
    try:
        parsed = int(round(float(raw_val)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid duration_sec value: {raw_val!r}") from exc
    return parsed


def _extract_bvid_from_url(url: str) -> str | None:
    m = _BILI_URL_RE.search(url or "")
    if not m:
        return None
    bvid = m.group(1)
    return bvid if psc.BILIBILI_BVID_RE.match(bvid) else None


def _extract_youtube_id_from_url(url: str) -> tuple[str | None, bool]:
    """Return ``(youtube_id, is_short)`` extracted from a public YouTube URL."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return None, False
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        if psc.YOUTUBE_ID_RE.match(vid):
            return vid, False
    if host in {"youtube.com", "m.youtube.com"}:
        if parsed.path.startswith("/watch"):
            vid = (parse_qs(parsed.query).get("v") or [""])[0].strip()
            if psc.YOUTUBE_ID_RE.match(vid):
                return vid, False
        m_short = _YT_SHORTS_RE.search(url)
        if m_short:
            vid = m_short.group(1)
            if psc.YOUTUBE_ID_RE.match(vid):
                return vid, True
    return None, False


def _sanitize_public_watch_url(raw_url: str, dropped_urls: list[str]) -> str | None:
    raw = str(raw_url or "").strip()
    if not raw:
        return None
    cleaned = psc.clean_external_url(raw)
    if not cleaned or psc.is_blocked_video_admin_url(cleaned):
        dropped_urls.append(raw)
        return None
    return cleaned


def _coerce_links_input(
    raw_links: Any,
    *,
    locale: str,
    dropped_urls: list[str],
) -> list[dict[str, str]]:
    """Accept list of link dicts or platform-keyed dict and return cleaned, deduped link list."""
    if not raw_links:
        return []
    platform_map = ZH_PLATFORM_MAP if locale == "zh" else EN_PLATFORM_MAP
    entries: list[dict[str, str]] = []

    def _append_clean(platform: str, label: str, raw_url: str) -> None:
        cleaned = _sanitize_public_watch_url(raw_url, dropped_urls)
        if not cleaned:
            return
        entries.append(
            {
                "platform": platform.strip() or "Watch",
                "label": label.strip() or platform.strip() or "Watch",
                "url": cleaned,
            }
        )

    if isinstance(raw_links, dict):
        for raw_key, raw_val in raw_links.items():
            key_norm = str(raw_key or "").strip().lower()
            default_plat, default_label = platform_map.get(
                key_norm,
                (
                    str(raw_key or "Watch").strip(),
                    f"在 {raw_key} 观看" if locale == "zh" else f"Watch on {raw_key}",
                ),
            )
            if isinstance(raw_val, str):
                _append_clean(default_plat, default_label, raw_val)
            elif isinstance(raw_val, dict):
                _append_clean(
                    str(raw_val.get("platform") or default_plat),
                    str(raw_val.get("label") or default_label),
                    str(raw_val.get("url") or ""),
                )
            elif isinstance(raw_val, list):
                for item in raw_val:
                    if isinstance(item, str):
                        _append_clean(default_plat, default_label, item)
                    elif isinstance(item, dict):
                        _append_clean(
                            str(item.get("platform") or default_plat),
                            str(item.get("label") or default_label),
                            str(item.get("url") or ""),
                        )
    elif isinstance(raw_links, list):
        for item in raw_links:
            if not isinstance(item, dict):
                continue
            plat_raw = str(item.get("platform") or "").strip()
            mapped = platform_map.get(plat_raw.lower())
            plat = mapped[0] if mapped and plat_raw.lower() == plat_raw else (plat_raw or "Watch")
            default_lbl = mapped[1] if mapped else plat
            lbl = str(item.get("label") or default_lbl).strip()
            _append_clean(plat, lbl, str(item.get("url") or ""))
    else:
        raise ValueError(f"{locale}.links must be a list or mapping")

    return _merge_links([], entries, dropped_urls=dropped_urls)


def _merge_links(
    existing: list[dict[str, str]] | None,
    incoming: list[dict[str, str]] | None,
    *,
    dropped_urls: list[str] | None = None,
) -> list[dict[str, str]]:
    """Merge existing and incoming links cleanly, stripping blocked admin URLs and deduplicating by URL.

    When an incoming link matches an already-stored URL, existing curated platform/label metadata
    is preserved so routine re-syncs never downgrade richer labels or cause YAML churn.
    """
    merged: list[dict[str, str]] = []
    by_norm_url: dict[str, int] = {}
    sink = dropped_urls if dropped_urls is not None else []

    for is_incoming, source_list in ((False, existing or []), (True, incoming or [])):
        for item in source_list:
            if not isinstance(item, dict):
                continue
            url = _sanitize_public_watch_url(str(item.get("url") or ""), sink)
            if not url:
                continue
            norm_key = url.rstrip("/")
            entry = {
                "platform": str(item.get("platform") or "Watch").strip(),
                "label": str(item.get("label") or item.get("platform") or "Watch").strip(),
                "url": url,
            }
            if norm_key in by_norm_url:
                if not is_incoming:
                    merged[by_norm_url[norm_key]] = entry
                continue
            by_norm_url[norm_key] = len(merged)
            merged.append(entry)
    return merged


def _normalize_thumbnail_url(raw_val: Any, dropped_urls: list[str]) -> str | None:
    norm = psc.normalize_video_thumbnail_url(raw_val)
    if not norm:
        return None
    cleaned = _sanitize_public_watch_url(norm, dropped_urls)
    if not cleaned or not cleaned.startswith("https://"):
        if norm not in dropped_urls:
            dropped_urls.append(str(raw_val))
        return None
    return cleaned


def _sanitize_chapters(raw_chapters: Any) -> list[dict[str, Any]] | None:
    if raw_chapters is None:
        return None
    if not isinstance(raw_chapters, list):
        raise ValueError("chapters must be a list of chapter mappings")
    cleaned: list[dict[str, Any]] = []
    for ch in raw_chapters:
        if not isinstance(ch, dict):
            continue
        title = str(ch.get("title") or "").strip()
        if not title:
            continue
        start_sec = int(ch.get("start_sec") or 0)
        end_sec = int(ch.get("end_sec") or start_sec)
        entry: dict[str, Any] = {
            "timestamp": str(ch.get("timestamp") or psc._format_sec_timestamp(start_sec)).strip(),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "title": title,
        }
        summary = str(ch.get("summary") or "").strip()
        if summary:
            entry["summary"] = summary
        cleaned.append(entry)
    return cleaned


def _chapters_richness(chapters: list[dict[str, Any]]) -> tuple[int, int]:
    summarized = sum(1 for c in chapters if isinstance(c, dict) and str(c.get("summary") or "").strip())
    return (summarized, len(chapters))


def _en_patch_has_cjk(patch: dict[str, Any]) -> bool:
    parts: list[str] = [
        str(patch.get("title") or ""),
        str(patch.get("summary") or ""),
    ]
    for ch in patch.get("chapters") or []:
        if isinstance(ch, dict):
            parts.append(str(ch.get("title") or ""))
            parts.append(str(ch.get("summary") or ""))
    for lnk in patch.get("links") or []:
        if isinstance(lnk, dict):
            parts.append(str(lnk.get("platform") or ""))
            parts.append(str(lnk.get("label") or ""))
    return bool(psc.CJK_CHAR_RE.search(" ".join(parts)))


def _build_locale_patch(
    *,
    locale: str,
    slug: str,
    title: str | None = None,
    summary: str | None = None,
    bvid: str | None = None,
    youtube_id: str | None = None,
    links: Any = None,
    chapters: Any = None,
    thumbnail_url: str | None = None,
    dropped_urls: list[str],
) -> dict[str, Any]:
    patch: dict[str, Any] = {}
    if title is not None and str(title).strip():
        patch["title"] = str(title).strip()
    if summary is not None and str(summary).strip():
        patch["summary"] = str(summary).strip()

    norm_thumb = _normalize_thumbnail_url(thumbnail_url, dropped_urls)
    if norm_thumb:
        patch["thumbnail_url"] = norm_thumb

    derived_links = _coerce_links_input(links, locale=locale, dropped_urls=dropped_urls)

    # Validate explicit embed IDs immediately (placeholder IDs fail-closed)
    clean_bvid = str(bvid or "").strip() or None
    if locale == "zh" and clean_bvid:
        psc._assert_not_placeholder_video_id(clean_bvid, f"{slug}.zh")
    clean_yt = str(youtube_id or "").strip() or None
    if locale == "en" and clean_yt:
        psc._assert_not_placeholder_video_id(clean_yt, f"{slug}.en")

    # Infer embed ID from cleaned public links when omitted explicitly
    if locale == "zh" and not clean_bvid:
        for lnk in derived_links:
            inferred = _extract_bvid_from_url(lnk["url"])
            if inferred:
                psc._assert_not_placeholder_video_id(inferred, f"{slug}.zh")
                clean_bvid = inferred
                break
    elif locale == "en" and not clean_yt:
        fallback_short_id: str | None = None
        for lnk in derived_links:
            inferred, is_short = _extract_youtube_id_from_url(lnk["url"])
            if not inferred:
                continue
            psc._assert_not_placeholder_video_id(inferred, f"{slug}.en")
            if not is_short:
                clean_yt = inferred
                break
            if fallback_short_id is None:
                fallback_short_id = inferred
        if not clean_yt and fallback_short_id:
            clean_yt = fallback_short_id

    if locale == "zh" and clean_bvid:
        patch["embed"] = {"platform": "bilibili", "bvid": clean_bvid}
        bili_url = f"https://www.bilibili.com/video/{clean_bvid}/"
        if not any(lnk["url"].rstrip("/") == bili_url.rstrip("/") for lnk in derived_links):
            derived_links.insert(0, {"platform": "Bilibili", "label": "在 B 站观看", "url": bili_url})
    elif locale == "en" and clean_yt:
        patch["embed"] = {"platform": "youtube", "youtube_id": clean_yt}
        yt_url = f"https://www.youtube.com/watch?v={clean_yt}"
        if not any(clean_yt in lnk["url"] for lnk in derived_links):
            derived_links.insert(0, {"platform": "YouTube", "label": "Watch on YouTube", "url": yt_url})

    if derived_links:
        patch["links"] = derived_links

    cleaned_chapters = _sanitize_chapters(chapters)
    if cleaned_chapters is not None:
        patch["chapters"] = cleaned_chapters
    return patch


def _normalize_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Normalize flat CLI/JSON payload or nested ``{zh: ..., en: ...}`` payload."""
    slug = str(payload.get("slug") or "").strip()
    if not slug or not psc.VIDEO_SLUG_RE.match(slug):
        raise ValueError(f"Invalid companion slug (lowercase alphanumeric + hyphens): {slug!r}")

    dropped_urls: list[str] = []
    normalized: dict[str, Any] = {"slug": slug}

    if "source_kind" in payload and payload["source_kind"] is not None and str(payload["source_kind"]).strip():
        sk = str(payload["source_kind"]).strip().lower()
        if sk not in psc.VALID_VIDEO_SOURCE_KINDS:
            raise ValueError(
                f"{slug}: invalid source_kind {sk!r}; expected one of {sorted(psc.VALID_VIDEO_SOURCE_KINDS)}"
            )
        normalized["source_kind"] = sk

    if "pin_on_root" in payload and payload["pin_on_root"] is not None:
        normalized["pin_on_root"] = _parse_bool(payload["pin_on_root"], field_name="pin_on_root")
    if "featured_on_root" in payload and payload["featured_on_root"] is not None:
        normalized["featured_on_root"] = _parse_bool(payload["featured_on_root"], field_name="featured_on_root")

    if "duration_sec" in payload and payload["duration_sec"] is not None:
        parsed_dur = _parse_duration_sec(payload["duration_sec"])
        if parsed_dur is not None:
            normalized["duration_sec"] = parsed_dur

    for key in ("aspect_ratio", "published_at"):
        if key in payload and payload[key] is not None and str(payload[key]).strip():
            normalized[key] = str(payload[key]).strip()

    if "thumbnail_url" in payload and payload["thumbnail_url"] is not None:
        norm_thumb = _normalize_thumbnail_url(payload["thumbnail_url"], dropped_urls)
        if norm_thumb:
            normalized["thumbnail_url"] = norm_thumb

    if "tags" in payload and payload["tags"] is not None:
        if not isinstance(payload["tags"], list):
            raise ValueError(f"{slug}: tags must be a list")
        normalized["tags"] = [str(t).strip() for t in payload["tags"] if str(t).strip()]

    if "related_projects" in payload and payload["related_projects"] is not None:
        if not isinstance(payload["related_projects"], list):
            raise ValueError(f"{slug}: related_projects must be a list")
        normalized["related_projects"] = [
            str(p).strip() for p in payload["related_projects"] if str(p).strip()
        ]

    if "deep_dive_slug" in payload and payload["deep_dive_slug"] is not None:
        dd_slug = str(payload["deep_dive_slug"]).strip()
        if dd_slug:
            normalized["deep_dive_slug"] = dd_slug

    locale = str(payload.get("locale") or "").strip().lower()
    if locale in {"zh", "zh-cn"}:
        normalized["zh"] = _build_locale_patch(
            locale="zh",
            slug=slug,
            title=payload.get("title"),
            summary=payload.get("summary"),
            bvid=payload.get("bvid"),
            links=payload.get("links"),
            chapters=payload.get("chapters"),
            thumbnail_url=payload.get("locale_thumbnail_url"),
            dropped_urls=dropped_urls,
        )
    elif locale == "en":
        normalized["en"] = _build_locale_patch(
            locale="en",
            slug=slug,
            title=payload.get("title"),
            summary=payload.get("summary"),
            youtube_id=payload.get("youtube_id"),
            links=payload.get("links"),
            chapters=payload.get("chapters"),
            thumbnail_url=payload.get("locale_thumbnail_url"),
            dropped_urls=dropped_urls,
        )
    elif locale:
        raise ValueError(f"Unsupported locale {locale!r}; expected 'zh' or 'en'")

    # Support explicit nested zh/en sections directly in JSON payloads
    for loc_key in ("zh", "en"):
        raw_loc = payload.get(loc_key)
        if isinstance(raw_loc, dict) and raw_loc:
            loc_embed = raw_loc.get("embed") if isinstance(raw_loc.get("embed"), dict) else {}
            nested_patch = _build_locale_patch(
                locale=loc_key,
                slug=slug,
                title=raw_loc.get("title"),
                summary=raw_loc.get("summary"),
                bvid=raw_loc.get("bvid") or (loc_embed.get("bvid") if loc_key == "zh" else None),
                youtube_id=raw_loc.get("youtube_id") or (loc_embed.get("youtube_id") if loc_key == "en" else None),
                links=raw_loc.get("links"),
                chapters=raw_loc.get("chapters"),
                thumbnail_url=raw_loc.get("thumbnail_url"),
                dropped_urls=dropped_urls,
            )
            if loc_key in normalized:
                base_loc = normalized[loc_key]
                merged_links = _merge_links(base_loc.get("links"), nested_patch.get("links"), dropped_urls=dropped_urls)
                base_loc.update(nested_patch)
                if merged_links:
                    base_loc["links"] = merged_links
            else:
                normalized[loc_key] = nested_patch

    if "zh" not in normalized and "en" not in normalized:
        raise ValueError(f"{slug}: payload must specify 'locale' ('zh'|'en') or nested 'zh'/'en' section")

    return normalized, dropped_urls


def _merge_locale_section(
    existing: dict[str, Any] | None,
    patch: dict[str, Any],
    *,
    preserve_rich_fields: bool = True,
    dropped_urls: list[str] | None = None,
) -> dict[str, Any]:
    merged = copy.deepcopy(existing) if isinstance(existing, dict) else {}

    if patch.get("title"):
        merged["title"] = patch["title"]

    incoming_summary = str(patch.get("summary") or "").strip()
    existing_summary = str(merged.get("summary") or "").strip()
    if incoming_summary:
        if not preserve_rich_fields or not existing_summary or len(incoming_summary) >= len(existing_summary):
            merged["summary"] = incoming_summary

    if patch.get("embed"):
        merged["embed"] = copy.deepcopy(patch["embed"])

    if patch.get("thumbnail_url"):
        merged["thumbnail_url"] = patch["thumbnail_url"]

    if "chapters" in patch and patch["chapters"] is not None:
        incoming_chapters = patch["chapters"]
        existing_chapters = merged.get("chapters") if isinstance(merged.get("chapters"), list) else []
        if incoming_chapters:
            if (
                preserve_rich_fields
                and existing_chapters
                and _chapters_richness(existing_chapters) > _chapters_richness(incoming_chapters)
            ):
                pass
            else:
                merged["chapters"] = copy.deepcopy(incoming_chapters)
        elif not preserve_rich_fields:
            merged["chapters"] = []

    if "links" in patch or merged.get("links"):
        merged_links = _merge_links(
            merged.get("links"),
            patch.get("links"),
            dropped_urls=dropped_urls,
        )
        if merged_links:
            merged["links"] = merged_links
        else:
            merged.pop("links", None)

    return merged


def _validate_catalog_payload(catalog_obj: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_catalog = Path(tmp) / "catalog.yaml"
        tmp_catalog.write_text(
            yaml.safe_dump(catalog_obj, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return psc.prepare_video_pages_from_catalog(
            repo_root=repo_root,
            git_map={},
            catalog_path=tmp_catalog,
        )


def register_video_companion(
    payload: dict[str, Any],
    *,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    repo_root: Path = DEFAULT_REPO_ROOT,
    dry_run: bool = False,
    preserve_rich_fields: bool = True,
) -> dict[str, Any]:
    """Validate and idempotently upsert a video companion into ``catalog.yaml``."""
    resolved_catalog = catalog_path.expanduser().resolve()
    if not resolved_catalog.is_file():
        raise FileNotFoundError(f"Video catalog not found: {resolved_catalog}")

    normalized, dropped_urls = _normalize_payload(payload)
    slug = normalized["slug"]
    lock_path = resolved_catalog.with_name(f".{resolved_catalog.name}.lock")
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        return _register_video_companion_locked(
            normalized=normalized,
            dropped_urls=dropped_urls,
            slug=slug,
            resolved_catalog=resolved_catalog,
            repo_root=repo_root,
            dry_run=dry_run,
            preserve_rich_fields=preserve_rich_fields,
        )


def _register_video_companion_locked(
    *,
    normalized: dict[str, Any],
    dropped_urls: list[str],
    slug: str,
    resolved_catalog: Path,
    repo_root: Path,
    dry_run: bool,
    preserve_rich_fields: bool,
) -> dict[str, Any]:
    raw_text = resolved_catalog.read_text(encoding="utf-8")
    catalog_obj = yaml.safe_load(raw_text)
    if not isinstance(catalog_obj, dict) or not isinstance(catalog_obj.get("videos"), list):
        raise ValueError(f"{resolved_catalog}: invalid catalog structure")

    updated_obj = copy.deepcopy(catalog_obj)
    videos_list: list[dict[str, Any]] = updated_obj["videos"]
    companions_list: list[dict[str, Any]] = list(updated_obj.get("companions") or [])

    target_section = "companions"
    target_entry: dict[str, Any] | None = None
    for item in videos_list:
        if isinstance(item, dict) and item.get("slug") == slug:
            target_section = "videos"
            target_entry = item
            break
    if target_entry is None:
        for item in companions_list:
            if isinstance(item, dict) and item.get("slug") == slug:
                target_section = "companions"
                target_entry = item
                break

    existing_has_zh = isinstance(target_entry, dict) and bool(target_entry.get("zh"))
    has_zh_side = ("zh" in normalized) or existing_has_zh

    # Enforce EN CJK & valid-watch-link hygiene before mutating target_entry
    dropped_en_reason: str | None = None
    validation_errors: list[str] = []
    warnings: list[str] = []
    if "en" in normalized:
        en_patch = normalized["en"]
        existing_en = target_entry.get("en") if isinstance(target_entry, dict) else None
        en_has_cjk = _en_patch_has_cjk(en_patch)
        en_has_watch = bool(
            en_patch.get("embed")
            or en_patch.get("links")
            or (isinstance(existing_en, dict) and (existing_en.get("embed") or existing_en.get("links")))
        )
        en_has_meta = bool(
            (en_patch.get("title") or (isinstance(existing_en, dict) and existing_en.get("title")))
            and (en_patch.get("summary") or (isinstance(existing_en, dict) and existing_en.get("summary")))
        )
        if en_has_cjk:
            if has_zh_side:
                normalized.pop("en", None)
                dropped_en_reason = "en_contains_cjk"
                msg = f"{slug}.en: Chinese text leakage detected in English video metadata (dropped en side)"
                validation_errors.append(msg)
                warnings.append(msg)
                print(f"[warn] {msg}", file=sys.stderr)
            else:
                raise ValueError(f"{slug}.en: Chinese text leakage detected in English video metadata")
        elif not en_has_watch:
            if has_zh_side:
                normalized.pop("en", None)
                dropped_en_reason = "en_missing_watch_link"
                msg = f"{slug}.en: missing public watch link or real embed id (dropped en side)"
                validation_errors.append(msg)
                warnings.append(msg)
                print(f"[warn] {msg}", file=sys.stderr)
            else:
                raise ValueError(f"{slug}.en: at least one public watch link or real embed id is required")
        elif not en_has_meta:
            if has_zh_side:
                normalized.pop("en", None)
                dropped_en_reason = "en_incomplete_metadata"
                msg = f"{slug}.en: title and summary are required (dropped en side)"
                validation_errors.append(msg)
                warnings.append(msg)
                print(f"[warn] {msg}", file=sys.stderr)
            else:
                raise ValueError(f"{slug}.en: title and summary are required")

    created = target_entry is None
    if target_entry is None:
        target_entry = {
            "slug": slug,
            "source_kind": normalized.get("source_kind", "studio"),
            "pin_on_root": bool(normalized.get("pin_on_root", False)),
            "published_at": str(
                normalized.get("published_at")
                or datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            ),
            "duration_sec": int(normalized.get("duration_sec") or 0),
            "aspect_ratio": str(normalized.get("aspect_ratio") or "16:9"),
            "tags": [str(t).strip() for t in (normalized.get("tags") or []) if str(t).strip()],
        }
        if "featured_on_root" in normalized:
            target_entry["featured_on_root"] = bool(normalized["featured_on_root"])
        if normalized.get("related_projects"):
            target_entry["related_projects"] = list(dict.fromkeys(normalized["related_projects"]))
        if normalized.get("deep_dive_slug"):
            target_entry["deep_dive_slug"] = normalized["deep_dive_slug"]
        companions_list.append(target_entry)
    else:
        if "source_kind" in normalized:
            target_entry["source_kind"] = normalized["source_kind"]
        if "pin_on_root" in normalized:
            target_entry["pin_on_root"] = bool(normalized["pin_on_root"])
        if "featured_on_root" in normalized:
            target_entry["featured_on_root"] = bool(normalized["featured_on_root"])
        if "published_at" in normalized:
            target_entry["published_at"] = str(normalized["published_at"])
        if "duration_sec" in normalized and int(normalized["duration_sec"]) > 0:
            target_entry["duration_sec"] = int(normalized["duration_sec"])
        if "aspect_ratio" in normalized:
            target_entry["aspect_ratio"] = str(normalized["aspect_ratio"])
        if "tags" in normalized:
            existing_tags = [str(t).strip() for t in (target_entry.get("tags") or []) if str(t).strip()]
            for tag in normalized["tags"]:
                t_clean = str(tag).strip()
                if t_clean and t_clean not in existing_tags:
                    existing_tags.append(t_clean)
            target_entry["tags"] = existing_tags
        if "related_projects" in normalized:
            existing_rel = [
                str(p).strip() for p in (target_entry.get("related_projects") or []) if str(p).strip()
            ]
            incoming_rel = [str(p).strip() for p in normalized["related_projects"] if str(p).strip()]
            if incoming_rel:
                merged_rel = list(existing_rel) if preserve_rich_fields else []
                for proj in incoming_rel:
                    if proj not in merged_rel:
                        merged_rel.append(proj)
                target_entry["related_projects"] = merged_rel
            elif not preserve_rich_fields:
                target_entry.pop("related_projects", None)
        if "deep_dive_slug" in normalized and normalized["deep_dive_slug"]:
            target_entry["deep_dive_slug"] = normalized["deep_dive_slug"]

    if "thumbnail_url" in normalized and str(normalized["thumbnail_url"]).strip():
        target_entry["thumbnail_url"] = str(normalized["thumbnail_url"]).strip()

    for loc_key in ("zh", "en"):
        if loc_key in normalized:
            target_entry[loc_key] = _merge_locale_section(
                target_entry.get(loc_key),
                normalized[loc_key],
                preserve_rich_fields=preserve_rich_fields,
                dropped_urls=dropped_urls,
            )

    if companions_list:
        updated_obj["companions"] = companions_list

    # Validate full resulting catalog before touching disk
    prepared = _validate_catalog_payload(updated_obj, repo_root=repo_root)

    # Check whether entry content actually changed (ignoring updated_at)
    before_cmp = copy.deepcopy(catalog_obj)
    after_cmp = copy.deepcopy(updated_obj)
    changed = before_cmp != after_cmp

    if changed and not dry_run:
        updated_obj["updated_at"] = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        rendered = yaml.safe_dump(updated_obj, allow_unicode=True, sort_keys=False)
        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=resolved_catalog.parent,
                prefix=f".{resolved_catalog.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_name = tmp_file.name
                tmp_file.write(rendered)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_name, resolved_catalog)
        finally:
            if tmp_name is not None:
                Path(tmp_name).unlink(missing_ok=True)

    zh_match = next((v for v in prepared["zh_videos"] if v["slug"] == slug), None)
    en_match = next((v for v in prepared["en_videos"] if v["slug"] == slug), None)
    locales: list[str] = []
    urls: dict[str, str] = {}
    schema_types: dict[str, str] = {}
    if zh_match is not None:
        locales.append("zh")
        urls["zh"] = f"{CANONICAL_SITE_BASE}/zh/videos/{slug}/"
        schema_types["zh"] = str(zh_match["schema_type"])
    if en_match is not None:
        locales.append("en")
        urls["en"] = f"{CANONICAL_SITE_BASE}/en/videos/{slug}/"
        schema_types["en"] = str(en_match["schema_type"])

    resolved_match = zh_match or en_match
    status = "dry_run" if dry_run else ("registered" if created else ("updated" if changed else "unchanged"))
    return {
        "status": status,
        "slug": slug,
        "section": target_section,
        "source_kind": str(resolved_match["source_kind"]) if resolved_match else "studio",
        "pin_on_root": bool(resolved_match["pin_on_root"]) if resolved_match else False,
        "locales": locales,
        "has_bilingual_twin": len(locales) == 2,
        "schema_types": schema_types,
        "urls": urls,
        "dropped_urls": list(dict.fromkeys(dropped_urls)),
        "dropped_en_reason": dropped_en_reason,
        "en_hygiene_failed": dropped_en_reason is not None,
        "validation_errors": validation_errors,
        "warnings": warnings,
        "catalog_path": str(resolved_catalog),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotently register a published video companion into content-meta/videos/catalog.yaml."
    )
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH, help="Path to videos/catalog.yaml")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root path")
    parser.add_argument(
        "--payload-file",
        type=str,
        default=None,
        help="JSON payload file path (or '-' for stdin)",
    )
    parser.add_argument(
        "--from-json",
        type=str,
        default=None,
        help="Legacy alias for --payload-file (JSON payload file path or '-' for stdin)",
    )
    parser.add_argument("--slug", type=str, default=None, help="URL slug (lowercase alphanumeric + hyphens)")
    parser.add_argument("--locale", type=str, choices=["zh", "en"], default=None, help="Companion locale ('zh' or 'en')")
    parser.add_argument(
        "--source-kind",
        type=str,
        choices=["studio", "clipper", "remixer"],
        default=None,
        help="Video production source kind ('studio' | 'clipper' | 'remixer')",
    )
    parser.add_argument("--title", type=str, default=None, help="Video companion page title")
    parser.add_argument("--summary", type=str, default=None, help="Concise video summary")
    parser.add_argument("--duration-sec", type=int, default=None, help="Video duration in seconds (> 0)")
    parser.add_argument("--aspect-ratio", type=str, default=None, help="Aspect ratio, e.g. 16:9 or 9:16")
    parser.add_argument("--bvid", type=str, default=None, help="Real published Bilibili BVID (for zh locale)")
    parser.add_argument("--youtube-id", type=str, default=None, help="Real published YouTube video ID (for en locale)")
    parser.add_argument(
        "--link",
        action="append",
        default=[],
        help="Public watch link formatted as 'Platform|Label|URL' (repeatable)",
    )
    parser.add_argument("--tags", type=str, default=None, help="Comma-separated topic tags")
    parser.add_argument("--related-projects", type=str, default=None, help="Comma-separated related project names")
    parser.add_argument("--deep-dive-slug", type=str, default=None, help="Optional linked deep-dive slug")
    parser.add_argument("--chapters-json", type=Path, default=None, help="Optional JSON file containing chapter list")
    parser.add_argument("--published-at", type=str, default=None, help="ISO-8601 publication timestamp")
    parser.add_argument("--thumbnail-url", type=str, default=None, help="Optional verified public thumbnail URL or site path")
    parser.add_argument("--pin-on-root", action="store_true", help="Pin entry to host root showcase")
    parser.add_argument("--featured-on-root", action="store_true", help="Legacy flag to mark entry as featured on host root")
    parser.add_argument(
        "--no-preserve-rich-fields",
        action="store_true",
        help="Allow empty/shorter incoming chapters or summary to overwrite existing curated fields",
    )
    parser.add_argument(
        "--strict-en",
        action="store_true",
        help="Exit with code 1 if bilingual EN metadata was dropped due to hygiene failure.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and preview result without modifying catalog.yaml")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    json_source = args.payload_file or args.from_json
    if json_source:
        payload = load_companion_json(json_source)
        if args.source_kind is not None:
            payload["source_kind"] = args.source_kind
        if args.pin_on_root:
            payload["pin_on_root"] = True
        if args.featured_on_root:
            payload["featured_on_root"] = True
        if args.deep_dive_slug:
            payload["deep_dive_slug"] = args.deep_dive_slug
        if args.related_projects:
            payload["related_projects"] = [p.strip() for p in args.related_projects.split(",") if p.strip()]
    else:
        if not args.slug or not args.locale:
            raise SystemExit("Either --payload-file/--from-json or both --slug and --locale must be provided")
        payload = {
            "slug": args.slug,
            "locale": args.locale,
            "title": args.title,
            "summary": args.summary,
            "duration_sec": args.duration_sec,
            "aspect_ratio": args.aspect_ratio,
            "bvid": args.bvid,
            "youtube_id": args.youtube_id,
            "links": [_parse_link_arg(spec) for spec in args.link],
            "published_at": args.published_at,
            "thumbnail_url": args.thumbnail_url,
        }
        if args.source_kind is not None:
            payload["source_kind"] = args.source_kind
        if args.pin_on_root:
            payload["pin_on_root"] = True
        if args.featured_on_root:
            payload["featured_on_root"] = True
        if args.tags:
            payload["tags"] = [t.strip() for t in args.tags.split(",") if t.strip()]
        if args.related_projects:
            payload["related_projects"] = [p.strip() for p in args.related_projects.split(",") if p.strip()]
        if args.deep_dive_slug:
            payload["deep_dive_slug"] = args.deep_dive_slug
        if args.chapters_json:
            payload["chapters"] = json.loads(args.chapters_json.read_text(encoding="utf-8"))

    result = register_video_companion(
        payload,
        catalog_path=args.catalog,
        repo_root=args.repo_root,
        dry_run=args.dry_run,
        preserve_rich_fields=not args.no_preserve_rich_fields,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.strict_en and result.get("en_hygiene_failed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
