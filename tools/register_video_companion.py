#!/usr/bin/env python3
"""Idempotently register or update a published video companion in content-meta/videos/catalog.yaml.

Accepts real post-publish platform identifiers (Bilibili BVID, YouTube ID, or public
watch URLs) via CLI flags or JSON payload, merges cleanly into ``companions:`` (or updates
an existing slug in ``videos:`` / ``companions:``), validates the resulting catalog through
``prepare_video_pages_from_catalog`` before writing atomically, and never fabricates
missing platform IDs or dead cross-locale links.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import prepare_site_content as psc  # noqa: E402

DEFAULT_REPO_ROOT = TOOLS_DIR.parent
DEFAULT_CATALOG_PATH = DEFAULT_REPO_ROOT / "content-meta" / "videos" / "catalog.yaml"
CANONICAL_SITE_BASE = "https://tingaicompass.github.io/AI-Compass"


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


def _merge_links(
    existing: list[dict[str, str]] | None,
    incoming: list[dict[str, str]] | None,
) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    by_url: dict[str, int] = {}
    for item in list(existing or []) + list(incoming or []):
        if not isinstance(item, dict):
            continue
        url = psc.clean_external_url(str(item.get("url") or ""))
        if not url:
            continue
        entry = {
            "platform": str(item.get("platform") or "Watch").strip(),
            "label": str(item.get("label") or item.get("platform") or "Watch").strip(),
            "url": url,
        }
        if url in by_url:
            merged[by_url[url]] = entry
        else:
            by_url[url] = len(merged)
            merged.append(entry)
    return merged


def _build_locale_patch(
    *,
    locale: str,
    title: str | None = None,
    summary: str | None = None,
    bvid: str | None = None,
    youtube_id: str | None = None,
    links: list[dict[str, str]] | None = None,
    chapters: list[dict[str, Any]] | None = None,
    thumbnail_url: str | None = None,
) -> dict[str, Any]:
    patch: dict[str, Any] = {}
    if title is not None and title.strip():
        patch["title"] = title.strip()
    if summary is not None and summary.strip():
        patch["summary"] = summary.strip()
    if thumbnail_url is not None and thumbnail_url.strip():
        patch["thumbnail_url"] = thumbnail_url.strip()

    derived_links = list(links or [])
    if locale == "zh" and bvid and bvid.strip():
        clean_bvid = bvid.strip()
        patch["embed"] = {"platform": "bilibili", "bvid": clean_bvid}
        bili_url = f"https://www.bilibili.com/video/{clean_bvid}/"
        if not any(psc.clean_external_url(str(l.get("url") or "")) == bili_url for l in derived_links):
            derived_links.insert(0, {"platform": "Bilibili", "label": "在 B 站观看", "url": bili_url})
    elif locale == "en" and youtube_id and youtube_id.strip():
        clean_yt = youtube_id.strip()
        patch["embed"] = {"platform": "youtube", "youtube_id": clean_yt}
        yt_url = f"https://www.youtube.com/watch?v={clean_yt}"
        if not any(clean_yt in str(l.get("url") or "") for l in derived_links):
            derived_links.insert(0, {"platform": "YouTube", "label": "Watch on YouTube", "url": yt_url})

    if derived_links:
        patch["links"] = derived_links
    if chapters is not None:
        patch["chapters"] = chapters
    return patch


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize flat CLI/JSON payload or nested ``{zh: ..., en: ...}`` payload."""
    slug = str(payload.get("slug") or "").strip()
    if not slug or not psc.VIDEO_SLUG_RE.match(slug):
        raise ValueError(f"Invalid companion slug (lowercase alphanumeric + hyphens): {slug!r}")

    normalized: dict[str, Any] = {"slug": slug}
    for key in ("duration_sec", "aspect_ratio", "published_at", "featured_on_root", "thumbnail_url", "tags"):
        if key in payload and payload[key] is not None:
            normalized[key] = payload[key]

    locale = str(payload.get("locale") or "").strip().lower()
    if locale in {"zh", "zh-cn"}:
        normalized["zh"] = _build_locale_patch(
            locale="zh",
            title=payload.get("title"),
            summary=payload.get("summary"),
            bvid=payload.get("bvid"),
            links=payload.get("links"),
            chapters=payload.get("chapters"),
            thumbnail_url=payload.get("locale_thumbnail_url"),
        )
    elif locale == "en":
        normalized["en"] = _build_locale_patch(
            locale="en",
            title=payload.get("title"),
            summary=payload.get("summary"),
            youtube_id=payload.get("youtube_id"),
            links=payload.get("links"),
            chapters=payload.get("chapters"),
            thumbnail_url=payload.get("locale_thumbnail_url"),
        )
    elif locale:
        raise ValueError(f"Unsupported locale {locale!r}; expected 'zh' or 'en'")

    # Also support explicit nested zh/en sections directly in JSON payloads
    for loc_key in ("zh", "en"):
        raw_loc = payload.get(loc_key)
        if isinstance(raw_loc, dict) and raw_loc:
            loc_embed = raw_loc.get("embed") if isinstance(raw_loc.get("embed"), dict) else {}
            nested_patch = _build_locale_patch(
                locale=loc_key,
                title=raw_loc.get("title"),
                summary=raw_loc.get("summary"),
                bvid=raw_loc.get("bvid") or (loc_embed.get("bvid") if loc_key == "zh" else None),
                youtube_id=raw_loc.get("youtube_id") or (loc_embed.get("youtube_id") if loc_key == "en" else None),
                links=raw_loc.get("links"),
                chapters=raw_loc.get("chapters"),
                thumbnail_url=raw_loc.get("thumbnail_url"),
            )
            if loc_key in normalized:
                normalized[loc_key].update(nested_patch)
            else:
                normalized[loc_key] = nested_patch

    if "zh" not in normalized and "en" not in normalized:
        raise ValueError(f"{slug}: payload must specify 'locale' ('zh'|'en') or nested 'zh'/'en' section")

    return normalized


def _merge_locale_section(existing: dict[str, Any] | None, patch: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(existing) if isinstance(existing, dict) else {}
    for key in ("title", "summary", "embed", "thumbnail_url", "chapters"):
        if key in patch and patch[key] is not None:
            merged[key] = copy.deepcopy(patch[key])
    if "links" in patch:
        merged["links"] = _merge_links(merged.get("links"), patch["links"])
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
) -> dict[str, Any]:
    """Validate and idempotently upsert a video companion into ``catalog.yaml``."""
    resolved_catalog = catalog_path.expanduser().resolve()
    if not resolved_catalog.is_file():
        raise FileNotFoundError(f"Video catalog not found: {resolved_catalog}")

    normalized = _normalize_payload(payload)
    slug = normalized["slug"]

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

    created = target_entry is None
    if target_entry is None:
        target_entry = {
            "slug": slug,
            "featured_on_root": bool(normalized.get("featured_on_root", False)),
            "published_at": str(
                normalized.get("published_at")
                or datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            ),
            "duration_sec": int(normalized.get("duration_sec") or 0),
            "aspect_ratio": str(normalized.get("aspect_ratio") or "16:9"),
            "tags": [str(t).strip() for t in (normalized.get("tags") or []) if str(t).strip()],
        }
        companions_list.append(target_entry)
    else:
        if "featured_on_root" in normalized:
            target_entry["featured_on_root"] = bool(normalized["featured_on_root"])
        if "published_at" in normalized:
            target_entry["published_at"] = str(normalized["published_at"])
        if "duration_sec" in normalized:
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

    if "thumbnail_url" in normalized and str(normalized["thumbnail_url"]).strip():
        target_entry["thumbnail_url"] = str(normalized["thumbnail_url"]).strip()

    for loc_key in ("zh", "en"):
        if loc_key in normalized:
            target_entry[loc_key] = _merge_locale_section(target_entry.get(loc_key), normalized[loc_key])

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
        tmp_path = resolved_catalog.with_suffix(".yaml.tmp")
        tmp_path.write_text(rendered, encoding="utf-8")
        tmp_path.replace(resolved_catalog)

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

    status = "dry_run" if dry_run else ("registered" if created else ("updated" if changed else "unchanged"))
    return {
        "status": status,
        "slug": slug,
        "section": target_section,
        "locales": locales,
        "has_bilingual_twin": len(locales) == 2,
        "schema_types": schema_types,
        "urls": urls,
        "catalog_path": str(resolved_catalog),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotently register a published video companion into content-meta/videos/catalog.yaml."
    )
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH, help="Path to videos/catalog.yaml")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root path")
    parser.add_argument("--from-json", type=str, default=None, help="JSON payload file path (or '-' for stdin)")
    parser.add_argument("--slug", type=str, default=None, help="URL slug (lowercase alphanumeric + hyphens)")
    parser.add_argument("--locale", type=str, choices=["zh", "en"], default=None, help="Companion locale ('zh' or 'en')")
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
    parser.add_argument("--chapters-json", type=Path, default=None, help="Optional JSON file containing chapter list")
    parser.add_argument("--published-at", type=str, default=None, help="ISO-8601 publication timestamp")
    parser.add_argument("--thumbnail-url", type=str, default=None, help="Optional verified public thumbnail URL")
    parser.add_argument("--featured-on-root", action="store_true", help="Mark entry as featured on host root")
    parser.add_argument("--dry-run", action="store_true", help="Validate and preview result without modifying catalog.yaml")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.from_json:
        payload = load_companion_json(args.from_json)
    else:
        if not args.slug or not args.locale:
            raise SystemExit("Either --from-json or both --slug and --locale must be provided")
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
        if args.featured_on_root:
            payload["featured_on_root"] = True
        if args.tags:
            payload["tags"] = [t.strip() for t in args.tags.split(",") if t.strip()]
        if args.chapters_json:
            payload["chapters"] = json.loads(args.chapters_json.read_text(encoding="utf-8"))

    result = register_video_companion(
        payload,
        catalog_path=args.catalog,
        repo_root=args.repo_root,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
