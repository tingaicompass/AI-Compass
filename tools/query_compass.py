#!/usr/bin/env python3
"""Zero-dependency CLI to query AI-Compass projects_index.json with lifecycle filtering.

Defaults to ``--status active`` so agents and users prioritize actively maintained
projects unless ``--include-stale`` or ``--status all`` is explicitly requested.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_PATH = "content-meta/projects_index.json"
VALID_STATUSES = frozenset({"active", "stale", "archived", "dead"})


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_index(index_path: Path) -> dict[str, Any]:
    """Load and validate content-meta/projects_index.json."""
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Projects index not found: {index_path}. Run tools/audit_projects_health.py first."
        )
    data = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("projects"), list):
        raise ValueError(f"Invalid projects index format: {index_path}")
    return data


def _parse_status_filter(status_arg: str, include_stale: bool) -> set[str]:
    if not isinstance(status_arg, str) or not status_arg.strip():
        raise ValueError("status filter must not be empty; use active, all, or comma-separated statuses.")
    raw = status_arg.strip().lower()
    if raw == "all":
        return set(VALID_STATUSES)
    statuses = {tok.strip() for tok in raw.split(",") if tok.strip()}
    if not statuses:
        raise ValueError("status filter must not be empty; use active, all, or comma-separated statuses.")
    if include_stale:
        statuses.add("stale")
    unknown = statuses - VALID_STATUSES
    if unknown:
        raise ValueError(f"Unknown status value(s): {', '.join(sorted(unknown))}")
    return statuses


def _match_topic(topic_id: str, filters: set[str]) -> bool:
    for f in filters:
        if topic_id == f or topic_id.startswith(f + "."):
            return True
    return False


def _relevance_score(project: dict[str, Any], terms: list[str]) -> tuple[int, int, str]:
    stars_val = project.get("stars") if _is_real_int(project.get("stars")) else -1
    if not terms:
        pushed = str(project.get("pushed_at") or "")
        return (stars_val, 1 if project.get("lifecycle") == "active" else 0, pushed)

    title = str(project.get("title") or "").lower()
    gh = str(project.get("github_repo") or "").lower()
    hf = str(project.get("hf_repo") or "").lower()
    summary = str(project.get("summary") or "").lower()
    topic_zh = str(project.get("topic_title_zh") or "").lower()
    topic_en = str(project.get("topic_title_en") or "").lower()
    url = str(project.get("primary_url") or "").lower()
    anchor = str(project.get("anchor") or "").lower()

    score = 0
    for term in terms:
        if term == title or term == gh.split("/")[-1]:
            score += 50
        elif term in title:
            score += 25
        elif term in gh or term in hf:
            score += 20
        elif term in topic_zh or term in topic_en:
            score += 12
        elif term in summary or term in url or term in anchor:
            score += 8
    if project.get("lifecycle") == "active":
        score += 5
    return (score, stars_val, str(project.get("pushed_at") or ""))


def query_projects(
    index_data: dict[str, Any],
    *,
    query: str = "",
    topic: str | None = None,
    module: str | None = None,
    status: str = "active",
    include_stale: bool = False,
    open_source_only: bool = False,
    min_stars: int | None = None,
    has_image: bool = False,
    status_reason: str | None = None,
    license_filter: str | None = None,
    sort_by: str | None = None,
    limit: int = 15,
) -> dict[str, Any]:
    """Filter and rank projects from index_data without mutating inputs."""
    if not _is_real_int(limit) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got: {limit!r}")
    if min_stars is not None:
        if not _is_real_int(min_stars) or min_stars < 0:
            raise ValueError(f"min_stars must be a non-negative integer, got: {min_stars!r}")

    allowed_statuses = _parse_status_filter(status, include_stale)
    topic_filters = {t.strip() for t in topic.split(",") if t.strip()} if topic else set()
    module_filters = {m.strip() for m in module.split(",") if m.strip()} if module else set()
    reason_filters = (
        {r.strip().lower() for r in status_reason.split(",") if r.strip()} if status_reason else set()
    )
    license_filters = (
        {lic.strip().lower() for lic in license_filter.split(",") if lic.strip()} if license_filter else set()
    )
    terms = [t.lower() for t in query.split() if t.strip()]

    matched: list[dict[str, Any]] = []
    for proj in index_data.get("projects", []):
        lc = str(proj.get("lifecycle") or "stale").lower()
        if lc not in allowed_statuses:
            continue
        if topic_filters and not _match_topic(str(proj.get("topic_id") or ""), topic_filters):
            continue
        if module_filters and str(proj.get("module_id") or "") not in module_filters:
            continue
        if reason_filters and str(proj.get("status_reason") or "").strip().lower() not in reason_filters:
            continue
        if license_filters and str(proj.get("license") or "").strip().lower() not in license_filters:
            continue
        if open_source_only and not proj.get("open_source"):
            continue
        if has_image and not proj.get("has_image"):
            continue
        if min_stars is not None:
            stars = proj.get("stars")
            if not _is_real_int(stars) or stars < min_stars:
                continue
        if terms:
            haystack = " ".join(
                str(proj.get(k) or "")
                for k in (
                    "title",
                    "summary",
                    "github_repo",
                    "hf_repo",
                    "topic_title_zh",
                    "topic_title_en",
                    "anchor",
                    "primary_url",
                )
            ).lower()
            if not all(term in haystack for term in terms):
                continue
        matched.append(proj)

    effective_sort = sort_by or ("relevance" if terms else "stars")
    if effective_sort == "pushed":
        matched.sort(
            key=lambda p: (
                str(p.get("pushed_at") or ""),
                p.get("stars") if _is_real_int(p.get("stars")) else -1,
            ),
            reverse=True,
        )
    elif effective_sort == "stars":
        matched.sort(
            key=lambda p: (
                p.get("stars") if _is_real_int(p.get("stars")) else -1,
                str(p.get("pushed_at") or ""),
            ),
            reverse=True,
        )
    else:
        matched.sort(key=lambda p: _relevance_score(p, terms), reverse=True)

    capped = matched[:limit]
    return {
        "schema_version": index_data.get("schema_version", 1),
        "generated_at": index_data.get("generated_at", ""),
        "filters": {
            "query": query,
            "topic": sorted(topic_filters),
            "module": sorted(module_filters),
            "status": sorted(allowed_statuses),
            "status_reason": sorted(reason_filters),
            "license": sorted(license_filters),
            "open_source_only": open_source_only,
            "min_stars": min_stars,
            "has_image": has_image,
            "sort": effective_sort,
            "limit": limit,
        },
        "total_matched": len(matched),
        "returned": len(capped),
        "results": capped,
    }


def format_text_output(payload: dict[str, Any]) -> str:
    """Render query results as concise human-readable text."""
    lines = [
        f"Matched {payload['total_matched']} project(s) (showing {payload['returned']}, "
        f"status={','.join(payload['filters']['status'])}, sort={payload['filters']['sort']}):",
    ]
    if not payload["results"]:
        lines.append("  (no matching projects)")
        return "\n".join(lines)

    for idx, proj in enumerate(payload["results"], start=1):
        stars = f"★{proj['stars']:,}" if _is_real_int(proj.get("stars")) else "n/a"
        pushed = proj.get("pushed_at") or "unknown"
        lc = proj.get("lifecycle", "unknown")
        topic = proj.get("topic_id", "")
        url = proj.get("primary_url") or "-"
        loc = f"{proj.get('repo_path', '')}#{proj.get('anchor', '')}"
        lines.append(f"{idx}. [{lc}] {proj['title']} ({topic} | {stars} | pushed:{pushed})")
        lines.append(f"   URL: {url}")
        lines.append(f"   Ref: {loc}")
        if proj.get("summary"):
            lines.append(f"   {proj['summary']}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query AI-Compass structured project index with lifecycle filtering."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--index", type=Path, default=None, help="Override path to projects_index.json.")
    parser.add_argument("--query", "-q", type=str, default="", help="Space-separated search keywords.")
    parser.add_argument("--topic", type=str, default=None, help="Comma-separated topic_id filter (supports prefixes).")
    parser.add_argument("--module", type=str, default=None, help="Comma-separated module_id filter.")
    parser.add_argument(
        "--status",
        type=str,
        default="active",
        help="Lifecycle filter: active (default), all, or comma-separated active,stale,archived,dead.",
    )
    parser.add_argument(
        "--status-reason",
        type=str,
        default=None,
        help="Comma-separated status_reason filter (e.g. recent_record_no_external_url).",
    )
    parser.add_argument(
        "--license",
        type=str,
        default=None,
        dest="license_filter",
        help="Comma-separated SPDX license filter (e.g. MIT,Apache-2.0).",
    )
    parser.add_argument("--include-stale", action="store_true", help="Include stale entries in addition to --status.")
    parser.add_argument("--open-source-only", action="store_true", help="Only return open-source entries.")
    parser.add_argument("--min-stars", type=int, default=None, help="Minimum GitHub star count.")
    parser.add_argument("--has-image", action="store_true", help="Only return entries with preview images.")
    parser.add_argument("--sort", choices=("stars", "pushed", "relevance"), default=None)
    parser.add_argument("--limit", type=int, default=15, help="Maximum number of results (default: 15, must be > 0).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    index_path = (args.index or (args.repo_root.expanduser().resolve() / DEFAULT_INDEX_PATH)).resolve()
    try:
        index_data = load_index(index_path)
        payload = query_projects(
            index_data,
            query=args.query,
            topic=args.topic,
            module=args.module,
            status=args.status,
            include_stale=args.include_stale,
            open_source_only=args.open_source_only,
            min_stars=args.min_stars,
            has_image=args.has_image,
            status_reason=args.status_reason,
            license_filter=args.license_filter,
            sort_by=args.sort,
            limit=args.limit,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_text_output(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
