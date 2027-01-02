#!/usr/bin/env python3
"""Idempotently apply lifecycle annotations, visible badges, clickable TOC, topic stats,
and managed top-picks matrices to AI-Compass core topic Markdown files.

Reads ``content-meta/projects_index.json`` and updates each topic file in-place:
1. Inserts or updates a single-line metadata HTML comment immediately below each indexed
   H2 heading (after any preserved anchor/source HTML comments):
   ``<!-- ai-compass:meta status=<lifecycle> pushed=<YYYY-MM-DD|unknown> stars=<int|na> checked=<YYYY-MM-DD> -->``
   Freezes ``checked=<date>`` when semantic fields (``status``/``pushed``/``stars``) are
   unchanged so routine audits produce zero noise diffs.
2. Inserts or updates a visible single-line badge callout immediately below the meta
   comment (wrapped in ``<!-- ai-compass:badge start/end -->``).
3. Inserts or updates a managed status callout block for ``stale``, ``archived``, or
   ``dead`` entries, and removes it automatically when an entry returns to ``active``.
4. Upgrades plain-text ``## 目录`` entries to clickable ``[label](#anchor)`` links,
   syncs ``[停更]`` / ``[已归档]`` / ``[已失效]`` tags, deduplicates redundant TOC
   entries, backfills missing project H2 headings, preserves cross-file related links,
   and generates a ``## 目录`` section when a core topic lacks one.
5. Inserts or updates a top-of-topic health overview bar
   (``<!-- ai-compass:topic-stats start/end -->``), freezing its audit date when counts
   are unchanged.
6. Generates a managed ``### ⚡ 核心选型速查矩阵`` block
   (``<!-- ai-compass:top-picks start/end -->``) for topics that do not already have a
   hand-curated unmanaged ``### ⚡ 核心选型速查矩阵`` section.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

try:
    import _markdown_contract as _mc
except ImportError:  # pragma: no cover - fallback when imported as package
    from tools import _markdown_contract as _mc  # type: ignore[no-redef]

try:
    import audit_projects_health as _aph
except ImportError:  # pragma: no cover - fallback when imported as package
    from tools import audit_projects_health as _aph  # type: ignore[no-redef]

_strip_dirty_xin_prefix = _mc.strip_dirty_xin_prefix

DEFAULT_REPO_ROOT = _aph.DEFAULT_REPO_ROOT
DEFAULT_INDEX_PATH = _aph.DEFAULT_INDEX_PATH

# Re-exported SSOT markers and regexes
META_LINE_RE = _mc.META_LINE_RE
META_FIELDS_RE = _mc.META_FIELDS_RE
STATUS_START_MARKER = _mc.STATUS_START_MARKER
STATUS_END_MARKER = _mc.STATUS_END_MARKER
BADGE_START_MARKER = _mc.BADGE_START_MARKER
BADGE_END_MARKER = _mc.BADGE_END_MARKER
TOPIC_STATS_START_MARKER = _mc.TOPIC_STATS_START_MARKER
TOPIC_STATS_END_MARKER = _mc.TOPIC_STATS_END_MARKER
TOP_PICKS_START_MARKER = _mc.TOP_PICKS_START_MARKER
TOP_PICKS_END_MARKER = _mc.TOP_PICKS_END_MARKER

TOP_PICKS_HEADING = "### ⚡ 核心选型速查矩阵"
EXPLORE_URL = "https://tingaicompass.github.io/AI-Compass/zh/explore/"

BADGE_BLOCK_RE = _mc.BADGE_BLOCK_RE
STATUS_NOTE_BLOCK_RE = _mc.STATUS_NOTE_BLOCK_RE
TOPIC_STATS_BLOCK_RE = _mc.TOPIC_STATS_BLOCK_RE
TOP_PICKS_BLOCK_RE = _mc.TOP_PICKS_BLOCK_RE

H3_RE = _mc.H3_RE
ANY_TOC_BOUNDARY_RE = re.compile(r"^(?:#{1,2}|#{4,6})\s+")
VALID_ANCHOR_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
LEADING_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)*[.、]\s*")

TOC_STATUS_TAGS: dict[str, str] = {
    "stale": "[停更]",
    "archived": "[已归档]",
    "dead": "[已失效]",
}
TOC_TAG_STRIP_RE = re.compile(r"(?:\s*\[(?:停更|已归档|已失效)\])+")
TOC_LINE_RE = re.compile(
    r"^(?P<prefix>\s*(?:(?P<num>\d+)\.|(?P<bullet>[-*]))\s+)(?P<body>.+?)(?P<comment>\s*<!--.*?-->)?\s*$"
)
TOC_LINK_RE = re.compile(
    r"^\[(?P<label>(?:\\.|[^\]\\])+)\]\((?P<target>(?:[^()]*|\([^()]*\))+)\)(?P<suffix>.*)$"
)
ROUTE_COMMENT_RE = re.compile(r"<!--\s*(?:github-issue-resource|ai-compass-weekly-highlight-sync):")
ESCAPED_BRACKET_RE = re.compile(r"\\([\[\]])")
CATEGORY_SUMMARY_RE = re.compile(r"^分类[：:]")

FOOTER_CHROME_EXACT = _mc.FOOTER_CHROME_EXACT
FOOTER_CHROME_RE = _mc.FOOTER_CHROME_RE

TOPIC_STATS_PARSE_RE = re.compile(
    r"收录 \*\*(\d+)\*\* 项 · 🟢 活跃 \*\*(\d+)\*\* 项（(\d+)%）"
    r" · 🔓 开源 \*\*(\d+)\*\* 项 · 🖼️ 活跃图文覆盖 \*\*(\d+)%\*\*"
    r" · 🕒 巡检 \*\*(\d{4}-\d{2}-\d{2})\*\*"
)
DEAD_NOTE_DATE_RE = re.compile(r"原始链接当前无法访问（404/失效，巡检日期：(\d{4}-\d{2}-\d{2})）")

BADGE_LIFECYCLE_LABELS: dict[str, str] = {
    "active": "🟢 **活跃**",
    "stale": "⏳ **停更**",
    "archived": "📦 **已归档**",
    "dead": "⚠️ **已失效**",
}


@dataclass
class _SectionInfo:
    sec_idx: int
    h_idx: int
    sec_end: int
    title: str
    audit_anchor: str
    explicit_anchor: str | None
    gh_slug: str
    link_anchor: str
    insert_anchor_tag: str | None
    project: dict[str, Any] | None
    is_footer: bool


def _is_footer_or_chrome_h2(title: str) -> bool:
    """Return True for non-project chrome or footer headings excluded from TOC backfill."""
    return _mc.is_footer_or_chrome_h2(title)


def github_heading_slug(title: str, seen_counts: dict[str, int] | None = None) -> str:
    """Compute a github-slugger compatible heading anchor (SSOT from _markdown_contract)."""
    return _mc.github_heading_slug(title, seen_counts)


def format_stars(stars: Any) -> str | None:
    """Format star count: exact integer for <1000, one decimal 'k' for >=1000."""
    if not isinstance(stars, int) or isinstance(stars, bool) or stars < 0:
        return None
    if stars < 1000:
        return str(stars)
    return f"{stars / 1000:.1f}k"


def _url_link_label(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host in {"github.com", "www.github.com"}:
        return "GitHub"
    if host in {"huggingface.co", "www.huggingface.co"}:
        return "Hugging Face"
    if host in {"arxiv.org", "www.arxiv.org"}:
        return "arXiv"
    return "官网/文档"


def _safe_md_url(url: str) -> str:
    return url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def _escape_link_label(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    # Escape unescaped brackets so Markdown link syntax stays intact.
    cleaned = re.sub(r"(?<!\\)\[", r"\[", cleaned)
    cleaned = re.sub(r"(?<!\\)\]", r"\]", cleaned)
    # Prevent a trailing odd run of backslashes from escaping the closing `]` of `[label](#anchor)`.
    trailing_slashes = len(cleaned) - len(cleaned.rstrip("\\"))
    if trailing_slashes % 2 == 1:
        cleaned += "\\"
    return cleaned


def _escape_table_cell(text: str) -> str:
    cleaned = text.replace("\r", " ").replace("\n", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.replace("|", r"\|")


def _project_primary_url(project: dict[str, Any]) -> str:
    url = str(project.get("primary_url") or "").strip()
    if url.startswith(("http://", "https://")):
        return url
    gh = str(project.get("github_repo") or "").strip()
    if gh:
        return f"https://github.com/{gh}"
    return ""


def _valid_date_prefix(value: Any) -> str | None:
    raw = str(value or "").strip()
    if not raw or raw.lower() == "unknown":
        return None
    m = ISO_DATE_PREFIX_RE.match(raw)
    return m.group(1) if m else None


def format_meta_comment(
    project: dict[str, Any],
    *,
    preserve_checked_from: str | None = None,
) -> str:
    """Format the canonical single-line ai-compass:meta HTML comment.

    When ``preserve_checked_from`` carries an existing meta comment whose semantic
    fields (``status``, ``pushed``, ``stars``) match the new values, the existing
    ``checked`` date is frozen to eliminate noise-only diffs.
    """
    status = str(project.get("lifecycle") or "stale")
    pushed = str(project.get("pushed_at") or "unknown")
    if len(pushed) >= 10 and pushed != "unknown":
        pushed = pushed[:10]
    stars_raw = project.get("stars")
    stars = str(stars_raw) if isinstance(stars_raw, int) and not isinstance(stars_raw, bool) else "na"
    checked = str(project.get("checked_at") or "unknown")[:10]

    if preserve_checked_from:
        old_m = META_FIELDS_RE.search(preserve_checked_from)
        if old_m:
            old_status = old_m.group("status")
            old_pushed = old_m.group("pushed")
            old_stars = old_m.group("stars")
            old_checked = _valid_date_prefix(old_m.group("checked"))
            if (
                old_checked
                and old_status == status
                and old_pushed == pushed
                and old_stars == stars
            ):
                checked = old_checked

    return f"<!-- ai-compass:meta status={status} pushed={pushed} stars={stars} checked={checked} -->"


def format_badge_block(project: dict[str, Any]) -> str:
    """Format the managed visible single-line metadata badge block."""
    lifecycle = str(project.get("lifecycle") or "stale")
    status_reason = str(project.get("status_reason") or "").strip()
    if lifecycle == "active" and status_reason == "recent_record_no_external_url":
        status_label = "📝 **近期收录 · 待补外链**"
    elif lifecycle == "stale" and status_reason == "no_url_found":
        status_label = "ℹ️ **待核验**"
    else:
        status_label = BADGE_LIFECYCLE_LABELS.get(lifecycle, "⏳ **停更**")
    parts: list[str] = [status_label]
    if project.get("open_source"):
        parts.append("🔓 开源")
    stars_text = format_stars(project.get("stars"))
    if stars_text is not None:
        parts.append(f"⭐ {stars_text}")
    pushed = _valid_date_prefix(project.get("pushed_at"))
    if pushed:
        parts.append(f"🕒 {pushed}")
    url = _project_primary_url(project)
    if url:
        label = _url_link_label(url)
        parts.append(f"🔗 [{label}]({_safe_md_url(url)})")
    line = "> " + " · ".join(parts)
    return f"{BADGE_START_MARKER}\n{line}\n{BADGE_END_MARKER}"


def format_status_note(
    project: dict[str, Any],
    *,
    preserve_checked_from: str | None = None,
) -> str | None:
    """Return managed status callout block for non-active projects, else None."""
    lifecycle = str(project.get("lifecycle") or "active")
    if lifecycle == "active":
        return None
    status_reason = str(project.get("status_reason") or "").strip()
    pushed = str(project.get("pushed_at") or "").strip()
    pushed_label = pushed[:7] if len(pushed) >= 7 else (pushed or "未知")
    checked = str(project.get("checked_at") or "未知")[:10]

    if lifecycle == "stale":
        if status_reason == "no_url_found":
            quote = "> ℹ️ **维护状态**：当前条目暂缺可直达官网/仓库链接，待补充核验。"
        elif status_reason in ("site_alive_no_update_record", "site_anti_bot_no_update_record"):
            quote = "> ⏳ **维护状态**：官网可访问但暂未识别到近 1 年公开更新日期，技术选型时建议结合最新动态复核。"
        else:
            quote = (
                f"> ⏳ **维护状态**：超过 1 年未更新（最近提交：{pushed_label}），"
                "技术选型时建议优先参考本专题活跃项目。"
            )
    elif lifecycle == "archived":
        quote = (
            f"> 📦 **维护状态**：项目已归档或超过 2 年未更新（最近提交：{pushed_label}），"
            "仅供历史参考。"
        )
    elif lifecycle == "dead":
        if preserve_checked_from:
            old_m = DEAD_NOTE_DATE_RE.search(preserve_checked_from)
            if old_m:
                checked = old_m.group(1)
        quote = (
            f"> ⚠️ **维护状态**：原始链接当前无法访问（404/失效，巡检日期：{checked}），"
            "已登记至维护清理清单。"
        )
    else:
        return None
    return f"{STATUS_START_MARKER}\n{quote}\n{STATUS_END_MARKER}"


def format_topic_stats_block(
    topic_projects: list[dict[str, Any]],
    fallback_checked_date: str = "unknown",
    *,
    preserve_checked_from: str | None = None,
) -> str | None:
    """Format the top-of-topic health summary bar.

    Freezes the displayed audit date when all statistical counters match ``preserve_checked_from``.
    """
    total = len(topic_projects)
    if total == 0:
        return None
    active_items = [p for p in topic_projects if str(p.get("lifecycle") or "active") == "active"]
    active_count = len(active_items)
    active_pct = round(active_count * 100 / total)
    oss_count = sum(1 for p in topic_projects if p.get("open_source"))
    active_with_img = sum(1 for p in active_items if p.get("has_image"))
    img_cov_pct = round(active_with_img * 100 / active_count) if active_count else 0

    checked_dates = [d for p in topic_projects if (d := _valid_date_prefix(p.get("checked_at")))]
    checked_date = max(checked_dates) if checked_dates else (_valid_date_prefix(fallback_checked_date) or "unknown")

    if preserve_checked_from:
        old_m = TOPIC_STATS_PARSE_RE.search(preserve_checked_from)
        if old_m:
            old_counts = tuple(int(old_m.group(i)) for i in range(1, 6))
            if old_counts == (total, active_count, active_pct, oss_count, img_cov_pct):
                checked_date = old_m.group(6)

    line = (
        f"> 📊 **专题健康度**：收录 **{total}** 项 · 🟢 活跃 **{active_count}** 项（{active_pct}%）"
        f" · 🔓 开源 **{oss_count}** 项 · 🖼️ 活跃图文覆盖 **{img_cov_pct}%**"
        f" · 🕒 巡检 **{checked_date}** · [🔍 交互式筛选全部项目]({EXPLORE_URL})"
    )
    return f"{TOPIC_STATS_START_MARKER}\n{line}\n{TOPIC_STATS_END_MARKER}"


def _short_project_name(title: str, max_len: int = 36) -> str:
    cleaned = LEADING_NUMBER_RE.sub("", title.strip()).strip()
    parts = re.split(r"\s+[–—-]\s+", cleaned, maxsplit=1)
    name = parts[0].strip() if len(parts[0].strip()) >= 2 else cleaned
    if len(name) > max_len:
        cut = name[: max_len - 1]
        if " " in cut and cut[-1].isascii() and name[max_len - 1].isascii():
            word_cut = cut.rsplit(" ", 1)[0].rstrip(" ,;，；、-")
            if len(word_cut) >= 12:
                cut = word_cut
        name = _balance_brackets(cut.rstrip(" ,;，；、-")) + "…"
    return name


def _format_project_kind(project: dict[str, Any]) -> str:
    if project.get("open_source"):
        stars_text = format_stars(project.get("stars"))
        return f"开源 ⭐{stars_text}" if stars_text is not None else "开源"
    url = _project_primary_url(project).lower()
    if "arxiv.org/" in url:
        return "论文"
    return "闭源官网"


_BRACKET_PAIRS: tuple[tuple[str, str], ...] = (
    ("（", "）"),
    ("(", ")"),
    ("【", "】"),
    ("《", "》"),
)


def _balance_brackets(text: str) -> str:
    """Ensure truncated positioning text never leaves unclosed parentheses or brackets."""
    out = text
    had_ellipsis = out.endswith("…")
    if had_ellipsis:
        out = out[:-1]

    changed = True
    while changed:
        changed = False
        for open_ch, close_ch in _BRACKET_PAIRS:
            stack: list[int] = []
            for idx, ch in enumerate(out):
                if ch == open_ch:
                    stack.append(idx)
                elif ch == close_ch and stack:
                    stack.pop()
            if stack:
                # Trim from the earliest unclosed opening bracket cleanly.
                cut_at = stack[0]
                prefix = out[:cut_at].rstrip(" ,;，；、。:：-")
                if prefix:
                    out = prefix
                else:
                    # Fallback if text literally began with an unclosed bracket: close it.
                    out = out + close_ch
                changed = True
                break

    out = out.rstrip(" ,;，；、。:：")
    if had_ellipsis and out and not out.endswith("…"):
        out += "…"
    return out


def _distill_positioning(project: dict[str, Any], min_len: int = 25, max_len: int = 42) -> str:
    """Extract a clean 25-42 char Chinese positioning phrase without mid-clause truncation or unclosed parens."""
    raw = str(project.get("summary") or "").replace("\r", " ").replace("\n", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    title = str(project.get("title") or "").strip()
    # Fall back to subtitle in title when summary is missing or too terse.
    if len(raw) < 10:
        parts = re.split(r"\s+[–—]\s+", title, maxsplit=1)
        if len(parts) == 2 and parts[1].strip():
            raw = parts[1].strip()
        elif not raw:
            raw = title
    if not raw:
        return "活跃收录项目"

    # Trim redundant leading "<project name>（<alias>）是一个/是一款/是" prefix when summary is long.
    if len(raw) > max_len:
        short_name = _short_project_name(title, max_len=60)
        if short_name:
            name_pat = re.escape(short_name)
            trimmed = re.sub(
                rf"^(?:AI\s+)?{name_pat}(?:\s*[（(][^）)]{{1,80}}[）)])?\s*(?:是|为|作为)(?:一个|一款|一套|一种|面向)?\s*",
                "",
                raw,
                flags=re.IGNORECASE,
            ).strip()
            if trimmed and len(trimmed) >= 12:
                raw = trimmed
        # Remove verbose parenthetical glosses (including mixed-language aliases/acronyms) if still too long.
        if len(raw) > max_len:
            no_paren = re.sub(r"\s*[（(][^（）()]{4,80}[）)]", "", raw).strip()
            if len(no_paren) >= 14:
                raw = no_paren

    # Pick complete sentences/clauses fitting cleanly within max_len.
    sentences = [s.strip() for s in re.split(r"(?<=[。！？；;])", raw) if s.strip()]
    if sentences:
        first = sentences[0].rstrip("。！？；;，,、 ")
        if min_len <= len(first) <= max_len:
            return _balance_brackets(first)
        if len(first) < min_len:
            acc = first
            for nxt in sentences[1:]:
                cand = nxt.rstrip("。！？；;，,、 ")
                if not cand:
                    continue
                joined = f"{acc}，{cand}"
                if len(joined) <= max_len:
                    acc = joined
                    if len(acc) >= min_len:
                        return _balance_brackets(acc)
                else:
                    break
            return _balance_brackets(acc)
        raw = first

    # Split overly long first sentence on clause boundaries (skipping delimiters inside parens).
    clauses = [c.strip() for c in re.split(r"[，,；;：:]", raw) if c.strip()]
    if clauses:
        acc = ""
        for clause in clauses:
            cand = f"{acc}，{clause}" if acc else clause
            if len(cand) <= max_len:
                acc = cand
                if len(acc) >= min_len:
                    balanced = _balance_brackets(acc)
                    if len(balanced) >= 14:
                        return balanced
            else:
                break
        if len(acc) >= 14:
            balanced = _balance_brackets(acc.rstrip("，,；;、。 "))
            if len(balanced) >= 12:
                return balanced

    # Softly avoid chopping the last 1-2 chars of a natural single phrase if close to max_len.
    if len(raw) <= max_len + 6:
        return _balance_brackets(raw.rstrip(" ,;，；、。:："))

    # Prefer cutting at natural connector/boundary inside [min_len-6, max_len-1].
    window = raw[: max_len - 1]
    for sep in ("，", "、", "的", "并", "与", "及", "和", " "):
        pos = window.rfind(sep, min_len - 6)
        if pos >= min_len - 6:
            if sep in ("，", "、", " ", "并", "与", "及", "和"):
                return _balance_brackets(window[:pos].rstrip(" ,;，；、。:：") + "…")

    cut = window
    if " " in cut and cut[-1].isascii() and len(raw) >= max_len and raw[max_len - 1].isascii():
        word_cut = cut.rsplit(" ", 1)[0].rstrip(" ,;，；、-")
        if len(word_cut) >= min_len - 6:
            cut = word_cut
    return _balance_brackets(cut.rstrip(" ,;，；、。:：") + "…")


def format_top_picks_block(
    sections: list[_SectionInfo],
    *,
    limit: int = 7,
) -> str | None:
    """Build managed ``### ⚡ 核心选型速查矩阵`` block from active sections."""
    active_candidates: list[tuple[tuple[Any, ...], _SectionInfo, dict[str, Any]]] = []
    for sec in sections:
        if sec.is_footer or sec.project is None:
            continue
        proj = sec.project
        if str(proj.get("lifecycle") or "active") != "active":
            continue
        stars = proj.get("stars")
        has_stars = isinstance(stars, int) and not isinstance(stars, bool) and stars > 0
        pushed = _valid_date_prefix(proj.get("pushed_at")) or ""
        has_img = 1 if proj.get("has_image") else 0
        is_oss = 1 if proj.get("open_source") else 0
        has_url = 1 if _project_primary_url(proj) else 0
        has_summary = 1 if len(str(proj.get("summary") or "").strip()) >= 15 else 0
        is_category = 1 if CATEGORY_SUMMARY_RE.match(str(proj.get("summary") or "").strip()) else 0
        sort_key = (
            0 if is_category else 1,
            has_url,
            1 if has_stars else 0,
            stars if has_stars else 0,
            has_img,
            is_oss,
            pushed,
            has_summary,
            -sec.h_idx,
        )
        active_candidates.append((sort_key, sec, proj))

    if not active_candidates:
        return None

    active_candidates.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[_SectionInfo, dict[str, Any]]] = []
    seen_repos: set[str] = set()
    seen_hf_repos: set[str] = set()
    seen_names: set[str] = set()
    for _, sec, proj in active_candidates:
        gh_repo = str(proj.get("github_repo") or "").strip().lower()
        hf_repo = str(proj.get("hf_repo") or "").strip().lower()
        name_key = _short_project_name(str(proj.get("title") or sec.title)).lower()
        if gh_repo and gh_repo in seen_repos:
            continue
        if hf_repo and hf_repo in seen_hf_repos:
            continue
        if name_key and name_key in seen_names:
            continue
        if gh_repo:
            seen_repos.add(gh_repo)
        if hf_repo:
            seen_hf_repos.add(hf_repo)
        if name_key:
            seen_names.add(name_key)
        chosen.append((sec, proj))
        if len(chosen) >= limit:
            break

    if not chosen:
        return None

    rows = [
        TOP_PICKS_START_MARKER,
        TOP_PICKS_HEADING,
        "",
        "> 基于 `content-meta/projects_index.json` 已核验活跃（`active`）项目精选，点击项目名直达本页详解：",
        "",
        "| 项目 | 形态 | 核心定位 | 最近更新 |",
        "| --- | --- | --- | --- |",
    ]
    for sec, proj in chosen:
        short_name = _escape_table_cell(_escape_link_label(_short_project_name(str(proj.get("title") or sec.title))))
        proj_cell = f"[{short_name}](#{sec.link_anchor})"
        kind_cell = _escape_table_cell(_format_project_kind(proj))
        pos_cell = _escape_table_cell(_distill_positioning(proj))
        updated_cell = _valid_date_prefix(proj.get("pushed_at")) or "—"
        rows.append(f"| {proj_cell} | {kind_cell} | {pos_cell} | {updated_cell} |")
    rows.append(TOP_PICKS_END_MARKER)
    return "\n".join(rows)


def _normalize_title_key(text: str) -> str:
    cleaned = ESCAPED_BRACKET_RE.sub(r"\1", text)
    cleaned = TOC_TAG_STRIP_RE.sub("", cleaned).strip()
    cleaned = LEADING_NUMBER_RE.sub("", cleaned)
    cleaned, _ = _strip_dirty_xin_prefix(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _compact_title_key(text: str) -> str:
    return re.sub(r"\s+", "", _normalize_title_key(text))


def _scan_headings(lines: list[str]) -> tuple[list[tuple[int, str]], set[str]]:
    """Return H2 headings (line_idx, title) and H3 github slugs using one shared H1-H6 counter."""
    doc_headings = _mc.scan_document_heading_slugs(lines)
    h2s = [(idx, title) for idx, lvl, title, _ in doc_headings if lvl == 2]
    h3_slugs = {slug for _, lvl, _, slug in doc_headings if lvl == 3}
    return h2s, h3_slugs


def _has_unmanaged_top_picks(lines: list[str]) -> bool:
    """Return True if a hand-curated ``### ⚡ 核心选型速查矩阵`` exists outside managed markers."""
    in_managed = False
    for _, line in _mc.iter_non_fenced_lines(lines):
        stripped = line.strip()
        if stripped == TOP_PICKS_START_MARKER:
            in_managed = True
            continue
        if stripped == TOP_PICKS_END_MARKER:
            in_managed = False
            continue
        if not in_managed and stripped == TOP_PICKS_HEADING:
            return True
    return False


def _strip_managed_top_block(lines: list[str], start_marker: str, end_marker: str) -> tuple[list[str], str | None]:
    """Remove a managed top-level block and collapse adjacent excess blank lines.

    Fails closed by raising ``ValueError`` when a ``start_marker`` lacks a matching
    ``end_marker`` (or an orphan ``end_marker`` appears before ``start_marker``) so
    broken markers never trigger duplicate block appending.

    Returns ``(new_lines, old_block_text_or_None)``.
    """
    start_idx: int | None = None
    end_idx: int | None = None
    for idx, line in _mc.iter_non_fenced_lines(lines):
        stripped = line.strip()
        if stripped == start_marker:
            if start_idx is not None:
                raise ValueError(f"Duplicate or unclosed managed block start marker: {start_marker} at line {idx + 1}")
            start_idx = idx
        elif stripped == end_marker:
            if start_idx is None:
                raise ValueError(f"Orphan managed block end marker without start: {end_marker} at line {idx + 1}")
            end_idx = idx
            break

    if start_idx is not None and end_idx is None:
        raise ValueError(f"Unclosed managed block missing end marker: {start_marker} (line {start_idx + 1})")
    if start_idx is None:
        return lines, None

    assert end_idx is not None
    old_block = "\n".join(lines[start_idx : end_idx + 1])
    cut_start = start_idx
    cut_end = end_idx + 1
    while cut_start > 0 and not lines[cut_start - 1].strip():
        cut_start -= 1
    while cut_end < len(lines) and not lines[cut_end].strip():
        cut_end += 1

    before = lines[:cut_start]
    after = lines[cut_end:]
    if before and after:
        return before + [""] + after, old_block
    return before + after, old_block


def _find_top_block_insert_index(lines: list[str]) -> int:
    """Locate insertion line for topic-stats / top-picks above matrix or ``## 目录``."""
    matrix_idx: int | None = None
    toc_idx: int | None = None
    first_h2_idx: int | None = None

    for idx, line in _mc.iter_non_fenced_lines(lines):
        stripped = line.strip()
        if stripped == TOP_PICKS_HEADING and matrix_idx is None:
            matrix_idx = idx
            break
        hm = _aph.H2_RE.match(line)
        if hm:
            title = hm.group(1).strip()
            if title == "目录" and toc_idx is None:
                toc_idx = idx
                break
            if first_h2_idx is None and not _is_footer_or_chrome_h2(title):
                first_h2_idx = idx

    anchor_idx = matrix_idx if matrix_idx is not None else (toc_idx if toc_idx is not None else first_h2_idx)
    if anchor_idx is None:
        return 0

    insert_idx = anchor_idx
    if anchor_idx == toc_idx or anchor_idx == first_h2_idx:
        while insert_idx > 0:
            s = lines[insert_idx - 1].strip()
            if (
                not s
                or _aph.HRULE_RE.match(s)
                or (
                    anchor_idx == first_h2_idx
                    and (s.startswith("<!--") or _aph.ANCHOR_TAG_RE.fullmatch(s))
                )
            ):
                insert_idx -= 1
                continue
            break
    else:
        while insert_idx > 0 and not lines[insert_idx - 1].strip():
            insert_idx -= 1

    return insert_idx


def _insert_blocks_at(lines: list[str], insert_idx: int, blocks: list[str]) -> list[str]:
    if not blocks:
        return lines
    payload: list[str] = []
    for i, blk in enumerate(blocks):
        if i > 0:
            payload.append("")
        payload.extend(blk.splitlines())

    before = list(lines[:insert_idx])
    after = list(lines[insert_idx:])
    while before and not before[-1].strip():
        before.pop()
    while after and not after[0].strip():
        after.pop(0)

    out: list[str] = []
    if before:
        out.extend(before)
        out.append("")
    out.extend(payload)
    if after:
        out.append("")
        out.extend(after)
    return out


def _rewrite_section_header(
    section_lines: list[str],
    project: dict[str, Any],
    *,
    include_badges: bool,
) -> tuple[list[str], int, int, int, int]:
    """Update meta comment, optional badge block, and status note inside one H2 section.

    Preserves managed block order ``meta -> badge -> status-note -> cover`` and freezes
    ``checked_at`` when semantic fields have not changed.

    Returns ``(new_lines, meta_updated, badges_updated, note_added_or_updated, note_removed)``.
    """
    insert_offset = _aph.find_header_insert_offset(section_lines, 1, len(section_lines))
    preserved_head = section_lines[:insert_offset]
    tail = section_lines[insert_offset:]

    tail_text = "\n".join(tail)
    old_meta_match = re.match(
        r"^(?:\s*\n)*([ \t]*<!--\s*ai-compass:meta\b[^>]*-->)[ \t]*(?:\n|$)",
        tail_text,
    )
    old_meta_line = old_meta_match.group(1).strip() if old_meta_match else None
    if old_meta_match:
        tail_text = tail_text[old_meta_match.end() :]

    # Parse leading managed badge and status-note blocks regardless of order.
    old_badge_block: str | None = None
    old_note_block: str | None = None
    while True:
        bm = re.match(
            r"^(?:\s*\n)*(<!--\s*ai-compass:badge\s+start\s*-->.*?<!--\s*ai-compass:badge\s+end\s*-->)[ \t]*(?:\n|$)",
            tail_text,
            re.DOTALL,
        )
        if bm and old_badge_block is None:
            old_badge_block = bm.group(1).strip()
            tail_text = tail_text[bm.end() :]
            continue
        nm = re.match(
            r"^(?:\s*\n)*(<!--\s*ai-compass:status-note\s+start\s*-->.*?<!--\s*ai-compass:status-note\s+end\s*-->)[ \t]*(?:\n|$)",
            tail_text,
            re.DOTALL,
        )
        if nm and old_note_block is None:
            old_note_block = nm.group(1).strip()
            tail_text = tail_text[nm.end() :]
            continue
        break

    tail_text = tail_text.lstrip("\n")

    new_meta_line = format_meta_comment(project, preserve_checked_from=old_meta_line)
    new_badge_block = format_badge_block(project) if include_badges else old_badge_block
    new_note_block = format_status_note(project, preserve_checked_from=old_note_block)

    meta_updated = 1 if new_meta_line != old_meta_line else 0
    badges_updated = 1 if (include_badges and new_badge_block != old_badge_block) else 0
    note_added = 0
    note_removed = 0
    if new_note_block and new_note_block != old_note_block:
        note_added = 1
    elif not new_note_block and old_note_block:
        note_removed = 1

    clean_head = list(preserved_head)
    while clean_head and not clean_head[-1].strip():
        clean_head.pop()

    out_lines = clean_head + [new_meta_line]
    if new_badge_block:
        out_lines.extend(new_badge_block.splitlines())
    if new_note_block:
        out_lines.extend(new_note_block.splitlines())
    if tail_text:
        out_lines.append("")
        out_lines.extend(tail_text.splitlines())

    return out_lines, meta_updated, badges_updated, note_added, note_removed


def _strip_managed_header_blocks(section_lines: list[str]) -> list[str]:
    """Strip previously injected meta/badge/status-note/cover blocks from a non-project section."""
    insert_offset = _aph.find_header_insert_offset(section_lines, 1, len(section_lines))
    preserved_head = section_lines[:insert_offset]
    tail_text = "\n".join(section_lines[insert_offset:])
    changed = False
    while True:
        matched = False
        for pat in (
            r"^(?:\s*\n)*([ \t]*<!--\s*ai-compass:meta\b[^>]*-->)[ \t]*(?:\n|$)",
            r"^(?:\s*\n)*(<!--\s*ai-compass:badge\s+start\s*-->.*?<!--\s*ai-compass:badge\s+end\s*-->)[ \t]*(?:\n|$)",
            r"^(?:\s*\n)*(<!--\s*ai-compass:status-note\s+start\s*-->.*?<!--\s*ai-compass:status-note\s+end\s*-->)[ \t]*(?:\n|$)",
            r"^(?:\s*\n)*(<!--\s*ai-compass:cover\s+start\s*-->.*?<!--\s*ai-compass:cover\s+end\s*-->)[ \t]*(?:\n|$)",
        ):
            m = re.match(pat, tail_text, re.DOTALL)
            if m:
                tail_text = tail_text[m.end() :]
                changed = True
                matched = True
                break
        if not matched:
            break
    if not changed:
        return section_lines
    clean_head = list(preserved_head)
    while clean_head and not clean_head[-1].strip():
        clean_head.pop()
    tail_text = tail_text.lstrip("\n")
    if tail_text:
        return clean_head + [""] + tail_text.splitlines()
    return clean_head


def _resolve_sections(
    lines: list[str],
    projects_by_anchor: dict[str, dict[str, Any]],
    projects_by_title: dict[str, dict[str, Any]],
    *,
    allow_insert_anchor: bool,
    global_unsafe_anchors: set[str],
) -> list[_SectionInfo]:
    doc_headings = _mc.scan_document_heading_slugs(lines)
    boundary_lines = [(idx, lvl, title, slug) for idx, lvl, title, slug in doc_headings if lvl in (1, 2)]
    footer_line: int | None = None
    for idx, line in _mc.iter_non_fenced_lines(lines):
        if _aph.FOOTER_START_RE.match(line):
            footer_line = idx
            break

    existing_explicit_in_file = {
        m.group(1).strip()
        for _, line in _mc.iter_non_fenced_lines(lines)
        for m in _aph.ANCHOR_TAG_RE.finditer(line)
    }

    seen_final_anchors: set[str] = set()
    claimed_new_anchors: set[str] = set()
    sections: list[_SectionInfo] = []

    for pos, (h_idx, level, title, gh_slug) in enumerate(boundary_lines):
        if level != 2:
            continue
        if title in _aph.PAGE_CHROME_H2:
            continue
        if footer_line is not None and h_idx >= footer_line:
            break

        next_boundary = boundary_lines[pos + 1][0] if pos + 1 < len(boundary_lines) else len(lines)
        if footer_line is not None and footer_line < next_boundary:
            raw_end = footer_line
            has_next_heading = False
        else:
            raw_end = next_boundary
            has_next_heading = pos + 1 < len(boundary_lines)

        if has_next_heading:
            sec_end = _aph._trim_section_end(lines, h_idx + 1, raw_end)
        else:
            sec_end = raw_end

        _, pre_anchor = _aph._collect_pre_context(lines, h_idx)
        explicit_anchor = pre_anchor
        if not explicit_anchor:
            post_check = "\n".join(lines[h_idx + 1 : min(sec_end, h_idx + 6)])
            am = _aph.ANCHOR_TAG_RE.search(post_check)
            if am:
                explicit_anchor = am.group(1).strip()

        base_anchor = explicit_anchor or gh_slug
        audit_anchor = base_anchor
        suffix = 2
        while audit_anchor in seen_final_anchors:
            audit_anchor = f"{base_anchor}-{suffix}"
            suffix += 1
        seen_final_anchors.add(audit_anchor)

        project = (
            projects_by_anchor.get(audit_anchor)
            or projects_by_anchor.get(gh_slug)
            or projects_by_anchor.get(_aph.slugify_title(title))
        )
        if project is None:
            project = projects_by_title.get(_normalize_title_key(title))

        insert_anchor_tag: str | None = None
        if explicit_anchor:
            link_anchor = explicit_anchor
        elif (
            allow_insert_anchor
            and project is not None
            and isinstance(project.get("anchor"), str)
            and VALID_ANCHOR_ID_RE.fullmatch(project["anchor"].strip())
            and project["anchor"].strip() not in global_unsafe_anchors
            and project["anchor"].strip() not in existing_explicit_in_file
            and project["anchor"].strip() not in claimed_new_anchors
        ):
            cand = project["anchor"].strip()
            link_anchor = cand
            insert_anchor_tag = cand
            claimed_new_anchors.add(cand)
        else:
            link_anchor = gh_slug

        sections.append(
            _SectionInfo(
                sec_idx=len(sections),
                h_idx=h_idx,
                sec_end=sec_end,
                title=title,
                audit_anchor=audit_anchor,
                explicit_anchor=explicit_anchor,
                gh_slug=gh_slug,
                link_anchor=link_anchor,
                insert_anchor_tag=insert_anchor_tag,
                project=project,
                is_footer=_is_footer_or_chrome_h2(title),
            )
        )
    return sections


def _update_or_create_toc(
    lines: list[str],
    sections: list[_SectionInfo],
    *,
    include_toc_links: bool,
) -> tuple[list[str], dict[str, int]]:
    """Update existing ``## 目录`` (tags, links, dedup, backfill) or create one if absent."""
    toc_stats = {
        "toc_updated": 0,
        "toc_links_upgraded": 0,
        "toc_missing_added": 0,
        "toc_duplicates_removed": 0,
        "toc_generated": 0,
    }
    doc_headings = _mc.scan_document_heading_slugs(lines)
    h2s = [(idx, title) for idx, lvl, title, _ in doc_headings if lvl == 2]
    h3_slugs = {slug for _, lvl, _, slug in doc_headings if lvl == 3}

    toc_heading_idx: int | None = None
    for idx, title in h2s:
        if title == "目录":
            toc_heading_idx = idx
            break

    # If TOC is missing, create one before the first non-footer H2 heading.
    if toc_heading_idx is None:
        if not include_toc_links:
            return lines, toc_stats
        toc_targets = [s for s in sections if not s.is_footer]
        if not toc_targets:
            return lines, toc_stats
        toc_lines = ["## 目录", ""]
        for num, sec in enumerate(toc_targets, start=1):
            label = _escape_link_label(sec.title)
            tag = TOC_STATUS_TAGS.get(str(sec.project.get("lifecycle") or "active")) if sec.project else None
            suffix = f" {tag}" if tag else ""
            toc_lines.append(f"{num}. [{label}](#{sec.link_anchor}){suffix}")

        insert_idx = _find_top_block_insert_index(lines)
        updated = _insert_blocks_at(lines, insert_idx, ["\n".join(toc_lines)])
        toc_stats["toc_generated"] = 1
        toc_stats["toc_missing_added"] = len(toc_targets)
        toc_stats["toc_updated"] = len(toc_targets)
        return updated, toc_stats

    toc_start = toc_heading_idx + 1
    toc_end = len(lines)
    for idx, line in _mc.iter_non_fenced_lines(lines):
        if idx < toc_start:
            continue
        if ANY_TOC_BOUNDARY_RE.match(line):
            toc_end = idx
            break

    sec_by_anchor: dict[str, _SectionInfo] = {}
    secs_by_norm: dict[str, list[_SectionInfo]] = defaultdict(list)
    secs_by_compact: dict[str, list[_SectionInfo]] = defaultdict(list)
    for sec in sections:
        for anc in (sec.link_anchor, sec.explicit_anchor, sec.audit_anchor, sec.gh_slug):
            if anc and anc not in sec_by_anchor:
                sec_by_anchor[anc] = sec
        nk = _normalize_title_key(sec.title)
        if nk:
            secs_by_norm[nk].append(sec)
        ck = _compact_title_key(sec.title)
        if ck:
            secs_by_compact[ck].append(sec)

    # Index legacy body H1 headings (after toc_end) using the SAME document-wide slug counter.
    h1_slug_by_norm: dict[str, str] = {}
    h1_slug_by_compact: dict[str, str] = {}
    h1_slugs: set[str] = set()
    for idx, lvl, h1_title, slug in doc_headings:
        if lvl == 1 and idx >= toc_end:
            h1_slugs.add(slug)
            nk = _normalize_title_key(h1_title)
            ck = _compact_title_key(h1_title)
            if nk and nk not in h1_slug_by_norm:
                h1_slug_by_norm[nk] = slug
            if ck and ck not in h1_slug_by_compact:
                h1_slug_by_compact[ck] = slug

    # First pass: parse TOC lines inside [toc_start, toc_end) and match sections.
    seen_sec_indices: set[int] = set()
    kept_indices_by_sec: dict[int, int] = {}
    new_toc_slice: list[str] = list(lines[toc_start:toc_end])
    drop_rel_indices: set[int] = set()
    last_list_rel_idx: int | None = None
    max_num = 0
    uses_bullets = False
    saw_numbers = False

    def pick_unseen(candidates: list[_SectionInfo]) -> tuple[_SectionInfo | None, bool]:
        if not candidates:
            return None, False
        for cand in candidates:
            if cand.sec_idx not in seen_sec_indices:
                return cand, False
        return candidates[0], True

    for rel_idx, raw_line in enumerate(new_toc_slice):
        m = TOC_LINE_RE.match(raw_line)
        if not m:
            continue
        last_list_rel_idx = rel_idx
        if m.group("num"):
            saw_numbers = True
            max_num = max(max_num, int(m.group("num")))
        else:
            uses_bullets = True

        prefix = m.group("prefix")
        body = m.group("body")
        comment = m.group("comment") or ""
        parsed_link = _mc.parse_markdown_link_prefix(body)

        matched_sec: _SectionInfo | None = None
        is_dup_ref = False
        new_line = raw_line
        upgraded = False

        if parsed_link is not None:
            label, target, suffix = parsed_link
            target = target.strip()
            if not target.startswith("#"):
                # Always preserve cross-file related links and external links untouched.
                continue
            frag = target[1:]
            frag_decoded = unquote(frag)
            matched_sec = sec_by_anchor.get(frag) or sec_by_anchor.get(frag_decoded)
            if matched_sec is None:
                if frag in h3_slugs or frag_decoded in h3_slugs or frag in h1_slugs or frag_decoded in h1_slugs:
                    continue
                cand, is_dup_ref = pick_unseen(
                    secs_by_norm.get(_normalize_title_key(label), [])
                    or secs_by_compact.get(_compact_title_key(label), [])
                )
                matched_sec = cand
            elif matched_sec.sec_idx in seen_sec_indices:
                is_dup_ref = True

            if matched_sec is None:
                continue

            if is_dup_ref and include_toc_links:
                prev_rel = kept_indices_by_sec.get(matched_sec.sec_idx)
                prev_has_route = prev_rel is not None and bool(ROUTE_COMMENT_RE.search(new_toc_slice[prev_rel]))
                curr_has_route = bool(ROUTE_COMMENT_RE.search(raw_line))
                if curr_has_route and not prev_has_route and prev_rel is not None:
                    drop_rel_indices.add(prev_rel)
                    kept_indices_by_sec[matched_sec.sec_idx] = rel_idx
                    toc_stats["toc_duplicates_removed"] += 1
                    toc_stats["toc_updated"] += 1
                else:
                    drop_rel_indices.add(rel_idx)
                    toc_stats["toc_duplicates_removed"] += 1
                    toc_stats["toc_updated"] += 1
                    continue

            seen_sec_indices.add(matched_sec.sec_idx)
            kept_indices_by_sec.setdefault(matched_sec.sec_idx, rel_idx)

            clean_suffix = TOC_TAG_STRIP_RE.sub("", suffix).rstrip()
            keep_frag = frag
            display_label = label
            if include_toc_links:
                if frag_decoded != matched_sec.explicit_anchor and frag_decoded != matched_sec.gh_slug:
                    keep_frag = matched_sec.link_anchor
                if label.startswith("新") and not matched_sec.title.startswith("新"):
                    display_label, _ = _strip_dirty_xin_prefix(label)
            base_body = f"[{display_label}](#{keep_frag}){clean_suffix}"
        else:
            clean_body = TOC_TAG_STRIP_RE.sub("", body).rstrip()
            display_body, _ = _strip_dirty_xin_prefix(clean_body)
            cands = secs_by_norm.get(_normalize_title_key(clean_body), [])
            if not cands:
                cands = secs_by_compact.get(_compact_title_key(clean_body), [])
            matched_sec, is_dup_ref = pick_unseen(cands)
            if matched_sec is None:
                if include_toc_links:
                    h1_slug = (
                        h1_slug_by_norm.get(_normalize_title_key(clean_body))
                        or h1_slug_by_compact.get(_compact_title_key(clean_body))
                    )
                    if h1_slug:
                        tag_keep = ""
                        tag_m = TOC_TAG_STRIP_RE.search(body)
                        if tag_m:
                            tag_keep = f" {tag_m.group(0).strip()}"
                        new_line = f"{prefix}[{_escape_link_label(display_body)}](#{h1_slug}){tag_keep}{comment}"
                        if new_line != raw_line:
                            new_toc_slice[rel_idx] = new_line
                            toc_stats["toc_updated"] += 1
                            toc_stats["toc_links_upgraded"] += 1
                continue

            if is_dup_ref and include_toc_links:
                drop_rel_indices.add(rel_idx)
                toc_stats["toc_duplicates_removed"] += 1
                toc_stats["toc_updated"] += 1
                continue

            seen_sec_indices.add(matched_sec.sec_idx)
            kept_indices_by_sec.setdefault(matched_sec.sec_idx, rel_idx)
            if include_toc_links:
                base_body = f"[{_escape_link_label(display_body)}](#{matched_sec.link_anchor})"
                upgraded = True
            else:
                base_body = clean_body

        tag = TOC_STATUS_TAGS.get(str(matched_sec.project.get("lifecycle") or "active")) if matched_sec.project else None
        new_line = f"{prefix}{base_body} {tag}{comment}" if tag else f"{prefix}{base_body}{comment}"
        if new_line != raw_line:
            new_toc_slice[rel_idx] = new_line
            toc_stats["toc_updated"] += 1
            if upgraded:
                toc_stats["toc_links_upgraded"] += 1

    rebuilt_toc: list[str] = [
        line for idx, line in enumerate(new_toc_slice) if idx not in drop_rel_indices
    ]
    adjusted_insert_at: int | None = None
    if last_list_rel_idx is not None:
        adjusted_insert_at = sum(1 for i in range(last_list_rel_idx + 1) if i not in drop_rel_indices)

    if include_toc_links:
        missing_sections = [
            sec for sec in sections if not sec.is_footer and sec.sec_idx not in seen_sec_indices
        ]
        if missing_sections:
            add_lines: list[str] = []
            for offset, sec in enumerate(missing_sections, start=1):
                label = _escape_link_label(sec.title)
                tag = TOC_STATUS_TAGS.get(str(sec.project.get("lifecycle") or "active")) if sec.project else None
                suffix = f" {tag}" if tag else ""
                if uses_bullets and not saw_numbers:
                    add_lines.append(f"- [{label}](#{sec.link_anchor}){suffix}")
                else:
                    add_lines.append(f"{max_num + offset}. [{label}](#{sec.link_anchor}){suffix}")
            if adjusted_insert_at is not None:
                rebuilt_toc[adjusted_insert_at:adjusted_insert_at] = add_lines
            else:
                rebuilt_toc = [""] + add_lines + [""] + rebuilt_toc
            toc_stats["toc_missing_added"] += len(missing_sections)
            toc_stats["toc_updated"] += len(missing_sections)

    updated = lines[:toc_start] + rebuilt_toc + lines[toc_end:]
    return updated, toc_stats


def apply_annotations_to_text(
    text: str,
    topic: _aph.TopicSpec,
    topic_projects: list[dict[str, Any]],
    repo_root: Path,
    *,
    include_badges: bool = True,
    include_toc_links: bool = True,
    include_topic_stats: bool = True,
    include_top_picks: bool = True,
    global_unsafe_anchors: set[str] | None = None,
    fallback_checked_date: str = "unknown",
) -> tuple[str, dict[str, int]]:
    """Apply lifecycle annotations, badges, clickable TOC, topic stats, and top-picks."""
    newline = "\r\n" if "\r\n" in text and text.count("\r\n") >= text.count("\n") // 2 else "\n"
    trailing_newline = text.endswith(("\n", "\r\n"))
    lines = text.splitlines()
    unsafe_anchors = global_unsafe_anchors or set()

    projects_by_anchor: dict[str, dict[str, Any]] = {}
    projects_by_title: dict[str, dict[str, Any]] = {}
    for proj in topic_projects:
        anc = str(proj.get("anchor") or "").strip()
        if anc:
            projects_by_anchor[anc] = proj
        t_key = _normalize_title_key(str(proj.get("title") or ""))
        if t_key and t_key not in projects_by_title:
            projects_by_title[t_key] = proj

    stats = {
        "meta_updated": 0,
        "badges_updated": 0,
        "notes_added": 0,
        "notes_removed": 0,
        "anchors_inserted": 0,
        "toc_updated": 0,
        "toc_links_upgraded": 0,
        "toc_missing_added": 0,
        "toc_duplicates_removed": 0,
        "toc_generated": 0,
        "topic_stats_updated": 0,
        "top_picks_updated": 0,
        "top_picks_preserved_manual": 0,
    }

    has_manual_matrix = _has_unmanaged_top_picks(lines)
    if has_manual_matrix:
        stats["top_picks_preserved_manual"] = 1

    # Strip existing managed top blocks before resolving section indices (fail-closed on unclosed markers).
    old_stats_block: str | None = None
    if include_topic_stats:
        lines, old_stats_block = _strip_managed_top_block(
            lines, TOPIC_STATS_START_MARKER, TOPIC_STATS_END_MARKER
        )
    old_picks_block: str | None = None
    if include_top_picks and not has_manual_matrix:
        lines, old_picks_block = _strip_managed_top_block(
            lines, TOP_PICKS_START_MARKER, TOP_PICKS_END_MARKER
        )

    sections = _resolve_sections(
        lines,
        projects_by_anchor,
        projects_by_title,
        allow_insert_anchor=(include_toc_links or include_top_picks),
        global_unsafe_anchors=unsafe_anchors,
    )

    # Rebuild body sections bottom-to-top so earlier line indices remain valid.
    new_lines = list(lines)
    for sec in reversed(sections):
        if sec.project is not None:
            sec_slice = new_lines[sec.h_idx : sec.sec_end]
            rewritten, m_upd, b_upd, n_add, n_rem = _rewrite_section_header(
                sec_slice, sec.project, include_badges=include_badges
            )
            stats["meta_updated"] += m_upd
            stats["badges_updated"] += b_upd
            stats["notes_added"] += n_add
            stats["notes_removed"] += n_rem
            if rewritten != sec_slice:
                new_lines[sec.h_idx : sec.sec_end] = rewritten
        else:
            sec_slice = new_lines[sec.h_idx : sec.sec_end]
            sec_body = "\n".join(sec_slice[1:])
            if _mc.is_footer_or_chrome_h2(sec.title) or _mc.is_editorial_or_non_project_h2(
                sec.title, topic.repo_path, sec_body
            ):
                stripped = _strip_managed_header_blocks(sec_slice)
                if stripped != sec_slice:
                    new_lines[sec.h_idx : sec.sec_end] = stripped
                    stats["notes_removed"] += 1
        if sec.insert_anchor_tag:
            new_lines.insert(sec.h_idx, f'<a id="{sec.insert_anchor_tag}"></a>')
            stats["anchors_inserted"] += 1

    new_lines, toc_stats = _update_or_create_toc(
        new_lines, sections, include_toc_links=include_toc_links
    )
    for k, v in toc_stats.items():
        stats[k] += v

    top_blocks: list[str] = []
    if include_topic_stats:
        new_stats_block = format_topic_stats_block(
            topic_projects,
            fallback_checked_date,
            preserve_checked_from=old_stats_block,
        )
        if new_stats_block:
            top_blocks.append(new_stats_block)
        if new_stats_block != old_stats_block:
            stats["topic_stats_updated"] = 1

    if include_top_picks and not has_manual_matrix:
        new_picks_block = format_top_picks_block(sections)
        if new_picks_block:
            top_blocks.append(new_picks_block)
        if new_picks_block != old_picks_block:
            stats["top_picks_updated"] = 1

    if top_blocks:
        insert_idx = _find_top_block_insert_index(new_lines)
        new_lines = _insert_blocks_at(new_lines, insert_idx, top_blocks)

    result = newline.join(new_lines)
    if trailing_newline:
        result += newline
    return result, stats


def _collect_global_unsafe_anchors(
    repo_root: Path,
    all_projects: list[dict[str, Any]],
) -> set[str]:
    """Identify anchors that would collide if inserted as explicit ``<a id>`` tags.

    Scans only core topic directories (excluding blogs/interviews/games/etc.) and skips
    fenced code blocks so code examples never trigger false anchor collisions.
    """
    idx_anchor_paths: dict[str, set[str]] = defaultdict(set)
    idx_anchor_counts: Counter[str] = Counter()
    for proj in all_projects:
        anc = str(proj.get("anchor") or "").strip()
        rp = str(proj.get("repo_path") or "").replace("\\", "/")
        if anc and rp:
            idx_anchor_paths[anc].add(rp)
            idx_anchor_counts[anc] += 1

    unsafe: set[str] = {
        anc for anc, paths in idx_anchor_paths.items() if len(paths) > 1 or idx_anchor_counts[anc] > 1
    }

    real_anchor_paths: dict[str, set[str]] = defaultdict(set)
    resolved_root = repo_root.resolve()
    for folder in sorted(resolved_root.iterdir()):
        if not folder.is_dir() or folder.is_symlink() or not re.match(r"^\d+\.", folder.name):
            continue
        for md_file in sorted(folder.rglob("*.md")):
            if md_file.is_symlink() or not md_file.resolve().is_relative_to(resolved_root):
                continue
            rel = md_file.relative_to(resolved_root).as_posix()
            if _aph.is_excluded_repo_path(rel):
                continue
            try:
                content = md_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for _, line in _mc.iter_non_fenced_lines(content.splitlines()):
                for m in _aph.ANCHOR_TAG_RE.finditer(line):
                    real_anchor_paths[m.group(1).strip()].add(rel)

    for anc, paths in real_anchor_paths.items():
        if len(paths) > 1:
            unsafe.add(anc)
        elif anc in idx_anchor_paths and not idx_anchor_paths[anc].issubset(paths):
            unsafe.add(anc)

    return unsafe


def apply_annotations(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    index_path: Path | None = None,
    topic_filter: set[str] | None = None,
    dry_run: bool = False,
    include_badges: bool = True,
    include_toc_links: bool = True,
    include_topic_stats: bool = True,
    include_top_picks: bool = True,
) -> dict[str, Any]:
    """Read projects_index.json and idempotently annotate matching topic Markdown files."""
    resolved_root = repo_root.expanduser().resolve()
    resolved_index = (index_path or (resolved_root / DEFAULT_INDEX_PATH)).resolve()
    if not resolved_index.is_file():
        raise FileNotFoundError(f"Projects index not found: {resolved_index}")

    index_data = json.loads(resolved_index.read_text(encoding="utf-8"))
    projects: list[dict[str, Any]] = index_data.get("projects", [])
    fallback_checked = str(index_data.get("generated_at") or "unknown")[:10]
    global_unsafe_anchors = _collect_global_unsafe_anchors(resolved_root, projects)

    by_repo_path: dict[str, list[dict[str, Any]]] = {}
    for proj in projects:
        if topic_filter and proj.get("topic_id") not in topic_filter:
            continue
        rp = str(proj.get("repo_path") or "").replace("\\", "/")
        if rp:
            by_repo_path.setdefault(rp, []).append(proj)

    topics_by_path = {t.repo_path: t for t in _aph.discover_core_topics(resolved_root)}
    # Also visit editorial/hub topic files with 0 indexed projects if they still carry stale managed markers.
    for rp, t in topics_by_path.items():
        if rp in by_repo_path:
            continue
        if topic_filter and t.topic_id not in topic_filter:
            continue
        md_candidate = resolved_root / rp
        if md_candidate.is_file() and (
            rp in _mc.EDITORIAL_GUIDE_FILES or "<!-- ai-compass:" in md_candidate.read_text(encoding="utf-8", errors="ignore")
        ):
            by_repo_path[rp] = []
    totals = {
        "updated_files": 0,
        "meta_updated": 0,
        "badges_updated": 0,
        "notes_added": 0,
        "notes_removed": 0,
        "anchors_inserted": 0,
        "toc_updated": 0,
        "toc_links_upgraded": 0,
        "toc_missing_added": 0,
        "toc_duplicates_removed": 0,
        "toc_generated_files": 0,
        "topic_stats_updated": 0,
        "top_picks_updated": 0,
        "top_picks_preserved_manual": 0,
    }
    changed_files: list[str] = []

    for repo_path, topic_projects in sorted(by_repo_path.items()):
        md_path = resolved_root / repo_path
        if not md_path.is_file():
            continue
        topic = topics_by_path.get(repo_path)
        if topic is None:
            sample = topic_projects[0]
            topic = _aph.TopicSpec(
                topic_id=str(sample.get("topic_id", "")),
                module_id=str(sample.get("module_id", "")),
                module_title_zh="",
                module_title_en="",
                title_zh=str(sample.get("topic_title_zh", "")),
                title_en=str(sample.get("topic_title_en", "")),
                repo_path=repo_path,
            )
        original = md_path.read_bytes().decode("utf-8")
        updated, stats = apply_annotations_to_text(
            original,
            topic,
            topic_projects,
            resolved_root,
            include_badges=include_badges,
            include_toc_links=include_toc_links,
            include_topic_stats=include_topic_stats,
            include_top_picks=include_top_picks,
            global_unsafe_anchors=global_unsafe_anchors,
            fallback_checked_date=fallback_checked,
        )
        for key in (
            "meta_updated",
            "badges_updated",
            "notes_added",
            "notes_removed",
            "anchors_inserted",
            "toc_updated",
            "toc_links_upgraded",
            "toc_missing_added",
            "toc_duplicates_removed",
            "topic_stats_updated",
            "top_picks_updated",
            "top_picks_preserved_manual",
        ):
            totals[key] += stats[key]
        totals["toc_generated_files"] += stats["toc_generated"]
        if updated != original:
            changed_files.append(repo_path)
            totals["updated_files"] += 1
            if not dry_run:
                md_path.write_bytes(updated.encode("utf-8"))

    return {
        "repo_root": str(resolved_root),
        "index_path": str(resolved_index),
        "dry_run": dry_run,
        "changed_files": changed_files,
        **totals,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply idempotent lifecycle comments, visible badges, clickable TOC, topic stats, and top-picks."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--index", type=Path, default=None, help="Path to projects_index.json.")
    parser.add_argument("--topic", type=str, default=None, help="Comma-separated topic_id filter.")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Dry-run verification mode: exit with code 1 when any topic file needs annotation updates.",
    )
    parser.add_argument("--no-badges", action="store_true", help="Skip visible ai-compass:badge bars.")
    parser.add_argument("--no-toc-links", action="store_true", help="Skip TOC link upgrade, backfill, dedup, and generation.")
    parser.add_argument("--no-topic-stats", action="store_true", help="Skip top-of-topic health stats bars.")
    parser.add_argument("--no-top-picks", action="store_true", help="Skip managed top-picks matrices.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    topic_filter = (
        {tok.strip() for tok in args.topic.split(",") if tok.strip()} if args.topic else None
    )
    effective_dry_run = bool(args.dry_run or args.check)
    try:
        report = apply_annotations(
            repo_root=args.repo_root,
            index_path=args.index,
            topic_filter=topic_filter,
            dry_run=effective_dry_run,
            include_badges=not args.no_badges,
            include_toc_links=not args.no_toc_links,
            include_topic_stats=not args.no_topic_stats,
            include_top_picks=not args.no_top_picks,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.check:
        report["check"] = True
        report["passed"] = report["updated_files"] == 0
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check and report["updated_files"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
