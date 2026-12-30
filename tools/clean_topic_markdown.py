#!/usr/bin/env python3
"""Clean, deduplicate, and normalize core AI-Compass topic Markdown files.

Capabilities (dry-run by default; pass ``--apply`` to write changes):
A. Safely merge duplicate H2 project entries within the same topic file while
   migrating explicit ``<a id>`` anchors, historical GitHub slugs, and source
   route comments to the winning entry without introducing duplicate anchors.
B. Strip dirty leading ``新`` collection-badge prefixes from project H2 titles
   (preserving legitimate Chinese words such as ``新程``, ``新词``, ``新一代``)
   and migrate the previous GitHub heading slug above the cleaned heading.
C. Split bare URLs glued directly to CJK characters or fullwidth punctuation
   outside fenced code blocks, inline code, HTML comments/tags, and Markdown
   link/image syntax.
D. Normalize heading hierarchy and blank lines: promote ``#### `` to ``### ``
   inside H2 sections that have no ``### ``, convert non-initial ``# `` lines
   outside code fences to ``## ``, and collapse runs of >=4 blank lines to 2.
E. Apply targeted verified URL replacements or section link insertions supplied
   via ``--url-fixes-json``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from tools import audit_projects_health as aph
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools import audit_projects_health as aph  # type: ignore[no-redef]

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]

# Legitimate Chinese words/brands starting with "新" that must never be stripped.
SAFE_XIN_PREFIXES: tuple[str, ...] = (
    "新程",
    "新词",
    "新一代",
    "新加坡",
    "新智元",
    "新浪",
    "新华",
    "新闻",
    "新东方",
    "新世界",
    "新范式",
    "新物种",
    "新锐",
    "新星",
    "新茶",
    "新媒",
    "新芽",
    "新潮",
    "新基建",
    "新时代",
    "新经济",
    "新质",
    "新势力",
    "新型",
    "新版本",
    "新功能",
    "新品",
    "新书",
    "新课",
    "新学",
    "新生",
    "新秀",
    "新手",
    "新知",
    "新思",
    "新美",
    "新华三",
    "新松",
    "新希望",
    "新大陆",
    "新世纪",
    "新篇章",
    "新突破",
    "新架构",
    "新模型",
    "新方案",
    "新方法",
    "新框架",
    "新工具",
    "新平台",
)

# Brand prefixes where a leading "新" is definitely a dirty badge (e.g. "新星火" -> "星火").
DIRTY_XIN_AFTER_PREFIXES: tuple[str, ...] = ("星火",)

GENERIC_SECTION_TITLES = frozenset(
    {
        "项目合集",
        "其他",
        "其它",
        "后续补充",
        "简介",
        "参考",
        "榜单",
        "行业案例",
        "数据集",
        "关系推理",
        "文本纠错",
        "数学建模",
        "项目推荐",
        "资源合集",
        "更多",
        "实测",
        "教程",
        "评测",
        "盘点",
        "周刊",
        "ai开源项目周刊",
        "快讯",
        "指南",
        "更新",
        "解读",
        "对比",
    }
)

ANCHOR_EXACT_RE = re.compile(
    r"""<a\s+[^>]*\b(?:id|name)=["']([^"']+)["'][^>]*>\s*(?:</a>)?""",
    re.IGNORECASE,
)
WEEKLY_START_COMMENT_RE = re.compile(
    r"^<!--\s*ai-compass-weekly-highlight-sync:start\s+(.+?)\s*-->$"
)
WEEKLY_END_COMMENT_RE = re.compile(
    r"^<!--\s*ai-compass-weekly-highlight-sync:end\s+(.+?)\s*-->$"
)
WEEKLY_ROUTE_COMMENT_RE = re.compile(
    r"^<!--\s*ai-compass-weekly-highlight-sync:route\s+(.+?)\s*-->$"
)
ISSUE_START_COMMENT_RE = re.compile(
    r"^<!--\s*github-issue-resource:\s*#?(\d+)\s*-->$",
    re.IGNORECASE,
)
ISSUE_END_COMMENT_RE = re.compile(
    r"^<!--\s*github-issue-resource:\s*end\s+#?(\d+)\s*-->$",
    re.IGNORECASE,
)
H3_RE = re.compile(r"^###\s+")
H4_RE = re.compile(r"^####\s+")
H1_INDEX_PREFIX_RE = re.compile(r"^(?:\d|[一二三四五六七八九十]+[、.])")
PROJECT_SUBHEADING_RE = re.compile(
    r"^#{3,4}\s+.*(?:简介|核心功能|技术原理|应用场景|开源与使用说明|项目地址|官网)",
    re.MULTILINE,
)
PROJECT_OFFICIAL_LINE_RE = re.compile(
    r"(?:项目官网|GitHub\s*仓库|官网[：:]|项目地址[：:])",
    re.IGNORECASE,
)
NUMBER_PREFIX_RE = re.compile(r"^\d+(?:\.\d+)*\s*[.、]\s*")
STATUS_TAG_SUFFIX_RE = re.compile(r"\s*\[(?:停更|已归档|已失效)\]\s*$")
CORE_SPLIT_RE = re.compile(r"\s+[–—-]\s+|[：:]")

# Protected inline tokens for URL-glue splitting.
PROTECTED_INLINE_RE = re.compile(
    r"("
    r"<!--.*?-->"
    r"|`+[^`]*`+"
    r"|!?\[[^\]]*\]\([^)]*\)"
    r"|<https?://[^>]+>"
    r"|<[^>]+>"
    r")"
)
URL_GLUE_RE = re.compile(
    r"(https?://[^\s<>\"'`\)\]\u4e00-\u9fff，。！？；：、“”‘’（）【】《》、]+)"
    r"([\u4e00-\u9fff，。！？；：、“”‘’（）【】《》、])"
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NON_ASCII_MEDIA_EXT_RE = re.compile(
    r"^[\u4e00-\u9fffA-Za-z0-9_.-]*\.(?:png|jpg|jpeg|gif|webp|svg|pdf)\b",
    re.IGNORECASE,
)
META_LINE_RE = re.compile(r"^<!--\s*ai-compass:meta\b")
FULL_COMMENT_LINE_RE = re.compile(r"^<!--.*-->$")


@dataclass
class _EntryBlock:
    order_idx: int
    is_chrome: bool
    pre_lines: list[str]
    heading_line: str
    title: str
    body_lines: list[str]
    trailing_end_lines: list[str] = field(default_factory=list)
    cleaned_title: str = ""
    norm_title: str = ""
    core_name: str = ""
    primary_url: str = ""
    norm_primary_url: str = ""
    has_real_image: bool = False
    content_length: int = 0
    has_official_url: bool = False
    recorded_date: str = ""


def github_slugify(title: str) -> str:
    """Approximate GitHub Markdown heading anchor slug generation."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", title)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("`", "").strip().lower()
    out: list[str] = []
    for ch in text:
        if ch in ("-", "_"):
            out.append(ch)
        elif ch == " ":
            out.append("-")
        elif unicodedata.category(ch)[0] in ("L", "N", "M"):
            out.append(ch)
    return "".join(out)


def strip_dirty_xin_prefix(title: str) -> tuple[str, bool]:
    """Strip a leading dirty ``新`` badge from an H2 title unless whitelisted."""
    stripped = title.strip()
    if len(stripped) < 2 or not stripped.startswith("新"):
        return stripped, False
    rest = stripped[1:]
    if any(rest.startswith(brand) for brand in DIRTY_XIN_AFTER_PREFIXES):
        cleaned = rest.lstrip()
        return (cleaned, True) if cleaned else (stripped, False)
    if any(stripped.startswith(safe) for safe in SAFE_XIN_PREFIXES):
        return stripped, False
    cleaned = rest.lstrip()
    if not cleaned:
        return stripped, False
    return cleaned, True


def normalize_entry_title(title: str) -> str:
    """Normalize an entry title for duplicate matching."""
    cleaned, _ = strip_dirty_xin_prefix(title)
    cleaned = NUMBER_PREFIX_RE.sub("", cleaned)
    cleaned = STATUS_TAG_SUFFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def extract_core_project_name(norm_title: str) -> str:
    """Extract the leading project/model name before subtitle delimiters."""
    parts = CORE_SPLIT_RE.split(norm_title, maxsplit=1)
    core = parts[0].strip()
    return core


def normalize_url_for_dedup(url: str) -> str:
    """Normalize URL for duplicate comparison, returning empty for low-priority URLs."""
    raw = url.strip()
    if not raw or aph.is_low_priority_url(raw):
        return ""
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError:
        return ""
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.netloc:
        return ""
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/")
    query = parsed.query
    return urllib.parse.urlunsplit((scheme, host, path, query, ""))


def _fence_transition(line: str, in_fence: bool, fence_char: str, fence_len: int) -> tuple[bool, bool, str, int]:
    """Return ``(is_fence_line, new_in_fence, new_char, new_len)``."""
    fm = aph.FENCE_RE.match(line)
    if not fm:
        return False, in_fence, fence_char, fence_len
    marker = fm.group(1)
    if not in_fence:
        return True, True, marker[0], len(marker)
    if marker[0] == fence_char and len(marker) >= fence_len:
        return True, False, "", 0
    return False, in_fence, fence_char, fence_len


def _is_entry_start_marker(stripped: str) -> bool:
    if ANCHOR_EXACT_RE.fullmatch(stripped):
        return True
    if WEEKLY_START_COMMENT_RE.fullmatch(stripped):
        return True
    if WEEKLY_ROUTE_COMMENT_RE.fullmatch(stripped):
        return True
    if ISSUE_START_COMMENT_RE.fullmatch(stripped):
        return True
    return False


def _is_entry_end_marker(stripped: str) -> bool:
    return bool(WEEKLY_END_COMMENT_RE.fullmatch(stripped) or ISSUE_END_COMMENT_RE.fullmatch(stripped))


def _is_alias_span_mask(lines: list[str]) -> list[bool]:
    """Mark lines inside alias jump tables (mirrors check_batch alias_spans)."""
    text = "\n".join(lines)
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"^[ \t]*\|.*$", text, re.M):
        spans.append((m.start(), m.end()))
    for m in re.finditer(r"<details\b.*?</details>", text, re.S | re.I):
        if "github-issue-resource:" not in m.group(0):
            spans.append((m.start(), m.end()))
    for m in re.finditer(
        r"<!--\s*(?:compat|alias)[-\w ]*:?\s*start\s*-->.*?<!--\s*(?:compat|alias)[-\w ]*:?\s*end\s*-->",
        text,
        re.S | re.I,
    ):
        spans.append((m.start(), m.end()))
    mask: list[bool] = []
    pos = 0
    for line in lines:
        in_alias = any(a <= pos < b for a, b in spans)
        mask.append(in_alias)
        pos += len(line) + 1
    return mask


def _split_document(lines: list[str]) -> tuple[list[str], list[_EntryBlock], list[str]]:
    """Split a topic Markdown file losslessly into (prefix, H2 blocks, footer)."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    h2_positions: list[tuple[int, str]] = []
    footer_idx: int | None = None

    for idx, line in enumerate(lines):
        is_fence, in_fence, fence_char, fence_len = _fence_transition(line, in_fence, fence_char, fence_len)
        if is_fence or in_fence:
            continue
        if footer_idx is None and aph.FOOTER_START_RE.match(line):
            footer_idx = idx
            break
        hm = aph.H2_RE.match(line)
        if hm:
            h2_positions.append((idx, hm.group(1).strip()))

    if not h2_positions:
        if footer_idx is not None:
            return lines[:footer_idx], [], lines[footer_idx:]
        return list(lines), [], []

    content_end = footer_idx if footer_idx is not None else len(lines)
    # Attach horizontal rules / blank lines right above footer back to footer_lines
    # so footer stays cleanly outside the last project entry.
    tail_start = content_end
    if footer_idx is not None:
        look = footer_idx - 1
        while look > h2_positions[-1][0]:
            st = lines[look].strip()
            if not st or aph.HRULE_RE.match(st):
                look -= 1
                continue
            break
        tail_start = look + 1

    # Determine each H2's pre_start (leading anchors/start/route markers & separators).
    pre_starts: list[int] = []
    for pos, (h_idx, _title) in enumerate(h2_positions):
        floor = h2_positions[pos - 1][0] + 1 if pos > 0 else 0
        cursor = h_idx - 1
        earliest_marker = h_idx
        while cursor >= floor:
            st = lines[cursor].strip()
            if not st or aph.HRULE_RE.match(st):
                cursor -= 1
                continue
            if _is_entry_start_marker(st):
                earliest_marker = cursor
                cursor -= 1
                continue
            break
        # Include any separator/blank lines immediately before earliest_marker?
        # Keep lines strictly belonging to previous end-marker out of this pre_block.
        pre_start = earliest_marker
        if pos > 0 and pre_start > floor:
            scan = pre_start - 1
            while scan >= floor:
                st = lines[scan].strip()
                if not st or aph.HRULE_RE.match(st):
                    scan -= 1
                    continue
                break
            pre_start = scan + 1
        pre_starts.append(pre_start)

    prefix_lines = lines[: pre_starts[0]]
    footer_lines = lines[tail_start:] if footer_idx is not None else []
    blocks: list[_EntryBlock] = []

    for pos, (h_idx, title) in enumerate(h2_positions):
        raw_end = pre_starts[pos + 1] if pos + 1 < len(h2_positions) else tail_start
        body_slice = lines[h_idx + 1 : raw_end]
        # Separate trailing `<!-- ...:end ... -->` lines so they never get treated as body content.
        end_cut = len(body_slice)
        while end_cut > 0:
            st = body_slice[end_cut - 1].strip()
            if not st:
                end_cut -= 1
                continue
            if _is_entry_end_marker(st):
                end_cut -= 1
                continue
            break
        # Keep blanks inside body only if followed by more body; move trailing end lines explicitly.
        actual_end_idx = end_cut
        while actual_end_idx < len(body_slice) and not body_slice[actual_end_idx].strip():
            actual_end_idx += 1
        # If there are no end markers in the tail, keep all lines in body_lines for lossless join.
        trailing_end: list[str] = []
        if actual_end_idx < len(body_slice):
            body_lines = body_slice[:actual_end_idx]
            trailing_end = body_slice[actual_end_idx:]
        else:
            body_lines = body_slice

        blocks.append(
            _EntryBlock(
                order_idx=pos,
                is_chrome=(title in aph.PAGE_CHROME_H2),
                pre_lines=lines[pre_starts[pos] : h_idx],
                heading_line=lines[h_idx],
                title=title,
                body_lines=body_lines,
                trailing_end_lines=trailing_end,
            )
        )

    return prefix_lines, blocks, footer_lines


def _has_real_image(body_text: str, repo_root: Path, md_path: Path) -> bool:
    cover_m = aph.COVER_BLOCK_RE.search(body_text)
    if cover_m:
        chunk = cover_m.group(1)
        if aph.MD_IMAGE_RE.search(chunk) or aph.HTML_IMG_RE.search(chunk):
            has_img, _, _ = aph._extract_existing_image(chunk, repo_root, md_path)
            if has_img:
                return True
    has_img, _, _ = aph._extract_existing_image(body_text, repo_root, md_path)
    return has_img


def _content_char_count(body_text: str) -> int:
    cleaned = aph.COVER_BLOCK_RE.sub("", body_text)
    cleaned = aph.STATUS_NOTE_BLOCK_RE.sub("", cleaned)
    cleaned = aph.HTML_COMMENT_RE.sub("", cleaned)
    cleaned = ANCHOR_EXACT_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", "", cleaned)
    return len(cleaned)


def _populate_block_metrics(block: _EntryBlock, repo_root: Path, md_path: Path) -> None:
    block.cleaned_title, _ = strip_dirty_xin_prefix(block.title)
    block.norm_title = normalize_entry_title(block.title)
    block.core_name = extract_core_project_name(block.norm_title)
    body_text = "\n".join(block.body_lines)
    primary_url, _, _, _, _ = aph._extract_links_and_repos(body_text)
    block.primary_url = primary_url
    block.norm_primary_url = normalize_url_for_dedup(primary_url)
    block.has_real_image = _has_real_image(body_text, repo_root, md_path)
    block.content_length = _content_char_count(body_text)
    block.has_official_url = bool(primary_url and not aph.is_low_priority_url(primary_url))
    pre_context = "\n".join(block.pre_lines)
    anchor_m = ANCHOR_EXACT_RE.search(pre_context)
    anchor = anchor_m.group(1).strip() if anchor_m else ""
    _, rec_date = aph._extract_source_and_date(pre_context, body_text, anchor)
    block.recorded_date = rec_date or ""


def _should_merge_pair(a: _EntryBlock, b: _EntryBlock) -> bool:
    if a.is_chrome or b.is_chrome:
        return False
    # Condition 1: exact normalized title match.
    if a.norm_title and a.norm_title == b.norm_title:
        if a.norm_title in GENERIC_SECTION_TITLES:
            return bool(a.norm_primary_url and a.norm_primary_url == b.norm_primary_url)
        return True
    # Condition 2: identical core project name AND identical non-low-priority primary URL.
    if (
        len(a.core_name) >= 2
        and a.core_name == b.core_name
        and a.core_name not in GENERIC_SECTION_TITLES
        and a.norm_primary_url
        and a.norm_primary_url == b.norm_primary_url
    ):
        return True
    return False


def _winner_sort_key(block: _EntryBlock) -> tuple[int, int, int, str, int]:
    return (
        1 if block.has_real_image else 0,
        block.content_length,
        1 if block.has_official_url else 0,
        block.recorded_date,
        -block.order_idx,
    )


def _extract_anchors_in_lines(lines: list[str]) -> list[str]:
    anchors: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for m in ANCHOR_EXACT_RE.finditer(line):
            aid = m.group(1).strip()
            if aid and aid not in seen:
                seen.add(aid)
                anchors.append(aid)
    return anchors


def _extract_migrated_source_comments(lines: list[str]) -> list[str]:
    comments: list[str] = []
    seen: set[str] = set()
    for line in lines:
        st = line.strip()
        wm = WEEKLY_START_COMMENT_RE.fullmatch(st)
        if wm:
            c = f"<!-- ai-compass-weekly-highlight-sync:route {wm.group(1).strip()} -->"
            if c not in seen:
                seen.add(c)
                comments.append(c)
            continue
        rm = WEEKLY_ROUTE_COMMENT_RE.fullmatch(st)
        if rm:
            c = f"<!-- ai-compass-weekly-highlight-sync:route {rm.group(1).strip()} -->"
            if c not in seen:
                seen.add(c)
                comments.append(c)
            continue
        im = ISSUE_START_COMMENT_RE.fullmatch(st)
        if im:
            c = f"<!-- github-issue-resource: #{im.group(1)} -->"
            if c not in seen:
                seen.add(c)
                comments.append(c)
    return comments


def _existing_route_keys(lines: list[str]) -> set[str]:
    keys: set[str] = set()
    for line in lines:
        st = line.strip()
        wm = WEEKLY_START_COMMENT_RE.fullmatch(st)
        if wm:
            keys.add(f"weekly:{wm.group(1).strip()}")
        rm = WEEKLY_ROUTE_COMMENT_RE.fullmatch(st)
        if rm:
            keys.add(f"weekly:{rm.group(1).strip()}")
        im = ISSUE_START_COMMENT_RE.fullmatch(st)
        if im:
            keys.add(f"issue:{im.group(1)}")
    return keys


def _insert_before_heading_markers(pre_lines: list[str], extra_lines: list[str]) -> list[str]:
    """Place migrated comments/anchors right above the H2 heading line."""
    if not extra_lines:
        return list(pre_lines)
    # Trim trailing blank lines so anchors sit neatly above `## `.
    out = list(pre_lines)
    while out and not out[-1].strip():
        out.pop()
    out.extend(extra_lines)
    return out


def _dedup_and_strip_xin(
    prefix_lines: list[str],
    blocks: list[_EntryBlock],
    footer_lines: list[str],
    repo_root: Path,
    md_path: Path,
) -> tuple[list[_EntryBlock], dict[str, Any]]:
    """Run Feature A (duplicate H2 merge) and Feature B (dirty leading ``新`` cleanup)."""
    for blk in blocks:
        if not blk.is_chrome:
            _populate_block_metrics(blk, repo_root, md_path)

    # Group duplicates using union-find over non-chrome blocks.
    n = len(blocks)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    non_chrome_idx = [i for i, b in enumerate(blocks) if not b.is_chrome]
    # Bucket candidates by norm_title and (core_name, norm_primary_url) for O(n) grouping.
    by_norm_title: dict[str, list[int]] = {}
    by_core_url: dict[tuple[str, str], list[int]] = {}
    for i in non_chrome_idx:
        blk = blocks[i]
        if blk.norm_title:
            by_norm_title.setdefault(blk.norm_title, []).append(i)
        if blk.core_name and blk.norm_primary_url and len(blk.core_name) >= 2 and blk.core_name not in GENERIC_SECTION_TITLES:
            by_core_url.setdefault((blk.core_name, blk.norm_primary_url), []).append(i)

    for bucket in (by_norm_title, by_core_url):
        for indices in bucket.values():
            if len(indices) < 2:
                continue
            for j in range(1, len(indices)):
                if _should_merge_pair(blocks[indices[0]], blocks[indices[j]]):
                    union(indices[0], indices[j])

    groups: dict[int, list[int]] = {}
    for i in non_chrome_idx:
        groups.setdefault(find(i), []).append(i)

    # Collect anchors already present across non-alias regions of prefix/footer/chrome
    # so migrated anchors can never duplicate an existing anchor anywhere in the file.
    full_lines = list(prefix_lines)
    for b in blocks:
        full_lines.extend(b.pre_lines)
        full_lines.append(b.heading_line)
        full_lines.extend(b.body_lines)
        full_lines.extend(b.trailing_end_lines)
    full_lines.extend(footer_lines)
    alias_mask = _is_alias_span_mask(full_lines)
    used_anchors: set[str] = set()
    for line, is_alias in zip(full_lines, alias_mask):
        if is_alias:
            continue
        for m in ANCHOR_EXACT_RE.finditer(line):
            used_anchors.add(m.group(1).strip())

    # Also reserve final heading slugs of kept entries so migrated old slugs won't collide.
    removed_indices: set[int] = set()
    winners_by_group: dict[int, int] = {}
    merged_groups_report: list[dict[str, Any]] = []

    for root_idx, member_indices in sorted(groups.items()):
        if len(member_indices) < 2:
            winners_by_group[root_idx] = member_indices[0]
            continue
        winner_idx = max(member_indices, key=lambda idx: _winner_sort_key(blocks[idx]))
        winners_by_group[root_idx] = winner_idx
        losers = [idx for idx in member_indices if idx != winner_idx]
        removed_indices.update(losers)

    reserved_slugs: set[str] = set()
    for i, blk in enumerate(blocks):
        if i in removed_indices or blk.is_chrome:
            continue
        s = github_slugify(blk.cleaned_title)
        if s:
            reserved_slugs.add(s)

    xin_cleaned_report: list[dict[str, str]] = []
    merged_entries_removed = 0
    anchors_migrated = 0

    for i, blk in enumerate(blocks):
        if i in removed_indices or blk.is_chrome:
            continue

        group_root = find(i)
        losers_idx = [m for m in groups.get(group_root, [i]) if m != i]
        extra_lines: list[str] = []
        existing_routes = _existing_route_keys(blk.pre_lines + blk.body_lines[:5])
        winner_own_anchors = set(_extract_anchors_in_lines(blk.pre_lines + blk.body_lines[:5]))

        # Feature B: strip dirty leading "新" prefix on the kept entry itself.
        new_title, stripped_xin = strip_dirty_xin_prefix(blk.title)
        if stripped_xin:
            old_slug = github_slugify(blk.title)
            new_slug = github_slugify(new_title)
            blk.heading_line = f"## {new_title}"
            xin_cleaned_report.append(
                {
                    "old_title": blk.title,
                    "new_title": new_title,
                    "old_slug": old_slug,
                }
            )
            if (
                old_slug
                and old_slug != new_slug
                and old_slug not in used_anchors
                and old_slug not in reserved_slugs
            ):
                extra_lines.append(f'<a id="{old_slug}"></a>')
                used_anchors.add(old_slug)
                winner_own_anchors.add(old_slug)
                anchors_migrated += 1

        if losers_idx:
            merged_entries_removed += len(losers_idx)
            migrated_anchor_ids: list[str] = []
            migrated_comments: list[str] = []
            winner_final_slug = github_slugify(new_title)

            for l_idx in losers_idx:
                loser = blocks[l_idx]
                source_lines = loser.pre_lines + loser.body_lines[:5]
                for aid in _extract_anchors_in_lines(source_lines):
                    if aid not in winner_own_anchors:
                        # Remove duplicates of non-alias anchors that only lived in losers:
                        # loser is being deleted, so migrating it once keeps global count == 1.
                        if aid not in migrated_anchor_ids:
                            migrated_anchor_ids.append(aid)
                            winner_own_anchors.add(aid)
                            used_anchors.add(aid)
                loser_slug = github_slugify(loser.title)
                if (
                    loser_slug
                    and loser_slug != winner_final_slug
                    and loser_slug not in winner_own_anchors
                    and loser_slug not in used_anchors
                    and loser_slug not in reserved_slugs
                ):
                    migrated_anchor_ids.append(loser_slug)
                    winner_own_anchors.add(loser_slug)
                    used_anchors.add(loser_slug)

                for comment in _extract_migrated_source_comments(loser.pre_lines):
                    wm = WEEKLY_ROUTE_COMMENT_RE.fullmatch(comment)
                    im = ISSUE_START_COMMENT_RE.fullmatch(comment)
                    rkey = f"weekly:{wm.group(1).strip()}" if wm else (f"issue:{im.group(1)}" if im else comment)
                    if rkey not in existing_routes:
                        existing_routes.add(rkey)
                        migrated_comments.append(comment)

            # Deduplicate any accidental repeat of the same anchor inside the winner's own pre_lines.
            deduped_pre: list[str] = []
            seen_winner_pre: set[str] = set()
            for line in blk.pre_lines:
                m = ANCHOR_EXACT_RE.fullmatch(line.strip())
                if m:
                    aid = m.group(1).strip()
                    if aid in seen_winner_pre:
                        continue
                    seen_winner_pre.add(aid)
                deduped_pre.append(line)
            blk.pre_lines = deduped_pre

            migrated_block = migrated_comments + [f'<a id="{aid}"></a>' for aid in migrated_anchor_ids]
            anchors_migrated += len(migrated_anchor_ids)
            extra_lines = migrated_block + extra_lines
            merged_groups_report.append(
                {
                    "kept_title": new_title,
                    "removed_count": len(losers_idx),
                    "removed_titles": [blocks[x].title for x in losers_idx],
                    "migrated_anchors": migrated_anchor_ids,
                    "migrated_comments": len(migrated_comments),
                }
            )

        if extra_lines:
            # Ensure we never append an anchor already written in extra_lines or winner pre_lines.
            seen_pre_final: set[str] = set(_extract_anchors_in_lines(blk.pre_lines))
            filtered_extra: list[str] = []
            for ln in extra_lines:
                m = ANCHOR_EXACT_RE.fullmatch(ln.strip())
                if m:
                    aid = m.group(1).strip()
                    if aid in seen_pre_final:
                        continue
                    seen_pre_final.add(aid)
                filtered_extra.append(ln)
            blk.pre_lines = _insert_before_heading_markers(blk.pre_lines, filtered_extra)

    kept_blocks = [b for i, b in enumerate(blocks) if i not in removed_indices]
    stats = {
        "merged_groups": len(merged_groups_report),
        "merged_entries_removed": merged_entries_removed,
        "merged_group_details": merged_groups_report,
        "xin_prefixes_cleaned": len(xin_cleaned_report),
        "xin_cleaned_details": xin_cleaned_report,
        "anchors_migrated": anchors_migrated,
    }
    return kept_blocks, stats


def _reassemble_lines(prefix_lines: list[str], blocks: list[_EntryBlock], footer_lines: list[str]) -> list[str]:
    out = list(prefix_lines)
    for b in blocks:
        out.extend(b.pre_lines)
        out.append(b.heading_line)
        out.extend(b.body_lines)
        out.extend(b.trailing_end_lines)
    out.extend(footer_lines)
    return out


def split_glued_urls_in_line(line: str) -> tuple[str, int]:
    """Split bare URLs glued directly to CJK characters or fullwidth punctuation."""
    stripped = line.strip()
    if not stripped or FULL_COMMENT_LINE_RE.fullmatch(stripped) or ANCHOR_EXACT_RE.fullmatch(stripped):
        return line, 0

    fixes = 0
    parts = PROTECTED_INLINE_RE.split(line)
    out_parts: list[str] = []
    for idx, part in enumerate(parts):
        # Odd indices are protected spans captured by PROTECTED_INLINE_RE.
        if idx % 2 == 1:
            out_parts.append(part)
            continue

        def _repl(match: re.Match[str]) -> str:
            nonlocal fixes
            url = match.group(1)
            ch = match.group(2)
            # Avoid breaking a bare media path containing Chinese filename segments.
            tail = part[match.end(1) :]
            if NON_ASCII_MEDIA_EXT_RE.match(tail):
                return match.group(0)
            fixes += 1
            if CJK_RE.fullmatch(ch):
                return f"{url} {ch}"
            return f"[{url}]({url}){ch}"

        out_parts.append(URL_GLUE_RE.sub(_repl, part))
    return "".join(out_parts), fixes


def _select_misplaced_h1_lines(lines: list[str]) -> set[int]:
    """Return line indices of non-initial H1 headings that are genuinely misplaced entries.

    A candidate H1 (outside fenced code blocks and after the file's first H1)
    is promoted to ``## `` only when all three conditions hold:
    1. Its title does not start with a numeric or Chinese-numeral index prefix.
    2. It contains no non-chrome ``## `` child heading before the next H1/footer/EOF.
    3. Its body contains project-entry subsections/official links, OR it is
       immediately flanked by non-chrome ``## `` headings (before its own body
       ends at the next H1/H2/footer).
    """
    headings: list[tuple[int, int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(lines):
        is_fence, in_fence, fence_char, fence_len = _fence_transition(line, in_fence, fence_char, fence_len)
        if is_fence or in_fence:
            continue
        if aph.FOOTER_START_RE.match(line):
            break
        m1 = aph.H1_RE.match(line)
        if m1:
            headings.append((idx, 1, m1.group(1).strip()))
            continue
        m2 = aph.H2_RE.match(line)
        if m2:
            headings.append((idx, 2, m2.group(1).strip()))

    selected: set[int] = set()
    saw_first_h1 = False
    for pos, (line_idx, level, title) in enumerate(headings):
        if level != 1:
            continue
        if not saw_first_h1:
            saw_first_h1 = True
            continue
        # Condition 1: exclude numbered / Chinese-numeral section headings.
        if H1_INDEX_PREFIX_RE.match(title):
            continue
        # Condition 2: exclude parent H1 groups that contain non-chrome H2 subheadings.
        next_h1_pos = len(headings)
        for j in range(pos + 1, len(headings)):
            if headings[j][1] == 1:
                next_h1_pos = j
                break
        has_child_h2 = any(
            headings[j][1] == 2 and headings[j][2] not in aph.PAGE_CHROME_H2
            for j in range(pos + 1, next_h1_pos)
        )
        if has_child_h2:
            continue

        sec_end = headings[next_h1_pos][0] if next_h1_pos < len(headings) else len(lines)
        body_lines: list[str] = []
        bf = False
        bfc = ""
        bfl = 0
        for ln in lines[line_idx + 1 : sec_end]:
            if aph.FOOTER_START_RE.match(ln):
                break
            is_f, bf, bfc, bfl = _fence_transition(ln, bf, bfc, bfl)
            if is_f or bf:
                continue
            body_lines.append(ln)
        body_text = "\n".join(body_lines)
        has_project_marker = bool(
            PROJECT_SUBHEADING_RE.search(body_text) or PROJECT_OFFICIAL_LINE_RE.search(body_text)
        )
        prev_nc = next((h for h in reversed(headings[:pos]) if h[2] not in aph.PAGE_CHROME_H2), None)
        next_nc = next((h for h in headings[pos + 1 :] if h[2] not in aph.PAGE_CHROME_H2), None)
        sandwiched = bool(prev_nc and prev_nc[1] == 2 and next_nc and next_nc[1] == 2)
        if has_project_marker or sandwiched:
            selected.add(line_idx)
    return selected


def apply_line_normalizations(lines: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Run Feature C (URL glue) and Feature D (targeted H1->H2, H4->H3, blank collapse)."""
    misplaced_h1_lines = _select_misplaced_h1_lines(lines)
    # Pass 1: URL glue splitting + targeted non-initial H1 -> H2 outside code fences.
    pass1: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    url_glue_fixes = 0
    h1_to_h2_fixes = 0
    h1_to_h2_details: list[str] = []

    for idx, line in enumerate(lines):
        is_fence, in_fence, fence_char, fence_len = _fence_transition(line, in_fence, fence_char, fence_len)
        if is_fence or in_fence:
            pass1.append(line)
            continue
        if idx in misplaced_h1_lines:
            hm1 = aph.H1_RE.match(line)
            if hm1:
                title = hm1.group(1).strip()
                pass1.append(f"## {title}")
                h1_to_h2_fixes += 1
                h1_to_h2_details.append(title)
                continue
        fixed_line, n_fix = split_glued_urls_in_line(line)
        url_glue_fixes += n_fix
        pass1.append(fixed_line)

    # Pass 2: Promote #### -> ### inside H2 sections lacking any ### (outside fences).
    pass2 = list(pass1)
    in_fence = False
    fence_char = ""
    fence_len = 0
    h2_starts: list[tuple[int, str]] = []
    for idx, line in enumerate(pass2):
        is_fence, in_fence, fence_char, fence_len = _fence_transition(line, in_fence, fence_char, fence_len)
        if is_fence or in_fence:
            continue
        hm2 = aph.H2_RE.match(line)
        if hm2:
            h2_starts.append((idx, hm2.group(1).strip()))

    h4_to_h3_sections = 0
    h4_to_h3_lines = 0
    for pos, (start_idx, title) in enumerate(h2_starts):
        if title in aph.PAGE_CHROME_H2:
            continue
        end_idx = h2_starts[pos + 1][0] if pos + 1 < len(h2_starts) else len(pass2)
        sec_in_fence = False
        sec_fc = ""
        sec_fl = 0
        has_h3 = False
        h4_indices: list[int] = []
        for j in range(start_idx + 1, end_idx):
            is_f, sec_in_fence, sec_fc, sec_fl = _fence_transition(pass2[j], sec_in_fence, sec_fc, sec_fl)
            if is_f or sec_in_fence:
                continue
            if aph.FOOTER_START_RE.match(pass2[j]):
                break
            if H3_RE.match(pass2[j]):
                has_h3 = True
            elif H4_RE.match(pass2[j]):
                h4_indices.append(j)
        if h4_indices and not has_h3:
            h4_to_h3_sections += 1
            for j in h4_indices:
                pass2[j] = "### " + pass2[j][5:]
                h4_to_h3_lines += 1

    # Pass 3: Compress runs of >= 4 consecutive blank lines outside fences to 2.
    pass3: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    blank_run = 0
    blank_runs_collapsed = 0

    for line in pass2:
        is_fence, in_fence, fence_char, fence_len = _fence_transition(line, in_fence, fence_char, fence_len)
        if is_fence or in_fence:
            if blank_run >= 4:
                pass3.extend(["", ""])
                blank_runs_collapsed += 1
            elif blank_run > 0:
                pass3.extend([""] * blank_run)
            blank_run = 0
            pass3.append(line)
            continue
        if line.strip() == "":
            blank_run += 1
        else:
            if blank_run >= 4:
                pass3.extend(["", ""])
                blank_runs_collapsed += 1
            elif blank_run > 0:
                pass3.extend([""] * blank_run)
            blank_run = 0
            pass3.append(line)

    if blank_run >= 4:
        pass3.extend(["", ""])
        blank_runs_collapsed += 1
    elif blank_run > 0:
        pass3.extend([""] * blank_run)

    return pass3, {
        "url_glue_fixes": url_glue_fixes,
        "h1_to_h2_fixes": h1_to_h2_fixes,
        "h1_to_h2_details": h1_to_h2_details,
        "h4_to_h3_sections": h4_to_h3_sections,
        "h4_to_h3_lines": h4_to_h3_lines,
        "blank_runs_collapsed": blank_runs_collapsed,
    }


def _default_link_label(url: str) -> str:
    low = url.lower()
    if "github.com/" in low:
        return "GitHub 仓库"
    if "huggingface.co/" in low:
        return "HuggingFace"
    return "项目官网"


def _section_matches_fix(block: _EntryBlock, heading_hint: str, anchor_hint: str) -> bool:
    if anchor_hint:
        anchors = set(_extract_anchors_in_lines(block.pre_lines + block.body_lines[:5]))
        if anchor_hint in anchors or github_slugify(block.title) == anchor_hint:
            return True
    if heading_hint:
        norm_hint = normalize_entry_title(heading_hint)
        if block.norm_title == norm_hint or norm_hint in block.title.lower():
            return True
    return False


def apply_url_fixes_to_file(
    lines: list[str],
    fixes: list[dict[str, Any]],
) -> tuple[list[str], int, list[dict[str, Any]]]:
    """Apply Feature E URL fixes for a single file."""
    if not fixes:
        return lines, 0, []

    applied = 0
    unmatched: list[dict[str, Any]] = []
    current = list(lines)

    for fix in fixes:
        old_url = str(fix.get("old_url") or "").strip()
        new_url = str(fix.get("new_url") or "").strip()
        heading_hint = str(fix.get("heading") or "").strip()
        anchor_hint = str(fix.get("anchor") or "").strip()
        label = str(fix.get("label") or "").strip()

        if not new_url:
            unmatched.append(fix)
            continue

        if old_url:
            replaced = False
            if heading_hint or anchor_hint:
                prefix, blocks, footer = _split_document(current)
                for blk in blocks:
                    if blk.is_chrome:
                        continue
                    blk.norm_title = normalize_entry_title(blk.title)
                    if not _section_matches_fix(blk, heading_hint, anchor_hint):
                        continue
                    in_f = False
                    fc = ""
                    fl = 0
                    for idx, ln in enumerate(blk.body_lines):
                        is_f, in_f, fc, fl = _fence_transition(ln, in_f, fc, fl)
                        if is_f or in_f:
                            continue
                        if old_url in ln:
                            blk.body_lines[idx] = ln.replace(old_url, new_url)
                            replaced = True
                if replaced:
                    current = _reassemble_lines(prefix, blocks, footer)
            else:
                in_f = False
                fc = ""
                fl = 0
                for idx, ln in enumerate(current):
                    is_f, in_f, fc, fl = _fence_transition(ln, in_f, fc, fl)
                    if is_f or in_f:
                        continue
                    if old_url in ln:
                        current[idx] = ln.replace(old_url, new_url)
                        replaced = True
            if replaced:
                applied += 1
            else:
                unmatched.append(fix)
        else:
            # Insert link into a matching H2 section (idempotent).
            if not (heading_hint or anchor_hint):
                unmatched.append(fix)
                continue
            prefix, blocks, footer = _split_document(current)
            inserted = False
            already_present = False
            for blk in blocks:
                if blk.is_chrome:
                    continue
                blk.norm_title = normalize_entry_title(blk.title)
                if not _section_matches_fix(blk, heading_hint, anchor_hint):
                    continue
                if new_url in "\n".join(blk.body_lines):
                    already_present = True
                    break
                link_label = label or _default_link_label(new_url)
                bullet = f"* {link_label}：{new_url}"
                insert_pos = len(blk.body_lines)
                while insert_pos > 0 and not blk.body_lines[insert_pos - 1].strip():
                    insert_pos -= 1
                if insert_pos > 0 and not blk.body_lines[insert_pos - 1].lstrip().startswith(("*", "-")):
                    blk.body_lines.insert(insert_pos, "")
                    insert_pos += 1
                blk.body_lines.insert(insert_pos, bullet)
                inserted = True
                break
            if inserted:
                current = _reassemble_lines(prefix, blocks, footer)
                applied += 1
            elif not already_present:
                unmatched.append(fix)

    return current, applied, unmatched


def load_url_fixes(path: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Load ``--url-fixes-json`` grouped by normalized repo-relative path."""
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        raw_list = payload.get("fixes", [])
    elif isinstance(payload, list):
        raw_list = payload
    else:
        raise ValueError("url-fixes JSON must be a list or an object with a 'fixes' list")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        rel = str(item.get("repo_path") or "").replace("\\", "/").lstrip("./")
        if not rel:
            continue
        grouped.setdefault(rel, []).append(item)
    return grouped


def clean_markdown_file(
    repo_root: Path,
    rel_path: str,
    *,
    apply: bool = False,
    url_fixes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Clean a single topic Markdown file and return its per-file report."""
    md_path = (repo_root / rel_path).resolve()
    original_text = md_path.read_text(encoding="utf-8")
    had_trailing_nl = original_text.endswith("\n")
    original_lines = original_text.splitlines()

    prefix_lines, blocks, footer_lines = _split_document(original_lines)
    kept_blocks, ab_stats = _dedup_and_strip_xin(prefix_lines, blocks, footer_lines, repo_root, md_path)
    lines_after_ab = _reassemble_lines(prefix_lines, kept_blocks, footer_lines)

    lines_after_cd, cd_stats = apply_line_normalizations(lines_after_ab)
    lines_final, url_fixes_applied, unmatched_fixes = apply_url_fixes_to_file(
        lines_after_cd, url_fixes or []
    )

    new_text = "\n".join(lines_final) + ("\n" if had_trailing_nl else "")
    changed = new_text != original_text

    if apply and changed:
        md_path.write_text(new_text, encoding="utf-8")

    return {
        "repo_path": rel_path,
        "changed": changed,
        "merged_groups": ab_stats["merged_groups"],
        "merged_entries_removed": ab_stats["merged_entries_removed"],
        "merged_group_details": ab_stats["merged_group_details"],
        "xin_prefixes_cleaned": ab_stats["xin_prefixes_cleaned"],
        "xin_cleaned_details": ab_stats["xin_cleaned_details"],
        "anchors_migrated": ab_stats["anchors_migrated"],
        "url_glue_fixes": cd_stats["url_glue_fixes"],
        "h1_to_h2_fixes": cd_stats["h1_to_h2_fixes"],
        "h1_to_h2_details": cd_stats["h1_to_h2_details"],
        "h4_to_h3_sections": cd_stats["h4_to_h3_sections"],
        "h4_to_h3_lines": cd_stats["h4_to_h3_lines"],
        "blank_runs_collapsed": cd_stats["blank_runs_collapsed"],
        "url_fixes_applied": url_fixes_applied,
        "unmatched_url_fixes": unmatched_fixes,
    }


def _resolve_target_files(repo_root: Path, explicit_files: list[str] | None) -> list[str]:
    resolved_root = repo_root.resolve()
    if explicit_files:
        rels: list[str] = []
        seen: set[str] = set()
        for raw in explicit_files:
            p = Path(raw)
            full = p.resolve() if p.is_absolute() else (resolved_root / p).resolve()
            rel = full.relative_to(resolved_root).as_posix()
            if rel not in seen:
                seen.add(rel)
                rels.append(rel)
        return rels
    return [t.repo_path for t in aph.discover_core_topics(resolved_root)]


def run_cleaner(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    files: list[str] | None = None,
    apply: bool = False,
    url_fixes_json: Path | None = None,
    report_json: Path | None = None,
) -> dict[str, Any]:
    """Run cleaning across selected or all core topic Markdown files."""
    resolved_root = repo_root.resolve()
    target_files = _resolve_target_files(resolved_root, files)
    fixes_by_file = load_url_fixes(url_fixes_json)

    file_reports: list[dict[str, Any]] = []
    totals = {
        "files_scanned": len(target_files),
        "files_changed": 0,
        "merged_groups": 0,
        "merged_entries_removed": 0,
        "xin_prefixes_cleaned": 0,
        "anchors_migrated": 0,
        "url_glue_fixes": 0,
        "h1_to_h2_fixes": 0,
        "h4_to_h3_sections": 0,
        "h4_to_h3_lines": 0,
        "blank_runs_collapsed": 0,
        "url_fixes_applied": 0,
        "unmatched_url_fixes": 0,
    }

    for rel in target_files:
        rep = clean_markdown_file(
            resolved_root,
            rel,
            apply=apply,
            url_fixes=fixes_by_file.get(rel),
        )
        file_reports.append(rep)
        if rep["changed"]:
            totals["files_changed"] += 1
        for key in (
            "merged_groups",
            "merged_entries_removed",
            "xin_prefixes_cleaned",
            "anchors_migrated",
            "url_glue_fixes",
            "h1_to_h2_fixes",
            "h4_to_h3_sections",
            "h4_to_h3_lines",
            "blank_runs_collapsed",
            "url_fixes_applied",
        ):
            totals[key] += rep[key]
        totals["unmatched_url_fixes"] += len(rep["unmatched_url_fixes"])

    # Also track any URL fixes targeting files not included in target_files.
    target_set = set(target_files)
    orphan_fixes: list[dict[str, Any]] = []
    for rel, flist in fixes_by_file.items():
        if rel not in target_set:
            orphan_fixes.extend(flist)
    totals["unmatched_url_fixes"] += len(orphan_fixes)

    report: dict[str, Any] = {
        "apply": apply,
        "summary": totals,
        "orphan_url_fixes": orphan_fixes,
        "files": file_reports,
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, deduplicate, and normalize AI-Compass topic Markdown files."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Report planned edits without writing files (default).")
    mode.add_argument("--apply", action="store_true", help="Write cleaned Markdown back to disk.")
    parser.add_argument("--report-json", type=Path, default=None, help="Write structured JSON report to this path.")
    parser.add_argument("--files", nargs="+", default=None, help="Restrict cleaning to specific Markdown files.")
    parser.add_argument("--url-fixes-json", type=Path, default=None, help="Optional JSON file of verified URL fixes.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_cleaner(
        repo_root=args.repo_root,
        files=args.files,
        apply=args.apply,
        url_fixes_json=args.url_fixes_json,
        report_json=args.report_json,
    )
    print(json.dumps({"apply": report["apply"], "summary": report["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
