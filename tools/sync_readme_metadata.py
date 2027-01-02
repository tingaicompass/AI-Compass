#!/usr/bin/env python3
"""Synchronize dynamic badges, issue numbers, module entry counts, and hygiene gates in README files.

Counting calibration (D3-A honest dual-metric contract):
- Core verified project index (`indexed_projects_total`, `non_empty_topics`, `scope_files`):
  loaded directly from `content-meta/projects_index.json` when present (single source of truth
  for audited open-source/product entries).
- Per-topic counts (`TOPIC_COUNT_PATHS` + `MULTI_FILE_TOPICS` + `DIRECTORY_AGGREGATED_TOPICS`):
  exact count of Markdown level-2 headings (`^##\\s+`) outside fenced code blocks and excluding
  repeated page chrome headings (`目录` / `💬技术博客` / `📍社交媒体`) uniformly across all files.
- Repository Markdown sections total (`repo_markdown_sections_total` / `total_entries_raw`):
  sum of clean non-fenced, non-chrome H2 headings across all numbered top-level directories
  (`0.*`–`12.*`) plus curated weekly issue reports under `weeklyHighlights/` (excluding
  `INDEX.md`, `TEMPLATE.md`, `latest.md`), floored to the nearest hundred (`5,500+`) when >= 100.

Hygiene validation (`--check`):
- Verifies README-EN.md Weekly Highlights section contains zero leaked Chinese prose.
- Verifies external links in READMEs and `content-meta/profiles.yaml` have zero dirty tracking
  parameters (`xsec_token`, `share_token`, `spm=`).
- Verifies `picture/main/wx.png` is a valid PNG smaller than 100KB (`< 102400` bytes).
- Verifies relative links (Markdown links, double/single-quoted `href`, stripping `?query`),
  local `<img>` `src` attributes resolve to existing paths, and zero mis-directed
  `3.Agent.md#<anchor>` jumps remain.
- Verifies paired `<!-- AUTO:... -->` / `<!-- /AUTO:... -->` and `_START` / `_END` markers.
- Verifies required metadata and governance files (`content-meta/*.yaml`, `CITATION.cff`,
  `LICENSE`, `THIRD_PARTY_NOTICES.md`, `llms.txt`) exist and are well-formed (warns loudly
  when PyYAML is unavailable).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote

try:
    import yaml
except ImportError:  # pragma: no cover - optional fallback if PyYAML is absent
    yaml = None  # type: ignore[assignment]

try:
    import privacy_guard as _privacy_guard
except ImportError:  # pragma: no cover - fallback when imported as package
    from tools import privacy_guard as _privacy_guard  # type: ignore[no-redef]

try:
    import render_weekly_hero as _render_weekly_hero
except ImportError:  # pragma: no cover - fallback when imported as package
    from tools import render_weekly_hero as _render_weekly_hero  # type: ignore[no-redef]

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET_FILES = ("README.md", "README-EN.md")

FENCE_OPEN_CLOSE_PATTERN = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
H2_LINE_PATTERN = re.compile(r"^##\s+(.*?)\s*$")
# Standard page chrome (table of contents + shared footer) carried by every topic page.
PAGE_CHROME_H2 = frozenset({"目录", "💬技术博客", "📍社交媒体"})
NUMBERED_DIR_PATTERN = re.compile(r"^\d+")
WEEKLY_META_FILES = frozenset({"INDEX.md", "TEMPLATE.md", "latest.md"})

# Canonical mapping from AUTO:COUNT_{ZH,EN}:<key> keys to repository-relative paths.
TOPIC_COUNT_PATHS: dict[str, str] = {
    "1.1": "1.1 Prompt工程/2.Prompt工程.md",
    "1.2": "1.2 LLM测评榜/1.大模型测评榜.md",
    "1.3": "1.3 LLM合集-语言/1.LLM合集-语言.md",
    "1.4": "1.4 LLM合集-多模态/多模态.md",
    "2.0": "2.0 Embedding模型/2.Embedding模型.md",
    "2.1": "2.1 LLM训练框架/2.大模型训练框架.md",
    "2.2": "2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md",
    "2.3": "2.3 LLM评估框架/2.LLM模型评估.md",
    "2.4": "2.4 RLHF/2.RLHF.md",
    "3.0": "3.0 MCP+A2A/3.MCP+A2A.md",
    "3.1": "3.1 RAG+workflow/3.RAG+workflow.md",
    "3.2": "3.2 Agent/3.Agent.md",
    "3.3": "3.3 DeepSearch/3.DeepSearch.md",
    "3.4": "3.4 GraphRAG/3.GraphRAG.md",
    "3.5": "3.5 NLP2SQL/3.NL2SQL.md",
    "3.6": "3.6 AI Popular Framework/3.AI Popular Framework.md",
    "3.7": "3.7 AI Robot/3.AIRobot.md",
    "4.apps": "4.AI 应用/4.AI应用.md",
    "5.products": "5.AI产品/5.AI产品.md",
    "7.projects": "7.AI项目推荐/7.AI项目推荐.md",
    "10.datawhale": "10.Datawhale/Datawhale.md",
    "10.huawei": "10.华为开源/华为.md",
    "10.tencent": "10.腾讯/腾讯.md",
    "10.ali": "10.阿里开源/阿里.md",
    "10.paddle": "10.paddle/paddle1.md",
    "11.skills": "11.Skills/11.skills.md",
    "12.gamedev": "12.AI游戏开发/AI游戏开发.md",
}

DIRECTORY_AGGREGATED_TOPICS = frozenset({"1.4", "3.2"})
MULTI_FILE_TOPICS: dict[str, tuple[str, ...]] = {
    "10.paddle": ("10.paddle/paddle1.md", "10.paddle/paddle2.md"),
    "12.gamedev": (
        "12.AI游戏开发/AI游戏开发.md",
        "12.AI游戏开发/12.1 主流游戏引擎与3D基建.md",
        "12.AI游戏开发/12.2 程序化动画与视频引擎.md",
    ),
}

SIMPLE_MARKER_PATTERN = re.compile(
    r"(<!-- AUTO:(?P<name>[A-Z0-9_]+) -->)(.*?)(<!-- /AUTO:(?P=name) -->)",
    re.DOTALL,
)
COUNT_MARKER_PATTERN = re.compile(
    r"(<!-- AUTO:COUNT_(?P<lang>ZH|EN):(?P<key>[A-Za-z0-9._-]+) -->)"
    r"(.*?)"
    r"(<!-- /AUTO:COUNT_(?P=lang):(?P=key) -->)",
    re.DOTALL,
)

# Hygiene validation constants.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
WX_PNG_REL_PATH = "picture/main/wx.png"
WX_PNG_MAX_BYTES = 100 * 1024  # 100 KiB
DIRTY_LINK_PATTERN = re.compile(
    r"https?://[^\s)\">]*(?:[?&](?:xsec_token|share_token|spm)=)[^\s)\">]*",
    re.IGNORECASE,
)
CJK_CHAR_PATTERN = re.compile(r"[\u4e00-\u9fff]")
MARKDOWN_LINK_PATTERN = re.compile(r"\]\((?P<target>[^)]+)\)")
HTML_HREF_PATTERN = re.compile(r"""\bhref\s*=\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)')""", re.IGNORECASE)
HTML_IMG_SRC_PATTERN = re.compile(
    r"""<img\b[^>]*?\bsrc\s*=\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)')""",
    re.IGNORECASE,
)
AUTO_TOKEN_PATTERN = re.compile(r"<!--\s*(?P<closing>/)?AUTO:(?P<name>[A-Z0-9_:.-]+)\s*-->")
MD_LINK_TARGET_STRIP_PATTERN = re.compile(r"\]\([^)]+\)")
REQUIRED_GOVERNANCE_FILES: tuple[str, ...] = (
    "content-meta/brand_profile.yaml",
    "content-meta/entities.yaml",
    "content-meta/profiles.yaml",
    "content-meta/topics.yaml",
    "content-meta/routes.yaml",
    "CITATION.cff",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "llms.txt",
)


@dataclass(frozen=True)
class RepoMetadata:
    latest_issue: int
    prev_issue: int
    total_entries_raw: int
    total_entries_label: str
    numbered_sections_total: int
    weekly_sections_total: int
    repo_markdown_sections_total: int
    indexed_projects_total: int
    non_empty_topics: int
    scope_files: int
    topic_counts: dict[str, int]


def _iter_non_fenced_lines(text: str):
    """Yield lines outside CommonMark fenced code blocks (backtick or tilde)."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        m = FENCE_OPEN_CLOSE_PATTERN.match(line)
        if m:
            tok = m.group(1)
            rest = m.group(2)
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
                continue
            if tok[0] == fence_char and len(tok) >= fence_len and not rest.strip():
                in_fence = False
                fence_char = ""
                fence_len = 0
                continue
        if not in_fence:
            yield line


def _strip_matching_quotes(value: str) -> str:
    s = value.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
        return s[1:-1].strip()
    return s


def parse_frontmatter(text: str) -> dict[str, str]:
    """Parse flat key: value frontmatter from weeklyHighlights/latest.md (CRLF & quote safe)."""
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    if not norm.startswith("---\n"):
        return {}
    end = norm.find("\n---\n", 4)
    if end == -1:
        if norm.endswith("\n---"):
            end = len(norm) - 4
        else:
            return {}
    meta: dict[str, str] = {}
    for line in norm[4:end].splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = _strip_matching_quotes(value)
    return meta


def parse_latest_issue(repo_root: Path) -> int:
    """Read `latest_issue` from `weeklyHighlights/latest.md` frontmatter."""
    latest_path = repo_root / "weeklyHighlights" / "latest.md"
    if not latest_path.exists():
        raise FileNotFoundError(f"Latest weekly pointer does not exist: {latest_path}")
    meta = parse_frontmatter(latest_path.read_text(encoding="utf-8"))
    raw_issue = meta.get("latest_issue")
    if raw_issue is None or not raw_issue.isdigit():
        raise ValueError(f"Unable to parse integer latest_issue from {latest_path}")
    return int(raw_issue)


def count_markdown_h2(path: Path) -> int:
    """Count clean H2 headings outside fenced code blocks, excluding PAGE_CHROME_H2."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    total = 0
    for line in _iter_non_fenced_lines(text):
        m = H2_LINE_PATTERN.match(line)
        if m and m.group(1).strip() not in PAGE_CHROME_H2:
            total += 1
    return total


def count_subpage_h2(path: Path) -> int:
    """Count entry H2s of a sub-topic page, excluding code fences and page chrome headings."""
    return count_markdown_h2(path)


def count_topic_h2(index_path: Path, *, aggregate_dir: bool = False) -> int:
    """Count topic entries; optionally aggregate all sibling sub-topic pages of `index_path`."""
    total = count_markdown_h2(index_path)
    if not aggregate_dir:
        return total
    for sibling in sorted(index_path.parent.glob("*.md")):
        if sibling == index_path or not sibling.is_file():
            continue
        total += count_subpage_h2(sibling)
    return total


def _read_projects_index_metrics(repo_root: Path) -> tuple[int, int, int]:
    """Read (indexed_projects_total, non_empty_topics, scope_files) from projects_index.json."""
    index_path = repo_root / "content-meta" / "projects_index.json"
    if not index_path.is_file():
        return 0, 0, 0
    try:
        loaded = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0, 0, 0
    if not isinstance(loaded, dict):
        return 0, 0, 0
    raw_projects = loaded.get("projects")
    summary = loaded.get("summary") if isinstance(loaded.get("summary"), dict) else {}
    if isinstance(raw_projects, list):
        indexed_total = len(raw_projects)
    else:
        indexed_total = int(summary.get("total") or 0)
    raw_topics = loaded.get("topics") if isinstance(loaded.get("topics"), list) else []
    non_empty_topics = sum(
        1 for t in raw_topics if isinstance(t, dict) and int(t.get("total") or 0) > 0
    )
    scope_files = int(loaded.get("scope_files") or len(raw_topics) or 0)
    return indexed_total, non_empty_topics, scope_files


def format_total_entries_label(total_raw: int) -> str:
    """Floor totals >= 100 to the nearest hundred with comma grouping and `+` suffix."""
    if total_raw >= 100:
        floored = (total_raw // 100) * 100
        return f"{floored:,}+"
    return f"{max(0, total_raw)}+"


def collect_repo_metadata(
    repo_root: Path,
    *,
    issue_override: int | None = None,
) -> RepoMetadata:
    """Scan repository topics, weekly digests, projects index, and latest weekly metadata."""
    resolved_root = repo_root.expanduser().resolve()
    latest_issue = issue_override if issue_override is not None else parse_latest_issue(resolved_root)
    prev_issue = max(0, latest_issue - 1)

    topic_counts: dict[str, int] = {}
    for key, rel_path in TOPIC_COUNT_PATHS.items():
        if key in MULTI_FILE_TOPICS:
            paths = [resolved_root / rp for rp in MULTI_FILE_TOPICS[key] if (resolved_root / rp).is_file()]
            if paths:
                topic_counts[key] = sum(count_markdown_h2(p) for p in paths)
            continue
        target = resolved_root / rel_path
        if target.is_file():
            topic_counts[key] = count_topic_h2(target, aggregate_dir=key in DIRECTORY_AGGREGATED_TOPICS)

    numbered_sections_total = 0
    for child in sorted(resolved_root.iterdir()):
        if not child.is_dir() or not NUMBERED_DIR_PATTERN.match(child.name):
            continue
        for md_file in sorted(child.rglob("*.md")):
            if not md_file.is_file():
                continue
            numbered_sections_total += count_markdown_h2(md_file)

    weekly_sections_total = 0
    weekly_dir = resolved_root / "weeklyHighlights"
    if weekly_dir.is_dir():
        for md_file in sorted(weekly_dir.glob("*.md")):
            if not md_file.is_file() or md_file.name in WEEKLY_META_FILES:
                continue
            weekly_sections_total += count_markdown_h2(md_file)

    repo_sections_total = numbered_sections_total + weekly_sections_total
    total_label = format_total_entries_label(repo_sections_total)
    indexed_projects_total, non_empty_topics, scope_files = _read_projects_index_metrics(resolved_root)

    return RepoMetadata(
        latest_issue=latest_issue,
        prev_issue=prev_issue,
        total_entries_raw=repo_sections_total,
        total_entries_label=total_label,
        numbered_sections_total=numbered_sections_total,
        weekly_sections_total=weekly_sections_total,
        repo_markdown_sections_total=repo_sections_total,
        indexed_projects_total=indexed_projects_total,
        non_empty_topics=non_empty_topics,
        scope_files=scope_files,
        topic_counts=topic_counts,
    )


def build_simple_replacements(metadata: RepoMetadata) -> dict[str, str]:
    """Build exact replacement strings for non-parameterized AUTO markers."""
    issue = metadata.latest_issue
    prev_issue = metadata.prev_issue
    total_label = metadata.total_entries_label
    total_urlencoded = quote(total_label, safe="")
    indexed_total = metadata.indexed_projects_total
    indexed_label = format_total_entries_label(indexed_total) if indexed_total > 0 else total_label
    indexed_exact = f"{indexed_total:,}" if indexed_total > 0 else ""

    weekly_badge = (
        '<a href="./weeklyHighlights/latest.md">'
        f'<img src="https://img.shields.io/badge/Weekly-Issue%20{issue}-0EA5E9'
        f'?style=flat-square&logo=rss&logoColor=white" alt="Weekly Issue {issue}" />'
        "</a>"
    )
    if indexed_total > 0:
        badge_value = quote(indexed_label, safe="")
        entries_badge_zh = (
            '<a href="#-五大模块全景导航">'
            f'<img src="https://img.shields.io/badge/Verified%20Projects-{badge_value}-4F46E5'
            f'?style=flat-square&logo=bookstack&logoColor=white" '
            f'alt="{indexed_exact} Verified AI Projects" />'
            "</a>"
        )
        entries_badge_en = (
            '<a href="#-five-pillar-atlas">'
            f'<img src="https://img.shields.io/badge/Verified%20Projects-{badge_value}-4F46E5'
            f'?style=flat-square&logo=bookstack&logoColor=white" '
            f'alt="{indexed_exact} Verified AI Projects" />'
            "</a>"
        )
    else:
        entries_badge_zh = (
            '<a href="#-五大模块全景导航">'
            f'<img src="https://img.shields.io/badge/Curated%20Entries-{total_urlencoded}-4F46E5'
            f'?style=flat-square&logo=bookstack&logoColor=white" '
            f'alt="{total_label} Curated Entries" />'
            "</a>"
        )
        entries_badge_en = (
            '<a href="#-five-pillar-atlas">'
            f'<img src="https://img.shields.io/badge/Curated%20Entries-{total_urlencoded}-4F46E5'
            f'?style=flat-square&logo=bookstack&logoColor=white" '
            f'alt="{total_label} Curated Entries" />'
            "</a>"
        )

    weekly_hero_zh = (
        '\n<p align="center">\n'
        '  <a href="./weeklyHighlights/latest.md">\n'
        "    <picture>\n"
        '      <source media="(prefers-color-scheme: dark)" srcset="./picture/banners/weekly-latest-dark.webp" />\n'
        f'      <img src="./picture/banners/weekly-latest-light.webp" alt="AI Compass 第 {issue} 期每周前沿速览主线杂志视觉卡" width="100%" />\n'
        "    </picture>\n"
        "  </a>\n"
        "</p>\n"
    )
    weekly_hero_en = (
        '\n<p align="center">\n'
        '  <a href="./weeklyHighlights/latest.md">\n'
        "    <picture>\n"
        '      <source media="(prefers-color-scheme: dark)" srcset="./picture/banners/weekly-latest-dark.webp" />\n'
        f'      <img src="./picture/banners/weekly-latest-light.webp" alt="AI Compass Weekly Frontier Digest Issue {issue} Editorial Card" width="100%" />\n'
        "    </picture>\n"
        "  </a>\n"
        "</p>\n"
    )

    return {
        "WEEKLY_BADGE_ZH": weekly_badge,
        "WEEKLY_BADGE_EN": weekly_badge,
        "WEEKLY_HERO_ZH": weekly_hero_zh,
        "WEEKLY_HERO_EN": weekly_hero_en,
        "ENTRIES_BADGE_ZH": entries_badge_zh,
        "ENTRIES_BADGE_EN": entries_badge_en,
        "LATEST_NAV_ZH": f'<a href="./weeklyHighlights/latest.md">最新周报（第 {issue} 期）</a>',
        "LATEST_NAV_EN": f'<a href="./weeklyHighlights/latest.md">Latest Weekly (Issue {issue})</a>',
        "ISSUE_NUM": str(issue),
        "PREV_ISSUE_NUM": str(prev_issue),
        "TOTAL_ENTRIES": total_label,
        "REPO_SECTIONS": total_label,
        "REPO_SECTIONS_RAW": f"{metadata.repo_markdown_sections_total:,}",
        **(
            {
                "INDEXED_PROJECTS": indexed_exact,
                "INDEXED_PROJECTS_LABEL": indexed_label,
                "NON_EMPTY_TOPICS": str(metadata.non_empty_topics),
                "SCOPE_FILES": str(metadata.scope_files),
            }
            if indexed_total > 0
            else {}
        ),
    }


def apply_readme_metadata(text: str, metadata: RepoMetadata) -> tuple[str, int]:
    """Idempotently replace all known paired AUTO markers in a README document."""
    simple_map = build_simple_replacements(metadata)
    replacements = 0

    def replace_simple(match: re.Match[str]) -> str:
        nonlocal replacements
        name = match.group("name")
        if name not in simple_map:
            return match.group(0)
        new_value = simple_map[name]
        if match.group(3) != new_value:
            replacements += 1
        return f"{match.group(1)}{new_value}{match.group(4)}"

    def replace_count(match: re.Match[str]) -> str:
        nonlocal replacements
        lang = match.group("lang")
        key = match.group("key")
        if key not in metadata.topic_counts:
            return match.group(0)
        count = metadata.topic_counts[key]
        new_value = f"{count} 条" if lang == "ZH" else f"{count} entries"
        if match.group(4) != new_value:
            replacements += 1
        return f"{match.group(1)}{new_value}{match.group(5)}"

    updated = SIMPLE_MARKER_PATTERN.sub(replace_simple, text)
    updated = COUNT_MARKER_PATTERN.sub(replace_count, updated)
    return updated, replacements


def _extract_en_weekly_section(text: str) -> str:
    """Return the Weekly Highlights section (past issues + latest digest) of README-EN.md."""
    chunks: list[str] = []
    heading_match = re.search(r"^##\s+📅\s*Weekly Highlights\b.*$", text, re.MULTILINE)
    if heading_match:
        rest = text[heading_match.start():]
        next_h2 = re.search(r"^##\s+", rest[heading_match.end() - heading_match.start():], re.MULTILINE)
        if next_h2:
            chunks.append(rest[: (heading_match.end() - heading_match.start()) + next_h2.start()])
        else:
            chunks.append(rest)
    auto_match = re.search(
        r"<!-- AUTO:EN_LATEST_WEEKLY_START -->(.*?)<!-- AUTO:EN_LATEST_WEEKLY_END -->",
        text,
        re.DOTALL,
    )
    if auto_match and auto_match.group(1) not in "\n".join(chunks):
        chunks.append(auto_match.group(1))
    return "\n".join(chunks)


def _clean_local_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    else:
        # Strip optional markdown link title like: ./file.md "title"
        target = re.split(r'\s+["\']', target, maxsplit=1)[0].strip()
    # Strip fragment and query string before checking local filesystem existence.
    target = target.partition("#")[0].partition("?")[0]
    return target


def _check_auto_marker_closure(text: str) -> list[str]:
    """Validate that all AUTO markers outside code fences are properly paired and closed."""
    stack: list[str] = []
    block_open: list[str] = []
    errors: list[str] = []

    for line in _iter_non_fenced_lines(text):
        for match in AUTO_TOKEN_PATTERN.finditer(line):
            closing = bool(match.group("closing"))
            name = match.group("name")
            if not closing and name.endswith("_START"):
                block_open.append(name[: -len("_START")])
                continue
            if not closing and name.endswith("_END"):
                base = name[: -len("_END")]
                if base in block_open:
                    block_open.remove(base)
                else:
                    errors.append(f"Unmatched AUTO block end marker: {name}")
                continue
            if not closing:
                stack.append(name)
            else:
                if not stack:
                    errors.append(f"Unmatched closing marker: /AUTO:{name}")
                elif stack[-1] == name:
                    stack.pop()
                elif name in stack:
                    errors.append(f"Misnested closing marker: /AUTO:{name} (expected /AUTO:{stack[-1]})")
                    stack.remove(name)
                else:
                    errors.append(f"Unmatched closing marker: /AUTO:{name}")

    for unclosed in stack:
        errors.append(f"Unclosed AUTO marker: AUTO:{unclosed}")
    for unclosed_block in block_open:
        errors.append(f"Unclosed AUTO block marker: AUTO:{unclosed_block}_START")
    return errors


def validate_repo_hygiene(
    repo_root: Path,
    *,
    target_files: tuple[str, ...] = DEFAULT_TARGET_FILES,
) -> dict[str, object]:
    """Run deterministic repository hygiene checks required by `--check`."""
    resolved_root = repo_root.expanduser().resolve()
    issues: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    checks: dict[str, dict[str, object]] = {}

    # 1. README-EN.md weekly section must have zero Chinese prose leakage.
    en_leaks: list[str] = []
    en_path = resolved_root / "README-EN.md"
    if en_path.is_file():
        weekly_block = _extract_en_weekly_section(en_path.read_text(encoding="utf-8"))
        for raw_line in weekly_block.splitlines():
            # Strip link URL targets so historical filenames like `./weeklyHighlights/5.趣味应用.md` do not false-positive.
            visible = MD_LINK_TARGET_STRIP_PATTERN.sub("]", raw_line)
            if CJK_CHAR_PATTERN.search(visible):
                en_leaks.append(visible.strip()[:100])
    if en_leaks:
        issues.append({
            "check": "en_weekly_no_cjk",
            "path": "README-EN.md",
            "detail": f"Found {len(en_leaks)} line(s) with Chinese text in Weekly Highlights: {en_leaks[0]}",
        })
    checks["en_weekly_no_cjk"] = {"passed": not en_leaks, "leak_count": len(en_leaks)}

    # 2. Zero dirty tracking parameters (xsec_token / share_token / spm=) in READMEs & profiles.yaml.
    dirty_hits: list[dict[str, str]] = []
    scan_paths = [*target_files, "content-meta/profiles.yaml"]
    for rel_path in scan_paths:
        target = resolved_root / rel_path
        if not target.is_file():
            continue
        content = target.read_text(encoding="utf-8")
        for match in DIRTY_LINK_PATTERN.findall(content):
            dirty_hits.append({"path": rel_path, "url": match})
            issues.append({
                "check": "no_dirty_tracking_params",
                "path": rel_path,
                "detail": f"Dirty tracking parameter in URL: {match[:120]}",
            })
    checks["no_dirty_tracking_params"] = {"passed": not dirty_hits, "dirty_count": len(dirty_hits)}

    # 3. picture/main/wx.png exists, is a genuine PNG, and is < 100KB.
    wx_path = resolved_root / WX_PNG_REL_PATH
    wx_ok = False
    wx_size: int | None = None
    wx_is_png = False
    if not wx_path.is_file():
        issues.append({
            "check": "wx_png_under_100kb",
            "path": WX_PNG_REL_PATH,
            "detail": "Missing picture/main/wx.png",
        })
    else:
        raw_bytes = wx_path.read_bytes()
        wx_size = len(raw_bytes)
        wx_is_png = raw_bytes.startswith(PNG_SIGNATURE)
        wx_ok = wx_is_png and wx_size < WX_PNG_MAX_BYTES
        if not wx_is_png:
            issues.append({
                "check": "wx_png_under_100kb",
                "path": WX_PNG_REL_PATH,
                "detail": "picture/main/wx.png does not have a valid PNG file signature",
            })
        if wx_size >= WX_PNG_MAX_BYTES:
            issues.append({
                "check": "wx_png_under_100kb",
                "path": WX_PNG_REL_PATH,
                "detail": f"picture/main/wx.png is {wx_size} bytes (>= {WX_PNG_MAX_BYTES} bytes limit)",
            })
    checks["wx_png_under_100kb"] = {
        "passed": wx_ok,
        "bytes": wx_size,
        "is_png": wx_is_png,
        "limit_bytes": WX_PNG_MAX_BYTES,
    }

    # 4. Core relative links (markdown, double/single-quoted href, ?query stripped) and local <img> src exist;
    #    zero mis-directed `3.Agent.md#<anchor>` jumps.
    broken_links: list[dict[str, str]] = []
    bad_agent_links: list[dict[str, str]] = []
    broken_imgs: list[dict[str, str]] = []
    auto_marker_errors: list[dict[str, str]] = []
    for rel_name in target_files:
        path = resolved_root / rel_name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")

        for err in _check_auto_marker_closure(text):
            auto_marker_errors.append({"path": rel_name, "detail": err})
            issues.append({
                "check": "auto_markers_closed",
                "path": rel_name,
                "detail": err,
            })

        non_fenced = "\n".join(_iter_non_fenced_lines(text))

        link_targets: list[str] = [m.group("target").strip() for m in MARKDOWN_LINK_PATTERN.finditer(non_fenced)]
        for hm in HTML_HREF_PATTERN.finditer(non_fenced):
            val = hm.group("dq") if hm.group("dq") is not None else hm.group("sq")
            if val is not None:
                link_targets.append(val.strip())

        for raw_target in link_targets:
            if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "data:", "#")):
                continue
            file_part_no_frag, _, frag = raw_target.partition("#")
            clean_part = _clean_local_target(file_part_no_frag)
            if not clean_part:
                continue
            decoded_file = unquote(clean_part)
            if decoded_file.endswith("3.Agent.md") and frag:
                bad_agent_links.append({"path": rel_name, "target": raw_target})
                issues.append({
                    "check": "core_links_and_agent_routes",
                    "path": rel_name,
                    "detail": f"Mis-directed 3.Agent.md fragment link (use 3.2.1-3.2.8 sub-topic): {raw_target}",
                })
            resolved_target = (path.parent / decoded_file).resolve()
            if not resolved_target.exists():
                broken_links.append({"path": rel_name, "target": raw_target})
                issues.append({
                    "check": "core_links_and_agent_routes",
                    "path": rel_name,
                    "detail": f"Broken relative link: {raw_target}",
                })

        for im in HTML_IMG_SRC_PATTERN.finditer(non_fenced):
            raw_src = (im.group("dq") if im.group("dq") is not None else im.group("sq") or "").strip()
            if not raw_src or raw_src.startswith(("http://", "https://", "data:", "//", "#")):
                continue
            clean_src = _clean_local_target(raw_src)
            if not clean_src:
                continue
            decoded_src = unquote(clean_src)
            resolved_img = (path.parent / decoded_src).resolve()
            if not resolved_img.is_file():
                broken_imgs.append({"path": rel_name, "src": raw_src})
                issues.append({
                    "check": "local_img_assets",
                    "path": rel_name,
                    "detail": f"Missing local <img> src: {raw_src}",
                })

    checks["core_links_and_agent_routes"] = {
        "passed": not broken_links and not bad_agent_links,
        "broken_count": len(broken_links),
        "bad_agent_anchor_count": len(bad_agent_links),
    }
    checks["local_img_assets"] = {
        "passed": not broken_imgs,
        "broken_img_count": len(broken_imgs),
    }
    checks["auto_markers_closed"] = {
        "passed": not auto_marker_errors,
        "error_count": len(auto_marker_errors),
    }

    # 5. Required governance & metadata files present and valid.
    missing_gov: list[str] = []
    invalid_yaml: list[str] = []
    yaml_available = yaml is not None
    if not yaml_available:
        msg = "PyYAML is not installed; skipping YAML syntax validation for governance files."
        warnings.append({"check": "required_governance_files", "path": "content-meta/", "detail": msg})
        print(f"Warning: {msg}", file=sys.stderr)
    for rel_path in REQUIRED_GOVERNANCE_FILES:
        target = resolved_root / rel_path
        if not target.is_file() or not target.read_text(encoding="utf-8", errors="ignore").strip():
            missing_gov.append(rel_path)
            issues.append({
                "check": "required_governance_files",
                "path": rel_path,
                "detail": f"Required metadata/governance file missing or empty: {rel_path}",
            })
            continue
        if yaml is not None and target.suffix in {".yaml", ".yml", ".cff"}:
            try:
                loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError("top-level YAML value must be a mapping")
            except Exception as exc:
                invalid_yaml.append(rel_path)
                issues.append({
                    "check": "required_governance_files",
                    "path": rel_path,
                    "detail": f"Invalid YAML in {rel_path}: {exc}",
                })
    checks["required_governance_files"] = {
        "passed": not missing_gov and not invalid_yaml,
        "missing": missing_gov,
        "invalid_yaml": invalid_yaml,
        "yaml_available": yaml_available,
    }

    # 6. Privacy & internal-info leakage guard across repository files.
    privacy_report = _privacy_guard.scan_repository(resolved_root)
    for viol in privacy_report["violations"]:
        issues.append({
            "check": "privacy_guard",
            "path": str(viol["path"]),
            "detail": f"L{viol['line']}: {viol['detail']}",
        })
    checks["privacy_guard"] = {
        "passed": bool(privacy_report["passed"]),
        "scanned_files": int(privacy_report["scanned_files"]),
        "violation_count": int(privacy_report["violation_count"]),
    }

    # 7. Dual-mode Weekly Hero cards (enforced whenever WEEKLY_HERO_{ZH,EN} marker is used).
    uses_weekly_hero = any(
        (resolved_root / rel).is_file()
        and ("AUTO:WEEKLY_HERO_ZH" in (resolved_root / rel).read_text(encoding="utf-8")
             or "AUTO:WEEKLY_HERO_EN" in (resolved_root / rel).read_text(encoding="utf-8"))
        for rel in target_files
    )
    if uses_weekly_hero:
        try:
            hero_check = _render_weekly_hero.check_weekly_hero(resolved_root)
            for h_issue in hero_check["issues"]:
                issues.append({
                    "check": "weekly_hero_assets",
                    "path": "picture/banners/weekly-latest-light.webp",
                    "detail": str(h_issue),
                })
            checks["weekly_hero_assets"] = {
                "passed": bool(hero_check["passed"]),
                "issue": hero_check["issue"],
                "sizes_bytes": hero_check["sizes_bytes"],
            }
        except Exception as exc:
            issues.append({
                "check": "weekly_hero_assets",
                "path": "picture/banners/weekly-latest-light.webp",
                "detail": f"Weekly hero check error: {exc}",
            })
            checks["weekly_hero_assets"] = {"passed": False, "error": str(exc)}

    return {
        "passed": len(issues) == 0,
        "issue_count": len(issues),
        "issues": issues,
        "warning_count": len(warnings),
        "warnings": warnings,
        "checks": checks,
    }


def sync_readme_metadata(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    issue_override: int | None = None,
    dry_run: bool = False,
    check: bool = False,
    render_hero: bool = False,
    target_files: tuple[str, ...] = DEFAULT_TARGET_FILES,
) -> dict[str, object]:
    """Refresh paired AUTO markers in README files and return a structured report."""
    resolved_root = repo_root.expanduser().resolve()
    metadata = collect_repo_metadata(resolved_root, issue_override=issue_override)

    hero_render_result: dict[str, object] | None = None
    hero_warning: str | None = None
    if render_hero and not dry_run and not check:
        try:
            hero_render_result = _render_weekly_hero.render_weekly_hero(
                resolved_root, issue_override=metadata.latest_issue
            )
        except FileNotFoundError as exc:
            hero_warning = f"Skipped weekly hero rendering: {exc}"
            print(f"Warning: {hero_warning}", file=sys.stderr)

    file_reports: dict[str, dict[str, object]] = {}
    changed_files: list[str] = []

    for rel_name in target_files:
        path = resolved_root / rel_name
        if not path.is_file():
            file_reports[rel_name] = {
                "exists": False,
                "changed": False,
                "replacements": 0,
            }
            continue

        original = path.read_text(encoding="utf-8")
        updated, replacement_count = apply_readme_metadata(original, metadata)
        changed = updated != original
        if changed:
            changed_files.append(rel_name)
            if not dry_run and not check:
                path.write_text(updated, encoding="utf-8")

        file_reports[rel_name] = {
            "exists": True,
            "changed": changed,
            "replacements": replacement_count,
        }

    # Auto-refresh dual-mode weekly hero cards when invoked in write mode if stale & assets exist
    if not dry_run and not check and not render_hero:
        uses_hero = any(
            (resolved_root / rel).is_file()
            and "AUTO:WEEKLY_HERO_" in (resolved_root / rel).read_text(encoding="utf-8")
            for rel in target_files
        )
        assets_ready = (resolved_root / "site" / "public" / "assets" / "editorial-frontier-loop.webp").is_file()
        if uses_hero and assets_ready:
            hc = _render_weekly_hero.check_weekly_hero(resolved_root, issue_override=metadata.latest_issue)
            if not hc["passed"]:
                try:
                    hero_render_result = _render_weekly_hero.render_weekly_hero(
                        resolved_root, issue_override=metadata.latest_issue
                    )
                except FileNotFoundError as exc:
                    hero_warning = f"Skipped auto weekly hero refresh: {exc}"
                    print(f"Warning: {hero_warning}", file=sys.stderr)

    validation = validate_repo_hygiene(resolved_root, target_files=target_files)

    report: dict[str, object] = {
        "repo_root": str(resolved_root),
        "latest_issue": metadata.latest_issue,
        "prev_issue": metadata.prev_issue,
        "total_entries_raw": metadata.total_entries_raw,
        "total_entries_label": metadata.total_entries_label,
        "numbered_sections_total": metadata.numbered_sections_total,
        "weekly_sections_total": metadata.weekly_sections_total,
        "repo_markdown_sections_total": metadata.repo_markdown_sections_total,
        "indexed_projects_total": metadata.indexed_projects_total,
        "non_empty_topics": metadata.non_empty_topics,
        "scope_files": metadata.scope_files,
        "topic_counts": dict(sorted(metadata.topic_counts.items())),
        "files": file_reports,
        "changed_files": changed_files,
        "needs_update": bool(changed_files),
        "validation": validation,
        "dry_run": dry_run,
        "check": check,
    }
    if hero_render_result is not None:
        report["weekly_hero_render"] = hero_render_result
    if hero_warning is not None:
        report["weekly_hero_warning"] = hero_warning
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Synchronize AUTO-marked weekly badges, issue numbers, total entries, "
            "and per-topic counts in README.md and README-EN.md, and run hygiene checks."
        )
    )
    parser.add_argument(
        "--repo-root",
        default=str(DEFAULT_REPO_ROOT),
        help="Path to the AI-Compass repository root (default: auto-detected).",
    )
    parser.add_argument(
        "--issue",
        type=int,
        default=None,
        help="Override latest_issue instead of reading weeklyHighlights/latest.md.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify README sync and repository hygiene without writing; exit 1 on drift or violations.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print JSON summary without writing files.",
    )
    parser.add_argument(
        "--render-hero",
        action="store_true",
        help="Force re-rendering dual-mode Plan W-A weekly hero WebP cards before syncing README markers.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = sync_readme_metadata(
            Path(args.repo_root),
            issue_override=args.issue,
            dry_run=args.dry_run,
            check=args.check,
            render_hero=args.render_hero,
        )
    except Exception as exc:  # pragma: no cover - CLI entrypoint
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    validation = report.get("validation")
    hygiene_failed = isinstance(validation, dict) and not validation.get("passed", True)
    if args.check and (report["needs_update"] or hygiene_failed):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
