#!/usr/bin/env python3
"""Synchronize dynamic badges, issue numbers, module entry counts, and hygiene gates in README files.

Counting calibration (verified against the AI-Compass repository v1 baseline):
- Per-topic counts (`TOPIC_COUNT_PATHS`): exact count of Markdown level-2 headings
  (`^##\\s+`) in each canonical topic file. This matches every v1 baseline metric
  1-for-1:
    1.4=622, 1.3=146, 2.1=17, 2.2=59, 2.3=60, 3.0=16, 3.1=22, 3.2=303,
    3.7=28, 4.apps=136, 5.products=177, 7.projects=129, 11.skills=19.
  Every new item inserted by `sync_weekly_highlight.py` or `ai-compass-issues-adopt`
  adds exactly one `## <title>` section heading, so counts grow monotonically by +1
  per curated entry without jumping or over-counting.
- Repository total (`total_entries_raw` -> `total_entries_label`): sum of `^##\\s+`
  headings across all `.md` files inside numbered top-level directories (`0.*`–`11.*`),
  excluding the repeated page chrome (`目录` / `💬技术博客` / `📍社交媒体`) on the split
  sub-topic pages of 1.4 / 3.2. After the weekly-section pseudo-H2 cleanup it is 3,890 at
  Issue 70, floored to the nearest hundred (`3,800+`) when >= 100.

Hygiene validation (`--check`):
- Verifies README-EN.md Weekly Highlights section contains zero leaked Chinese prose.
- Verifies external links in READMEs and `content-meta/profiles.yaml` have zero dirty tracking
  parameters (`xsec_token`, `share_token`, `spm=`).
- Verifies `picture/main/wx.png` is a valid PNG smaller than 100KB (`< 102400` bytes).
- Verifies relative links in READMEs resolve to existing paths and contain no broken
  `3.Agent.md#<anchor>` jumps to migrated sub-topic items.
- Verifies required metadata and governance files (`content-meta/*.yaml`, `CITATION.cff`,
  `LICENSE`, `THIRD_PARTY_NOTICES.md`, `llms.txt`) exist and are well-formed.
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

H2_HEADING_PATTERN = re.compile(r"^##\s+", re.MULTILINE)
H2_TITLE_PATTERN = re.compile(r"^##\s+(.*?)\s*$", re.MULTILINE)
# Standard page chrome (table of contents + shared footer) carried by every topic page.
PAGE_CHROME_H2 = frozenset({"目录", "💬技术博客", "📍社交媒体"})
NUMBERED_DIR_PATTERN = re.compile(r"^\d+")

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
    "11.skills": "11.Skills/11.skills.md",
    "12.gamedev": "12.AI游戏开发/12.1 主流游戏引擎与3D基建.md",
}

DIRECTORY_AGGREGATED_TOPICS = frozenset({"1.4", "3.2"})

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
MARKDOWN_OR_HTML_LINK_PATTERN = re.compile(r'(?:\]\(|href=")(?P<target>[^)"]+)')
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
    topic_counts: dict[str, int]


def parse_frontmatter(text: str) -> dict[str, str]:
    """Parse flat key: value frontmatter from weeklyHighlights/latest.md."""
    if not text.startswith("---\n"):
        return {}
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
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
    """Count Markdown level-2 headings (`^##\\s+`) in a topic file."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    return len(H2_HEADING_PATTERN.findall(text))


def count_subpage_h2(path: Path) -> int:
    """Count entry H2s of a sub-topic page, excluding repeated page chrome headings."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    return sum(1 for title in H2_TITLE_PATTERN.findall(text) if title not in PAGE_CHROME_H2)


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
    """Scan repository topics and latest weekly metadata deterministically."""
    resolved_root = repo_root.expanduser().resolve()
    latest_issue = issue_override if issue_override is not None else parse_latest_issue(resolved_root)
    prev_issue = max(0, latest_issue - 1)

    topic_counts: dict[str, int] = {}
    for key, rel_path in TOPIC_COUNT_PATHS.items():
        target = resolved_root / rel_path
        if target.is_file():
            topic_counts[key] = count_topic_h2(target, aggregate_dir=key in DIRECTORY_AGGREGATED_TOPICS)

    subpages: set[Path] = set()
    for key in DIRECTORY_AGGREGATED_TOPICS:
        index_path = (resolved_root / TOPIC_COUNT_PATHS[key]).resolve() if key in TOPIC_COUNT_PATHS else None
        if index_path is not None and index_path.is_file():
            subpages.update(
                sibling.resolve()
                for sibling in index_path.parent.glob("*.md")
                if sibling.resolve() != index_path
            )

    total_raw = 0
    for child in sorted(resolved_root.iterdir()):
        if not child.is_dir() or not NUMBERED_DIR_PATTERN.match(child.name):
            continue
        for md_file in sorted(child.rglob("*.md")):
            if not md_file.is_file():
                continue
            if md_file.resolve() in subpages:
                total_raw += count_subpage_h2(md_file)
            else:
                total_raw += count_markdown_h2(md_file)

    total_label = format_total_entries_label(total_raw)
    return RepoMetadata(
        latest_issue=latest_issue,
        prev_issue=prev_issue,
        total_entries_raw=total_raw,
        total_entries_label=total_label,
        topic_counts=topic_counts,
    )


def build_simple_replacements(metadata: RepoMetadata) -> dict[str, str]:
    """Build exact replacement strings for non-parameterized AUTO markers."""
    issue = metadata.latest_issue
    prev_issue = metadata.prev_issue
    total_label = metadata.total_entries_label
    total_urlencoded = quote(total_label, safe="")

    weekly_badge = (
        '<a href="./weeklyHighlights/latest.md">'
        f'<img src="https://img.shields.io/badge/Weekly-Issue%20{issue}-0EA5E9'
        f'?style=flat-square&logo=rss&logoColor=white" alt="Weekly Issue {issue}" />'
        "</a>"
    )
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


def validate_repo_hygiene(
    repo_root: Path,
    *,
    target_files: tuple[str, ...] = DEFAULT_TARGET_FILES,
) -> dict[str, object]:
    """Run deterministic repository hygiene checks required by `--check`."""
    resolved_root = repo_root.expanduser().resolve()
    issues: list[dict[str, str]] = []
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

    # 4. Core relative links exist and zero mis-directed `3.Agent.md#<anchor>` jumps.
    broken_links: list[dict[str, str]] = []
    bad_agent_links: list[dict[str, str]] = []
    for rel_name in target_files:
        path = resolved_root / rel_name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for match in MARKDOWN_OR_HTML_LINK_PATTERN.finditer(text):
            raw_target = match.group("target").strip()
            if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            file_part, _, frag = raw_target.partition("#")
            decoded_file = unquote(file_part)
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
    checks["core_links_and_agent_routes"] = {
        "passed": not broken_links and not bad_agent_links,
        "broken_count": len(broken_links),
        "bad_agent_anchor_count": len(bad_agent_links),
    }

    # 5. Required governance & metadata files present and valid.
    missing_gov: list[str] = []
    invalid_yaml: list[str] = []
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
    if render_hero and not dry_run and not check:
        hero_render_result = _render_weekly_hero.render_weekly_hero(
            resolved_root, issue_override=metadata.latest_issue
        )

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
                hero_render_result = _render_weekly_hero.render_weekly_hero(
                    resolved_root, issue_override=metadata.latest_issue
                )

    validation = validate_repo_hygiene(resolved_root, target_files=target_files)

    report: dict[str, object] = {
        "repo_root": str(resolved_root),
        "latest_issue": metadata.latest_issue,
        "prev_issue": metadata.prev_issue,
        "total_entries_raw": metadata.total_entries_raw,
        "total_entries_label": metadata.total_entries_label,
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
