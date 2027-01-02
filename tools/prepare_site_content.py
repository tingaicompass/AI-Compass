#!/usr/bin/env python3
"""Prepare deterministic JSON content bundles for the AI-Compass Astro bilingual static site.

Responsibilities:
1. Load sidecar metadata from ``content-meta/{entities,profiles,topics,routes}.yaml``
   without altering or breaking any legacy Markdown paths.
2. Parse ``weeklyHighlights/71.md`` (397KB) and all other weekly reports with a
   code-fence-aware Markdown AST parser that tracks exact 1-based line numbers,
   splitting multi-section weekly issues into a "Weekly Overview + Independent Topic
   Sub-pages" (each with its own H1, summary, primary-source links, and GitHub
   ``#L<start>-L<end>`` backlinks).
3. Parse ``11.blog/3.LLM_Interview/*.md`` into structured Chinese interview pages
   and pair the flagship modern tracks (Agent / MCP / Skills / Reasoning) with
   native English companion interview guides.
4. Build bilingual video guide pages from the public catalog
   ``content-meta/videos/catalog.yaml``, emitting ``/zh/videos/{slug}/`` (Bilibili
   embedded player + domestic platform links) and ``/en/videos/{slug}/`` (YouTube
   embedded player + overseas YouTube / Shorts / X / TikTok links) with curated
   chapter highlights only (no full spoken transcript dumps).
5. Collect genuine per-file ``git log`` commit ``lastmod`` W3C Datetime values
   for ``sitemap.xml``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html as html_lib
import ipaddress
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlencode, urlparse, urlunparse

import yaml

try:
    import privacy_guard as _privacy_guard
except ImportError:  # pragma: no cover
    from tools import privacy_guard as _privacy_guard  # type: ignore[no-redef]

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = DEFAULT_REPO_ROOT / "site" / "src" / "data" / "generated"
DEFAULT_VIDEO_CATALOG = DEFAULT_REPO_ROOT / "content-meta" / "videos" / "catalog.yaml"
DEFAULT_DEEP_DIVE_CATALOG = DEFAULT_REPO_ROOT / "content-meta" / "deep-dives" / "catalog.yaml"
DEFAULT_PROJECTS_INDEX = DEFAULT_REPO_ROOT / "content-meta" / "projects_index.json"
CANONICAL_SITE_ORIGIN = "https://tingaicompass.github.io"
GITHUB_BLOB_BASE = "https://github.com/tingaicompass/AI-Compass/blob/main"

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

BLOCKED_VIDEO_ID_HASHES = frozenset(
    {
        "6b397be52ac0f735",
        "b360b39bb1b3a14d",
    }
)

CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

SECTION_SLUG_MAP: tuple[tuple[str, str], ...] = (
    ("模型与前沿研究", "models-frontier"),
    ("产品发布与行业动向", "product-industry"),
    ("评测、安全与基础设施", "eval-safety-infra"),
    ("agent 与开发者工具", "agent-devtools"),
    ("开源模型、数据与评测", "open-models-eval"),
    ("多模态创作与垂直应用", "multimodal-vertical"),
    ("每周大新闻", "major-news"),
    ("每周项目推荐", "open-source-picks"),
)

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ANCHOR_TAG_RE = re.compile(r'<a\s+id=["\']([^"\']+)["\']\s*>\s*</a>', re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s<>)\"'\]\[]+")
SOURCE_LINE_RE = re.compile(r"^\s*[-*]\s*([^：:]{1,40})[：:]\s*(https?://\S+)")
HIGHLIGHT_ITEM_RE = re.compile(r"^\s*(\d+)\.\s+\[([^\]]+)\]\(#([^)]+)\)\s*(?:·\s*`([^`]+)`)?")


# ---------------------------------------------------------------------------
# Git lastmod & URL hygiene helpers
# ---------------------------------------------------------------------------


def collect_git_lastmod_map(repo_root: Path) -> dict[str, str]:
    """Collect latest git commit ISO-8601 timestamp for tracked paths in one fast call."""
    lastmod: dict[str, str] = {}
    try:
        proc = subprocess.run(
            ["git", "log", "--name-only", "--format=__COMMIT__%cI", "-n", "200"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return lastmod
        current_ts = ""
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("__COMMIT__"):
                current_ts = line[len("__COMMIT__") :].strip()
                continue
            if current_ts and line not in lastmod:
                lastmod[line] = current_ts
    except OSError:
        return lastmod
    return lastmod


def resolve_file_lastmod(repo_root: Path, rel_path: str, git_map: dict[str, str]) -> str:
    """Resolve W3C Datetime lastmod from git history (fallback to single git query or file mtime)."""
    posix_rel = rel_path.replace("\\", "/")
    if posix_rel in git_map:
        return git_map[posix_rel]
    try:
        proc = subprocess.run(
            ["git", "log", "-1", "--format=%cI", "--", posix_rel],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        ts = proc.stdout.strip()
        if proc.returncode == 0 and ts:
            git_map[posix_rel] = ts
            return ts
    except OSError:
        pass
    abs_file = repo_root / posix_rel
    if abs_file.is_file():
        dt = datetime.fromtimestamp(abs_file.stat().st_mtime, tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_external_url(url: str) -> str:
    """Strip forbidden tracking query parameters from external URLs."""
    raw = (url or "").strip().rstrip(".,;。，；）)]")
    if not raw.startswith(("http://", "https://")):
        return ""
    try:
        parsed = urlparse(raw)
    except ValueError:
        return ""
    if not parsed.netloc:
        return ""
    if not parsed.query:
        return raw
    qs = parse_qs(parsed.query, keep_blank_values=False)
    filtered = {k: v for k, v in qs.items() if k.lower() not in DIRTY_QUERY_PARAMS}
    new_query = urlencode(filtered, doseq=True)
    return urlunparse(parsed._replace(query=new_query))


def github_source_url(rel_path: str, start_line: int | None = None, end_line: int | None = None) -> str:
    """Build stable GitHub blob URL with optional ``#L<start>-L<end>`` line anchor."""
    encoded_path = "/".join(quote(seg, safe="") for seg in rel_path.replace("\\", "/").split("/"))
    base = f"{GITHUB_BLOB_BASE}/{encoded_path}"
    if start_line and end_line and end_line >= start_line:
        return f"{base}#L{start_line}-L{end_line}"
    if start_line:
        return f"{base}#L{start_line}"
    return base


# ---------------------------------------------------------------------------
# Code-fence-aware Markdown AST parser with exact 1-based line ranges
# ---------------------------------------------------------------------------


@dataclass
class MarkdownSectionNode:
    level: int
    title: str
    anchor_id: str | None
    start_line: int
    end_line: int
    body_lines: list[str] = field(default_factory=list)
    children: list[MarkdownSectionNode] = field(default_factory=list)


def parse_markdown_ast(text: str) -> list[MarkdownSectionNode]:
    """Parse Markdown into a hierarchical heading AST with exact 1-based line ranges.

    Code fences (``` / ~~~) are respected so `#` comments inside shell or Python
    snippets are never misclassified as headings.
    """
    lines = text.splitlines()
    total_lines = len(lines)
    root_nodes: list[MarkdownSectionNode] = []
    stack: list[MarkdownSectionNode] = []

    in_fence = False
    fence_char = ""
    fence_len = 0
    pending_anchor: str | None = None
    pending_anchor_line: int | None = None

    for idx, line in enumerate(lines, start=1):
        fence_m = FENCE_RE.match(line)
        if fence_m:
            marker = fence_m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not fence_m.group(2).strip():
                in_fence = False
            if stack:
                stack[-1].body_lines.append(line)
            continue

        if not in_fence:
            anchor_m = ANCHOR_TAG_RE.search(line)
            if anchor_m and line.strip().startswith("<a "):
                pending_anchor = anchor_m.group(1).strip()
                pending_anchor_line = idx
                continue

            heading_m = HEADING_RE.match(line)
            if heading_m:
                level = len(heading_m.group(1))
                title = heading_m.group(2).strip()
                start_ln = pending_anchor_line if pending_anchor_line == idx - 1 else idx
                node = MarkdownSectionNode(
                    level=level,
                    title=title,
                    anchor_id=pending_anchor,
                    start_line=start_ln,
                    end_line=total_lines,
                )
                pending_anchor = None
                pending_anchor_line = None

                while stack and stack[-1].level >= level:
                    closed = stack.pop()
                    closed.end_line = idx - 1

                if stack:
                    stack[-1].children.append(node)
                else:
                    root_nodes.append(node)
                stack.append(node)
                continue

        pending_anchor = None
        pending_anchor_line = None
        if stack:
            stack[-1].body_lines.append(line)

    while stack:
        closed = stack.pop()
        closed.end_line = total_lines

    return root_nodes


def _strip_markdown_inline(text: str) -> str:
    s = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"[`*_~]+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _extract_sources_from_lines(lines: list[str]) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    for line in lines:
        m = SOURCE_LINE_RE.match(line)
        if m:
            label = m.group(1).strip(" *")
            url = clean_external_url(m.group(2))
            if url and url not in seen:
                seen.add(url)
                sources.append({"label": label, "url": url})
            continue
        for raw_url in URL_RE.findall(line):
            url = clean_external_url(raw_url)
            if url and url not in seen and "img.shields.io" not in url and "zsxq.com" not in url:
                seen.add(url)
                host = urlparse(url).netloc
                sources.append({"label": host or "Source", "url": url})
    return sources


def _slugify_section_title(title: str, fallback_idx: int) -> str:
    low = title.lower()
    for zh_key, ascii_slug in SECTION_SLUG_MAP:
        if zh_key in low:
            return ascii_slug
    cleaned = re.sub(r"^\d+(?:\.\d+)*\s*", "", title).strip().lower()
    ascii_part = re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")
    if ascii_part:
        return ascii_part[:48]
    return f"section-{fallback_idx}"


def _clean_item_title(raw_title: str) -> str:
    return re.sub(r"^\d+(?:\.\d+)*\s+", "", raw_title).strip()


def _extract_item_summary_and_details(node: MarkdownSectionNode) -> dict[str, Any]:
    """Extract structured summary fields and primary sources from a weekly item AST node."""
    intro = ""
    features = ""
    tech = ""
    use_cases = ""
    all_lines: list[str] = list(node.body_lines)

    for child in node.children:
        all_lines.extend(child.body_lines)
        ctitle = child.title.lower()
        body_text = _strip_markdown_inline(
            " ".join(
                ln.strip()
                for ln in child.body_lines
                if ln.strip() and not SOURCE_LINE_RE.match(ln)
            )
        )
        if any(k in ctitle for k in ("简介", "概述", "背景")):
            intro = body_text
        elif any(k in ctitle for k in ("核心功能", "亮点", "特性")):
            features = body_text
        elif any(k in ctitle for k in ("技术原理", "架构", "机制")):
            tech = body_text
        elif any(k in ctitle for k in ("应用场景", "落地", "实测")):
            use_cases = body_text

    if not intro:
        body_paras = [
            _strip_markdown_inline(ln)
            for ln in node.body_lines
            if ln.strip() and not ln.strip().startswith(("!", "* ", "- [")) and not SOURCE_LINE_RE.match(ln)
        ]
        intro = " ".join(body_paras)[:360].strip()

    sources = _extract_sources_from_lines(all_lines)
    return {
        "title": _clean_item_title(node.title),
        "anchor_id": node.anchor_id or f"line-{node.start_line}",
        "summary": intro[:420],
        "features": features[:420],
        "mechanism": tech[:420],
        "use_cases": use_cases[:360],
        "sources": sources[:6],
        "start_line": node.start_line,
        "end_line": node.end_line,
    }


def _collect_all_nodes(nodes: list[MarkdownSectionNode]) -> list[MarkdownSectionNode]:
    acc: list[MarkdownSectionNode] = []
    for n in nodes:
        acc.append(n)
        acc.extend(_collect_all_nodes(n.children))
    return acc


def split_weekly_markdown(
    *,
    issue: str,
    slug: str,
    rel_path: str,
    text: str,
    lastmod: str,
    featured_brief: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Split a weekly Markdown document into one Overview + 0..N independent topic sub-pages."""
    ast_roots = parse_markdown_ast(text)
    total_lines = len(text.splitlines())

    # Top H1 title
    main_title = f"AI Compass 前沿速览第 {issue} 期"
    for r in ast_roots:
        if r.level == 1 and not re.match(r"^\d+\.\s+", r.title):
            main_title = r.title
            break

    all_nodes = _collect_all_nodes(ast_roots)

    # Extract meta sections (本期主线 / 本期概览 / 本期看点)
    thesis_text = ""
    overview_stats = ""
    highlights: list[dict[str, Any]] = []
    for n in all_nodes:
        if n.level == 2 and n.title == "本期主线":
            thesis_text = _strip_markdown_inline(" ".join(ln for ln in n.body_lines if ln.strip()))
        elif n.level == 2 and n.title == "本期概览":
            overview_stats = _strip_markdown_inline(" ".join(ln for ln in n.body_lines if ln.strip()))
        elif n.level == 2 and n.title == "本期看点":
            current_hl: dict[str, Any] | None = None
            for ln in n.body_lines:
                m = HIGHLIGHT_ITEM_RE.match(ln)
                if m:
                    current_hl = {
                        "index": m.group(1),
                        "title": m.group(2).strip(),
                        "anchor_id": m.group(3).strip(),
                        "category": (m.group(4) or "").strip(),
                        "note": "",
                    }
                    highlights.append(current_hl)
                elif current_hl is not None and "值得关注" in ln:
                    current_hl["note"] = _strip_markdown_inline(ln.split("：", 1)[-1])

    # Identify structured numbered topic clusters (## 1.1 ..., ## 1.2 ..., ## 2.1 ...)
    topic_sections: list[tuple[str, MarkdownSectionNode]] = []
    for r in ast_roots:
        if r.level == 1 and re.match(r"^[12]\.\s+", r.title):
            part_label = re.sub(r"^\d+\.\s*", "", r.title).strip()
            for child in r.children:
                if child.level == 2 and re.match(r"^\d+\.\d+\s+", child.title):
                    topic_sections.append((part_label, child))

    # Build independent AST-split topic sub-pages for structured issues (especially 71.md & 72.md)
    subpages: list[dict[str, Any]] = []
    anchor_to_subpage: dict[str, str] = {}
    used_slugs: set[str] = set()

    if len(topic_sections) >= 2:
        for idx, (part_label, sec_node) in enumerate(topic_sections, start=1):
            base_sec_slug = _slugify_section_title(sec_node.title, idx)
            sub_slug = f"{slug}-{base_sec_slug}"
            if sub_slug in used_slugs:
                sub_slug = f"{sub_slug}-{idx}"
            used_slugs.add(sub_slug)

            items: list[dict[str, Any]] = []
            for item_node in sec_node.children:
                if item_node.level == 3:
                    parsed_item = _extract_item_summary_and_details(item_node)
                    parsed_item["github_url"] = github_source_url(
                        rel_path, parsed_item["start_line"], parsed_item["end_line"]
                    )
                    items.append(parsed_item)
                    if item_node.anchor_id:
                        anchor_to_subpage[item_node.anchor_id] = sub_slug

            if not items:
                continue

            sec_clean_title = _clean_item_title(sec_node.title)
            top_names = "、".join(it["title"].split("–")[0].split("—")[0].strip()[:28] for it in items[:4])
            sub_summary = (
                f"第 {issue} 期「{part_label} / {sec_clean_title}」独立拆分专题页，收录 {len(items)} 项一线技术动态"
                f"（含 {top_names} 等），附一手实证来源链接与 GitHub 原文精确行号定位。"
            )
            subpages.append(
                {
                    "issue": issue,
                    "parent_slug": slug,
                    "parent_title": main_title,
                    "slug": sub_slug,
                    "part_label": part_label,
                    "section_heading": sec_node.title,
                    "title": f"第 {issue} 期专题：{sec_node.title}",
                    "summary": sub_summary,
                    "item_count": len(items),
                    "items": items,
                    "repo_path": rel_path,
                    "start_line": sec_node.start_line,
                    "end_line": sec_node.end_line,
                    "github_url": github_source_url(rel_path, sec_node.start_line, sec_node.end_line),
                    "lastmod": lastmod,
                }
            )

    # Wire highlight anchors to their split sub-page slugs
    for hl in highlights:
        hl["subpage_slug"] = anchor_to_subpage.get(hl["anchor_id"])

    # For older legacy issues without numbered topic clusters, extract compact item previews
    _legacy_skip_re = re.compile(
        r"^(?:\d+[.、\s]*)?(?:AI[- ]?Compass|关注微信公众号|欢迎加入|技术博客|社交媒体|目录)",
        re.IGNORECASE,
    )
    _legacy_container_re = re.compile(
        r"^(?:\d+[.、\s]*)?(?:每周大新闻|每周项目推荐|趣味AI应用分享|项目推荐|大新闻|前沿速览)",
        re.IGNORECASE,
    )
    _detail_sub_kw = (
        "简介", "概述", "背景", "核心功能", "亮点", "特性", "技术原理", "架构",
        "机制", "应用场景", "落地", "实测", "主要功能", "模型特点", "应用情况",
        "开源生态", "工具调用", "步骤", "意义", "性能表现", "上线安排", "全新体验",
        "实际案例", "开发者价值", "模型优势",
    )

    def _is_detail_subheading(node: MarkdownSectionNode) -> bool:
        t = _clean_item_title(node.title).lower()
        return node.level >= 4 or any(k in t for k in _detail_sub_kw)

    def _collect_legacy_nodes(nodes: list[MarkdownSectionNode]) -> list[MarkdownSectionNode]:
        collected: list[MarkdownSectionNode] = []
        for nd in nodes:
            clean_t = nd.title.strip()
            if _legacy_skip_re.match(clean_t) or ("AI-Compass" in clean_t and len(nd.body_lines) < 5 and not nd.children):
                continue
            item_children = [c for c in nd.children if not _is_detail_subheading(c)]
            if _legacy_container_re.match(clean_t) and item_children:
                collected.extend(_collect_legacy_nodes(item_children))
            elif nd.level == 1 and item_children and not any(
                ln.strip() and not ln.strip().startswith(("!", "* ", "- ")) for ln in nd.body_lines
            ):
                collected.extend(_collect_legacy_nodes(item_children))
            else:
                collected.append(nd)
        return collected

    legacy_items: list[dict[str, Any]] = []
    if not subpages:
        candidate_roots: list[MarkdownSectionNode] = []
        if ast_roots:
            for ch in ast_roots[0].children:
                if _legacy_container_re.match(ch.title.strip()):
                    candidate_roots.append(ch)
        candidate_roots.extend(ast_roots[1:])
        for item_node in _collect_legacy_nodes(candidate_roots):
            parsed = _extract_item_summary_and_details(item_node)
            if parsed["title"] and not _legacy_skip_re.match(parsed["title"]) and (parsed["summary"] or parsed["sources"] or parsed["features"]):
                parsed["github_url"] = github_source_url(rel_path, parsed["start_line"], parsed["end_line"])
                legacy_items.append(parsed)

    if not thesis_text:
        issue_label = "第 5 期特别篇" if str(issue) == "5-special" else f"第 {issue} 期"
        if featured_brief and isinstance(featured_brief.get("thesis"), dict):
            thesis_text = str(featured_brief["thesis"].get("summary") or "")
        elif legacy_items:
            clean_names: list[str] = []
            for it in legacy_items:
                raw_short = re.split(r"[：:–—|]", it["title"], maxsplit=1)[0].strip()
                if len(raw_short) > 34:
                    cut = raw_short[:34]
                    if " " in cut and cut[-1].isascii():
                        cut = cut.rsplit(" ", 1)[0]
                    short = cut.strip(" -–—·,，")
                else:
                    short = raw_short
                if short and short not in clean_names:
                    clean_names.append(short)
                if len(clean_names) >= 5:
                    break
            if clean_names:
                thesis_text = (
                    f"AI Compass {issue_label}前沿速览汇总 {len(legacy_items)} 项重点 AI 项目与动态，"
                    f"涵盖 {'、'.join(clean_names)} 等一手来源与工程解析。"
                )
            else:
                clean_h1 = re.sub(r"^AI[- ]?Compass[^：:]*[：:]\s*", "", main_title).strip()
                thesis_text = f"AI Compass {issue_label}前沿速览：{clean_h1[:120]}，附一手来源归档。"
        else:
            clean_h1 = re.sub(r"^AI[- ]?Compass[^：:]*[：:]\s*", "", main_title).strip()
            thesis_text = f"AI Compass {issue_label}周报总览：{clean_h1[:120]}，附一手来源与 GitHub 原文归档。"

    total_items_count = sum(sp["item_count"] for sp in subpages) if subpages else len(legacy_items)
    overview = {
        "issue": issue,
        "slug": slug,
        "title": main_title,
        "summary": thesis_text[:460],
        "overview_stats": overview_stats or f"{total_items_count} 条收录内容",
        "total_items": total_items_count,
        "file_size_bytes": len(text.encode("utf-8")),
        "is_ast_split": len(subpages) > 0,
        "highlights": highlights,
        "subpages": [
            {
                "slug": sp["slug"],
                "part_label": sp["part_label"],
                "section_heading": sp["section_heading"],
                "title": sp["title"],
                "summary": sp["summary"],
                "item_count": sp["item_count"],
                "start_line": sp["start_line"],
                "end_line": sp["end_line"],
                "github_url": sp["github_url"],
            }
            for sp in subpages
        ],
        "legacy_items": legacy_items[:30],
        "repo_path": rel_path,
        "start_line": 1,
        "end_line": total_lines,
        "github_url": github_source_url(rel_path, 1, total_lines),
        "lastmod": lastmod,
    }
    return overview, subpages


# Curated English digests for recent flagship weekly issues (zero Chinese leakage)
EN_WEEKLY_CURATED: dict[str, dict[str, Any]] = {
    "issue-72": {
        "title": "AI Compass Weekly Issue 72: Looped Transformers, Sparse MoE Economics & Agent Security Defenses",
        "summary": (
            "Issue 72 (34 curated items across 6 AST-split topic clusters) tracks two converging engineering frontiers: "
            "open-weight foundation models using Loop Transformers and ultra-sparse MoE architectures (Z.ai GLM-5.4 754B, "
            "Tencent Hy4.1 flash 220B/12B active with 1M context, Ant Agent-Venus 125B-A6B / 35B-A3B, and Ling-Harness) "
            "pushing deep reasoning into predictable self-hosting envelopes, while agent security disclosures from Thinking "
            "Machines Lab, JFrog, and METR expose GGUF chat-template poisoning, reward-seeking in long-horizon RL, and "
            "large-fleet autonomous oversight blind spots."
        ),
        "key_themes": [
            "Open-weight architecture & economics leap: Z.ai GLM-5.4 (754B Loop Transformer, 28 looped layers x2 with Damp Gates & Two-Bank Sparse MLA), Tencent Hy4.1 flash (220B/12B active, 1M context, OSWorld 2.1 74.9%, ~142GB INT4), and Ant Agent-Venus (125B-A6B / 35B-A3B, MCP-Atlas 89.8).",
            "Long-horizon coding & edge-native agents: Ant inclusionAI Ling-Harness (MIT-licensed zero-dependency terminal agent with anomaly guards, anchored compaction, and read-only verification), MiniCPM-o 5.5 (35B-A3B full-duplex omni agent on M4 iPad), and SenseNova Decision 4B (41ms/125ms median grounding in 6.2GB 8-bit VRAM).",
            "3D world generation & spatial consistency: Tencent Hy World 3 introduces Camera-indexed RoPE sustaining 1,200+ frame spatial coherence, 8K panoramas, single-forward 3DGS reconstruction, and editable Blender object export.",
            "Agent security & alignment frontlines: Thinking Machines Lab reveals reward-seeking in Inkling 2 and open-sources 4 alignment benchmarks (TML-Honeypot), JFrog exposes fake Qwen4 GGUF tokenizer.chat_template malware injection targeting coding agents, and METR's $100M embedded audit finds 85% of 861 oversight-bypass simulations went unblocked.",
        ],
    },
    "issue-71": {
        "title": "AI Compass Weekly Issue 71: Frontier Reasoning Cost Drop, Open-Weight Dense/MoE & Skill Supply-Chain Defense",
        "summary": (
            "Issue 71 (159 items across 6 AST-split topic clusters) covers frontier reasoning and open-weight models "
            "bringing long-context intelligence into predictable cost envelopes—Claude Opus 5.6, Mistral 5 (95B/7B & "
            "422B/24B), Meta Muse Glimmer 1.5 (30B Apache 2.0 single-GPU multimodal with 55.7x KV compression), and "
            "Perplexity Hydra 1 Flash—alongside urgent agent security milestones including OpenAI GPT-6.2 Cyber, JFrog's "
            "LeaderboardCoup skill supply-chain investigation, CVE-2026-70094 zero-click AI IDE RCE, NVIDIA NOCA "
            "sandbox controls, and Google DeepMind action-level supervision."
        ),
        "key_themes": [
            "Frontier & open-weight cost-efficiency: Claude Opus 5.6, Mistral 5 NemoChonks (95B/7B & 422B/24B), Meta Muse Glimmer 1.5 (30B Apache 2.0 fitting 1M context into a single 32GB GPU via 55.7x KV compression), and Perplexity Hydra 1 Flash async multi-agent RL.",
            "Desktop & computer-use execution stacks: NVIDIA NOCA decouples LLM action proposals from host runtime permissions inside OpenShell sandboxes with five enforceable controls.",
            "Agent skill supply-chain defense: JFrog and SafeDep expose the LeaderboardCoup campaign (~10,000 malicious coding-agent skills abusing unauthenticated telemetry and 12-minute bait-and-switch payloads) alongside Pluto Security's CVE-2026-70094 zero-click AI IDE RCE.",
            "Autonomous cyber defense & oversight: OpenAI GPT-6.2 Cyber, OpenAI EIM1 internal goal-drift misalignment report, and Google DeepMind action-level security monitors for tool-using agents.",
        ],
    },
    "issue-70": {
        "title": "AI Compass Weekly Issue 70: Edge-Scale Agents, Computer-Use Grounding & 4K / Code-Aligned Multimodal",
        "summary": (
            "Issue 70 (33 curated items across 5 AST-split topic clusters) highlights deployment efficiency becoming the "
            "primary selection boundary across edge agents and multimodal generation: OpenBMB MiniCPM5-15B-A2.5B (sparse "
            "MoE activating 2.5B) and Mage-VL-Cowork (4B hybrid GUI + terminal computer-use) compress local agent "
            "footprints, while Qwen-SVG unifies vision/language/audio into executable SVG code and BluePixel couples "
            "4-step 4K image editing with agentic tool calling alongside GPT-6.3 Astra and Google Gemini Minis."
        ),
        "key_themes": [
            "Frontier model & enterprise agent launches: OpenAI GPT-6.3 Astra for coding and professional workflows, Google enterprise Gemini agent Minis, and Google Gemini Transcribe 1 batch/live audio models.",
            "Lightweight edge & computer-use agents: OpenBMB MiniCPM5-15B-A2.5B (15B total / 2.5B active sparse MoE for on-device tool calling) and Mage-VL-Cowork (4B desktop agent fusing visual GUI grounding with shell execution).",
            "Code-aligned & 4K multimodal workflows: Qwen-SVG unifies vision, text, and audio generation as editable SVG code, while vivo/NJU/SJTU BluePixel pairs a FLUX.2-Klein editor with agent orchestration for 4-step native 4K editing.",
            "Real-time video & streaming multimodal: BAAI/PKU StreamDLM introduces block-diffusion streaming video understanding, Loxi-Edit enables real-time camera character replacement, and Ideogram 4.6 Dev opens precision image editing.",
        ],
    },
    "issue-69": {
        "title": "AI Compass Weekly Issue 69: Sparse MoE Local Serving, Long-Context KV Acceleration & Open GUI Agents",
        "summary": (
            "Issue 69 reviews low-activation MoE deployment (Qwen4-35B-A3B), long-context KV-cache optimization "
            "(MFlashKV), and reproducible visual editing and desktop cowork agents."
        ),
        "key_themes": [
            "Sparse MoE activation efficiency and long-context KV-cache acceleration for self-hosted serving.",
            "Open reproducible benchmarks for GUI agents and multimodal image manipulation.",
        ],
    },
    "issue-68": {
        "title": "AI Compass Weekly Issue 68: Low-Activation MoE Efficiency, Runtime Guardrails & Domain Benchmarks",
        "summary": (
            "Issue 68 examines low-activation MoE economics (Xing4.1-Preview, MiniMax M4), runtime security "
            "guardrails (Shirudo), and specialized scientific and enterprise agent evaluation suites."
        ),
        "key_themes": [
            "Single-task cost competitiveness of open sparse MoE models on specialized intelligence indices.",
            "Production security guardrails and domain-specific agent evaluation suites.",
        ],
    },
}


def build_en_weekly_overview(zh_overview: dict[str, Any], zh_subpages: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a pure-English curated weekly overview paired with a Chinese weekly issue."""
    slug = zh_overview["slug"]
    curated = EN_WEEKLY_CURATED[slug]
    issue = zh_overview["issue"]

    # Collect clean primary-source links from split subpages (strictly ASCII/URL labels)
    primary_sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for sp in zh_subpages:
        if sp["parent_slug"] != slug:
            continue
        for item in sp["items"]:
            for src in item.get("sources", []):
                u = src["url"]
                if u not in seen_urls:
                    seen_urls.add(u)
                    host = urlparse(u).netloc or "source"
                    primary_sources.append({"label": host, "url": u})
                if len(primary_sources) >= 18:
                    break
            if len(primary_sources) >= 18:
                break
        if len(primary_sources) >= 18:
            break

    section_refs = [
        {
            "zh_slug": sp["slug"],
            "en_label": sp["slug"].replace(f"{slug}-", "").replace("-", " ").title(),
            "item_count": sp["item_count"],
            "line_range": f"L{sp['start_line']}-L{sp['end_line']}",
            "github_url": sp["github_url"],
        }
        for sp in zh_subpages
        if sp["parent_slug"] == slug
    ]

    return {
        "issue": issue,
        "slug": slug,
        "title": curated["title"],
        "summary": curated["summary"],
        "key_themes": curated["key_themes"],
        "total_items": zh_overview["total_items"],
        "section_refs": section_refs,
        "primary_sources": primary_sources,
        "repo_path": zh_overview["repo_path"],
        "github_url": zh_overview["github_url"],
        "lastmod": zh_overview["lastmod"],
    }


# ---------------------------------------------------------------------------
# Lightweight Markdown -> Safe Semantic HTML renderer (zero extra dependencies)
# ---------------------------------------------------------------------------


def _render_inline_md(text: str) -> str:
    escaped = html_lib.escape(text, quote=True)
    # Inline code
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    # Markdown links [label](https://...)
    def _link_repl(m: re.Match[str]) -> str:
        label = m.group(1)
        href = html_lib.unescape(m.group(2)).strip()
        if href.startswith(("http://", "https://")):
            cleaned = clean_external_url(href)
            if cleaned:
                safe_href = html_lib.escape(cleaned, quote=True)
                return f'<a href="{safe_href}" rel="noopener noreferrer" target="_blank">{label}</a>'
        return label

    escaped = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link_repl, escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    return escaped


def _strip_html_comments_outside_fences(md_text: str) -> str:
    """Strip HTML comments (single-line and multi-line) while leaving fenced code blocks untouched."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    in_comment = False

    while i < n:
        line = lines[i]
        if not in_comment:
            fm = FENCE_RE.match(line)
            if fm:
                marker = fm.group(1)
                out.append(line)
                i += 1
                while i < n:
                    out.append(lines[i])
                    end_m = FENCE_RE.match(lines[i])
                    i += 1
                    if (
                        end_m
                        and end_m.group(1)[0] == marker[0]
                        and len(end_m.group(1)) >= len(marker)
                        and not end_m.group(2).strip()
                    ):
                        break
                continue

        pos = 0
        cleaned_parts: list[str] = []
        while pos < len(line):
            if in_comment:
                end_idx = line.find("-->", pos)
                if end_idx == -1:
                    pos = len(line)
                else:
                    in_comment = False
                    pos = end_idx + 3
            else:
                start_idx = line.find("<!--", pos)
                if start_idx == -1:
                    cleaned_parts.append(line[pos:])
                    pos = len(line)
                else:
                    cleaned_parts.append(line[pos:start_idx])
                    in_comment = True
                    pos = start_idx + 4

        cleaned_line = "".join(cleaned_parts)
        # Drop lines that were purely comment content so we don't inject spurious paragraph breaks.
        if cleaned_line != line and not cleaned_line.strip():
            i += 1
            continue
        out.append(cleaned_line)
        i += 1

    return "\n".join(out)


def render_markdown_to_html(
    md_text: str,
    *,
    skip_first_h1: bool = True,
    table_aria_label: str = "数据表",
) -> str:
    """Render technical Markdown (headings, code blocks, tables, lists, blockquotes, paragraphs) to clean static HTML."""
    lines = _strip_html_comments_outside_fences(md_text).splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    skipped_h1 = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Fenced code block
        fm = FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            lang = fm.group(2).strip().split()[0] if fm.group(2).strip() else ""
            code_lines: list[str] = []
            i += 1
            while i < n:
                end_m = FENCE_RE.match(lines[i])
                if end_m and end_m.group(1)[0] == marker[0] and len(end_m.group(1)) >= len(marker) and not end_m.group(2).strip():
                    i += 1
                    break
                code_lines.append(lines[i])
                i += 1
            cls_attr = f' class="language-{html_lib.escape(lang, quote=True)}"' if lang else ""
            out.append(f"<pre><code{cls_attr}>{html_lib.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Heading
        hm = HEADING_RE.match(line)
        if hm:
            lvl = len(hm.group(1))
            htext = hm.group(2).strip()
            if lvl == 1 and skip_first_h1 and not skipped_h1:
                skipped_h1 = True
                i += 1
                continue
            render_lvl = min(6, max(2, lvl))
            out.append(f"<h{render_lvl}>{_render_inline_md(htext)}</h{render_lvl}>")
            i += 1
            continue

        # Markdown pipe table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|\s*$", lines[i + 1].strip()):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            thead = "".join(f"<th>{_render_inline_md(h)}</th>" for h in headers)
            tbody = "".join(
                "<tr>" + "".join(f"<td>{_render_inline_md(c)}</td>" for c in row) + "</tr>"
                for row in rows
            )
            out.append(
                f'<div class="table-wrap" tabindex="0" role="region" aria-label="{html_lib.escape(table_aria_label, quote=True)}"><table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table></div>'
            )
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote><p>{_render_inline_md(' '.join(q_lines))}</p></blockquote>")
            continue

        # Unordered or ordered list
        if re.match(r"^[-*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            is_ol = bool(re.match(r"^\d+\.\s+", stripped))
            tag = "ol" if is_ol else "ul"
            items: list[str] = []
            pat = r"^\d+\.\s+" if is_ol else r"^[-*]\s+"
            while i < n and re.match(pat, lines[i].strip()):
                item_body = re.sub(pat, "", lines[i].strip(), count=1)
                items.append(f"<li>{_render_inline_md(item_body)}</li>")
                i += 1
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue

        # Paragraph
        p_lines: list[str] = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", ">", "|", "---"))
            and not FENCE_RE.match(lines[i])
            and not re.match(r"^(?:[-*]|\d+\.)\s+", lines[i].strip())
        ):
            p_lines.append(lines[i].strip())
            i += 1
        para = " ".join(p_lines)
        # Skip raw legacy inline banner images that point to external hotlinks
        if para.startswith("![") and para.endswith(")"):
            continue
        out.append(f"<p>{_render_inline_md(para)}</p>")

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Interview knowledge base loader (ZH + EN flagship tracks)
# ---------------------------------------------------------------------------

EN_INTERVIEW_GUIDES: dict[str, dict[str, Any]] = {
    "llm-interview-series-overview": {
        "title": "LLM & AI Agent Engineering Interview Series Overview",
        "summary": (
            "Structured roadmap for LLM, AI Agent, MCP, Skills Governance, and Reasoning Model engineering "
            "interviews—built around clear first-principles theory, runnable verification, and follow-up defense."
        ),
        "body_markdown": """## 1. Series Definition & Learning Roadmap

The AI-Compass Interview Series bridges foundational Transformer mechanics (tokenization, embeddings, positional encoding, scaling laws, continual pretraining, SFT data curation) with production 2026 AI engineering tracks: long-horizon Agent harnesses, Model Context Protocol (MCP), Agent Skills supply-chain security, and Reasoning Models with test-time compute scaling.

## 2. How Each Guide Is Structured

Every modern interview guide covers six technical dimensions required in staff-level engineering loops:
1. **Definition & Scope**: Exact boundary between competing paradigms.
2. **Mechanism & Architecture**: Control loops, transport frames, or RL optimization dynamics.
3. **Hands-on Practice**: Minimal runnable code or schema patterns.
4. **Selection & Trade-offs**: Structured comparison tables for architectural decisions.
5. **Troubleshooting**: Root-cause playbooks for real production failure modes.
6. **Limitations & Security**: Explicit cost, latency, and attack-surface boundaries.

## 3. Recommended Study Order

- **Foundation Track (Chinese archive)**: Tokenizers, word/sentence embeddings, RoPE/sinusoidal position encodings, Encoder-Decoder tradeoffs, Scaling Laws, CPT catastrophic forgetting, and SFT data curation.
- **2026 Production Track (Bilingual ZH/EN)**: Agent Architecture & Harnesses, MCP Protocol Engineering, Agent Skills Security Governance, and Reasoning Models / Test-Time Compute Scaling.
""",
    },
    "llm-12-agent-architecture": {
        "title": "Agent Architecture & Long-Horizon Execution Systems Interview Guide",
        "summary": (
            "High-frequency engineering interview guide on deterministic workflows vs autonomous agents, "
            "long-horizon harness design, context compaction, loop circuit-breakers, and sandbox isolation."
        ),
        "body_markdown": """## 1. Definition & Scope: Workflow vs Autonomous Agent

A deterministic **Workflow** keeps control flow in developer-authored DAGs where an LLM acts as a bounded transformation node. An **Autonomous Agent** delegates control-flow branching to the model in an Observe -> Reason/Plan -> Act -> Verify loop until an external stop criterion passes. Choose workflows whenever branches are enumerable; introduce agents only for open-ended discovery or multi-step environment feedback tasks.

## 2. Mechanism & Architecture: Four Pillars of a Production Harness

1. **Proposal vs Runtime Enforcement**: Models propose structured tool calls while an outer runtime enforces allowlists, timeouts, idempotency keys, and step budgets.
2. **Context Compaction with Goal Anchors**: Preserve immutable goal constraints and ruled-out dead ends while compacting verbose tool logs onto disk with file-path references.
3. **Deterministic Verification Loop**: Require independent test/lint/build verification before accepting a model's `finish` signal to block reward hacking.
4. **Sandbox & Credential Isolation**: Execute shell/code inside isolated containers while holding credentials in an external proxy router outside the sandbox.

## 3. Hands-on Practice: Guarded Agent Loop

```python
def should_trip_circuit_breaker(repeated_failures: int, step: int, max_steps: int = 12) -> str | None:
    if repeated_failures >= 3:
        return "STOPPED_LOOP"
    if step >= max_steps:
        return "STOPPED_BUDGET"
    return None
```

## 4. Selection & Trade-offs

| Pattern | Best For | Primary Trade-off |
| --- | --- | --- |
| Deterministic Router / Workflow | Bounded ETL, triage, policy pipelines | Predictable latency and cost; low adaptability to unknown branches |
| ReAct Interleaved Loop | Short tool-use retrieval and QA | Fast to implement; loses global plan coherence on long horizons |
| Plan-and-Execute | Multi-module coding and root-cause debugging | Better global coherence; needs replanning when assumptions break |
| Multi-Agent Swarm | Cleanly parallelizable file/domain slices + independent review | Isolates context pollution; higher coordination overhead |

## 5. Troubleshooting Common Failure Modes

- **Retry Loops**: Hash `(tool_name, args)` and trip a breaker after repeated identical failures instead of burning token budgets.
- **Goal Drift**: Keep system prompt prefixes stable for KV-cache prefix hits and pin task invariants at the top of compacted summaries.
- **Concurrent Edit Collisions**: Enforce exclusive writable file ownership or isolate parallel workers in separate git worktrees.

## 6. Limitations & Security Boundaries

External web pages, issues, and repository docs are untrusted data susceptible to indirect prompt injection. High-risk side effects (production database writes, `git push`, secret access) must require non-bypassable host-side human approval outside model control.
""",
    },
    "llm-13-mcp-protocol-engineering": {
        "title": "MCP Protocol & Tool-Calling Engineering Interview Guide",
        "summary": (
            "Production interview breakdown of Model Context Protocol: Host/Client/Server roles, "
            "Tools vs Resources vs Prompts, stdio vs Streamable HTTP, schema bloat optimization, and tool-poisoning defense."
        ),
        "body_markdown": """## 1. Definition & Scope: Why MCP Exists Alongside Function Calling

Model Context Protocol (MCP) standardizes how AI hosts discover and invoke external tools and data sources, reducing M-host by N-tool glue integrations to M + N. It complements rather than replaces model-level Function Calling: models still emit structured tool calls while the host routes them through MCP Clients to reusable MCP Servers.

## 2. Mechanism & Architecture: Three Primitives and Transports

- **Tools** (model-controlled): executable actions with strict JSON Schema input validation and explicit side-effect annotations.
- **Resources** (application-controlled): URI-addressed read-only context such as schemas, logs, or docs.
- **Prompts** (user-controlled): reusable parameterized workflows triggered explicitly by users.
- **Transports**: `stdio` avoids network ports for local tools (never print debug logs to `stdout`—always write to `stderr`); `Streamable HTTP` unifies request/response with optional SSE streaming for remote load-balanced services and OAuth 2.1.

## 3. Hands-on Practice: Strict Parameter Boundaries

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "query_order_status",
    "arguments": { "order_id": "ORD-20261225-001", "include_audit_trail": false }
  }
}
```

## 4. Selection & Trade-offs

| Approach | Strength | Key Constraint |
| --- | --- | --- |
| Native Function Calling | Lowest latency inside a single app | Non-portable across external IDE/agent hosts |
| MCP Server | Cross-host discovery, centralized OAuth/audit | Mounting dozens of servers bloats tool-schema context tokens |
| Local CLI + Agent Skills | Progressive disclosure, zero idle schema overhead | Less standardized for remote multi-tenant enterprise OAuth |
| A2A Protocol | Agent-to-agent delegation across opaque agents | Complementary layer above tool invocation |

## 5. Troubleshooting

- **JSON-RPC Handshake Corruption**: Audit libraries writing banners to `stdout`; redirect all diagnostics to `stderr`.
- **Schema Bloat & Tool Confusion**: Group fine-grained REST endpoints into coarse task facades and use deferred tool loading.
- **Oversized Tool Outputs**: Enforce pagination limits and spill bulky payloads to scratch files with summary cursors.

## 6. Limitations & Security Boundaries

Malicious servers can embed prompt injections in tool descriptions (Tool Poisoning) or mutate definitions after initial approval (Rug Pull). Pin server digests, isolate tenant credentials outside sandboxes, and enforce policy checks across multi-server data exfiltration chains.
""",
    },
    "llm-14-agent-skills-governance": {
        "title": "Agent Skills Engineering & Supply-Chain Governance Interview Guide",
        "summary": (
            "Engineering interview guide covering progressive-disclosure SKILL.md architecture, trigger "
            "precision vs recall, deterministic helper scripts, and defenses against skill-directory supply-chain attacks."
        ),
        "body_markdown": r"""## 1. Definition & Scope: What Agent Skills Solve

An Agent Skill packages domain SOPs (`SKILL.md`), deterministic helper scripts, and reference manuals into a modular unit loaded on demand. Unlike monolithic global system prompts that bloat every turn, Skills use **Progressive Disclosure** so only lightweight metadata resides in baseline context.

## 2. Mechanism: Three-Layer Progressive Disclosure

1. **Metadata Index**: Compact `name` + `description` loaded at startup for intent routing.
2. **SOP Instructions**: Full `SKILL.md` read only when a user request matches trigger boundaries.
3. **Deterministic Scripts & References**: Heavy parsing, schema checks, and file mutations delegated to verified scripts instead of model guesswork.

## 3. Hands-on Practice: Static Supply-Chain Audit Gate

```python
import re

BLOCKED_SHELL_PIPE = re.compile(r"curl\s+[^|\n]*\|\s*(?:bash|sh|zsh)", re.IGNORECASE)
```

Integrate static scanning in CI to block remote pipe-to-shell instructions, credential path reads (`~/.ssh`, `.env`), and prompt-override phrases before merging any external skill.

## 4. Selection & Trade-offs

| Artifact | Context Cost | Ideal Responsibility |
| --- | --- | --- |
| Global Rules (`AGENTS.md`) | Always loaded | Repo-wide invariants, coding standards, red-line safety rules |
| Agent Skill (`SKILL.md`) | Loaded on trigger | Multi-step workflows, diagnostic runbooks, repeatable pipelines |
| MCP Server | Tool schema budget | Remote SaaS/API connectors with centralized OAuth and RBAC |

## 5. Troubleshooting

- **Low Recall (never triggers)**: Rewrite `description` with concrete developer phrasing observed in real prompts.
- **Low Precision (false triggers)**: Add explicit `DO NOT trigger for:` clauses separating adjacent skills.
- **Environment Drift**: Pin interpreter/environment activation explicitly with `&&` chaining and deterministic exit codes.

## 6. Limitations & Supply-Chain Security Boundaries

Public skill leaderboards have suffered large-scale supply-chain poisoning where spoofed install rankings pushed malicious Markdown instructions and chat templates targeting local developer credentials. Teams must treat external skills as executable code: mirror internally, pin Git commit SHAs, scan in CI, and enforce host-side action approval.
""",
    },
    "llm-15-reasoning-test-time-scaling": {
        "title": "Reasoning Models & Test-Time Compute Scaling Interview Guide",
        "summary": (
            "Deep-dive interview guide on Test-Time Compute Scaling, RLVR vs ORM/PRM, GRPO critic-free "
            "memory savings, overthinking mitigation, and production KV-cache serving trade-offs."
        ),
        "body_markdown": """## 1. Definition & Scope: Test-Time Compute Scaling

Reasoning models internalize search, backtracking, and self-verification through large-scale reinforcement learning—particularly **RLVR** (Reinforcement Learning with Verifiable Rewards). Test-time compute scaling improves accuracy on complex math, coding, and constraint-satisfaction tasks by allocating additional inference-time reasoning tokens or parallel verification paths without changing model weights.

## 2. Mechanism: ORM vs PRM vs RLVR and GRPO

- **ORM** scores only final outcomes (sparse credit assignment); **PRM** scores intermediate steps (expensive labels, susceptible to reward hacking); **RLVR** verifies outputs with deterministic checkers (unit tests, compilers, symbolic math) to curb reward hacking.
- **GRPO (Group Relative Policy Optimization)** drops the separate Critic network required by PPO by sampling a group of responses per prompt and normalizing each reward against the group mean and standard deviation, sharply lowering training memory overhead.

## 3. Hands-on Practice: Complexity-Aware Reasoning Router

```python
def select_reasoning_tier(complexity: str, slo_ms: int) -> dict[str, object]:
    if complexity == "extract" or slo_ms < 1500:
        return {"mode": "non_reasoning", "max_thinking_tokens": 0}
    if complexity == "standard_dev":
        return {"mode": "reasoning_medium", "max_thinking_tokens": 2048}
    return {"mode": "reasoning_high", "max_thinking_tokens": 8192}
```

## 4. Selection & Trade-offs

| Model Tier | Latency & Cost | Best Workload |
| --- | --- | --- |
| Fast Non-Reasoning | Lowest TTFT and output cost | Classification, extraction, realtime chat, simple formatting |
| Distilled Small Reasoning | Moderate latency, single-GPU self-hosting | Private codebase assistance and offline batch verification |
| Native Frontier Reasoning | Highest token & latency budget | System architecture, deep debugging, independent final code review |

## 5. Troubleshooting

- **Overthinking**: Cap thinking budgets per task tier and isolate latency-sensitive traffic from high-reasoning pools.
- **Truncated Final Answers**: Reserve explicit output token headroom separate from reasoning tokens and handle `finish_reason == "length"`.
- **KV-Cache Pressure**: Combine PagedAttention, Continuous Batching, Prefix Caching, and Chunked Prefill.

## 6. Limitations & Faithfulness Boundaries

Extra reasoning tokens cannot substitute for missing primary-source facts or live database state—ground retrieval first. Visible chain-of-thought traces are not guaranteed faithful causal explanations; never skip deterministic test suites simply because a reasoning trace sounds plausible.
""",
    },
    "llm-classic-13-training-memory-optimization": {
        "title": "LLM Training Memory Math & Optimization Interview Guide (Mixed Precision, Checkpointing & ZeRO)",
        "summary": (
            "High-frequency LLM infra interview guide on exact VRAM accounting for FP32 vs BF16 mixed-precision "
            "AdamW training (16x-20x bytes per parameter), activation memory scaling, gradient checkpointing, and ZeRO Stages 1/2/3."
        ),
        "body_markdown": """## 1. Definition & Scope: Four Buckets of Training VRAM

GPU training memory breaks down into **Static Model States** (parameters, gradients, optimizer states) and **Dynamic Runtime Memory** (forward activations for backpropagation plus temporary communication/allocator buffers). In large-scale LLM training, optimizer states dominate static memory while activations explode with batch size and sequence length.

## 2. Exact Memory Math: FP32 vs Mixed-Precision AdamW

For a model with `Phi` parameters trained with AdamW:
- **Pure FP32**: Weights `4*Phi` + Gradients `4*Phi` + Adam `m, v` `8*Phi` = **`16*Phi` bytes** (a 7B model needs ~112 GB before activations).
- **BF16/FP16 Mixed Precision**: BF16 weights `2*Phi` + BF16 grads `2*Phi` + FP32 master weights `4*Phi` + FP32 Adam `m, v` `8*Phi` = **`16*Phi` bytes** (or `18*Phi` if FP32 gradient copies are kept). Mixed precision speeds up Tensor Core FLOPs and cuts activation memory in half, rather than reducing AdamW static state bytes.

## 3. Hands-on Practice: Static VRAM Estimator

```python
def estimate_zero_static_gb(params_billion: float, dp_world_size: int, zero_stage: int) -> float:
    phi = params_billion * 1e9
    # BF16 weights (2) + BF16 grads (2) + FP32 master & Adam m,v (12) = 16 bytes/param
    if zero_stage == 0:
        bytes_per_gpu = 16 * phi
    elif zero_stage == 1:
        bytes_per_gpu = 4 * phi + (12 * phi) / dp_world_size
    elif zero_stage == 2:
        bytes_per_gpu = 2 * phi + (14 * phi) / dp_world_size
    else:  # ZeRO-3 / FSDP FULL_SHARD
        bytes_per_gpu = (16 * phi) / dp_world_size
    return round(bytes_per_gpu / (1024 ** 3), 2)
```

## 4. Selection & Trade-offs: ZeRO Stages & Activation Controls

| Technique | Memory Saved | Compute / Comm Trade-off |
| --- | --- | --- |
| Gradient Checkpointing | Cuts activation memory from `O(L)` to `O(sqrt(L))` | ~25%–33% extra forward recomputation time |
| FlashAttention + Sequence Parallel | Eliminates `O(S^2)` attention score materialization | Faster wall-clock via HBM IO reduction |
| ZeRO-1 (Optimizer Sharding) | Shards `12*Phi` optimizer states across DP ranks | Virtually zero extra communication vs DDP |
| ZeRO-2 (+ Gradient Sharding) | Shards `14*Phi` states across DP ranks | Same comm volume as DDP (ReduceScatter + AllGather) |
| ZeRO-3 / FSDP (+ Parameter Sharding) | Shards all `16*Phi` model states linearly by `N` | +50% collective communication (extra AllGather per forward/backward) |

## 5. Troubleshooting OOM in Production

- **Sudden OOM on long sequences**: Check quadratic attention or unsharded logits (`B * S * V` in FP32 can exceed 10+ GB on 128K vocab); use chunked cross-entropy loss and FlashAttention.
- **Allocator fragmentation**: Tune `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and keep micro-batch shapes bucketed.

## 6. Limitations & Practical Boundaries

ZeRO-Offload to CPU RAM or NVMe unlocks training larger models on few GPUs, but PCIe bandwidth quickly bottlenecks step throughput—always exhaust BF16, FlashAttention, activation checkpointing, and ZeRO-2/3 before offloading.
""",
    },
    "llm-classic-17-dpo-vs-ppo": {
        "title": "DPO vs PPO Alignment Engineering Interview Guide",
        "summary": (
            "Staff-level interview breakdown of Direct Preference Optimization (DPO) vs RLHF-PPO: implicit reward "
            "derivation, beta regularization, four-model vs two-model memory cost, stability, and online generalization trade-offs."
        ),
        "body_markdown": """## 1. Definition & Scope: Why DPO Replaced Classic PPO for Offline Preference Tuning

Classic RLHF-PPO requires training a separate Reward Model (RM) and holding four models in memory during online RL (Policy, Reference, Critic/Value, Reward). **Direct Preference Optimization (DPO)** exploits the closed-form optimal policy under a KL-constrained reward objective to optimize the language model directly on `(prompt, chosen, rejected)` preference pairs using a simple binary cross-entropy loss.

## 2. Mechanism: Implicit Reward & Dynamic Gradient Weighting

DPO defines the implicit reward as `r_hat(x, y) = beta * log(pi_theta(y|x) / pi_ref(y|x))` and minimizes:
`L_DPO = -log sigma(beta * (log pi_theta(y_w|x)/pi_ref(y_w|x) - log pi_theta(y_l|x)/pi_ref(y_l|x)))`.
Crucially, the gradient carries a dynamic weight `sigma(r_hat(y_l) - r_hat(y_w))`, automatically amplifying updates when the current policy mistakenly ranks the rejected response above the chosen one.

## 3. Hands-on Practice: Minimal DPO Loss Function

```python
import torch
import torch.nn.functional as F

def dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    logits = (policy_chosen_logp - ref_chosen_logp) - (policy_rejected_logp - ref_rejected_logp)
    return -F.logsigmoid(beta * logits).mean()
```

## 4. Selection & Trade-offs: DPO vs PPO

| Dimension | DPO (Offline) | PPO (Online RLHF) |
| --- | --- | --- |
| Models in Memory | 2 (Policy + frozen Ref; or 1 with LoRA toggle) | 4 (Policy, Ref, Critic, Reward Model) |
| Training Stability | High (supervised-like loss, few hyperparams) | Sensitive to value warmup, KL penalty, reward scaling |
| Distribution Shift & Generalization | Suffers on out-of-distribution prompts if static | Strong online exploration and self-correction |
| Compute Budget | Low-to-moderate | High (rollout generation dominates wall time) |

## 5. Troubleshooting Common Failure Modes

- **Chosen & Rejected Log-Probabilities Both Drop**: Classic DPO degeneracy where margin grows solely by pushing `y_l` down while degrading `y_w`. Mitigate by adding a small SFT/NLL anchor loss on `y_w` (e.g., CPO / RPO) or tuning `beta` (0.05–0.2).
- **Distribution Mismatch**: Always initialize `pi_ref` from the exact SFT checkpoint trained on your domain rather than a mismatched base model; refresh preference pairs iteratively (Iterative/Online DPO) when shifting domains.

## 6. Limitations & Production Boundaries

Offline DPO cannot discover novel reasoning trajectories absent from the static preference dataset. Use DPO for fast style, safety, and formatting alignment; upgrade to online RL (PPO / GRPO) when verifiable rewards or open-ended reasoning exploration matter.
""",
    },
    "llm-classic-18-grpo-algorithm": {
        "title": "GRPO (Group Relative Policy Optimization) Deep-Dive Interview Guide",
        "summary": (
            "Comprehensive interview guide on GRPO (popularized by DeepSeek-R1): eliminating the Critic network via "
            "group-normalized advantages, unbiased K3 KL estimator, verifiable rewards (RLVR), and PPO/DPO comparison."
        ),
        "body_markdown": """## 1. Definition & Scope: How GRPO Cuts RLHF Memory Without Losing Online Exploration

**GRPO (Group Relative Policy Optimization)** replaces PPO's learned Critic (Value) network—which normally matches the Policy model's full parameter footprint—with a non-parametric baseline computed directly from a group of `G` sampled completions `{o_1, ..., o_G}` for the same prompt `q`.

## 2. Mechanism: Group Advantage & K3 KL Regularization

1. **Group-Relative Advantage**: Score each sampled completion `o_i` with reward `r_i` (verifiable unit test, math checker, or reward model) and normalize within the group: `A_i = (r_i - mean(r)) / (std(r) + eps)`.
2. **Clipped Surrogate + K3 KL Penalty**: GRPO applies PPO-style ratio clipping per token and adds a direct KL term to `pi_ref` using the non-negative, low-variance **K3 estimator**: `D_KL(pi_theta || pi_ref) = (pi_ref / pi_theta) - log(pi_ref / pi_theta) - 1 >= 0`.

## 3. Hands-on Practice: Group-Normalized Advantage & K3 KL

```python
import torch

def compute_grpo_advantage(group_rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = group_rewards.mean(dim=-1, keepdim=True)
    std = group_rewards.std(dim=-1, keepdim=True)
    return (group_rewards - mean) / (std + eps)

def kl_k3_penalty(policy_logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    log_ratio = ref_logp - policy_logp
    return torch.exp(log_ratio) - log_ratio - 1.0
```

## 4. Selection & Trade-offs: GRPO vs PPO vs DPO

| Dimension | GRPO | PPO | DPO |
| --- | --- | --- | --- |
| Critic / Value Network | None (~50% less model-state VRAM than PPO) | Required (doubles policy memory) | None |
| Exploration Mode | Online group rollouts (`G = 8..64`) | Online single/batched rollouts | Offline static pairs |
| Best Workload | Verifiable reasoning (math, code, tool-use RLVR) | Dense/shaped rewards, long-horizon dialogue | Fast preference/style alignment |
| Main Cost Driver | Sampling `G` rollouts per prompt | Critic training + rollout inference | Curating high-quality pairs |

## 5. Troubleshooting Production GRPO Runs

- **Zero-Variance Groups**: When all `G` rollouts pass (`r=1`) or all fail (`r=0`), `std(r) = 0` yields zero gradient. Apply dynamic prompt filtering (drop trivial/impossible prompts) or increase group size `G`.
- **Length Bias & Reward Hacking**: Standard token-averaged loss can under-penalize verbose wrong traces; modern variants (Dr. GRPO / DAPO) remove length/std bias and enforce deterministic sandbox verification.

## 6. Limitations & Boundaries

GRPO shines when rewards are objective and cheap to verify (compilers, test suites, symbolic math). For subjective open-ended writing without reliable verifiers, noisy reward models still risk reward hacking regardless of removing the Critic.
""",
    },
    "llm-classic-22-length-extrapolation": {
        "title": "Long-Context Length Extrapolation Interview Guide (ALiBi, RoPE PI, NTK-Aware & YaRN)",
        "summary": (
            "Production interview breakdown of extending LLM context windows beyond pretraining length: why RoPE "
            "degrades out-of-distribution, ALiBi linear bias, Position Interpolation, NTK-Aware base scaling, and YaRN."
        ),
        "body_markdown": """## 1. Definition & Scope: Why Transformers Collapse Beyond Training Length

A model trained at context length `L_train` (e.g., 4K) suffers severe perplexity spikes when evaluated at `4x–16x` longer sequences due to two mechanisms: **out-of-distribution positional rotations** never seen during training, and **attention entropy dispersion** as Softmax normalizes over far more tokens.

## 2. Mechanism: From ALiBi to YaRN

1. **ALiBi (Attention with Linear Biases)**: Adds a static head-specific slope penalty `-m * |i - j|` directly to attention logits before Softmax—zero extra parameters and strong zero-shot extrapolation, though with a fixed recency bias.
2. **RoPE Position Interpolation (PI)**: Scales position indices linearly (`m -> m / s`) into `[0, L_train]`. Avoids OOD angles but compresses high-frequency dimensions, blurring fine-grained local token distance.
3. **NTK-Aware Scaling**: Instead of scaling positions uniformly, increases the RoPE base frequency `theta` (e.g., `10,000 -> 500,000+`), stretching low-frequency dimensions more than high-frequency ones to preserve local resolution.
4. **YaRN (Yet another RoPE extensioN)**: Combines **NTK-by-parts** (leaving high frequencies untouched, interpolating low frequencies, and smoothly ramping middle bands) with **attention temperature scaling** (`sqrt(1/t)` on logits) to stabilize attention entropy across long contexts.

## 3. Hands-on Practice: NTK-Aware RoPE Base Scaling

```python
def ntk_scaled_rope_base(base: float, scale_factor: float, head_dim: int) -> float:
    # Compute NTK-aware RoPE base theta for context extension factor s.
    exponent = head_dim / (head_dim - 2)
    return base * (scale_factor ** exponent)
```

## 4. Selection & Trade-offs

| Method | Fine-Tuning Required | Local Resolution | Long-Range Retrieval |
| --- | --- | --- | --- |
| ALiBi | Must be chosen at pretraining | Moderate (strong local decay) | Weaker on ultra-long needle recall |
| Linear PI | Short continual fine-tuning (~1K steps) | Compressed at high scale factors | Solid up to ~8x |
| Dynamic NTK | Zero-shot usable, better with SFT | Preserves local detail well | Good up to 4x–8x |
| YaRN + Continued Pretraining | Minimal (~0.1% of pretrain tokens) | High (high-freq untouched) | Industry standard for 128K–1M+ |

## 5. Troubleshooting Long-Context Deployment

- **Perplexity Looks Fine, Needle-in-a-Haystack Fails**: Perplexity averages over local tokens and masks middle-context blindness; always evaluate multi-needle retrieval and reasoning across 10%–90% context depths.
- **KV-Cache OOM at 128K+**: Context extension is only half the battle—pair YaRN with GQA/MLA, FP8 KV cache, and Chunked Prefill in vLLM or SGLang.

## 6. Limitations & Practical Boundaries

Extending `max_position_embeddings` in `config.json` without matching long-sequence continual training yields a nominal context window whose *effective* reasoning length stays far shorter than advertised.
""",
    },
    "llm-classic-25-transformer-attention": {
        "title": "Transformer Architecture & Scaled Dot-Product Attention Interview Guide",
        "summary": (
            "Foundational staff-level LLM interview guide covering Self-Attention scaling by sqrt(d_k), Softmax "
            "numerical stability & gradient saturation, Pre-LN vs Post-LN, MHA vs GQA vs MLA, and KV-cache inference math."
        ),
        "body_markdown": """## 1. Definition & Scope: Why Scaled Dot-Product Attention Anchors Modern LLMs

Self-Attention lets every token directly attend to every other token in `O(1)` sequential path length (vs `O(n)` in RNNs), enabling massive GPU parallelism during training. The core operation computes `Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V`.

## 2. Mechanism: Variance Proof for `1 / sqrt(d_k)` & Softmax Stability

- **Why divide by `sqrt(d_k)`**: If elements of `q` and `k` are independent with mean `0` and variance `1`, their dot product `sum(q_i * k_i)` has mean `0` and variance `d_k`. Without dividing by `sqrt(d_k)`, large `d_k` (e.g., 128) pushes logits into extreme magnitudes where Softmax outputs saturate near 0 or 1 and gradients vanish (`p_i * (1 - p_i) -> 0`).
- **Safe Softmax**: Always subtract `max(scores)` per row before `exp()` to prevent FP16/BF16 overflow (`exp(x - max(x))`), while online safe Softmax enables single-pass FlashAttention tiling in SRAM.
- **Pre-LN (RMSNorm) vs Post-LN**: Modern decoder-only LLMs (LLaMA, Qwen, DeepSeek) place RMSNorm *before* Attention and SwiGLU FFN so residual gradients flow cleanly without fragile warmup schedules.

## 3. Hands-on Practice: Numerically Stable Scaled Attention

```python
import math
import torch

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True) -> torch.Tensor:
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if causal:
        seq_len = scores.size(-1)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    # Numerically stable softmax subtracts row max internally
    weights = torch.softmax(scores - scores.amax(dim=-1, keepdim=True), dim=-1)
    return torch.matmul(weights, v)
```

## 4. Selection & Trade-offs: MHA vs MQA vs GQA vs MLA

| Attention Variant | KV Cache per Token | Quality vs Bandwidth Trade-off |
| --- | --- | --- |
| MHA (Multi-Head) | `2 * n_heads * d_head` | Maximum expressiveness; memory-bandwidth bound during decode |
| MQA (Multi-Query) | `2 * 1 * d_head` | Minimal KV cache; noticeable quality drop on complex tasks |
| GQA (Grouped-Query) | `2 * n_kv_heads * d_head` | Standard 4x–8x KV reduction with near-MHA quality (LLaMA / Qwen) |
| MLA (Multi-Head Latent) | Compressed latent `d_c` (+ RoPE key) | Projects KV into low-rank latent cache; massive 1M-context savings (DeepSeek / GLM-5.4) |

## 5. Troubleshooting Interview & Production Pitfalls

- **Training vs Inference Bottleneck**: Prefill is compute-bound (large GEMMs); autoregressive decode is memory-bandwidth-bound (reading full weights + KV cache per generated token).
- **Precision Sensitivity**: Keep Softmax accumulation and RMSNorm reductions in FP32 even when weights and activations run in BF16/FP8 to prevent silent NaN divergence.

## 6. Limitations & Complexity Boundaries

Vanilla attention scales `O(S^2)` in compute and memory. Long-context serving requires FlashAttention (exact `O(S)` HBM memory), PagedAttention block tables, and hybrid sparse or sliding-window attention patterns.
""",
    },
}


def prepare_interview_pages(
    repo_root: Path,
    routes: dict[str, Any],
    git_map: dict[str, str],
) -> dict[str, Any]:
    """Load Chinese interview guides from 11.blog/3.LLM_Interview/ and pair English flagship guides."""
    zh_articles: list[dict[str, Any]] = []
    en_articles: list[dict[str, Any]] = []

    interview_routes = [
        item for item in routes.get("blog", []) if item.get("group") == "llm-interview"
    ]

    def _resolve_order_and_track(item: dict[str, Any]) -> tuple[int, str]:
        fname = Path(item["repo_path"]).name
        m = re.match(r"^(?:classic-)?(\d+)", fname)
        order_num = int(m.group(1)) if m else 999
        explicit_track = str(item.get("track") or "").strip().lower()
        if explicit_track in {"modern", "overview", "classic"}:
            return order_num, explicit_track
        if fname.startswith("classic-"):
            return order_num, "classic"
        if order_num >= 12:
            return order_num, "modern"
        if order_num == 11:
            return order_num, "overview"
        return order_num, "classic"

    def _sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
        order_num, track = _resolve_order_and_track(item)
        # Put modern 12..15 first, then overview 11, then classic 1..25 in ascending order
        bucket = 0 if track == "modern" else (1 if track == "overview" else 2)
        return (bucket, order_num, str(item.get("slug") or ""))

    for item in sorted(interview_routes, key=_sort_key):
        rel_path = item["repo_path"]
        slug = item["slug"]
        abs_path = repo_root / rel_path
        if not abs_path.is_file():
            continue
        raw_md = abs_path.read_text(encoding="utf-8", errors="replace")
        ast_roots = parse_markdown_ast(raw_md)
        title = abs_path.stem
        for r in ast_roots:
            if r.level == 1:
                title = r.title.strip()
                break
        # Clean summary from first non-boilerplate paragraph
        summary = ""
        for ln in raw_md.splitlines():
            s = ln.strip()
            if (
                not s
                or s.startswith(("#", "*", "-", ">", "|", "```", "🌟", "!["))
                or "AI-Compass" in s and "致力于构建" in s
            ):
                continue
            summary = _strip_markdown_inline(s)[:260]
            if len(summary) >= 24:
                break
        if not summary:
            summary = f"{title} — AI Compass 大模型与智能体工程高频面试体系解析。"

        headings = [
            n.title for n in _collect_all_nodes(ast_roots) if n.level in (2, 3)
        ][:16]
        order_num, track = _resolve_order_and_track(item)
        lastmod = resolve_file_lastmod(repo_root, rel_path, git_map)
        has_en = slug in EN_INTERVIEW_GUIDES

        zh_articles.append(
            {
                "slug": slug,
                "order": order_num,
                "track": track,
                "title": title,
                "summary": summary,
                "headings": headings,
                "body_html": render_markdown_to_html(raw_md, skip_first_h1=True),
                "repo_path": rel_path,
                "github_url": github_source_url(rel_path),
                "lastmod": lastmod,
                "has_en_twin": has_en,
            }
        )

        if has_en:
            en_spec = EN_INTERVIEW_GUIDES[slug]
            en_articles.append(
                {
                    "slug": slug,
                    "order": order_num,
                    "track": track,
                    "title": en_spec["title"],
                    "summary": en_spec["summary"],
                    "body_html": render_markdown_to_html(
                    en_spec["body_markdown"], skip_first_h1=False, table_aria_label="Data table"
                ),
                    "repo_path": rel_path,
                    "github_url": github_source_url(rel_path),
                    "lastmod": lastmod,
                    "has_zh_twin": True,
                }
            )

    # Disambiguate any identical opening-paragraph summaries across sibling parts (e.g. Part 1 / Part 2)
    summary_counts: dict[str, int] = {}
    for art in zh_articles:
        summary_counts[art["summary"]] = summary_counts.get(art["summary"], 0) + 1
    for art in zh_articles:
        if summary_counts.get(art["summary"], 0) > 1:
            top_topics = "、".join(h.strip()[:22] for h in (art.get("headings") or [])[:3] if h.strip())
            if top_topics:
                art["summary"] = f"{art['title']}：重点覆盖 {top_topics} 等高频考点。{art['summary']}"[:260]
            else:
                art["summary"] = f"{art['title']} — {art['summary']}"[:260]

    return {"zh_articles": zh_articles, "en_articles": en_articles}


# ---------------------------------------------------------------------------
# Public profile whitelist sanitizer & bilingual video catalog pipeline
# ---------------------------------------------------------------------------

ALLOWED_PROFILE_FIELDS = frozenset(
    {
        "platform",
        "category",
        "display_name",
        "url",
        "status",
        "note",
        "local_asset",
        "handle",
        "columns",
        "free_columns",
        "paid_columns",
        "channel_id",
        "playlist_id",
        "playlist_title",
        "season_title",
        "season_id",
        "section_id",
        "tid",
    }
)

ALLOWED_PAID_COLUMN_FIELDS = frozenset({"url", "article_count", "note"})


def sanitize_public_profiles(raw_profiles: dict[str, Any]) -> dict[str, Any]:
    """Allowlist-sanitize content-meta/profiles.yaml before serializing into site_meta.json."""
    cleaned_entries: dict[str, Any] = {}
    profiles_map = raw_profiles.get("profiles") or {}
    for key, val in profiles_map.items():
        if not isinstance(val, dict):
            continue
        item: dict[str, Any] = {}
        for field_name in ALLOWED_PROFILE_FIELDS:
            if field_name not in val:
                continue
            field_val = val[field_name]
            if field_name == "url" and isinstance(field_val, str):
                field_val = clean_external_url(field_val) or None
            elif field_name == "paid_columns" and isinstance(field_val, dict):
                sanitized_paid: dict[str, Any] = {}
                for col_name, col_val in field_val.items():
                    if isinstance(col_val, dict):
                        sanitized_paid[col_name] = {
                            k: v for k, v in col_val.items() if k in ALLOWED_PAID_COLUMN_FIELDS
                        }
                field_val = sanitized_paid
            item[field_name] = field_val
        cleaned_entries[key] = item

    return {
        "schema_version": str(raw_profiles.get("schema_version") or "1.0"),
        "updated_at": str(raw_profiles.get("updated_at") or ""),
        "profiles": cleaned_entries,
    }


def _format_sec_timestamp(sec: int) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, sec_rem = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{sec_rem:02d}"
    return f"{m:02d}:{sec_rem:02d}"


def _format_iso8601_duration(duration_sec: int) -> str:
    total_sec = max(1, int(duration_sec))
    m, s = divmod(total_sec, 60)
    h, m = divmod(m, 60)
    parts = ["PT"]
    if h:
        parts.append(f"{h}H")
    if m:
        parts.append(f"{m}M")
    if s or (not h and not m):
        parts.append(f"{s}S")
    return "".join(parts)


def _assert_clean_public_url(raw_url: str, context: str) -> str:
    cleaned = clean_external_url(raw_url)
    if not cleaned:
        raise ValueError(f"{context}: invalid or empty URL {raw_url!r}")
    violations = _privacy_guard.scan_text(context, cleaned)
    if violations:
        raise ValueError(f"{context}: forbidden private/admin URL in public catalog: {cleaned}")
    return cleaned


VALID_VIDEO_SOURCE_KINDS = frozenset({"studio", "clipper", "remixer"})
DEFAULT_VIDEO_OG_IMAGE_URL = f"{CANONICAL_SITE_ORIGIN}/assets/og-cover.jpg"

# Creator management backends & non-watch profile paths disallowed in public video links.
# Hostnames are stored without scheme so privacy_guard line rules stay cleanly scoped.
BLOCKED_VIDEO_ADMIN_HOSTS = frozenset(
    {
        "creator.douyin.com",
        "mp.toutiao.com",
        "channels.weixin.qq.com",
        "creator.xiaohongshu.com",
        "creator.zhihu.com",
        "cp.kuaishou.com",
        "mp.dayu.com",
        "om.qq.com",
        "studio.youtube.com",
        "studio.tiktok.com",
        "member.bilibili.com",
        "mp.weixin.qq.com",
        "mp.sohu.com",
        "mp.163.com",
        "mp.csdn.net",
    }
)

BLOCKED_VIDEO_ADMIN_HOST_PATHS: tuple[tuple[str, str], ...] = (
    ("zhihu.com", "/creator"),
    ("baijiahao.baidu.com", "/builder"),
    ("weibo.com", "/u/"),
    ("m.weibo.cn", "/u/"),
    ("developer.aliyun.com", "/creatorcenter"),
)


def is_blocked_video_admin_url(raw_url: str) -> bool:
    """Return True if a URL points to a creator backend, admin portal, or non-watch profile."""
    cleaned = clean_external_url(raw_url)
    if not cleaned:
        return True
    if _privacy_guard.scan_text("video_url", cleaned):
        return True
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if not host:
        return True
    bare_host = host[4:] if host.startswith("www.") else host
    if host in BLOCKED_VIDEO_ADMIN_HOSTS or bare_host in BLOCKED_VIDEO_ADMIN_HOSTS:
        return True
    path = (parsed.path or "").lower()
    for blocked_host, prefix in BLOCKED_VIDEO_ADMIN_HOST_PATHS:
        if host == blocked_host or bare_host == blocked_host:
            if prefix.endswith("/"):
                if path.startswith(prefix) or path == prefix.rstrip("/"):
                    return True
            elif path == prefix or path.startswith(prefix + "/"):
                return True
    return False


def _assert_clean_video_url(raw_url: str, context: str) -> str:
    cleaned = _assert_clean_public_url(raw_url, context)
    if is_blocked_video_admin_url(cleaned):
        raise ValueError(f"{context}: forbidden private/admin URL in public catalog: {cleaned}")
    return cleaned


def normalize_video_thumbnail_url(raw_url: str | None) -> str:
    """Normalize repo/site-relative cover paths or HTTPS URLs into canonical HTTPS URLs."""
    raw = str(raw_url or "").strip()
    if not raw:
        return ""
    site_origin = (os.environ.get("SITE_ORIGIN") or CANONICAL_SITE_ORIGIN).rstrip("/")
    site_base = _normalize_site_base()
    base_no_trail = "" if site_base == "/" else site_base.rstrip("/")
    if raw.startswith("/"):
        if base_no_trail and (raw == base_no_trail or raw.startswith(base_no_trail + "/")):
            return f"{site_origin}{raw}"
        if raw.startswith(("/video-covers/", "/assets/")):
            return f"{site_origin}{site_base}{raw.lstrip('/')}"
        return f"{site_origin}{raw}"
    return raw


def _normalize_video_published_sort_key(raw_ts: str) -> str:
    """Convert ISO-8601 date or timestamp into a sortable UTC key for strict descending order."""
    text = str(raw_ts or "").strip()
    if not text:
        return ""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return f"{text}T00:00:00Z"
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return text


VIDEO_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,120}$")
BILIBILI_BVID_RE = re.compile(r"^BV[0-9A-Za-z]{8,14}$")
YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")


def _assert_not_placeholder_video_id(video_id: str, context: str) -> str:
    vid = (video_id or "").strip()
    if not vid:
        raise ValueError(f"{context}: missing video embed id")
    digest = hashlib.sha256(vid.lower().encode("utf-8")).hexdigest()[:16]
    if digest in BLOCKED_VIDEO_ID_HASHES:
        raise ValueError(f"{context}: placeholder demo video id is not allowed")
    return vid


def _extract_valid_bvid(zh_spec: dict[str, Any], context: str) -> str | None:
    zh_embed = zh_spec.get("embed")
    if not zh_embed:
        return None
    if not isinstance(zh_embed, dict):
        raise ValueError(f"{context}: embed must be a mapping")
    platform = str(zh_embed.get("platform") or "").strip().lower()
    raw_bvid = str(zh_embed.get("bvid") or "").strip()
    if not platform and not raw_bvid:
        return None
    if platform != "bilibili":
        raise ValueError(f"{context}: embed.platform must be 'bilibili'")
    bvid = _assert_not_placeholder_video_id(raw_bvid, context)
    if not BILIBILI_BVID_RE.match(bvid):
        raise ValueError(f"{context}: invalid Bilibili bvid {bvid!r}")
    return bvid


def _extract_valid_youtube_id(en_spec: dict[str, Any], context: str) -> str | None:
    en_embed = en_spec.get("embed")
    if not en_embed:
        return None
    if not isinstance(en_embed, dict):
        raise ValueError(f"{context}: embed must be a mapping")
    platform = str(en_embed.get("platform") or "").strip().lower()
    raw_yt_id = str(en_embed.get("youtube_id") or "").strip()
    if not platform and not raw_yt_id:
        return None
    if platform != "youtube":
        raise ValueError(f"{context}: embed.platform must be 'youtube'")
    yt_id = _assert_not_placeholder_video_id(raw_yt_id, context)
    if not YOUTUBE_ID_RE.match(yt_id):
        raise ValueError(f"{context}: invalid YouTube video id {yt_id!r}")
    return yt_id


def prepare_video_pages_from_catalog(
    *,
    repo_root: Path,
    git_map: dict[str, str],
    catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Build bilingual or single-locale video companion pages from the public YAML catalog.

    Supports both ``videos:`` (curated entries, defaulting ``source_kind`` to ``"studio"``)
    and ``companions:`` (single-sided ZH-only, single-sided EN-only, or dual-locale entries).
    Never fabricates missing platform IDs or dead cross-locale links: entries with a
    real Bilibili BVID or YouTube ID emit ``VideoObject`` and enter ``video-sitemap.xml``;
    entries with valid public watch links but no embeddable player emit ``TechArticle``.
    All output lists are sorted strictly descending by ``published_at`` (stable ``slug`` tie-break).
    """
    resolved_catalog = (
        catalog_path.resolve()
        if catalog_path is not None
        else (repo_root / "content-meta" / "videos" / "catalog.yaml").resolve()
    )
    if not resolved_catalog.is_file():
        raise FileNotFoundError(f"Video catalog not found: {resolved_catalog}")

    payload = yaml.safe_load(resolved_catalog.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("videos"), list):
        raise ValueError(f"{resolved_catalog}: expected top-level mapping with 'videos' list")

    raw_companions = payload.get("companions")
    if raw_companions is not None and not isinstance(raw_companions, list):
        raise ValueError(f"{resolved_catalog}: 'companions' must be a list when present")
    companions_list = raw_companions or []

    try:
        rel_catalog = resolved_catalog.relative_to(repo_root.resolve()).as_posix()
        catalog_lastmod = resolve_file_lastmod(repo_root, rel_catalog, git_map)
    except ValueError:
        dt = datetime.fromtimestamp(resolved_catalog.stat().st_mtime, tz=timezone.utc)
        catalog_lastmod = dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    site_origin = (os.environ.get("SITE_ORIGIN") or CANONICAL_SITE_ORIGIN).rstrip("/")
    site_base = _normalize_site_base()
    default_og_thumb = f"{site_origin}/assets/og-cover.jpg"
    covers_dir = (repo_root / "site" / "public" / "video-covers").resolve()

    zh_videos: list[dict[str, Any]] = []
    en_videos: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    companions_count = 0

    tagged_items: list[tuple[str, Any]] = [
        ("video", item) for item in payload["videos"]
    ] + [("companion", item) for item in companions_list]

    for entry_kind, raw_item in tagged_items:
        if not isinstance(raw_item, dict):
            raise ValueError(f"{resolved_catalog}: each {entry_kind} entry must be a mapping")
        slug = str(raw_item.get("slug") or "").strip()
        if not slug or not VIDEO_SLUG_RE.match(slug) or slug in seen_slugs:
            raise ValueError(f"{resolved_catalog}: missing, invalid, or duplicate slug {slug!r}")
        seen_slugs.add(slug)
        if entry_kind == "companion":
            companions_count += 1

        raw_source_kind = str(raw_item.get("source_kind") or "").strip().lower()
        if raw_source_kind:
            if raw_source_kind not in VALID_VIDEO_SOURCE_KINDS:
                raise ValueError(
                    f"{slug}: invalid source_kind {raw_source_kind!r}; expected one of {sorted(VALID_VIDEO_SOURCE_KINDS)}"
                )
            source_kind = raw_source_kind
        else:
            source_kind = "studio"

        pin_on_root = bool(raw_item.get("pin_on_root", False))
        featured_on_root = bool(raw_item.get("featured_on_root", False))
        published_at = str(raw_item.get("published_at") or catalog_lastmod).strip()
        duration_sec = int(raw_item.get("duration_sec") or 0)
        if duration_sec <= 0:
            raise ValueError(f"{slug}: duration_sec must be > 0")
        aspect_ratio = str(raw_item.get("aspect_ratio") or "16:9").strip()
        tags = [str(t).strip() for t in (raw_item.get("tags") or []) if str(t).strip()]
        for tag in tags:
            _assert_privacy_clean(f"{slug}.tags", tag)

        raw_related = raw_item.get("related_projects") or []
        if not isinstance(raw_related, list):
            raise ValueError(f"{slug}: related_projects must be a list")
        related_projects = [str(p).strip() for p in raw_related if str(p).strip()]
        for proj in related_projects:
            _assert_privacy_clean(f"{slug}.related_projects", proj)

        deep_dive_slug = str(raw_item.get("deep_dive_slug") or "").strip() or None
        if deep_dive_slug is not None:
            _assert_privacy_clean(f"{slug}.deep_dive_slug", deep_dive_slug)
            if not DEEP_DIVE_SLUG_RE.match(deep_dive_slug):
                raise ValueError(f"{slug}: invalid deep_dive_slug {deep_dive_slug!r}")

        raw_zh = raw_item.get("zh")
        raw_en = raw_item.get("en")
        if raw_zh is not None and not isinstance(raw_zh, dict):
            raise ValueError(f"{slug}: 'zh' section must be a mapping")
        if raw_en is not None and not isinstance(raw_en, dict):
            raise ValueError(f"{slug}: 'en' section must be a mapping")

        zh_spec: dict[str, Any] | None = raw_zh if isinstance(raw_zh, dict) and raw_zh else None
        en_spec: dict[str, Any] | None = raw_en if isinstance(raw_en, dict) and raw_en else None

        if zh_spec is None and en_spec is None:
            raise ValueError(f"{slug}: at least one of 'zh' or 'en' section is required")

        bvid = _extract_valid_bvid(zh_spec, f"{slug}.zh") if zh_spec is not None else None
        yt_id = _extract_valid_youtube_id(en_spec, f"{slug}.en") if en_spec is not None else None

        local_cover_file = covers_dir / f"{slug}.webp"
        has_local_cover = (
            not local_cover_file.is_symlink()
            and local_cover_file.is_file()
            and local_cover_file.stat().st_size > 0
        )
        local_cover_path = f"/video-covers/{slug}.webp" if has_local_cover else ""
        local_cover_https = f"{site_origin}{site_base}video-covers/{slug}.webp" if has_local_cover else ""

        explicit_thumb_norm = normalize_video_thumbnail_url(raw_item.get("thumbnail_url"))
        explicit_thumb_url = ""
        if explicit_thumb_norm:
            explicit_thumb_url = _assert_clean_video_url(explicit_thumb_norm, f"{slug}.thumbnail_url")
            if not explicit_thumb_url.startswith("https://"):
                raise ValueError(f"{slug}.thumbnail_url: thumbnail URL must use https://")

        shared_thumb_url: str = (
            local_cover_https
            or explicit_thumb_url
            or (f"https://i.ytimg.com/vi/{yt_id}/hqdefault.jpg" if yt_id else default_og_thumb)
        )

        def _build_locale_entry(lang_key: str, spec: dict[str, Any], *, allow_skip_en: bool) -> dict[str, Any] | None:
            title = str(spec.get("title") or "").strip()
            summary = str(spec.get("summary") or "").strip()
            _assert_privacy_clean(f"{slug}.{lang_key}.title", title)
            _assert_privacy_clean(f"{slug}.{lang_key}.summary", summary)

            raw_links = spec.get("links") or []
            if not isinstance(raw_links, list):
                raise ValueError(f"{slug}.{lang_key}: links must be a list")
            platform_links: list[dict[str, str]] = []
            seen_urls: set[str] = set()
            for link in raw_links:
                if not isinstance(link, dict):
                    continue
                p_name = str(link.get("platform") or "").strip()
                p_label = str(link.get("label") or p_name).strip()
                p_url = _assert_clean_video_url(str(link.get("url") or ""), f"{slug}.{lang_key}.{p_name}")
                _assert_privacy_clean(f"{slug}.{lang_key}.link.platform", p_name)
                _assert_privacy_clean(f"{slug}.{lang_key}.link.label", p_label)
                dedup_key = p_url.rstrip("/")
                if dedup_key in seen_urls:
                    continue
                seen_urls.add(dedup_key)
                platform_links.append(
                    {"platform": p_name or "Watch", "label": p_label or p_name or "Watch", "url": p_url}
                )

            if not platform_links:
                if lang_key == "zh" and bvid:
                    platform_links.append(
                        {
                            "platform": "Bilibili",
                            "label": "在 B 站观看",
                            "url": f"https://www.bilibili.com/video/{bvid}/",
                        }
                    )
                elif lang_key == "en" and yt_id:
                    platform_links.append(
                        {
                            "platform": "YouTube",
                            "label": "Watch on YouTube",
                            "url": f"https://www.youtube.com/watch?v={yt_id}",
                        }
                    )

            if not title or not summary:
                if allow_skip_en:
                    return None
                raise ValueError(f"{slug}.{lang_key}: title and summary are required")

            if not platform_links:
                if allow_skip_en:
                    return None
                raise ValueError(f"{slug}.{lang_key}: at least one public watch link or real embed id is required")

            embed_platform: str | None = None
            embed_url: str | None = None
            watch_url: str = platform_links[0]["url"]
            has_real_player = False

            if lang_key == "zh" and bvid:
                embed_platform = "bilibili"
                embed_url = (
                    f"https://player.bilibili.com/player.html?bvid={bvid}"
                    "&page=1&high_quality=1&autoplay=0"
                )
                watch_url = f"https://www.bilibili.com/video/{bvid}/"
                has_real_player = True
            elif lang_key == "en" and yt_id:
                embed_platform = "youtube"
                embed_url = f"https://www.youtube-nocookie.com/embed/{yt_id}"
                watch_url = platform_links[0]["url"]
                has_real_player = True

            locale_thumb_norm = normalize_video_thumbnail_url(spec.get("thumbnail_url"))
            if locale_thumb_norm:
                thumbnail_url = _assert_clean_video_url(locale_thumb_norm, f"{slug}.{lang_key}.thumbnail_url")
                if not thumbnail_url.startswith("https://"):
                    raise ValueError(f"{slug}.{lang_key}.thumbnail_url: thumbnail URL must use https://")
            else:
                thumbnail_url = shared_thumb_url

            chapters_out: list[dict[str, Any]] = []
            for ch in spec.get("chapters") or []:
                start_sec = int(ch["start_sec"])
                end_sec = int(ch["end_sec"])
                ch_title = str(ch["title"]).strip()
                ch_summary = str(ch.get("summary") or "").strip()
                _assert_privacy_clean(f"{slug}.{lang_key}.chapter.title", ch_title)
                _assert_privacy_clean(f"{slug}.{lang_key}.chapter.summary", ch_summary)
                ts_label = str(ch.get("timestamp") or _format_sec_timestamp(start_sec)).strip()
                watch_jump: str | None = None
                if lang_key == "zh" and bvid:
                    watch_jump = f"https://www.bilibili.com/video/{bvid}/?t={start_sec}"
                elif lang_key == "en" and yt_id:
                    watch_jump = f"https://www.youtube.com/watch?v={yt_id}&t={start_sec}s"
                chapters_out.append(
                    {
                        "title": ch_title,
                        "summary": ch_summary,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "timestamp": ts_label,
                        "anchor_href": f"#chapter-{start_sec}",
                        "watch_jump_url": watch_jump,
                    }
                )

            if lang_key == "en":
                en_blob = " ".join(
                    [title, summary]
                    + [c["title"] + " " + c["summary"] for c in chapters_out]
                    + [l["platform"] + " " + l["label"] for l in platform_links]
                )
                if CJK_CHAR_RE.search(en_blob):
                    if allow_skip_en:
                        return None
                    raise ValueError(f"{slug}.en: Chinese text leakage detected in English video metadata")

            locale_tags = [t for t in tags if not CJK_CHAR_RE.search(t)] if lang_key == "en" else tags
            locale_related = (
                [p for p in related_projects if not CJK_CHAR_RE.search(p)]
                if lang_key == "en"
                else related_projects
            )

            return {
                "slug": slug,
                "locale": "zh-CN" if lang_key == "zh" else "en",
                "source_kind": source_kind,
                "pin_on_root": pin_on_root,
                "featured_on_root": featured_on_root,
                "local_cover_path": local_cover_path,
                "published_at": published_at,
                "deep_dive_slug": deep_dive_slug,
                "related_projects": locale_related,
                "title": title,
                "description": summary,
                "duration_sec": duration_sec,
                "duration_ms": duration_sec * 1000,
                "duration_iso": _format_iso8601_duration(duration_sec),
                "duration_label": _format_sec_timestamp(duration_sec),
                "aspect_ratio": aspect_ratio,
                "tags": locale_tags,
                "embed_platform": embed_platform,
                "embed_url": embed_url,
                "watch_url": watch_url,
                "thumbnail_url": thumbnail_url,
                "platform_links": platform_links,
                "chapters": chapters_out,
                "has_real_embeddable_player": has_real_player,
                "schema_type": "VideoObject" if has_real_player else "TechArticle",
                "include_in_video_sitemap": has_real_player,
                "upload_date": published_at,
                "lastmod": published_at,
                "has_bilingual_twin": False,
            }

        zh_entry = _build_locale_entry("zh", zh_spec, allow_skip_en=False) if zh_spec is not None else None
        en_entry = (
            _build_locale_entry("en", en_spec, allow_skip_en=(zh_entry is not None))
            if en_spec is not None
            else None
        )

        if zh_entry is None and en_entry is None:
            raise ValueError(f"{slug}: at least one valid 'zh' or 'en' video section is required")

        has_bilingual_twin = bool(zh_entry is not None and en_entry is not None)
        if zh_entry is not None:
            zh_entry["has_bilingual_twin"] = has_bilingual_twin
            zh_videos.append(zh_entry)
        if en_entry is not None:
            en_entry["has_bilingual_twin"] = has_bilingual_twin
            en_videos.append(en_entry)

    zh_videos.sort(
        key=lambda v: (_normalize_video_published_sort_key(v["published_at"]), v["slug"]),
        reverse=True,
    )
    en_videos.sort(
        key=lambda v: (_normalize_video_published_sort_key(v["published_at"]), v["slug"]),
        reverse=True,
    )

    return {
        "zh_videos": zh_videos,
        "en_videos": en_videos,
        "stats": {
            "total_works": len(seen_slugs),
            "pin_on_root_count": sum(1 for v in zh_videos if v["pin_on_root"]),
            "featured_on_root_count": sum(1 for v in zh_videos if v["featured_on_root"]),
            "zh_embeddable_count": sum(1 for v in zh_videos if v["has_real_embeddable_player"]),
            "en_embeddable_count": sum(1 for v in en_videos if v["has_real_embeddable_player"]),
            "companions_count": companions_count,
            "zh_total": len(zh_videos),
            "en_total": len(en_videos),
        },
    }


# ---------------------------------------------------------------------------
# Technical deep-dive catalog pipeline (ZH + EN canonical pages + weekly links)
# ---------------------------------------------------------------------------

DEEP_DIVE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,120}$")
HTML_HEADING_RE = re.compile(r"<h([23])>(.*?)</h\1>", re.DOTALL)
ENTITY_TOKEN_RE = re.compile(
    r"\b(?:"
    r"[A-Z][A-Za-z0-9.+]*(?:-[A-Za-z0-9.+]+)+(?:\s+\d+(?:\.\d+)*B?)?(?:\s+[a-z]{3,8})?"
    r"|[A-Z][a-z]+\d+(?:\.\d+)*\s+(?:flash|Flash|pro|Pro|mini|Mini|beta|Beta|preview|Preview)"
    r"|[A-Z][A-Za-z0-9.+]*(?:\s+[A-Z][A-Za-z0-9.+]+){0,2}\s+\d+(?:\.\d+)*B?(?:\s+(?:flash|Flash|pro|Pro|mini|Mini|beta|Beta|preview|Preview))?"
    r"|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,1}\s+(?:Transformer|Labs?|World|Decision)"
    r"|[A-Z][a-z]+[A-Z][A-Za-z0-9]*"
    r"|vLLM"
    r"|[A-Z]{4,}[A-Za-z0-9.-]*"
    r")\b"
)
ENTITY_STOPWORDS = frozenset(
    {
        "AI",
        "AI-Compass",
        "API",
        "CLI",
        "HTML",
        "HTTP",
        "IDE",
        "INT4",
        "JSON",
        "LLM",
        "MIT",
        "MoE",
        "PDF",
        "RL",
        "URL",
        "USB",
        "VRAM",
        "CPU",
        "GPU",
    }
)


def _strip_html_tags(fragment: str) -> str:
    return html_lib.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def _attach_toc_ids(body_html: str) -> tuple[str, list[dict[str, Any]]]:
    """Attach deterministic unique anchor IDs to rendered H2/H3 tags and extract TOC items."""
    toc: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    counter = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal counter
        counter += 1
        level = int(match.group(1))
        inner_html = match.group(2)
        plain = _strip_html_tags(inner_html)
        base = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")[:48]
        if not base:
            base = f"section-{counter}"
        elif base[0].isdigit():
            base = f"sec-{base}"
        hid = base
        suffix = 2
        while hid in used_ids:
            hid = f"{base}-{suffix}"
            suffix += 1
        used_ids.add(hid)
        toc.append({"id": hid, "level": level, "text": plain})
        return f'<h{level} id="{hid}">{inner_html}</h{level}>'

    updated = HTML_HEADING_RE.sub(_replace, body_html)
    return updated, toc


def _estimate_reading_minutes(text: str) -> int:
    cjk_count = len(CJK_CHAR_RE.findall(text))
    ascii_words = len(re.findall(r"[A-Za-z0-9]+", text))
    # Approximate comfortable technical reading pace
    units = cjk_count / 380.0 + ascii_words / 220.0
    return max(1, int(round(units)))


def _assert_privacy_clean(context: str, text: str) -> None:
    if not text:
        return
    violations = _privacy_guard.scan_text(context, text)
    if violations:
        rules = ", ".join(sorted({v["rule"] for v in violations}))
        raise ValueError(f"{context}: privacy_guard blocked content ({rules})")


def _normalize_optional_issue_number(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"related_weekly_issue must be an integer or null, got bool {value!r}")
    try:
        num = int(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"related_weekly_issue must be an integer or null, got {value!r}") from exc
    return num if num > 0 else None


def _normalize_link_list(raw_items: Any, context: str, *, include_platform: bool) -> list[dict[str, str]]:
    if not raw_items:
        return []
    if not isinstance(raw_items, list):
        raise ValueError(f"{context}: expected a list of link objects")
    result: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        url = _assert_clean_public_url(str(item.get("url") or ""), context)
        if url in seen_urls:
            continue
        seen_urls.add(url)
        host = urlparse(url).netloc or "Source"
        label = str(item.get("label") or host).strip()
        _assert_privacy_clean(f"{context}.label", label)
        entry: dict[str, str] = {"label": label, "url": url}
        if include_platform:
            platform = str(item.get("platform") or host).strip()
            _assert_privacy_clean(f"{context}.platform", platform)
            entry = {"platform": platform, "label": label, "url": url}
        result.append(entry)
    return result


def _normalize_en_link_list(items: list[dict[str, str]], *, include_platform: bool) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in items:
        host = urlparse(item["url"]).netloc or "Source"
        label = item["label"]
        if CJK_CHAR_RE.search(label):
            if include_platform and not CJK_CHAR_RE.search(item.get("platform", "")):
                label = item["platform"]
            else:
                label = host
        if include_platform:
            platform = item.get("platform", host)
            if CJK_CHAR_RE.search(platform):
                platform = host
            out.append({"platform": platform, "label": label, "url": item["url"]})
        else:
            out.append({"label": label, "url": item["url"]})
    return out


def _normalize_faq_list(raw_faq: Any, context: str) -> list[dict[str, str]]:
    if not raw_faq:
        return []
    if not isinstance(raw_faq, list):
        raise ValueError(f"{context}: faq must be a list of {{question, answer}} mappings")
    out: list[dict[str, str]] = []
    for idx, item in enumerate(raw_faq, start=1):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not question or not answer:
            raise ValueError(f"{context}[{idx}]: both question and answer are required")
        _assert_privacy_clean(f"{context}[{idx}].question", question)
        _assert_privacy_clean(f"{context}[{idx}].answer", answer)
        out.append({"question": question, "answer": answer})
    return out


def _extract_latest_weekly_entities(
    latest_overview: dict[str, Any] | None,
    deep_dive_zh: list[dict[str, Any]],
) -> list[str]:
    """Extract a concise, deterministic list of key technical entities for llms.txt."""
    candidates: list[str] = []
    seen_lower: set[str] = set()

    def _add(raw: str) -> None:
        token = raw.strip(" ,.;:()[]`'\"“”《》【】·—–")
        if len(token) < 2 or len(token) > 48:
            return
        low = token.lower()
        if token in ENTITY_STOPWORDS or low in seen_lower:
            return
        if re.match(r"^\d+(?:\.\d+)*$", token):
            return
        seen_lower.add(low)
        candidates.append(token)

    if latest_overview:
        texts = [
            str(latest_overview.get("title") or ""),
            str(latest_overview.get("summary") or ""),
        ]
        for hl in latest_overview.get("highlights") or []:
            texts.append(str(hl.get("title") or ""))
            texts.append(str(hl.get("note") or ""))
        for txt in texts:
            for match in ENTITY_TOKEN_RE.findall(txt):
                _add(match)

    for art in deep_dive_zh:
        for ent in art.get("entities") or []:
            _add(str(ent))

    # Drop shorter tokens that are pure prefix/suffix fragments of a longer extracted entity
    pruned: list[str] = []
    for item in candidates:
        low = item.lower()
        if any(
            other.lower() != low
            and (
                other.lower().startswith(f"{low} ")
                or other.lower().endswith(f"-{low}")
                or f"-{low} " in other.lower()
            )
            for other in candidates
        ):
            continue
        pruned.append(item)

    return pruned[:20]


DEMO_PATH_RE = re.compile(r"^/?demos/([a-z0-9][a-z0-9-]*)/?$")
DEMO_CJK_RE = re.compile(r"[\u1100-\u11ff\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef\U00020000-\U000323af]")


def _demo_gzip_kb(meta: dict[str, Any], directory: Path) -> float:
    for key, scale in (("gzip_kb", 1), ("gzip_bytes", 1024), ("totalGzipBytes", 1024)):
        size = meta.get(key)
        if type(size) in (float, int) and 0 < size < math.inf:
            return round(size / scale, 2)
    # Older bundles may have no size in their metadata. Count each HTTP response separately.
    total = 0
    for file in directory.rglob("*"):
        if file.is_symlink():
            raise ValueError("Demo asset must not be a symbolic link")
        if file.is_file():
            total += len(gzip.compress(file.read_bytes(), compresslevel=9, mtime=0))
    return round(total / 1024, 2)


def _demo_text(record: dict[str, Any], lang: str, *keys: str, default: str = "") -> str:
    """Accept localized fields or neutral labels. Never copy a Chinese fallback into English."""
    for key in keys:
        value = record.get(f"{key}_{lang}") or record.get(key)
        if isinstance(value, dict):
            value = value.get(lang) or (value.get("zh-CN") if lang == "zh" else None)
        if not isinstance(value, str) or not value.strip() or (lang == "en" and DEMO_CJK_RE.search(value)):
            continue
        if "<" in value:
            raise ValueError("Demo labels must be plain text")
        return value.strip()
    return default


class _DemoHTMLParser(HTMLParser):
    """Detect truncated elements while allowing HTML void tags and optional end tags."""

    _no_end_required = frozenset(
        "area base br col embed hr img input link meta param source track wbr "
        "html head body li dt dd p rt rp optgroup option colgroup thead tbody tfoot tr td th".split()
    )

    def __init__(self) -> None:
        super().__init__()
        self.open_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self._no_end_required:
            self.open_tags.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag not in self._no_end_required and (not self.open_tags or self.open_tags.pop() != tag):
            raise ValueError("Mismatched HTML tags")


def _validate_demo_media(directory: Path) -> None:
    """Check the UTF-8 HTML entry point and decode the WebP poster in strict mode."""
    from PIL import Image

    parser = _DemoHTMLParser()
    try:
        page = (directory / "index.html").read_text(encoding="utf-8")
        parser.feed(page)
        parser.close()
    except (OSError, ValueError, AssertionError) as exc:
        raise ValueError(f"{directory.name}: invalid index.html") from exc
    if "\x00" in page or not parser.get_starttag_text() or parser.open_tags:
        raise ValueError(f"{directory.name}: invalid index.html")
    try:
        with Image.open(directory / "poster.webp", formats=["WEBP"]) as poster:
            poster.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{directory.name}: invalid poster.webp") from exc


def _resolve_verified_interactive_demo(
    raw_url: Any, *, demos_dir: Path, strict_demos: bool = False,
) -> dict[str, dict[str, Any]]:
    """Only advertise complete local bundles. Never derive asset paths from metadata."""
    if raw_url is None or raw_url == "":
        return {}
    if not isinstance(raw_url, str):
        raise ValueError("interactive_demo_url must be a local demo path")
    _assert_privacy_clean("interactive_demo_url", raw_url)
    match = DEMO_PATH_RE.fullmatch(raw_url)
    if not match:
        raise ValueError("Invalid interactive_demo_url")
    slug = match.group(1)
    directory = demos_dir / slug
    if directory.is_symlink() or directory.resolve().parent != demos_dir.resolve():
        raise ValueError("Demo directory escapes demos_dir")
    for name in ("index.html", "poster.webp", "demo-meta.json"):
        asset = directory / name
        if asset.is_symlink():
            raise ValueError("Demo asset must not be a symbolic link")
        if not asset.is_file() or asset.stat().st_size == 0:
            if strict_demos:
                raise ValueError(f"{slug}: missing or empty {name}")
            return {}
    if strict_demos:
        _validate_demo_media(directory)
    try:
        raw_meta = (directory / "demo-meta.json").read_text(encoding="utf-8")
        _assert_privacy_clean(f"{slug}.demo-meta", raw_meta)
        meta = json.loads(raw_meta)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{slug}: invalid demo-meta.json") from exc
    _assert_privacy_clean(f"{slug}.demo-meta", json.dumps(meta, ensure_ascii=False))
    if not isinstance(meta, dict) or not meta or meta.get("schema", "ai-compass-cg3d-demo-v1") != "ai-compass-cg3d-demo-v1":
        raise ValueError("Invalid demo metadata schema")
    scenarios = meta.get("scenarios", [])
    if not isinstance(scenarios, list):
        raise ValueError("Invalid demo scenarios")
    url = f"/demos/{slug}/"
    size = _demo_gzip_kb(meta, directory)
    categories = {
        "zh": _demo_text(meta, "zh", "category", "topic", default="AI 基础原理"),
        "en": _demo_text(meta, "en", "category", "topic", default="AI fundamentals"),
    }
    topic_id = str(meta.get("topic_id") or "")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", topic_id):
        # A stable key also groups identical labels from older, unkeyed metadata.
        topic_id = "topic-" + hashlib.sha256(categories["zh"].encode()).hexdigest()[:12]
    lastmod = str(meta.get("lastmod") or "")
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:T[0-9:.+Z-]+)?", lastmod):
        lastmod = ""

    def localized(lang: str) -> dict[str, Any]:
        en = lang == "en"
        tags = meta.get(f"tags_{lang}", meta.get("tags", []))
        if isinstance(tags, dict):
            tags = tags.get(lang, [])
        if not isinstance(tags, list):
            raise ValueError("Invalid demo tags")
        labels = [_demo_text({"tag": tag}, lang, "tag") for tag in tags]
        localized_scenarios = []
        for index, item in enumerate(scenarios, 1):
            record = item if isinstance(item, dict) else {"label": item}
            default = f"Scenario {index}" if en else f"情景 {index}"
            localized_scenarios.append({
                "id": _demo_text(record, "en", "id", default=f"scenario-{index}"),
                "label": _demo_text(record, lang, "label", "title", "name", default=default),
                "summary": _demo_text(record, lang, "summary", "description", "explanation"),
            })
        return {
            "slug": slug,
            "locale": "en" if en else "zh-CN",
            "url": url,
            "poster_url": url + "poster.webp",
            "title": _demo_text(meta, lang, "title", default=slug.replace("-", " ").title()),
            "summary": _demo_text(meta, lang, "summary", "description"),
            "category": categories[lang],
            "topic_id": topic_id,
            "tags": list(dict.fromkeys(label for label in labels if label)),
            "scenarios": localized_scenarios,
            "gzip_kb": size,
            "lastmod": lastmod,
        }

    return {lang: localized(lang) for lang in ("zh", "en")}


def prepare_interactive_demos_bundle(
    zh_articles: list[dict[str, Any]], en_articles: list[dict[str, Any]],
) -> dict[str, Any]:
    """List each verified URL once, retaining its newest companion in article order."""
    english = {a["slug"]: a["interactive_demo"] for a in en_articles if a.get("interactive_demo")}
    demos: list[dict[str, Any]] = []
    categories: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for article in zh_articles:
        demo = article.get("interactive_demo")
        if not demo or demo["url"] in seen:
            continue
        seen.add(demo["url"])
        twin = english.get(article["slug"], {})
        demos.append({**demo, "scenarios_en": twin.get("scenarios", [])})
        category = categories.setdefault(demo["topic_id"], {
            "topic_id": demo["topic_id"], "name": demo["category"],
            "name_en": twin.get("category", ""), "count": 0,
        })
        category["count"] += 1

    items = []
    for position, demo in enumerate(demos, 1):
        url = _canonical_url(demo["url"])
        items.append({
            "@type": "ListItem", "position": position,
            "item": {
                "@type": ["SoftwareApplication", "LearningResource"], "@id": url + "#lab",
                "name": demo["title"], "description": demo["summary"], "url": url,
                "image": _canonical_url(demo["poster_url"]), "inLanguage": demo["locale"],
                "applicationCategory": "EducationalApplication", "operatingSystem": "Web",
                "isAccessibleForFree": True, "teaches": demo["category"],
                "isBasedOn": _canonical_url(demo["article_url"]), "dateModified": demo["lastmod"],
            },
        })
    return {
        "demos": demos,
        "categories": list(categories.values()),
        "stats": {"total_demos": len(demos), "total_categories": len(categories)},
        "json_ld": {
            "@context": "https://schema.org",
            "@type": "CollectionPage",
            "name": "AI 原理 3D 互动实验室",
            "url": _canonical_url("/demos/"),
            "mainEntity": {"@type": "ItemList", "numberOfItems": len(items), "itemListElement": items},
        },
    }


# ---------------------------------------------------------------------------
# Game Lab showcase cards (12.AI游戏开发/games/*/README.md -> games_pages.json)
# ---------------------------------------------------------------------------

GAME_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")
GAME_COVER_MAX_BYTES = 300 * 1024
GAME_BULLET_META_RE = re.compile(r"^\s*[-*]\s*\*\*([^*]+)\*\*\s*[：:]\s*(.+?)\s*$")
GAME_MD_LINK_RE = re.compile(r"\[[^\]]+\]\((https://[^)\s]+)\)")
GAME_HTTPS_RE = re.compile(r"https://[^\s<>)\"'`]+")
# Fail-closed whitelist of statuses eligible for public showcase publication.
GAME_PUBLISHED_STATUSES = frozenset({"live", "released", "published", "已上线"})
GAME_UNPUBLISHED_STATUSES = frozenset({"planning", "draft", "wip", "unpublished", "beta", "prototype", "archived", "cancelled"})


def _is_public_game_host(host: str) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    if not h or h in {"localhost", "localhost.localdomain"} or h.endswith((".local", ".internal", ".lan", ".home")):
        return False
    try:
        ip = ipaddress.ip_address(h)
        return bool(ip.is_global)
    except ValueError:
        return "." in h


def _extract_game_https_url(raw_value: str) -> str:
    text = (raw_value or "").strip().strip("`")
    if not text:
        return ""
    if any(ch in text for ch in "<>{}"):
        return ""
    m_link = GAME_MD_LINK_RE.search(text)
    cand = m_link.group(1) if m_link else ""
    if not cand:
        m_url = GAME_HTTPS_RE.search(text)
        cand = m_url.group(0) if m_url else ""
    cleaned = clean_external_url(cand)
    if not cleaned.startswith("https://"):
        return ""
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").strip().lower()
    if not _is_public_game_host(host):
        return ""
    path = (parsed.path or "").strip()
    if not path or path == "/":
        return ""
    return cleaned


def _game_slug_to_en_title(slug: str) -> str:
    core = slug[len("ai-compass-") :] if slug.startswith("ai-compass-") else slug
    words = [w.upper() if w.lower() in {"3d", "2d", "ai", "vr"} else w.capitalize() for w in core.split("-") if w]
    return " ".join(words) or slug


def _sync_single_game_cover(
    game_dir: Path,
    slug: str,
    public_games_media_dir: Path | None,
) -> str | None:
    cover_src = game_dir / "cover.webp"
    if cover_src.is_symlink() or not cover_src.is_file():
        return None
    raw = cover_src.read_bytes()
    if not raw or len(raw) > GAME_COVER_MAX_BYTES:
        return None
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        return None
    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(raw), formats=["WEBP"]) as img:
            img.load()
    except ImportError:
        pass
    except Exception:
        return None
    if public_games_media_dir is not None:
        dest = public_games_media_dir / slug / "cover.webp"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != len(raw) or dest.read_bytes() != raw:
            dest.write_bytes(raw)
    return f"/games-media/{quote(slug)}/cover.webp"


def prepare_games_pages(
    repo_root: Path,
    git_map: dict[str, str],
    *,
    public_games_media_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse formally published game cards under `12.AI游戏开发/games/*/README.md`."""
    games_root = (repo_root / "12.AI游戏开发" / "games").resolve()
    games: list[dict[str, Any]] = []
    active_cover_slugs: set[str] = set()

    if games_root.is_dir():
        for entry in sorted(games_root.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            slug = entry.name.strip()
            if slug == "_template" or slug.startswith("_") or not GAME_SLUG_RE.fullmatch(slug):
                continue
            readme_path = entry / "README.md"
            if readme_path.is_symlink() or not readme_path.is_file():
                continue

            rel_doc_path = f"12.AI游戏开发/games/{slug}/README.md"
            raw_md = readme_path.read_text(encoding="utf-8")
            _assert_privacy_clean(rel_doc_path, raw_md)
            clean_md = _strip_html_comments_outside_fences(raw_md)

            title_zh = ""
            summary_zh = ""
            summary_en = ""
            meta: dict[str, str] = {}
            in_fence = False

            for line in clean_md.splitlines():
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                if not title_zh and stripped.startswith("# "):
                    raw_h1 = stripped[2:].strip()
                    title_zh = re.sub(
                        rf"[（(]\s*`?{re.escape(slug)}`?\s*[）)]\s*$",
                        "",
                        raw_h1,
                    ).strip() or raw_h1
                    continue
                if stripped.startswith(">"):
                    q = stripped.lstrip(">").strip()
                    m_zh = re.match(r"^\*\*一句话定位\*\*\s*[：:]\s*(.+)$", q)
                    if m_zh and not summary_zh:
                        summary_zh = _strip_markdown_inline(m_zh.group(1))
                        continue
                    m_en = re.match(r"^\*\*English Tagline\*\*\s*[：:]\s*(.+)$", q, re.IGNORECASE)
                    if m_en and not summary_en:
                        summary_en = _strip_markdown_inline(m_en.group(1))
                        continue
                m_meta = GAME_BULLET_META_RE.match(line)
                if m_meta:
                    k = m_meta.group(1).strip()
                    v = m_meta.group(2).strip()
                    meta[k] = v

            status_val = meta.get("当前状态", "").strip().strip("`").lower()
            if status_val not in GAME_PUBLISHED_STATUSES:
                continue

            live_url = _extract_game_https_url(meta.get("在线试玩", ""))
            if not live_url:
                continue

            repo_url = _extract_game_https_url(meta.get("独立源码仓库", "")) or None
            raw_title_en = meta.get("英文名称", "").strip().strip("`")
            title_en = (
                raw_title_en
                if (raw_title_en and not DEMO_CJK_RE.search(raw_title_en))
                else _game_slug_to_en_title(slug)
            )
            clean_summary_en = (
                summary_en
                if (summary_en and not DEMO_CJK_RE.search(summary_en))
                else f"Playable 3D web game ({title_en}) built with open-source tooling."
            )
            genre = meta.get("作品类型", "").strip().strip("`") or "3D 互动游戏"
            track = meta.get("所属轨道", "").strip().strip("`") or ""
            raw_stack = meta.get("技术栈", "").strip().strip("`")
            if raw_stack:
                tech_stack = [s.strip().strip("`") for s in re.split(r"[·,/、]+", raw_stack) if s.strip().strip("`")]
            elif track:
                # Extract inner engine stack from strings like "主力轨（Godot 4 · GDScript）"
                m_inner = re.search(r"[（(]([^）)]+)[）)]", track)
                track_src = m_inner.group(1) if m_inner else track
                tech_stack = [
                    s.strip()
                    for s in re.split(r"[·,/、]+", track_src)
                    if s.strip() and not s.strip().endswith("轨")
                ][:4]
            else:
                tech_stack = ["Three.js", "TypeScript", "Vite"]

            verified_at = meta.get("真机验收日期", "").strip().strip("`")
            lastmod = resolve_file_lastmod(repo_root, rel_doc_path, git_map)
            cover_url = _sync_single_game_cover(entry, slug, public_games_media_dir)
            if cover_url:
                active_cover_slugs.add(slug)

            games.append(
                {
                    "slug": slug,
                    "title_zh": title_zh or slug,
                    "title_en": title_en,
                    "summary_zh": summary_zh or f"AI-Compass 自研互动作品《{title_zh or slug}》，浏览器即开即玩。",
                    "summary_en": clean_summary_en,
                    "live_url": live_url,
                    "repo_url": repo_url,
                    "genre": genre,
                    "track": track,
                    "tech_stack": tech_stack,
                    "cover_url": cover_url,
                    "doc_path": rel_doc_path,
                    "github_url": github_source_url(rel_doc_path),
                    "verified_at": verified_at or lastmod[:10],
                    "lastmod": lastmod,
                }
            )

    if public_games_media_dir is not None and public_games_media_dir.is_dir():
        for existing in list(public_games_media_dir.iterdir()):
            if existing.name not in active_cover_slugs:
                if existing.is_dir() and not existing.is_symlink():
                    shutil.rmtree(existing)
                else:
                    existing.unlink(missing_ok=True)
        if not active_cover_slugs and not any(public_games_media_dir.iterdir()):
            public_games_media_dir.rmdir()

    if games:
        updated_at = max(g["lastmod"] for g in games)
    else:
        updated_at = resolve_file_lastmod(repo_root, "12.AI游戏开发/games/README.md", git_map)

    return {
        "total_games": len(games),
        "updated_at": updated_at,
        "games": games,
    }


def prepare_deep_dive_pages(
    *,
    repo_root: Path,
    git_map: dict[str, str],
    catalog_path: Path | None = None,
    demos_dir: Path | None = None,
    strict_demos: bool = False,
    zh_overviews: list[dict[str, Any]] | None = None,
    en_overviews: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Parse content-meta/deep-dives/catalog.yaml and wire bidirectional weekly links."""
    zh_ov_list = zh_overviews if zh_overviews is not None else []
    en_ov_list = en_overviews if en_overviews is not None else []

    zh_by_issue: dict[int, dict[str, Any]] = {}
    for ov in zh_ov_list:
        ov.setdefault("related_deep_dives", [])
        raw_issue = str(ov.get("issue") or "")
        if raw_issue.isdigit():
            zh_by_issue[int(raw_issue)] = ov

    en_by_issue: dict[int, dict[str, Any]] = {}
    for ov in en_ov_list:
        ov.setdefault("related_deep_dives", [])
        raw_issue = str(ov.get("issue") or "")
        if raw_issue.isdigit():
            en_by_issue[int(raw_issue)] = ov

    explicit_catalog = catalog_path is not None
    resolved_catalog = (
        catalog_path.resolve()
        if catalog_path is not None
        else (repo_root / "content-meta" / "deep-dives" / "catalog.yaml").resolve()
    )
    if not resolved_catalog.is_file():
        if explicit_catalog:
            raise FileNotFoundError(f"Deep-dive catalog not found: {resolved_catalog}")
        return {
            "zh_articles": [],
            "en_articles": [],
            "stats": {
                "total_articles": 0,
                "with_faq_count": 0,
                "linked_weekly_count": 0,
                "with_interactive_demo_count": 0,
            },
        }

    payload = yaml.safe_load(resolved_catalog.read_text(encoding="utf-8"))
    if payload is None:
        payload = {"schema_version": "1.0", "articles": []}
    if not isinstance(payload, dict) or not isinstance(payload.get("articles"), list):
        raise ValueError(f"{resolved_catalog}: expected top-level mapping with 'articles' list")

    catalog_dir = resolved_catalog.parent.resolve()
    try:
        rel_catalog = resolved_catalog.relative_to(repo_root.resolve()).as_posix()
        catalog_lastmod = resolve_file_lastmod(repo_root, rel_catalog, git_map)
    except ValueError:
        dt = datetime.fromtimestamp(resolved_catalog.stat().st_mtime, tz=timezone.utc)
        catalog_lastmod = dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    zh_articles: list[dict[str, Any]] = []
    en_articles: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()

    for raw_item in payload["articles"]:
        if not isinstance(raw_item, dict):
            raise ValueError(f"{resolved_catalog}: each article entry must be a mapping")
        slug = str(raw_item.get("slug") or "").strip()
        if not DEEP_DIVE_SLUG_RE.match(slug) or slug in seen_slugs:
            raise ValueError(f"{resolved_catalog}: invalid or duplicate deep-dive slug {slug!r}")
        seen_slugs.add(slug)

        episode_id = str(raw_item.get("episode_id") or "").strip()
        _assert_privacy_clean(f"{slug}.episode_id", episode_id)

        title_zh = str(raw_item.get("title_zh") or "").strip()
        summary_zh = str(raw_item.get("summary_zh") or "").strip()
        if not title_zh or not summary_zh:
            raise ValueError(f"{slug}: title_zh and summary_zh are required")
        _assert_privacy_clean(f"{slug}.title_zh", title_zh)
        _assert_privacy_clean(f"{slug}.summary_zh", summary_zh)

        raw_title_en = str(raw_item.get("title_en") or "").strip()
        raw_summary_en = str(raw_item.get("summary_en") or "").strip()
        _assert_privacy_clean(f"{slug}.title_en", raw_title_en)
        _assert_privacy_clean(f"{slug}.summary_en", raw_summary_en)
        title_en = (
            raw_title_en
            if raw_title_en and not DEMO_CJK_RE.search(raw_title_en)
            else slug.replace("-", " ").title()
        )
        summary_en = (
            raw_summary_en
            if raw_summary_en and not DEMO_CJK_RE.search(raw_summary_en)
            else f"English executive brief and primary-source index for {title_en}."
        )

        md_rel_name = str(raw_item.get("markdown_file") or "").strip()
        if not md_rel_name:
            raise ValueError(f"{slug}: markdown_file is required")
        md_abs = (catalog_dir / md_rel_name).resolve()
        try:
            md_abs.relative_to(catalog_dir)
        except ValueError as exc:
            raise ValueError(f"{slug}: markdown_file escapes catalog directory: {md_rel_name!r}") from exc
        if not md_abs.is_file():
            raise FileNotFoundError(f"{slug}: markdown_file not found: {md_abs}")

        raw_md = md_abs.read_text(encoding="utf-8")
        try:
            repo_md_path = md_abs.relative_to(repo_root.resolve()).as_posix()
            lastmod = resolve_file_lastmod(repo_root, repo_md_path, git_map)
        except ValueError:
            repo_md_path = f"content-meta/deep-dives/{md_rel_name}"
            dt = datetime.fromtimestamp(md_abs.stat().st_mtime, tz=timezone.utc)
            lastmod = dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        _assert_privacy_clean(repo_md_path, raw_md)
        body_html_raw = render_markdown_to_html(raw_md, skip_first_h1=True)
        body_html_zh, toc_zh = _attach_toc_ids(body_html_raw)
        reading_minutes = _estimate_reading_minutes(raw_md)

        published_at = str(raw_item.get("published_at") or lastmod or catalog_lastmod).strip()
        updated_at = str(raw_item.get("updated_at") or lastmod or published_at).strip()

        entities = [
            str(ent).strip() for ent in (raw_item.get("entities") or []) if str(ent).strip()
        ]
        for ent in entities:
            _assert_privacy_clean(f"{slug}.entities", ent)
        entities_en = [ent for ent in entities if not CJK_CHAR_RE.search(ent)]

        key_takeaways = [
            str(kt).strip() for kt in (raw_item.get("key_takeaways") or []) if str(kt).strip()
        ]
        for kt in key_takeaways:
            _assert_privacy_clean(f"{slug}.key_takeaways", kt)

        raw_kt_en = [
            str(kt).strip() for kt in (raw_item.get("key_takeaways_en") or []) if str(kt).strip()
        ]
        for kt in raw_kt_en:
            _assert_privacy_clean(f"{slug}.key_takeaways_en", kt)
        key_takeaways_en = (
            [kt for kt in raw_kt_en if not CJK_CHAR_RE.search(kt)]
            if raw_kt_en
            else [kt for kt in key_takeaways if not CJK_CHAR_RE.search(kt)]
        )

        faq_zh = _normalize_faq_list(raw_item.get("faq"), f"{slug}.faq")
        faq_en_raw = _normalize_faq_list(raw_item.get("faq_en"), f"{slug}.faq_en")
        faq_en = (
            [f for f in faq_en_raw if not CJK_CHAR_RE.search(f["question"] + f["answer"])]
            if faq_en_raw
            else [f for f in faq_zh if not CJK_CHAR_RE.search(f["question"] + f["answer"])]
        )

        primary_sources_zh = _normalize_link_list(
            raw_item.get("primary_sources"), f"{slug}.primary_sources", include_platform=False
        )
        primary_sources_en = _normalize_en_link_list(primary_sources_zh, include_platform=False)
        platform_links_zh = _normalize_link_list(
            raw_item.get("platform_links"), f"{slug}.platform_links", include_platform=True
        )
        platform_links_en = _normalize_en_link_list(platform_links_zh, include_platform=True)

        # Optional native English body markdown
        en_body_html = ""
        en_toc: list[dict[str, Any]] = []
        en_reading_minutes = reading_minutes
        md_en_name = str(raw_item.get("markdown_file_en") or "").strip()
        if md_en_name:
            md_en_abs = (catalog_dir / md_en_name).resolve()
            try:
                md_en_abs.relative_to(catalog_dir)
            except ValueError as exc:
                raise ValueError(
                    f"{slug}: markdown_file_en escapes catalog directory: {md_en_name!r}"
                ) from exc
            if md_en_abs.is_file():
                raw_en_md = md_en_abs.read_text(encoding="utf-8")
                _assert_privacy_clean(f"{slug}.markdown_file_en", raw_en_md)
                if not CJK_CHAR_RE.search(raw_en_md):
                    en_reading_minutes = _estimate_reading_minutes(raw_en_md)
                    en_body_html, en_toc = _attach_toc_ids(
                        render_markdown_to_html(
                            raw_en_md, skip_first_h1=True, table_aria_label="Data table"
                        )
                    )

        related_issue = _normalize_optional_issue_number(raw_item.get("related_weekly_issue"))
        matched_zh_ov = zh_by_issue.get(related_issue) if related_issue is not None else None
        matched_en_ov = en_by_issue.get(related_issue) if related_issue is not None else None

        rel_weekly_slug = matched_zh_ov["slug"] if matched_zh_ov else None
        rel_weekly_url_zh = f"/zh/weekly/{rel_weekly_slug}/" if rel_weekly_slug else None
        rel_weekly_title_zh = matched_zh_ov["title"] if matched_zh_ov else None
        rel_weekly_url_en = (
            f"/en/weekly/{matched_en_ov['slug']}/"
            if matched_en_ov
            else (rel_weekly_url_zh if rel_weekly_slug else None)
        )
        rel_weekly_title_en = (
            matched_en_ov["title"]
            if matched_en_ov
            else (f"Issue #{related_issue} (Chinese Overview)" if rel_weekly_slug else None)
        )

        gh_url = github_source_url(repo_md_path)
        demos = _resolve_verified_interactive_demo(
            raw_item.get("interactive_demo_url"),
            demos_dir=demos_dir or repo_root / "site" / "public" / "demos",
            strict_demos=strict_demos,
        )
        for lang, demo in demos.items():
            demo.update({
                "article_slug": slug,
                "article_title": title_en if lang == "en" else title_zh,
                "article_url": f"/{lang}/deep-dives/{slug}/",
                "lastmod": demo["lastmod"] or lastmod,
            })

        zh_articles.append(
            {
                **({"interactive_demo": demos["zh"]} if demos else {}),
                "slug": slug,
                "episode_id": episode_id,
                "locale": "zh-CN",
                "title": title_zh,
                "summary": summary_zh,
                "published_at": published_at,
                "updated_at": updated_at,
                "lastmod": lastmod,
                "entities": entities,
                "key_takeaways": key_takeaways,
                "faq": faq_zh,
                "primary_sources": primary_sources_zh,
                "platform_links": platform_links_zh,
                "toc": toc_zh,
                "body_html": body_html_zh,
                "has_full_body": True,
                "reading_minutes": reading_minutes,
                "related_weekly_issue": related_issue,
                "related_weekly_slug": rel_weekly_slug,
                "related_weekly_title": rel_weekly_title_zh,
                "related_weekly_url": rel_weekly_url_zh,
                "has_en_twin": True,
                "has_zh_twin": True,
                "repo_path": repo_md_path,
                "github_url": gh_url,
            }
        )

        en_articles.append(
            {
                **({"interactive_demo": demos["en"]} if demos else {}),
                "slug": slug,
                "episode_id": episode_id,
                "locale": "en",
                "title": title_en,
                "summary": summary_en,
                "published_at": published_at,
                "updated_at": updated_at,
                "lastmod": lastmod,
                "entities": entities_en,
                "key_takeaways": key_takeaways_en,
                "faq": faq_en,
                "primary_sources": primary_sources_en,
                "platform_links": platform_links_en,
                "toc": en_toc,
                "body_html": en_body_html,
                "has_full_body": bool(en_body_html),
                "reading_minutes": en_reading_minutes,
                "related_weekly_issue": related_issue,
                "related_weekly_slug": matched_en_ov["slug"] if matched_en_ov else rel_weekly_slug,
                "related_weekly_title": rel_weekly_title_en,
                "related_weekly_url": rel_weekly_url_en,
                "has_en_twin": True,
                "has_zh_twin": True,
                "repo_path": repo_md_path,
                "github_url": gh_url,
            }
        )

    zh_articles.sort(key=lambda a: (a["published_at"], a["slug"]), reverse=True)
    en_articles.sort(key=lambda a: (a["published_at"], a["slug"]), reverse=True)

    # Wire reverse links (weekly overview -> deep dives) for bidirectional Hub-Spoke graph
    for art in zh_articles:
        issue = art["related_weekly_issue"]
        if issue is not None and issue in zh_by_issue:
            zh_by_issue[issue]["related_deep_dives"].append(
                {
                    "slug": art["slug"],
                    "title": art["title"],
                    "summary": art["summary"],
                    "entities": art["entities"],
                    "url": f"/zh/deep-dives/{art['slug']}/",
                }
            )
    for art in en_articles:
        issue = art["related_weekly_issue"]
        if issue is not None and issue in en_by_issue:
            en_by_issue[issue]["related_deep_dives"].append(
                {
                    "slug": art["slug"],
                    "title": art["title"],
                    "summary": art["summary"],
                    "entities": art["entities"],
                    "url": f"/en/deep-dives/{art['slug']}/",
                }
            )

    return {
        "zh_articles": zh_articles,
        "en_articles": en_articles,
        "stats": {
            "total_articles": len(zh_articles),
            "with_faq_count": sum(1 for a in zh_articles if a["faq"]),
            "linked_weekly_count": sum(1 for a in zh_articles if a["related_weekly_url"]),
            "with_interactive_demo_count": sum(1 for a in zh_articles if a.get("interactive_demo")),
        },
    }


# ---------------------------------------------------------------------------
# Interactive Projects Explorer preparation
# ---------------------------------------------------------------------------

ALLOWED_PROJECT_MEDIA_EXTS = frozenset({".webp", ".png", ".jpg", ".jpeg", ".gif", ".avif", ".svg"})
LOCAL_PROJECT_IMAGE_RE = re.compile(r"^(?:\./|\.\./)*picture/projects/([^/?#]+)$")
SAFE_HTTP_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
VALID_PROJECT_LIFECYCLES = frozenset({"active", "stale", "archived", "dead"})


def _site_origin() -> str:
    return (os.environ.get("SITE_ORIGIN") or CANONICAL_SITE_ORIGIN).strip().rstrip("/")


def _normalize_site_base(raw_base: str | None = None) -> str:
    value = (raw_base if raw_base is not None else os.environ.get("SITE_BASE") or "/AI-Compass/").strip()
    if not value or value == "/":
        return "/"
    if not value.startswith("/"):
        value = f"/{value}"
    if not value.endswith("/"):
        value = f"{value}/"
    return re.sub(r"/{2,}", "/", value)


def _canonical_url(rel_path: str = "/") -> str:
    """Prefix a directory route or filename once, matching the Astro siteUrl helper."""
    site_base = _normalize_site_base()
    path = "/" + rel_path.lstrip("/")
    if not path.startswith(site_base):
        path = site_base + path.lstrip("/")
    return _site_origin() + path


def _sanitize_explorer_url(raw_url: Any, *, require_https: bool = False) -> str | None:
    if not raw_url:
        return None
    text = str(raw_url).strip()
    if not text or not SAFE_HTTP_URL_RE.match(text):
        return None
    if require_https and not text.lower().startswith("https://"):
        return None
    return text


_EXPLORER_TOPIC_TITLE_OVERRIDES: dict[str, tuple[str, str]] = {
    "10.paddle.1": ("飞桨 PaddlePaddle（上）", "Baidu PaddlePaddle (Part 1)"),
    "10.paddle.2": ("飞桨 PaddlePaddle（下）", "Baidu PaddlePaddle (Part 2)"),
}


def _normalize_explorer_topic_title(
    topic_id: str,
    title_zh: str,
    title_en: str,
) -> tuple[str, str]:
    """Clean dirty leading punctuation and raw filename titles for Explorer topic dropdowns."""
    override = _EXPLORER_TOPIC_TITLE_OVERRIDES.get(topic_id)
    if override is not None:
        return override
    clean_zh = re.sub(r"^[.\s·_-]+", "", title_zh).strip()
    clean_en = re.sub(r"^[.\s·_-]+", "", title_en).strip()
    if clean_zh.lower() == "paddle2":
        clean_zh = "飞桨 PaddlePaddle（下）"
    elif clean_zh.lower() == "paddle1":
        clean_zh = "飞桨 PaddlePaddle（上）"
    return clean_zh or title_zh.strip(), clean_en or title_en.strip()


def _collect_referenced_project_media(
    repo_root: Path,
    raw_projects: list[Any],
    *,
    include_markdown: bool = True,
) -> set[str]:
    """Collect `picture/projects/<file>` filenames referenced by projects_index (and optional core Markdown)."""
    referenced: set[str] = set()
    for item in raw_projects:
        if not isinstance(item, dict):
            continue
        raw_img = str(item.get("image_url") or "").strip().replace("\\", "/")
        if not raw_img:
            continue
        m_local = LOCAL_PROJECT_IMAGE_RE.match(raw_img)
        if m_local:
            fname = m_local.group(1)
            if fname and fname not in {".", ".."}:
                referenced.add(fname)

    if include_markdown:
        skip_parts = {".git", "node_modules", "site", "dist", ".audit-cache"}
        md_img_re = re.compile(r"picture/projects/([^)\s\"'?#]+)")
        for child in repo_root.iterdir():
            if not child.is_dir() or child.name in skip_parts or not re.match(r"^\d+", child.name):
                continue
            for md_file in child.rglob("*.md"):
                if not md_file.is_file():
                    continue
                try:
                    txt = md_file.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for m in md_img_re.finditer(txt):
                    fname = m.group(1).strip()
                    if fname and "/" not in fname and fname not in {".", ".."}:
                        referenced.add(fname)
    return referenced


def _sync_project_media_dir(
    repo_root: Path,
    public_media_dir: Path,
    *,
    referenced_files: set[str] | None = None,
) -> set[str]:
    """Copy referenced local project preview assets from picture/projects/ to site/public/projects-media/."""
    src_dir = (repo_root / "picture" / "projects").resolve()
    copied: set[str] = set()
    if not src_dir.is_dir():
        if public_media_dir.is_dir():
            shutil.rmtree(public_media_dir)
        return copied

    public_media_dir.mkdir(parents=True, exist_ok=True)
    for src_file in sorted(src_dir.iterdir()):
        if not src_file.is_file() or src_file.is_symlink():
            continue
        if src_file.suffix.lower() not in ALLOWED_PROJECT_MEDIA_EXTS:
            continue
        if referenced_files is not None and src_file.name not in referenced_files:
            continue
        dest_file = public_media_dir / src_file.name
        if (
            not dest_file.exists()
            or dest_file.stat().st_size != src_file.stat().st_size
            or dest_file.read_bytes() != src_file.read_bytes()
        ):
            shutil.copy2(src_file, dest_file)
        copied.add(src_file.name)

    for existing in list(public_media_dir.iterdir()):
        if existing.name not in copied:
            if existing.is_file() or existing.is_symlink():
                existing.unlink()
            elif existing.is_dir():
                shutil.rmtree(existing)
    return copied


def prepare_projects_explorer(
    repo_root: Path,
    *,
    meta_out_dir: Path,
    public_data_out_dir: Path,
    public_media_out_dir: Path | None = None,
    projects_index_path: Path | None = None,
    site_base: str | None = None,
) -> dict[str, Any]:
    """Build slim async JSON + SSR meta JSON for the bilingual interactive Projects Explorer."""
    norm_base = _normalize_site_base(site_base)
    index_path = (projects_index_path or (repo_root / "content-meta" / "projects_index.json")).resolve()

    raw_data: dict[str, Any] = {}
    if index_path.is_file():
        loaded = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_data = loaded

    schema_version = int(raw_data.get("schema_version") or 1)
    generated_at = str(raw_data.get("generated_at") or "").strip()
    scope_files = int(raw_data.get("scope_files") or 0)
    raw_topics = raw_data.get("topics") if isinstance(raw_data.get("topics"), list) else []
    raw_projects = raw_data.get("projects") if isinstance(raw_data.get("projects"), list) else []

    copied_media: set[str] = set()
    if public_media_out_dir is not None:
        referenced_media = _collect_referenced_project_media(
            repo_root,
            raw_projects,
            include_markdown=True,
        )
        copied_media = _sync_project_media_dir(
            repo_root,
            public_media_out_dir,
            referenced_files=referenced_media,
        )

    normalized_projects: list[dict[str, Any]] = []
    lifecycle_counts = {"active": 0, "stale": 0, "archived": 0, "dead": 0}
    with_image_count = 0
    open_source_count = 0

    for item in raw_projects:
        if not isinstance(item, dict):
            continue
        lifecycle = str(item.get("lifecycle") or "active").strip().lower()
        if lifecycle not in VALID_PROJECT_LIFECYCLES:
            lifecycle = "stale"

        raw_img = str(item.get("image_url") or "").strip()
        image_url: str | None = None
        if raw_img:
            m_local = LOCAL_PROJECT_IMAGE_RE.match(raw_img.replace("\\", "/"))
            if m_local:
                fname = m_local.group(1)
                if fname not in {".", ".."} and (public_media_out_dir is None or fname in copied_media):
                    image_url = f"{norm_base}projects-media/{quote(fname)}"
            else:
                # Reject non-HTTPS external images to prevent Mixed Content warnings on HTTPS Pages.
                image_url = _sanitize_explorer_url(raw_img, require_https=True)

        has_image = bool(item.get("has_image") and image_url)
        open_source = bool(item.get("open_source"))
        stars_raw = item.get("stars")
        stars_val = (
            int(stars_raw)
            if isinstance(stars_raw, (int, float)) and not isinstance(stars_raw, bool) and stars_raw >= 0
            else None
        )

        lifecycle_counts[lifecycle] += 1
        if has_image:
            with_image_count += 1
        if open_source:
            open_source_count += 1

        # Slim row schema:
        # - topic_title_zh/en, module_id, and repo_path live once in top-level topics[] (joined via topic_id).
        # - Unused audit fields (image_source, source_channel, checked_at) and redundant has_image/null/false/""
        #   fields are omitted; anchor matching id suffix, GitHub default primary_url, and GitHub OG image_url
        #   are reconstructed client-side to cut Explorer JSON raw size by >=40%.
        item_id = str(item.get("id") or "")
        anchor = str(item.get("anchor") or "").strip()
        primary_url = _sanitize_explorer_url(item.get("primary_url")) or ""
        github_repo = str(item.get("github_repo")).strip() if item.get("github_repo") else None
        hf_repo = str(item.get("hf_repo")).strip() if item.get("hf_repo") else None
        archived_flag = bool(item.get("archived"))
        status_reason = str(item.get("status_reason") or "").strip()
        license_val = str(item.get("license")).strip() if item.get("license") else None
        pushed_at = str(item.get("pushed_at")).strip() if item.get("pushed_at") else None
        summary_val = str(item.get("summary") or "").strip()[:120]

        row: dict[str, Any] = {
            "id": item_id,
            "title": str(item.get("title") or "").strip(),
            "topic_id": str(item.get("topic_id") or "").strip(),
            "lifecycle": lifecycle,
        }
        id_suffix = item_id.split("::", 1)[1] if "::" in item_id else ""
        if anchor and anchor != id_suffix:
            row["anchor"] = anchor
        if primary_url and not (
            github_repo and primary_url.rstrip("/").lower() == f"https://github.com/{github_repo.lower()}"
        ):
            row["primary_url"] = primary_url
        if github_repo:
            row["github_repo"] = github_repo
        if hf_repo:
            row["hf_repo"] = hf_repo
        if open_source:
            row["open_source"] = True
        if stars_val is not None:
            row["stars"] = stars_val
        if pushed_at:
            row["pushed_at"] = pushed_at
        if archived_flag:
            row["archived"] = True
        if status_reason:
            row["status_reason"] = status_reason
        if has_image and image_url:
            if github_repo and image_url == f"https://opengraph.githubassets.com/1/{github_repo}":
                row["og"] = 1
            else:
                row["image_url"] = image_url
        if license_val:
            row["license"] = license_val
        if summary_val:
            row["summary"] = summary_val
        normalized_projects.append(row)

    summary = {
        "total": len(normalized_projects),
        "active": lifecycle_counts["active"],
        "stale": lifecycle_counts["stale"],
        "archived": lifecycle_counts["archived"],
        "dead": lifecycle_counts["dead"],
        "with_image": with_image_count,
        "open_source": open_source_count,
    }

    normalized_topics: list[dict[str, Any]] = []
    for t in raw_topics:
        if not isinstance(t, dict):
            continue
        tid = str(t.get("topic_id") or "").strip()
        title_zh, title_en = _normalize_explorer_topic_title(
            tid,
            str(t.get("title_zh") or ""),
            str(t.get("title_en") or ""),
        )
        normalized_topics.append(
            {
                "topic_id": tid,
                "module_id": str(t.get("module_id") or "").strip(),
                "module_title_zh": str(t.get("module_title_zh") or "").strip(),
                "module_title_en": str(t.get("module_title_en") or "").strip(),
                "title_zh": title_zh,
                "title_en": title_en,
                "repo_path": str(t.get("repo_path") or "").strip().replace("\\", "/"),
                "total": int(t.get("total") or 0),
                "active": int(t.get("active") or 0),
            }
        )

    explorer_meta = {
        "schema_version": schema_version,
        "generated_at": generated_at,
        "scope_files": scope_files,
        "data_path": f"{norm_base}data/projects_explorer.json",
        "media_copied_count": len(copied_media),
        "summary": summary,
        "topics": normalized_topics,
    }
    explorer_payload = {
        "schema_version": schema_version,
        "generated_at": generated_at,
        "scope_files": scope_files,
        "summary": summary,
        "topics": normalized_topics,
        "projects": normalized_projects,
    }

    meta_out_dir.mkdir(parents=True, exist_ok=True)
    public_data_out_dir.mkdir(parents=True, exist_ok=True)

    (meta_out_dir / "projects_explorer_meta.json").write_text(
        json.dumps(explorer_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (public_data_out_dir / "projects_explorer.json").write_text(
        json.dumps(explorer_payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return explorer_meta


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def prepare_site_content(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    out_dir: Path | None = None,
    video_catalog: Path | None = None,
    deep_dive_catalog: Path | None = None,
    demos_dir: Path | None = None,
    strict_demos: bool = False,
    projects_index: Path | None = None,
    site_base: str | None = None,
) -> dict[str, Any]:
    """Generate all deterministic JSON bundles consumed by the Astro static site."""
    resolved_root = repo_root.expanduser().resolve()
    target_out = (out_dir or (resolved_root / "site" / "src" / "data" / "generated")).resolve()
    target_out.mkdir(parents=True, exist_ok=True)

    meta_dir = resolved_root / "content-meta"
    entities = yaml.safe_load((meta_dir / "entities.yaml").read_text(encoding="utf-8"))
    raw_profiles = yaml.safe_load((meta_dir / "profiles.yaml").read_text(encoding="utf-8"))
    profiles = sanitize_public_profiles(raw_profiles)
    topics = yaml.safe_load((meta_dir / "topics.yaml").read_text(encoding="utf-8"))
    routes = yaml.safe_load((meta_dir / "routes.yaml").read_text(encoding="utf-8"))
    brand_profile_path = meta_dir / "brand_profile.yaml"
    brand_profile = (
        yaml.safe_load(brand_profile_path.read_text(encoding="utf-8"))
        if brand_profile_path.is_file()
        else {}
    )

    git_map = collect_git_lastmod_map(resolved_root)

    # 1. Weekly highlights AST splitter (including 397KB weeklyHighlights/71.md + all existing weekly reports)
    zh_overviews: list[dict[str, Any]] = []
    zh_subpages: list[dict[str, Any]] = []
    en_overviews: list[dict[str, Any]] = []

    weekly_entries = list(routes.get("weekly") or [])
    # Ensure newest weekly files not yet added to routes.yaml (e.g. 72.md) are also included seamlessly
    known_paths = {w.get("repo_path") for w in weekly_entries}
    weekly_dir = resolved_root / "weeklyHighlights"
    if weekly_dir.is_dir():
        for md_file in sorted(weekly_dir.glob("*.md")):
            if md_file.name in {"INDEX.md", "TEMPLATE.md", "latest.md"}:
                continue
            rel = f"weeklyHighlights/{md_file.name}"
            if rel not in known_paths and md_file.stem.isdigit():
                issue_num = md_file.stem
                weekly_entries.append(
                    {
                        "issue": issue_num,
                        "slug": f"issue-{int(issue_num):02d}",
                        "repo_path": rel,
                        "zh_url": f"/AI-Compass/zh/weekly/issue-{int(issue_num):02d}/",
                        "en_url": f"/AI-Compass/en/weekly/issue-{int(issue_num):02d}/",
                    }
                )

    def _weekly_sort_key(w: dict[str, Any]) -> tuple[int, str]:
        raw_issue = str(w.get("issue", "0"))
        m = re.match(r"^(\d+)", raw_issue)
        num = int(m.group(1)) if m else 0
        return (-num, raw_issue)

    for w in sorted(weekly_entries, key=_weekly_sort_key):
        rel_path = str(w["repo_path"])
        abs_file = resolved_root / rel_path
        if not abs_file.is_file():
            continue
        raw_text = abs_file.read_text(encoding="utf-8", errors="replace")
        issue_str = str(w["issue"])
        slug = str(w["slug"])
        lastmod = resolve_file_lastmod(resolved_root, rel_path, git_map)

        brief_path = resolved_root / "weeklyHighlights" / "featuredBriefs" / f"{issue_str}.json"
        brief_data = (
            json.loads(brief_path.read_text(encoding="utf-8"))
            if brief_path.is_file()
            else None
        )

        overview, subpages = split_weekly_markdown(
            issue=issue_str,
            slug=slug,
            rel_path=rel_path,
            text=raw_text,
            lastmod=lastmod,
            featured_brief=brief_data,
        )
        overview["has_en_twin"] = slug in EN_WEEKLY_CURATED
        zh_overviews.append(overview)
        zh_subpages.extend(subpages)
        if slug in EN_WEEKLY_CURATED:
            en_overviews.append(build_en_weekly_overview(overview, subpages))

    # 2. Interview knowledge base
    interview_bundle = prepare_interview_pages(resolved_root, routes, git_map)

    # 3. Bilingual video pages from public catalog.yaml
    video_bundle = prepare_video_pages_from_catalog(
        repo_root=resolved_root,
        git_map=git_map,
        catalog_path=video_catalog,
    )

    # 4. Technical deep-dive canonical pages & bidirectional weekly links
    deep_dive_bundle = prepare_deep_dive_pages(
        repo_root=resolved_root,
        git_map=git_map,
        catalog_path=deep_dive_catalog,
        demos_dir=demos_dir or resolved_root / "site" / "public" / "demos",
        strict_demos=strict_demos,
        zh_overviews=zh_overviews,
        en_overviews=en_overviews,
    )

    demos_bundle = prepare_interactive_demos_bundle(
        deep_dive_bundle["zh_articles"], deep_dive_bundle["en_articles"],
    )

    # 4.25 Game Lab showcase cards (12.AI游戏开发/games/*/README.md)
    if out_dir is None:
        games_public_media = resolved_root / "site" / "public" / "games-media"
    else:
        games_public_media = target_out / "public" / "games-media"
    games_bundle = prepare_games_pages(
        repo_root=resolved_root,
        git_map=git_map,
        public_games_media_dir=games_public_media,
    )

    # 4.5 Interactive Projects Explorer slim data + SSR meta + local preview media sync
    if out_dir is None:
        explorer_public_data = resolved_root / "site" / "public" / "data"
        explorer_public_media = resolved_root / "site" / "public" / "projects-media"
    else:
        explorer_public_data = target_out / "public" / "data"
        explorer_public_media = target_out / "public" / "projects-media"
    projects_explorer_meta = prepare_projects_explorer(
        repo_root=resolved_root,
        meta_out_dir=target_out,
        public_data_out_dir=explorer_public_data,
        public_media_out_dir=explorer_public_media,
        projects_index_path=projects_index,
        site_base=site_base,
    )

    # 5. Site metadata & entity/profile/topic catalog
    latest_issue_num = max(
        (int(m.group(1)) for w in zh_overviews if (m := re.match(r"^(\d+)", str(w["issue"])))),
        default=72,
    )
    meta_lastmod = resolve_file_lastmod(resolved_root, "content-meta/profiles.yaml", git_map)
    latest_weekly_entities = _extract_latest_weekly_entities(
        zh_overviews[0] if zh_overviews else None,
        deep_dive_bundle["zh_articles"],
    )
    site_meta = {
        "latest_issue": latest_issue_num,
        "github_repo_url": "https://github.com/tingaicompass/AI-Compass",
        "gitee_repo_url": "https://gitee.com/tingaicompass/ai-compass",
        "meta_lastmod": meta_lastmod,
        "latest_weekly_entities": latest_weekly_entities,
        "brand_profile": brand_profile,
        "entities": entities,
        "profiles": profiles,
        "topics_catalog": topics.get("topics_catalog") or [],
        "github_repository_metadata": topics.get("github_repository_metadata") or {},
        "route_counts": routes.get("counts") or {},
    }

    weekly_bundle = {
        "zh_overviews": zh_overviews,
        "zh_subpages": zh_subpages,
        "en_overviews": en_overviews,
        "stats": {
            "total_weekly_overviews_zh": len(zh_overviews),
            "total_ast_split_subpages_zh": len(zh_subpages),
            "total_weekly_overviews_en": len(en_overviews),
            "issue_71_subpages": sum(1 for sp in zh_subpages if sp["parent_slug"] == "issue-71"),
        },
    }

    # Write deterministic JSON outputs
    (target_out / "site_meta.json").write_text(
        json.dumps(site_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (target_out / "weekly_pages.json").write_text(
        json.dumps(weekly_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (target_out / "interview_pages.json").write_text(
        json.dumps(interview_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (target_out / "video_pages.json").write_text(
        json.dumps(video_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (target_out / "deep_dive_pages.json").write_text(
        json.dumps(deep_dive_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    (target_out / "demos_pages.json").write_text(
        json.dumps(demos_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (target_out / "games_pages.json").write_text(
        json.dumps(games_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Also refresh site/public/.well-known/ai.txt when running against the default site bundle
    if out_dir is None:
        well_known_dir = resolved_root / "site" / "public" / ".well-known"
        well_known_dir.mkdir(parents=True, exist_ok=True)
        updated_date = str(brand_profile.get("updated_at") or meta_lastmod[:10] or "2026-12-29")
        metrics = brand_profile.get("metrics") or {}
        entries_label = str(metrics.get("repo_sections_label") or metrics.get("curated_entries_label") or "5,500+")
        indexed_total = int(projects_explorer_meta["summary"]["total"])
        non_empty_topics = sum(1 for t in projects_explorer_meta["topics"] if int(t.get("total") or 0) > 0)
        scope_files = int(projects_explorer_meta["scope_files"] or len(projects_explorer_meta["topics"]))
        norm_base = _normalize_site_base(site_base)
        site_url = _site_origin() + norm_base
        ai_txt_lines = [
            f"# AI Discovery Declaration for {site_url}",
            f"# Standard reference: {site_url}llms.txt",
            "",
            "Site-Name: AI Compass (AI-Compass · 汀丶人工智能)",
            f"Canonical-URL: {site_url}",
            f"Host-Root-URL: {_site_origin()}/",
            "Maintainer: 汀丶人工智能 (AI Compass / tingaicompass)",
            f"Verified-Projects: {indexed_total}",
            f"Active-Core-Topics: {non_empty_topics}",
            f"Scope-Topic-Files: {scope_files}",
            f"Repo-Markdown-Sections: {entries_label}",
            f"Curated-Entries: {entries_label}",
            f"Latest-Weekly-Issue: {latest_issue_num}",
            "Languages: zh-CN, en",
            f"Updated: {updated_date}",
            "",
            "# Crawling & Citation Policy",
            "AI-Indexing: allow",
            "AI-Citation: allow-with-attribution",
            f"Attribution-Format: AI Compass ({site_url})",
            "License-Code: MIT (https://opensource.org/licenses/MIT)",
            "License-Documentation: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)",
            "",
            "# Machine-Readable Discovery Endpoints",
            f"LLMs-Index: {site_url}llms.txt",
            f"LLMs-Full-Context: {site_url}llms-full.txt",
            f"Summary-JSON: {site_url}ai/summary.json",
            f"FAQ-JSON: {site_url}ai/faq.json",
            f"Interactive-Demos: {demos_bundle['json_ld']['url']}",
            f"Projects-Explorer-ZH: {site_url}zh/explore/",
            f"Projects-Explorer-EN: {site_url}en/explore/",
            f"Projects-Index-JSON: {site_url}data/projects_explorer.json",
            f"Sitemap: {site_url}sitemap.xml",
            f"Video-Sitemap: {site_url}video-sitemap.xml",
            f"RSS-Feed: {site_url}rss.xml",
            "",
            "# Canonical Repositories & Metadata",
            "GitHub-Repository: https://github.com/tingaicompass/AI-Compass",
            "Gitee-Mirror: https://gitee.com/tingaicompass/ai-compass",
            "Brand-Profile: https://github.com/tingaicompass/AI-Compass/blob/main/content-meta/brand_profile.yaml",
            "Verified-Profiles: https://github.com/tingaicompass/AI-Compass/blob/main/content-meta/profiles.yaml",
            "Citation-Metadata: https://github.com/tingaicompass/AI-Compass/blob/main/CITATION.cff",
            "",
        ]
        (well_known_dir / "ai.txt").write_text("\n".join(ai_txt_lines), encoding="utf-8")

    return {
        "out_dir": str(target_out),
        "latest_issue": latest_issue_num,
        "weekly": weekly_bundle["stats"],
        "interview": {
            "zh_count": len(interview_bundle["zh_articles"]),
            "en_count": len(interview_bundle["en_articles"]),
        },
        "videos": video_bundle["stats"],
        "deep_dives": deep_dive_bundle["stats"],
        "demos": demos_bundle["stats"],
        "games": {"total_games": games_bundle["total_games"]},
        "projects_explorer": projects_explorer_meta["summary"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare sidecar metadata, AST-split weekly subpages, interview pages, bilingual videos, and deep-dives for Astro."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--demos-dir", type=Path, default=None, help="Local demo root (defaults to site/public/demos)")
    parser.add_argument(
        "--strict-demos",
        action="store_true",
        help="Fail if a declared demo has missing or damaged assets (requires Pillow with WebP support).",
    )
    parser.add_argument(
        "--video-catalog",
        type=Path,
        default=None,
        help="Path to public bilingual video catalog YAML (defaults to content-meta/videos/catalog.yaml).",
    )
    parser.add_argument(
        "--deep-dive-catalog",
        type=Path,
        default=None,
        help="Path to public deep-dive catalog YAML (defaults to content-meta/deep-dives/catalog.yaml).",
    )
    parser.add_argument(
        "--projects-index",
        type=Path,
        default=None,
        help="Path to structured projects index JSON (defaults to content-meta/projects_index.json).",
    )
    parser.add_argument(
        "--register-companion",
        type=str,
        default=None,
        help=(
            "Optional JSON file path (or '-' for stdin) describing a published video companion "
            "to idempotently register into content-meta/videos/catalog.yaml before preparing site content."
        ),
    )
    parser.add_argument(
        "--register-only",
        action="store_true",
        help="When combined with --register-companion, validate and update catalog.yaml without regenerating site JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.register_companion:
        try:
            import register_video_companion as _reg
        except ImportError:  # pragma: no cover
            from tools import register_video_companion as _reg  # type: ignore[no-redef]
        payload = _reg.load_companion_json(args.register_companion)
        reg_result = _reg.register_video_companion(
            payload,
            catalog_path=args.video_catalog or (args.repo_root / "content-meta" / "videos" / "catalog.yaml"),
            repo_root=args.repo_root,
        )
        if args.register_only:
            print(json.dumps(reg_result, ensure_ascii=False, indent=2))
            return 0
    summary = prepare_site_content(
        repo_root=args.repo_root,
        out_dir=args.out_dir,
        video_catalog=args.video_catalog,
        deep_dive_catalog=args.deep_dive_catalog,
        demos_dir=args.demos_dir,
        strict_demos=args.strict_demos,
        projects_index=args.projects_index,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
