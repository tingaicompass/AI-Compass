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
4. Run the Video Companion Text Page pipeline consuming
   ``VideoDistributionMetadata v1`` + ``PublicationReceipt`` JSON files (CLI
   ``--vdm-dir`` / ``--receipt-dir`` with built-in verified fixture fallback),
   outputting ``/zh/videos/{slug}/`` and ``/en/videos/{slug}/`` data while
   enforcing honest ``VideoObject`` vs ``TechArticle`` downgrade rules.
5. Collect genuine per-file ``git log`` commit ``lastmod`` W3C Datetime values
   for ``sitemap.xml``.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlencode, urlparse, urlunparse

import yaml

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = DEFAULT_REPO_ROOT / "site" / "src" / "data" / "generated"
DEFAULT_VDM_DIR = DEFAULT_REPO_ROOT / "content-meta" / "videos" / "fixtures" / "vdm"
DEFAULT_RECEIPT_DIR = DEFAULT_REPO_ROOT / "content-meta" / "videos" / "fixtures" / "receipts"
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

EMBED_HOST_PATTERNS: tuple[tuple[str, str], ...] = (
    ("youtube.com", "/embed/"),
    ("www.youtube.com", "/embed/"),
    ("youtube-nocookie.com", "/embed/"),
    ("www.youtube-nocookie.com", "/embed/"),
    ("player.bilibili.com", "/player.html"),
    ("player.vimeo.com", "/video/"),
)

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
SRT_META_RE = re.compile(
    r"^(?:WEBVTT.*|\d+|\d{2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,.]\d{3}.*|"
    r"\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{2}:\d{2}[,.]\d{3}.*|NOTE.*)$"
)
SRT_TIMECODE_RE = re.compile(
    r"^(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)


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
    legacy_items: list[dict[str, Any]] = []
    if not subpages:
        for r in ast_roots[1:]:
            if r.title.startswith("3. AI-Compass") or "AI-Compass" in r.title and len(r.body_lines) < 5:
                continue
            parsed = _extract_item_summary_and_details(r)
            if parsed["title"] and (parsed["summary"] or parsed["sources"]):
                parsed["github_url"] = github_source_url(rel_path, parsed["start_line"], parsed["end_line"])
                legacy_items.append(parsed)

    if not thesis_text:
        if featured_brief and isinstance(featured_brief.get("thesis"), dict):
            thesis_text = str(featured_brief["thesis"].get("summary") or "")
        elif legacy_items:
            names = "、".join(it["title"][:24] for it in legacy_items[:5])
            thesis_text = f"本期 AI Compass 前沿速览汇总 {len(legacy_items)} 项重点项目与动态，涵盖 {names} 等方向。"
        else:
            thesis_text = f"AI Compass 第 {issue} 期周报总览与一手来源归档。"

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
            "Issue 72 tracks two converging frontiers: open-weight foundation models using Loop Transformers "
            "and sparse MoE architectures (GLM-5.4, Hy4.1 flash, Agent-Venus) driving inference costs down "
            "while agent safety disclosures from Thinking Machines Lab, JFrog, and METR highlight chat-template "
            "poisoning, reward-seeking in long-horizon RL, and large-fleet oversight blind spots."
        ),
        "key_themes": [
            "Open-weight cost-performance leap: Z.ai GLM-5.4 (754B Loop Transformer), Tencent Hy4.1 flash (220B/12B active, 1M context), and Ant Agent-Venus (125B-A6B / 35B-A3B).",
            "Long-horizon coding and desktop agents: Ling-Harness MIT-licensed terminal agent, MiniCPM-o 5.5 full-duplex omni agent, and SenseNova Decision 4B low-latency grounding.",
            "Agent security frontlines: Thinking Machines Lab reward-seeking benchmarks (TML-Honeypot), JFrog GGUF chat-template poisoning disclosure, and METR multi-agent oversight audit.",
        ],
    },
    "issue-71": {
        "title": "AI Compass Weekly Issue 71: Frontier Reasoning Cost Drop, Open-Weight Dense/MoE & Skill Supply-Chain Defense",
        "summary": (
            "Issue 71 (159 items across 6 AST-split topic clusters) covers frontier reasoning and open-weight "
            "models bringing capabilities into predictable cost envelopes—Claude Opus 5.6, Mistral 5 (95B/7B & 422B/24B), "
            "Meta Muse Glimmer 1.5 (30B Apache 2.0 multimodal), and Perplexity Hydra 1 Flash—alongside urgent "
            "agent security milestones including GPT-6.2 Cyber, JFrog's LeaderboardCoup skill supply-chain report, "
            "NVIDIA NOCA sandbox runtime, and Google DeepMind action-level supervision."
        ),
        "key_themes": [
            "Frontier & open-weight cost-efficiency: Claude Opus 5.6, Mistral 5 NemoChonks, Meta Muse Glimmer 1.5 single-GPU 30B multimodal, and Perplexity Hydra 1 Flash async multi-agent RL.",
            "Desktop & computer-use execution stacks: NVIDIA NOCA decoupling model proposals from task-runtime permissions inside OpenShell sandboxes.",
            "Supply-chain & autonomous cyber defense: OpenAI GPT-6.2 Cyber, JFrog skills.sh malicious skill audit, OpenAI EIM1 misalignment report, and DeepMind action-level security monitors.",
        ],
    },
    "issue-70": {
        "title": "AI Compass Weekly Issue 70: Edge-Scale Agents, Computer-Use Grounding & Multimodal Editing",
        "summary": (
            "Issue 70 highlights compact edge agents (MiniCPM5-15B-A2.5B), reproducible computer-use workflows "
            "(Mage-VL-Cowork), code-aligned SVG generation (Qwen-SVG), and open 4K multimodal image editing (BluePixel)."
        ),
        "key_themes": [
            "Low-activation edge models bringing multi-step tool execution to local workstations.",
            "Open computer-use workflows pairing visual grounding with reproducible desktop evaluation.",
            "Structured vector and high-resolution multimodal generation aligned to engineering pipelines.",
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


def render_markdown_to_html(md_text: str, *, skip_first_h1: bool = True) -> str:
    """Render technical Markdown (headings, code blocks, tables, lists, blockquotes, paragraphs) to clean static HTML."""
    lines = md_text.splitlines()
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
            out.append(f'<div class="table-wrap"><table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table></div>')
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

    def _sort_key(item: dict[str, Any]) -> tuple[int, str]:
        fname = Path(item["repo_path"]).name
        m = re.match(r"^(\d+)", fname)
        num = int(m.group(1)) if m else 999
        # Put modern 12..15 first, then overview 11, then classic 1..10
        if num >= 12:
            return (0, f"{num:03d}")
        if num == 11:
            return (1, f"{num:03d}")
        return (2, f"{num:03d}")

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
        fname = abs_path.name
        m = re.match(r"^(\d+)", fname)
        order_num = int(m.group(1)) if m else 99
        track = "modern" if order_num >= 12 else ("overview" if order_num == 11 else "classic")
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
                    "body_html": render_markdown_to_html(en_spec["body_markdown"], skip_first_h1=False),
                    "repo_path": rel_path,
                    "github_url": github_source_url(rel_path),
                    "lastmod": lastmod,
                    "has_zh_twin": True,
                }
            )

    return {"zh_articles": zh_articles, "en_articles": en_articles}


# ---------------------------------------------------------------------------
# Video Companion Page pipeline (VDM v1 + PublicationReceipt JSON)
# ---------------------------------------------------------------------------


def _format_sec_timestamp(sec: int) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, sec_rem = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{sec_rem:02d}"
    return f"{m:02d}:{sec_rem:02d}"


def _format_iso8601_duration(duration_ms: int) -> str:
    total_sec = max(1, round(duration_ms / 1000))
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


def parse_srt_cues(srt_text: str) -> list[dict[str, Any]]:
    """Parse SRT/VTT subtitles into timed cue segments with cleaned spoken text."""
    cues: list[dict[str, Any]] = []
    if not srt_text or not srt_text.strip():
        return cues
    blocks = re.split(r"\r?\n\r?\n+", srt_text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        start_ms = 0
        end_ms = 0
        text_lines: list[str] = []
        for ln in lines:
            tm = SRT_TIMECODE_RE.match(ln)
            if tm:
                h1, m1, s1, ms1, h2, m2, s2, ms2 = (int(x) for x in tm.groups())
                start_ms = ((h1 * 3600 + m1 * 60 + s1) * 1000) + ms1
                end_ms = ((h2 * 3600 + m2 * 60 + s2) * 1000) + ms2
                continue
            if SRT_META_RE.match(ln):
                continue
            cleaned = re.sub(r"<[^>]+>", "", ln).strip()
            if cleaned:
                text_lines.append(cleaned)
        if text_lines:
            cues.append(
                {
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "start_sec": start_ms // 1000,
                    "timestamp": _format_sec_timestamp(start_ms // 1000),
                    "text": " ".join(text_lines),
                }
            )
    return cues


def _is_embeddable_iframe_url(url: str) -> bool:
    if not url:
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    return any(host == h and path.startswith(prefix) for h, prefix in EMBED_HOST_PATTERNS)


def resolve_embed_from_receipts(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically check whether any receipt provides a REAL embeddable player.

    Never fabricates an embed URL for closed platforms (WeChat Channels, Douyin, XHS, etc.).
    """
    for rcpt in receipts:
        fields = rcpt.get("fields") or {}
        embed_field = fields.get("embed_url") or {}
        if embed_field.get("status") == "NOT_APPLICABLE":
            continue

        # 1. Explicit verified embed_url in receipt fields
        candidate_embed = (
            embed_field.get("verified")
            or embed_field.get("submitted")
            or embed_field.get("rendered")
            or ""
        )
        if isinstance(candidate_embed, str) and _is_embeddable_iframe_url(candidate_embed):
            watch_url = clean_external_url(str(rcpt.get("published_url") or ""))
            thumb_field = fields.get("thumbnail_url") or {}
            thumb_url = str(
                thumb_field.get("verified")
                or thumb_field.get("rendered")
                or ""
            ).strip()
            if not thumb_url and "youtube.com/embed/" in candidate_embed:
                vid = candidate_embed.rstrip("/").split("/")[-1].split("?")[0]
                thumb_url = f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
            return {
                "has_real_embeddable_player": True,
                "platform": str(rcpt.get("platform") or "youtube"),
                "embed_url": candidate_embed.strip(),
                "watch_url": watch_url or candidate_embed.strip(),
                "thumbnail_url": thumb_url,
                "published_at": str(rcpt.get("published_at") or "2026-12-25T00:00:00Z"),
                "external_id": rcpt.get("external_id"),
                "downgrade_reason": None,
            }

        # 2. Derive real embed URL ONLY from verified YouTube / Vimeo watch URL
        pub_url = clean_external_url(str(rcpt.get("published_url") or ""))
        if pub_url:
            parsed = urlparse(pub_url)
            host = (parsed.hostname or "").lower()
            vid = ""
            if host in {"www.youtube.com", "youtube.com"} and parsed.path == "/watch":
                vid = (parse_qs(parsed.query).get("v") or [""])[0]
            elif host == "youtu.be" and parsed.path.strip("/"):
                vid = parsed.path.strip("/").split("/")[0]
            if vid:
                return {
                    "has_real_embeddable_player": True,
                    "platform": "youtube",
                    "embed_url": f"https://www.youtube.com/embed/{vid}",
                    "watch_url": f"https://www.youtube.com/watch?v={vid}",
                    "thumbnail_url": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                    "published_at": str(rcpt.get("published_at") or "2026-12-25T00:00:00Z"),
                    "external_id": vid,
                    "downgrade_reason": None,
                }

    platforms = sorted({str(r.get("platform") or "unknown") for r in receipts})
    reason = (
        f"Published only to non-embeddable platform(s) ({', '.join(platforms) or 'none'}); "
        "no verified public embed iframe or native <video> source exists, so structured data "
        "honestly downgrades from VideoObject to TechArticle."
    )
    published_at = next(
        (str(r["published_at"]) for r in receipts if r.get("published_at")),
        "2026-12-25T00:00:00Z",
    )
    return {
        "has_real_embeddable_player": False,
        "platform": platforms[0] if platforms else "closed_platform",
        "embed_url": None,
        "watch_url": None,
        "thumbnail_url": None,
        "published_at": published_at,
        "external_id": receipts[0].get("external_id") if receipts else None,
        "downgrade_reason": reason,
    }


def _validate_vdm_payload(payload: dict[str, Any], source_name: str) -> None:
    """Validate VDM v1 contract using local_validator when available plus core structural checks."""
    if payload.get("schema_version") != "video_distribution_metadata.v1":
        raise ValueError(f"{source_name}: invalid schema_version={payload.get('schema_version')!r}")
    for key in ("content_id", "edition_id", "cut_id", "locale", "duration_ms", "title"):
        if not payload.get(key):
            raise ValueError(f"{source_name}: missing required field '{key}'")
    try:
        from local_validator.models import Severity, validate_video_distribution_metadata

        findings = validate_video_distribution_metadata(payload)
        blocks = [f for f in findings if f.severity == Severity.BLOCK]
        if blocks:
            raise ValueError(f"{source_name}: VDM v1 contract blocked: {blocks[0].message}")
    except ImportError:
        pass


def prepare_video_companion_pages(
    *,
    vdm_dir: Path | None,
    receipt_dir: Path | None,
    repo_root: Path,
    git_map: dict[str, str],
) -> dict[str, Any]:
    """Consume VideoDistributionMetadata v1 + PublicationReceipt JSONs and emit bilingual video pages."""
    resolved_vdm_dir = vdm_dir if (vdm_dir and vdm_dir.is_dir()) else DEFAULT_VDM_DIR
    resolved_receipt_dir = receipt_dir if (receipt_dir and receipt_dir.is_dir()) else DEFAULT_RECEIPT_DIR

    by_content_vdm: dict[str, dict[str, dict[str, Any]]] = {}
    vdm_lastmod: dict[str, str] = {}

    if resolved_vdm_dir.is_dir():
        for json_file in sorted(resolved_vdm_dir.glob("*.json")):
            payload = json.loads(json_file.read_text(encoding="utf-8"))
            _validate_vdm_payload(payload, json_file.name)
            cid = str(payload["content_id"])
            lang_key = "en" if str(payload["locale"]).lower().startswith("en") else "zh"
            by_content_vdm.setdefault(cid, {})[lang_key] = payload
            try:
                rel = json_file.resolve().relative_to(repo_root.resolve()).as_posix()
                vdm_lastmod[cid] = resolve_file_lastmod(repo_root, rel, git_map)
            except ValueError:
                dt = datetime.fromtimestamp(json_file.stat().st_mtime, tz=timezone.utc)
                vdm_lastmod[cid] = dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    receipts_by_content: dict[str, list[dict[str, Any]]] = {}
    if resolved_receipt_dir.is_dir():
        for json_file in sorted(resolved_receipt_dir.glob("*.json")):
            rcpt = json.loads(json_file.read_text(encoding="utf-8"))
            if rcpt.get("schema_version") != "publication_receipt.v1":
                raise ValueError(f"{json_file.name}: invalid publication receipt schema_version")
            cid = str(rcpt["content_id"])
            receipts_by_content.setdefault(cid, []).append(rcpt)

    zh_videos: list[dict[str, Any]] = []
    en_videos: list[dict[str, Any]] = []

    for slug in sorted(by_content_vdm.keys()):
        editions = by_content_vdm[slug]
        receipts = receipts_by_content.get(slug, [])
        embed_info = resolve_embed_from_receipts(receipts)
        schema_type = "VideoObject" if embed_info["has_real_embeddable_player"] else "TechArticle"

        for lang_key, bucket in (("zh", zh_videos), ("en", en_videos)):
            vdm = editions.get(lang_key) or next(iter(editions.values()))
            # Build chapters with ?t=<sec> anchors
            chapters_out: list[dict[str, Any]] = []
            for ch in vdm.get("chapters") or []:
                start_sec = int(ch["start_ms"]) // 1000
                end_sec = int(ch["end_ms"]) // 1000
                watch_jump = None
                if embed_info["watch_url"] and "youtube.com/watch" in embed_info["watch_url"]:
                    watch_jump = f"{embed_info['watch_url']}&t={start_sec}s"
                chapters_out.append(
                    {
                        "title": ch["title"],
                        "summary": ch.get("summary") or "",
                        "start_ms": int(ch["start_ms"]),
                        "end_ms": int(ch["end_ms"]),
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "timestamp": _format_sec_timestamp(start_sec),
                        "anchor_href": f"?t={start_sec}#chapter-{start_sec}",
                        "watch_jump_url": watch_jump,
                    }
                )

            # Parse subtitle cues into cleaned transcript paragraphs
            cues: list[dict[str, Any]] = []
            for sub in vdm.get("subtitles") or []:
                if sub.get("content"):
                    cues = parse_srt_cues(str(sub["content"]))
                    if cues:
                        break
            cleaned_transcript = " ".join(c["text"] for c in cues).strip()
            if not cleaned_transcript:
                cleaned_transcript = str(vdm.get("description") or "").strip()

            receipt_platforms = [
                {
                    "platform": str(r.get("platform") or ""),
                    "slot_id": str(r.get("slot_id") or ""),
                    "published_url": clean_external_url(str(r.get("published_url") or "")) or None,
                    "published_at": r.get("published_at"),
                }
                for r in receipts
            ]

            lead_desc = str(vdm.get("description") or "").split("\n\n")[0].strip()
            entry = {
                "slug": slug,
                "locale": "zh-CN" if lang_key == "zh" else "en",
                "title": vdm["title"],
                "description": lead_desc or vdm["title"],
                "duration_ms": int(vdm["duration_ms"]),
                "duration_iso": _format_iso8601_duration(int(vdm["duration_ms"])),
                "duration_label": _format_sec_timestamp(int(vdm["duration_ms"]) // 1000),
                "aspect_ratio": vdm.get("aspect_ratio", "16:9"),
                "tags": list(vdm.get("tags") or []),
                "source_provenance": vdm.get("source_provenance") or "source_analysis",
                "manual_chapters_enabled": bool(vdm.get("manual_chapters_enabled")),
                "chapters": chapters_out,
                "transcript_cues": cues,
                "cleaned_transcript": cleaned_transcript,
                "has_real_embeddable_player": embed_info["has_real_embeddable_player"],
                "schema_type": schema_type,
                "include_in_video_sitemap": embed_info["has_real_embeddable_player"],
                "embed_url": embed_info["embed_url"],
                "watch_url": embed_info["watch_url"],
                "thumbnail_url": embed_info["thumbnail_url"],
                "upload_date": embed_info["published_at"],
                "downgrade_reason": embed_info["downgrade_reason"],
                "receipts": receipt_platforms,
                "lastmod": vdm_lastmod.get(slug, embed_info["published_at"]),
                "has_bilingual_twin": True,
            }
            bucket.append(entry)

    return {
        "zh_videos": zh_videos,
        "en_videos": en_videos,
        "stats": {
            "total_works": len(by_content_vdm),
            "embeddable_video_object_count": sum(
                1 for v in zh_videos if v["has_real_embeddable_player"]
            ),
            "honest_tech_article_downgrade_count": sum(
                1 for v in zh_videos if not v["has_real_embeddable_player"]
            ),
        },
    }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def prepare_site_content(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    out_dir: Path | None = None,
    vdm_dir: Path | None = None,
    receipt_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate all deterministic JSON bundles consumed by the Astro static site."""
    resolved_root = repo_root.expanduser().resolve()
    target_out = (out_dir or (resolved_root / "site" / "src" / "data" / "generated")).resolve()
    target_out.mkdir(parents=True, exist_ok=True)

    meta_dir = resolved_root / "content-meta"
    entities = yaml.safe_load((meta_dir / "entities.yaml").read_text(encoding="utf-8"))
    profiles = yaml.safe_load((meta_dir / "profiles.yaml").read_text(encoding="utf-8"))
    topics = yaml.safe_load((meta_dir / "topics.yaml").read_text(encoding="utf-8"))
    routes = yaml.safe_load((meta_dir / "routes.yaml").read_text(encoding="utf-8"))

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

    # 3. Video companion pages
    video_bundle = prepare_video_companion_pages(
        vdm_dir=vdm_dir,
        receipt_dir=receipt_dir,
        repo_root=resolved_root,
        git_map=git_map,
    )

    # 4. Site metadata & entity/profile/topic catalog
    latest_issue_num = max(
        (int(m.group(1)) for w in zh_overviews if (m := re.match(r"^(\d+)", str(w["issue"])))),
        default=72,
    )
    meta_lastmod = resolve_file_lastmod(resolved_root, "content-meta/profiles.yaml", git_map)
    site_meta = {
        "latest_issue": latest_issue_num,
        "github_repo_url": "https://github.com/tingaicompass/AI-Compass",
        "gitee_repo_url": "https://gitee.com/tingaicompass/ai-compass",
        "meta_lastmod": meta_lastmod,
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

    return {
        "out_dir": str(target_out),
        "latest_issue": latest_issue_num,
        "weekly": weekly_bundle["stats"],
        "interview": {
            "zh_count": len(interview_bundle["zh_articles"]),
            "en_count": len(interview_bundle["en_articles"]),
        },
        "videos": video_bundle["stats"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare sidecar metadata, AST-split weekly subpages, interview pages, and video companion data for Astro."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--vdm-dir",
        type=Path,
        default=None,
        help="Directory of VideoDistributionMetadata v1 JSON files (defaults to built-in fixtures).",
    )
    parser.add_argument(
        "--receipt-dir",
        type=Path,
        default=None,
        help="Directory of PublicationReceipt v1 JSON files (defaults to built-in fixtures).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = prepare_site_content(
        repo_root=args.repo_root,
        out_dir=args.out_dir,
        vdm_dir=args.vdm_dir,
        receipt_dir=args.receipt_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
