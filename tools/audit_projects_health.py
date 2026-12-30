#!/usr/bin/env python3
"""Audit lifecycle health of curated projects across core AI-Compass topic files.

Scans core topic Markdown files (excluding blogs, code labs, interviews, courses,
competitions, learning platforms, communities, software lists, article collections,
Python basics, indie game labs, weekly archives, docs, and site sources), parses
level-2 entry sections, probes repository / hub / website liveness across three
channels (GitHub REST API, HuggingFace Hub API, HTTP HEAD/GET), caches results
incrementally in ``.audit-cache/``, and emits:

1. ``content-meta/projects_index.json`` (structured project index, schema v1)
2. ``docs/dead-links-audit.md`` (human-readable maintenance and dead-link report)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import html
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    import yaml
except ImportError:  # pragma: no cover - optional fallback when PyYAML is absent
    yaml = None  # type: ignore[assignment]

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_PATH = "content-meta/projects_index.json"
DEFAULT_REPORT_PATH = "docs/dead-links-audit.md"
DEFAULT_CACHE_DIR = ".audit-cache"
DEFAULT_USER_AGENT = "ai-compass-health-audit/1.0 (+https://github.com/tingaicompass/AI-Compass)"

EXCLUDED_PREFIXES: tuple[str, ...] = (
    "11.blog/",
    "11.code/",
    "9.面试/",
    "6.AI课程/",
    "6.AI-LLM比赛/",
    "9.学习平台/",
    "9.社区论坛/",
    "9.软件/",
    "9.文章集/",
    "8.0 Python/",
    "12.AI游戏开发/games/",
    "weeklyHighlights/",
    "docs/",
    "site/",
)
EXCLUDED_FILENAMES = frozenset({"SKILL.md", "AGENTS.md"})
PAGE_CHROME_H2 = frozenset({"目录", "💬技术博客", "📍社交媒体"})

MODULE_TITLES: dict[str, tuple[str, str]] = {
    "0": ("AI 导航工具集", "AI Navigation Toolset"),
    "1": ("大模型与多模态", "Foundation & Multimodal Models"),
    "2": ("训练推理与评估", "Training, Inference & Evaluation"),
    "3": ("Agent 与 RAG 生态", "Agents, RAG & Protocols"),
    "4": ("AI 应用合集", "AI Applications"),
    "5": ("AI 产品与平台", "AI Products & Platforms"),
    "7": ("AI 开源项目推荐", "AI Open-Source Projects"),
    "8": ("数据与经典机器学习", "Data & Classic ML"),
    "9": ("学术与研究工具", "Academic & Research Tools"),
    "10": ("企业开源生态", "Enterprise Open Source"),
    "11": ("Coding Agent Skills", "Coding Agent Skills"),
    "12": ("AI 游戏开发", "AI Game Development"),
}

SUBTOPIC_TITLES_EN: dict[str, str] = {
    "1.4.1": "Image Generation & Editing",
    "1.4.2": "Video Generation",
    "1.4.3": "Digital Humans & Character Animation",
    "1.4.4": "3D & World Models",
    "1.4.5": "TTS & Voice Cloning",
    "1.4.6": "ASR & Realtime Voice",
    "1.4.7": "Music & Audio Generation",
    "1.4.8": "Vision Understanding & OCR",
    "1.4.9": "Omni Foundation Models",
    "3.2.1": "Coding Agents",
    "3.2.2": "GUI & Browser Agents",
    "3.2.3": "Multi-Agent Collaboration",
    "3.2.4": "Agent Frameworks & Platforms",
    "3.2.5": "Memory Tools & Infrastructure",
    "3.2.6": "Research & Data Analysis Agents",
    "3.2.7": "Enterprise & Vertical Agents",
    "3.2.8": "General & Personal Agents",
    "8.7.2": "Knowledge Graph Tools",
    "8.7.3": "Knowledge Graph Platforms",
    "10.paddle.2": "Baidu PaddlePaddle (Part 2)",
    "12.1": "Game Engines & 3D Infrastructure",
}

GITHUB_RESERVED_OWNERS = frozenset(
    {
        "about",
        "collections",
        "customer-stories",
        "enterprise",
        "events",
        "explore",
        "features",
        "issues",
        "join",
        "login",
        "marketplace",
        "new",
        "notifications",
        "orgs",
        "pricing",
        "pulls",
        "readme",
        "search",
        "security",
        "settings",
        "site",
        "sponsors",
        "stars",
        "team",
        "topics",
        "trending",
    }
)
SELF_GITHUB_REPOS = frozenset({"tingaicompass/ai-compass"})

HF_RESERVED_ROOTS = frozenset(
    {
        "blog",
        "chat",
        "collections",
        "datasets",
        "docs",
        "enterprise",
        "inference",
        "join",
        "learn",
        "login",
        "models",
        "organizations",
        "papers",
        "posts",
        "pricing",
        "settings",
        "spaces",
        "tasks",
    }
)

BADGE_IMAGE_PATTERNS: tuple[str, ...] = (
    "shields.io",
    "badgen.net",
    "star-history",
    "contrib.rocks",
    "komarev.com",
    "visitor-badge",
    "hits.seeyoufarm",
    "codecov.io",
    "coveralls.io",
    "travis-ci",
    "circleci.com",
    "avatars.githubusercontent.com",
    "repobeats.axiom.co",
    "trendshift.io",
    "producthunt.com/widgets",
    "opencollective.com",
    "buymeacoffee.com",
    "ko-fi.com",
    "favicon",
)

IGNORED_CONTENT_HOSTS = frozenset(
    {
        "img.shields.io",
        "shields.io",
        "badgen.net",
        "pic1.imgdb.cn",
        "pic.imgdb.cn",
        "i.imgur.com",
        "star-history.com",
        "contrib.rocks",
        "komarev.com",
    }
)

LOW_PRIORITY_URL_PATTERNS: tuple[str, ...] = (
    "t.zsxq.com",
    "blog.csdn.net/sinat_39620217",
    "toutiao.com/c/user/token/",
)

FOOTER_START_RE = re.compile(r"^\*\*\[⬆ 返回README目录", re.MULTILINE)

NUMBERED_DIR_RE = re.compile(r"^\d+")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
H2_RE = re.compile(r"^##\s+(.*?)\s*$")
H1_RE = re.compile(r"^#\s+(.*?)\s*$")
HRULE_RE = re.compile(r"^\s*[-*_]{3,}\s*$")
ANCHOR_TAG_RE = re.compile(r"""<a\s+[^>]*\b(?:id|name)=["']([^"']+)["'][^>]*>\s*(?:</a>)?""", re.IGNORECASE)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
MD_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<url>[^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
HTML_IMG_RE = re.compile(r"""<img\b[^>]*>""", re.IGNORECASE)
IMG_SRC_RE = re.compile(r"""\bsrc=["']([^"']+)["']""", re.IGNORECASE)
IMG_ALT_RE = re.compile(r"""\balt=["']([^"']*)["']""", re.IGNORECASE)
MD_LINK_RE = re.compile(r"(?<!!)\[(?P<label>[^\]]+)\]\((?P<url>https?://[^)\s]+)\)")
BARE_URL_RE = re.compile(r"https?://[^\s)\]>\"'`，。；：！？、“”‘’（）【】《》\u3000-\u303f\uff00-\uffef\u4e00-\u9fff]+")
WEEKLY_REPORT_DATE_RE = re.compile(r"weekly_report_(\d{4})(\d{2})(\d{2})")
ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
CURATED_YEAR_RE = re.compile(r"curated-(20\d{2})-")
ISSUE_MARKER_RE = re.compile(r"github-issue-resource:\s*#?\d+", re.IGNORECASE)
ISSUE_ANCHOR_RE = re.compile(r"^github-issue-\d+$", re.IGNORECASE)
WEEKLY_ROUTE_RE = re.compile(r"weekly-item-|ai-compass-weekly-highlight-sync:route", re.IGNORECASE)
COVER_BLOCK_RE = re.compile(
    r"<!--\s*ai-compass:cover\s+start\s*-->(.*?)<!--\s*ai-compass:cover\s+end\s*-->",
    re.DOTALL,
)
META_COMMENT_RE = re.compile(r"<!--\s*ai-compass:meta\b[^>]*-->")
BADGE_BLOCK_RE = re.compile(
    r"<!--\s*ai-compass:badge\s+start\s*-->.*?<!--\s*ai-compass:badge\s+end\s*-->",
    re.DOTALL,
)
STATUS_NOTE_BLOCK_RE = re.compile(
    r"<!--\s*ai-compass:status-note\s+start\s*-->.*?<!--\s*ai-compass:status-note\s+end\s*-->",
    re.DOTALL,
)

GITHUB_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+?)(?:\.git)?(?:/|$|\?|#)",
    re.IGNORECASE,
)
HF_URL_RE = re.compile(
    r"^https?://(?:www\.)?huggingface\.co/(?:(models|datasets|spaces)/)?([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)(?:/|$|\?|#)",
    re.IGNORECASE,
)

PREFERRED_LABEL_KEYWORDS: tuple[str, ...] = (
    "github",
    "源码",
    "仓库",
    "代码",
    "repo",
    "source",
    "官网",
    "官方网站",
    "主页",
    "项目主页",
    "official",
    "website",
    "homepage",
    "huggingface",
    "模型",
    "在线体验",
    "demo",
)

ANTI_BOT_HTTP_CODES = frozenset({401, 403, 405, 406, 429, 503})
TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
DEAD_HTTP_CODES = frozenset({404, 410})


@dataclass(frozen=True)
class TopicSpec:
    topic_id: str
    module_id: str
    module_title_zh: str
    module_title_en: str
    title_zh: str
    title_en: str
    repo_path: str


@dataclass
class SectionRecord:
    topic: TopicSpec
    heading_line: int  # 0-indexed line index of `## ...`
    body_start: int  # 0-indexed line index right after `## ...`
    body_end: int  # 0-indexed exclusive end line index
    title: str
    anchor: str
    pre_context: str
    body_text: str
    primary_url: str
    github_repo: str | None
    hf_repo: str | None
    hf_kind: str | None
    open_source: bool
    has_image: bool
    image_url: str
    image_source: str
    summary: str
    source_channel: str
    recorded_date: str | None


@dataclass
class ProbeResult:
    lifecycle: str
    status_reason: str
    stars: int | None = None
    pushed_at: str | None = None
    archived: bool = False
    license_id: str | None = None
    canonical_repo: str | None = None
    http_status: int | None = None
    transient: bool = False
    probe_state: str = "ok"  # ok | dead | unavailable | skipped
    error_detail: str = ""
    checked_at: str = ""


def is_excluded_repo_path(rel_path: str) -> bool:
    """Return True when a repository-relative Markdown path is outside audit scope."""
    norm = rel_path.replace("\\", "/").lstrip("./")
    if any(norm.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return True
    name = Path(norm).name
    if name.startswith("README") or name in EXCLUDED_FILENAMES:
        return True
    return False


def _module_id_for_topic(topic_id: str, repo_path: str) -> str:
    prefix = topic_id.split(".", 1)[0]
    if prefix.isdigit():
        return prefix
    m = re.match(r"^(\d+)", Path(repo_path).parts[0] if Path(repo_path).parts else "")
    return m.group(1) if m else "0"


def _derive_subtopic_title_zh(repo_path: str, file_path: Path) -> str:
    stem = Path(repo_path).stem
    cleaned = re.sub(r"^\d+(?:\.\d+)*\s*", "", stem).strip()
    if file_path.is_file():
        try:
            for line in file_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:20]:
                m = H1_RE.match(line)
                if m:
                    h1 = re.sub(r"^\d+(?:\.\d+)*\s*", "", m.group(1)).strip()
                    if h1:
                        return h1
        except OSError:
            pass
    return cleaned or stem


def _parse_topics_yaml_minimal(text: str) -> list[dict[str, Any]]:
    """Minimal fallback parser for topics_catalog when PyYAML is unavailable."""
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    current_sub: dict[str, Any] | None = None
    in_catalog = False
    in_subtopics = False
    for raw in text.splitlines():
        if raw.startswith("topics_catalog:"):
            in_catalog = True
            continue
        if in_catalog and raw and not raw.startswith((" ", "#")):
            break
        if not in_catalog:
            continue
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 2 and stripped.startswith("- id:"):
            val = stripped.split(":", 1)[1].strip().strip('"').strip("'")
            current = {"id": val, "subtopics": []}
            entries.append(current)
            current_sub = None
            in_subtopics = False
        elif indent == 4 and current is not None:
            if stripped == "subtopics:":
                in_subtopics = True
            elif ":" in stripped:
                in_subtopics = False
                k, v = stripped.split(":", 1)
                current[k.strip()] = v.strip().strip('"').strip("'")
        elif indent == 6 and in_subtopics and current is not None and stripped.startswith("- id:"):
            val = stripped.split(":", 1)[1].strip().strip('"').strip("'")
            current_sub = {"id": val}
            current["subtopics"].append(current_sub)
        elif indent == 8 and in_subtopics and current_sub is not None and ":" in stripped:
            k, v = stripped.split(":", 1)
            current_sub[k.strip()] = v.strip().strip('"').strip("'")
    return entries


def discover_core_topics(repo_root: Path) -> list[TopicSpec]:
    """Discover all core project/model/tool topic Markdown files under repo_root."""
    resolved_root = repo_root.expanduser().resolve()
    topics_yaml = resolved_root / "content-meta" / "topics.yaml"
    specs: list[TopicSpec] = []
    seen_paths: set[str] = set()

    catalog: list[dict[str, Any]] = []
    if topics_yaml.is_file():
        raw_text = topics_yaml.read_text(encoding="utf-8")
        if yaml is not None:
            loaded = yaml.safe_load(raw_text)
            if isinstance(loaded, dict) and isinstance(loaded.get("topics_catalog"), list):
                catalog = [item for item in loaded["topics_catalog"] if isinstance(item, dict)]
        else:
            catalog = _parse_topics_yaml_minimal(raw_text)

    for entry in catalog:
        topic_id = str(entry.get("id", "")).strip()
        repo_path = str(entry.get("repo_path", "")).strip().replace("\\", "/")
        title_zh = str(entry.get("title_zh", "")).strip() or topic_id
        title_en = str(entry.get("title_en", "")).strip() or title_zh
        if repo_path.endswith(".md") and not is_excluded_repo_path(repo_path):
            full_path = resolved_root / repo_path
            if full_path.is_file() and repo_path not in seen_paths:
                seen_paths.add(repo_path)
                module_id = _module_id_for_topic(topic_id, repo_path)
                mod_zh, mod_en = MODULE_TITLES.get(module_id, (title_zh, title_en))
                specs.append(
                    TopicSpec(
                        topic_id=topic_id,
                        module_id=module_id,
                        module_title_zh=mod_zh,
                        module_title_en=mod_en,
                        title_zh=title_zh,
                        title_en=title_en,
                        repo_path=repo_path,
                    )
                )
        for sub in entry.get("subtopics") or []:
            if not isinstance(sub, dict):
                continue
            sub_id = str(sub.get("id", "")).strip()
            sub_path = str(sub.get("repo_path", "")).strip().replace("\\", "/")
            if not sub_path.endswith(".md") or is_excluded_repo_path(sub_path):
                continue
            full_sub = resolved_root / sub_path
            if not full_sub.is_file() or sub_path in seen_paths:
                continue
            seen_paths.add(sub_path)
            sub_zh = str(sub.get("title_zh", "")).strip() or _derive_subtopic_title_zh(sub_path, full_sub)
            sub_en = (
                str(sub.get("title_en", "")).strip()
                or SUBTOPIC_TITLES_EN.get(sub_id)
                or str(sub.get("slug", sub_id)).replace("-", " ").title()
            )
            module_id = _module_id_for_topic(sub_id, sub_path)
            mod_zh, mod_en = MODULE_TITLES.get(module_id, (sub_zh, sub_en))
            specs.append(
                TopicSpec(
                    topic_id=sub_id,
                    module_id=module_id,
                    module_title_zh=mod_zh,
                    module_title_en=mod_en,
                    title_zh=sub_zh,
                    title_en=sub_en,
                    repo_path=sub_path,
                )
            )

    # Also catch any numbered-dir topic file not listed in topics.yaml.
    for child in sorted(resolved_root.iterdir()):
        if not child.is_dir() or not NUMBERED_DIR_RE.match(child.name):
            continue
        for md_file in sorted(child.rglob("*.md")):
            if not md_file.is_file():
                continue
            rel = md_file.relative_to(resolved_root).as_posix()
            if rel in seen_paths or is_excluded_repo_path(rel):
                continue
            seen_paths.add(rel)
            stem = md_file.stem
            id_match = re.match(r"^(\d+(?:\.\d+)*)", stem)
            topic_id = id_match.group(1) if id_match else Path(rel).parts[0].split(" ", 1)[0]
            module_id = _module_id_for_topic(topic_id, rel)
            title_zh = _derive_subtopic_title_zh(rel, md_file)
            mod_zh, mod_en = MODULE_TITLES.get(module_id, (title_zh, title_zh))
            specs.append(
                TopicSpec(
                    topic_id=topic_id,
                    module_id=module_id,
                    module_title_zh=mod_zh,
                    module_title_en=mod_en,
                    title_zh=title_zh,
                    title_en=SUBTOPIC_TITLES_EN.get(topic_id, title_zh),
                    repo_path=rel,
                )
            )

    return specs


def slugify_title(title: str) -> str:
    """Produce a deterministic URL-safe ASCII slug for an entry title."""
    cleaned = re.sub(r"^\d+(?:\.\d+)*\s*[.、]\s*", "", title).strip()
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "-", cleaned.lower()).strip("-")
    if len(ascii_part) >= 3:
        return ascii_part[:48].rstrip("-")
    digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
    if ascii_part:
        return f"{ascii_part}-{digest}"
    return f"item-{digest}"


def is_badge_or_noise_image(url: str, alt: str = "") -> bool:
    """Return True when an image URL or alt text looks like a badge, icon, or widget."""
    low_url = url.lower().strip()
    low_alt = alt.lower().strip()
    if not low_url or low_url.startswith("data:"):
        return True
    if any(pat in low_url for pat in BADGE_IMAGE_PATTERNS):
        return True
    if "/actions/workflows/" in low_url or "/workflows/" in low_url and "badge" in low_url:
        return True
    try:
        parsed = urllib.parse.urlparse(low_url)
    except ValueError:
        return True
    path_low = parsed.path
    if path_low.endswith(".ico"):
        return True
    if path_low.endswith(".svg"):
        svg_noise = ("badge", "shield", "icon", "star", "license", "build", "status", "ci", "logo-small")
        if any(tok in path_low or tok in low_alt or tok in parsed.query for tok in svg_noise):
            return True
        if "style=" in parsed.query:
            return True
    if "badge" in low_alt and len(low_alt) <= 24:
        return True
    return False


def _clean_trailing_url(url: str) -> str:
    return url.rstrip(".,;:!?)》」】>\"'")


def parse_github_repo(url: str) -> str | None:
    """Extract canonical ``owner/repo`` from a GitHub URL, or None if not a valid repo."""
    m = GITHUB_URL_RE.match(url.strip())
    if not m:
        return None
    owner, repo = m.group(1), m.group(2)
    if owner.lower() in GITHUB_RESERVED_OWNERS:
        return None
    full = f"{owner}/{repo}"
    if full.lower() in SELF_GITHUB_REPOS:
        return None
    return full


def parse_hf_repo(url: str) -> tuple[str | None, str | None]:
    """Extract ``(kind, org/name)`` from a HuggingFace URL."""
    m = HF_URL_RE.match(url.strip())
    if not m:
        return None, None
    kind, owner, name = m.group(1), m.group(2), m.group(3)
    if not kind and owner.lower() in HF_RESERVED_ROOTS:
        return None, None
    if name.lower() in {"resolve", "blob", "tree", "raw", "discussions"}:
        return None, None
    return kind or "models", f"{owner}/{name}"


def is_low_priority_url(url: str) -> bool:
    """Return True for community/footer/self-repo URLs that should not become primary_url."""
    low = url.strip().lower()
    if not low:
        return False
    if "github.com/tingaicompass/ai-compass" in low:
        return True
    try:
        host = urllib.parse.urlparse(low).netloc.lower()
    except ValueError:
        host = ""
    if host == "t.zsxq.com" or host.endswith(".t.zsxq.com"):
        return True
    return any(pat in low for pat in LOW_PRIORITY_URL_PATTERNS)


def _extract_links_and_repos(
    body_text: str,
) -> tuple[str, str | None, str | None, str | None, bool]:
    """Extract primary URL, github_repo, hf_repo, hf_kind, and open_source flag."""
    # Strip trailing page footer so footer community links never pollute the last entry.
    cleaned = body_text
    footer_match = FOOTER_START_RE.search(cleaned)
    if footer_match:
        cleaned = cleaned[: footer_match.start()]
    # Strip fenced code blocks, managed blocks, and image syntax so managed links/CDNs are not mistaken for project links.
    cleaned = BADGE_BLOCK_RE.sub("", cleaned)
    cleaned = STATUS_NOTE_BLOCK_RE.sub("", cleaned)
    cleaned = COVER_BLOCK_RE.sub("", cleaned)
    cleaned = re.sub(r"(?ms)^(`{3,}|~{3,}).*?^\1\s*$", "", cleaned)
    cleaned = HTML_COMMENT_RE.sub("", cleaned)
    cleaned = MD_IMAGE_RE.sub("", cleaned)
    cleaned = HTML_IMG_RE.sub("", cleaned)

    candidates: list[tuple[bool, int, str, str]] = []
    seen_urls: set[str] = set()

    def add_candidate(raw_url: str, label: str, base_priority: int) -> None:
        url = _clean_trailing_url(html.unescape(raw_url.strip()))
        if not url.startswith(("http://", "https://")) or url in seen_urls:
            return
        try:
            parsed = urllib.parse.urlparse(url)
        except ValueError:
            return
        host = parsed.netloc.lower()
        if not host:
            return
        if host in IGNORED_CONTENT_HOSTS or "github.com/tingaicompass/ai-compass" in url.lower():
            return
        if is_badge_or_noise_image(url, "") and parsed.path.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")):
            return
        seen_urls.add(url)
        low_priority = is_low_priority_url(url)
        score = base_priority
        low_label = label.lower()
        if any(kw in low_label for kw in PREFERRED_LABEL_KEYWORDS):
            score += 40
        if "github.com/" in url.lower() and parse_github_repo(url):
            score += 25
            # Prefer repo root links over deep blob/issue links.
            if re.match(r"^https?://(?:www\.)?github\.com/[^/]+/[^/]+/?$", url, re.IGNORECASE):
                score += 10
        elif "huggingface.co/" in url.lower() and parse_hf_repo(url)[1]:
            score += 20
        elif "weeklyhighlights" in url.lower():
            score -= 50
        if low_priority:
            score -= 200
        candidates.append((not low_priority, score, label, url))

    for m in MD_LINK_RE.finditer(cleaned):
        add_candidate(m.group("url"), m.group("label"), 50)
    for m in BARE_URL_RE.finditer(cleaned):
        add_candidate(m.group(0), "", 10)

    github_repo: str | None = None
    hf_repo: str | None = None
    hf_kind: str | None = None
    primary_url = ""

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if candidates:
        primary_url = candidates[0][3]

    for _, _, _, url in candidates:
        if github_repo is None:
            gh = parse_github_repo(url)
            if gh:
                github_repo = gh
        if hf_repo is None:
            kind, hf = parse_hf_repo(url)
            if hf:
                hf_kind, hf_repo = kind, hf

    has_alt_oss = any(
        any(h in url.lower() for h in ("gitlab.com/", "gitee.com/", "codeberg.org/", "gitcode.com/"))
        for _, _, _, url in candidates
    )
    open_source = bool(github_repo or hf_repo or has_alt_oss)
    return primary_url, github_repo, hf_repo, hf_kind, open_source


def _extract_existing_image(body_text: str, repo_root: Path, md_path: Path) -> tuple[bool, str, str]:
    """Extract an existing non-badge image reference from a section body."""
    cover_m = COVER_BLOCK_RE.search(body_text)
    search_order = [cover_m.group(1), body_text] if cover_m else [body_text]

    for idx, chunk in enumerate(search_order):
        from_cover = bool(cover_m and idx == 0)
        urls_with_alt: list[tuple[str, str]] = []
        for m in MD_IMAGE_RE.finditer(chunk):
            urls_with_alt.append((m.group("url").strip(), m.group("alt").strip()))
        for m in HTML_IMG_RE.finditer(chunk):
            tag = m.group(0)
            src_m = IMG_SRC_RE.search(tag)
            if not src_m:
                continue
            alt_m = IMG_ALT_RE.search(tag)
            urls_with_alt.append((src_m.group(1).strip(), alt_m.group(1).strip() if alt_m else ""))

        for raw_url, alt in urls_with_alt:
            if is_badge_or_noise_image(raw_url, alt):
                continue
            url = html.unescape(raw_url)
            if "opengraph.githubassets.com" in url.lower():
                return True, url, "github_og"
            if not url.startswith(("http://", "https://")):
                resolved = (md_path.parent / url).resolve()
                try:
                    rel = resolved.relative_to(repo_root.resolve()).as_posix()
                except ValueError:
                    rel = url
                if rel.startswith("picture/projects/"):
                    return True, rel, "local_webp"
                if from_cover:
                    return True, rel, "local_webp"
                return True, rel, "existing"
            if from_cover and "github" in url.lower() and "raw.githubusercontent.com" in url.lower():
                return True, url, "github_readme"
            return True, url, "existing"
    return False, "", "none"


def _extract_source_and_date(pre_context: str, body_text: str, anchor: str) -> tuple[str, str | None]:
    """Infer source channel (weekly|issue|curated) and best-effort recorded date."""
    # Strip managed annotation blocks before scanning dates so checked=<date> or badge dates never self-refresh stale items.
    clean_body = BADGE_BLOCK_RE.sub("", body_text)
    clean_body = STATUS_NOTE_BLOCK_RE.sub("", clean_body)
    clean_body = COVER_BLOCK_RE.sub("", clean_body)
    clean_body = META_COMMENT_RE.sub("", clean_body)
    combined = pre_context + "\n" + clean_body[:1000]
    if ISSUE_MARKER_RE.search(combined) or ISSUE_ANCHOR_RE.match(anchor) or "收录申请 #" in clean_body:
        date_m = ISO_DATE_RE.search(clean_body[:1200])
        return "issue", date_m.group(1) if date_m else None

    if WEEKLY_ROUTE_RE.search(combined) or "周报归档：" in clean_body or "weekly_report_" in clean_body:
        archive_line_m = re.search(r"周报归档：[^\n]*?(20\d{2}-\d{2}-\d{2})", clean_body[:800])
        if archive_line_m:
            return "weekly", archive_line_m.group(1)
        fn_m = WEEKLY_REPORT_DATE_RE.search(combined)
        if fn_m:
            return "weekly", f"{fn_m.group(1)}-{fn_m.group(2)}-{fn_m.group(3)}"
        date_m = ISO_DATE_RE.search(clean_body[:800])
        return "weekly", date_m.group(1) if date_m else None

    # Curated entry: check explicit date strings first, then curated-YYYY anchor.
    date_m = re.search(r"(?:核验日期|收录日期|更新日期|发布日期|最近更新)[：:\s]*(20\d{2}-\d{2}-\d{2})", clean_body[:1000])
    if date_m:
        return "curated", date_m.group(1)
    any_date = ISO_DATE_RE.search(clean_body[:600])
    if any_date:
        return "curated", any_date.group(1)
    year_m = CURATED_YEAR_RE.search(anchor)
    if year_m:
        return "curated", f"{year_m.group(1)}-06-01"
    return "curated", None


def _extract_summary(body_text: str, max_len: int = 180) -> str:
    """Build a concise plain-text summary (<= max_len chars) from a section body."""
    cleaned = BADGE_BLOCK_RE.sub("", body_text)
    cleaned = STATUS_NOTE_BLOCK_RE.sub("", cleaned)
    cleaned = COVER_BLOCK_RE.sub("", cleaned)
    cleaned = HTML_COMMENT_RE.sub("", cleaned)
    cleaned = re.sub(r"(?ms)^(`{3,}|~{3,}).*?^\1\s*$", "", cleaned)
    cleaned = MD_IMAGE_RE.sub("", cleaned)
    cleaned = HTML_IMG_RE.sub("", cleaned)

    parts: list[str] = []
    for raw in cleaned.splitlines():
        line = raw.strip()
        if not line:
            if parts:
                break
            continue
        if HRULE_RE.match(line) or line.startswith("#") or line.startswith("<a "):
            continue
        if line.startswith(">"):
            # Skip archive/metadata/status header blockquotes.
            if any(k in line for k in ("周报归档", "原始周报文件", "维护状态", "所属模块")):
                continue
            line = line.lstrip(">").strip()
        if re.match(r"^\[[^\]]+\]\([^)]+\)(?:\s*[·|]\s*\[[^\]]+\]\([^)]+\))*\s*$", line):
            continue
        line = MD_LINK_RE.sub(lambda m: m.group("label"), line)
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
        line = re.sub(r"<[^>]+>", "", line)
        line = re.sub(r"[*_`~]+", "", line)
        line = re.sub(r"^\s*[-*•]\s+", "", line)
        line = html.unescape(line).strip()
        if line:
            parts.append(line)
        if sum(len(p) for p in parts) >= max_len:
            break

    summary = re.sub(r"\s+", " ", " ".join(parts)).strip()
    if len(summary) > max_len:
        summary = summary[: max_len - 1].rstrip(" ,;，；、。") + "…"
    return summary


def find_header_insert_offset(lines: list[str], body_start: int, body_end: int) -> int:
    """Return line index immediately after any anchor/source HTML comments right below H2."""
    idx = body_start
    while idx < body_end:
        stripped = lines[idx].strip()
        if not stripped:
            # Look ahead: only consume blank line if another anchor/source comment follows.
            look = idx + 1
            while look < body_end and not lines[look].strip():
                look += 1
            if look < body_end and _is_preserved_header_marker(lines[look].strip()):
                idx = look
                continue
            break
        if _is_preserved_header_marker(stripped):
            idx += 1
            continue
        break
    return idx


def _is_preserved_header_marker(stripped: str) -> bool:
    if META_COMMENT_RE.fullmatch(stripped):
        return False
    if ANCHOR_TAG_RE.fullmatch(stripped):
        return True
    if stripped.startswith("<!--") and stripped.endswith("-->"):
        if any(
            marker in stripped
            for marker in (
                "github-issue-resource",
                "ai-compass-weekly-highlight-sync",
            )
        ):
            return True
    return False


def _collect_pre_context(lines: list[str], heading_line: int) -> tuple[str, str | None]:
    """Inspect lines directly above H2 to locate existing anchors and source comments."""
    collected: list[str] = []
    anchor: str | None = None
    idx = heading_line - 1
    while idx >= 0 and len(collected) < 8:
        stripped = lines[idx].strip()
        if not stripped or HRULE_RE.match(stripped):
            idx -= 1
            continue
        if stripped.startswith("<!--") or ANCHOR_TAG_RE.fullmatch(stripped):
            collected.append(stripped)
            if anchor is None:
                m = ANCHOR_TAG_RE.search(stripped)
                if m:
                    anchor = m.group(1).strip()
            idx -= 1
            continue
        break
    collected.reverse()
    return "\n".join(collected), anchor


def parse_topic_sections(topic: TopicSpec, repo_root: Path) -> list[SectionRecord]:
    """Parse all formal H2 project sections inside a topic Markdown file."""
    md_path = repo_root / topic.repo_path
    text = md_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    headings: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(lines):
        fm = FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue
        if in_fence:
            continue
        hm = H2_RE.match(line)
        if hm:
            headings.append((idx, hm.group(1).strip()))

    records: list[SectionRecord] = []
    used_anchors: dict[str, int] = {}

    for pos, (h_idx, title) in enumerate(headings):
        if title in PAGE_CHROME_H2:
            continue
        body_start = h_idx + 1
        body_end = headings[pos + 1][0] if pos + 1 < len(headings) else len(lines)
        # Exclude trailing pre-context lines belonging to the NEXT H2 heading.
        if pos + 1 < len(headings):
            trim = body_end - 1
            while trim >= body_start:
                s = lines[trim].strip()
                if not s or HRULE_RE.match(s) or ANCHOR_TAG_RE.fullmatch(s) or (
                    s.startswith("<!--")
                    and s.endswith("-->")
                    and ("github-issue-resource" in s or "ai-compass-weekly-highlight-sync" in s)
                ):
                    trim -= 1
                    continue
                break
            body_end_effective = trim + 1
        else:
            body_end_effective = body_end

        pre_context, pre_anchor = _collect_pre_context(lines, h_idx)
        body_text = "\n".join(lines[body_start:body_end_effective])

        anchor = pre_anchor
        if not anchor:
            post_check = "\n".join(lines[body_start : min(body_end_effective, body_start + 5)])
            am = ANCHOR_TAG_RE.search(post_check)
            if am:
                anchor = am.group(1).strip()
        if not anchor:
            anchor = slugify_title(title)

        count = used_anchors.get(anchor, 0) + 1
        used_anchors[anchor] = count
        if count > 1:
            anchor = f"{anchor}-{count}"

        primary_url, gh_repo, hf_repo, hf_kind, open_source = _extract_links_and_repos(body_text)
        has_image, image_url, image_source = _extract_existing_image(body_text, repo_root, md_path)
        source_channel, recorded_date = _extract_source_and_date(pre_context, body_text, anchor)
        summary = _extract_summary(body_text)

        records.append(
            SectionRecord(
                topic=topic,
                heading_line=h_idx,
                body_start=body_start,
                body_end=body_end_effective,
                title=title,
                anchor=anchor,
                pre_context=pre_context,
                body_text=body_text,
                primary_url=primary_url,
                github_repo=gh_repo,
                hf_repo=hf_repo,
                hf_kind=hf_kind,
                open_source=open_source,
                has_image=has_image,
                image_url=image_url,
                image_source=image_source,
                summary=summary,
                source_channel=source_channel,
                recorded_date=recorded_date,
            )
        )
    return records


def _parse_iso_date(value: str | None) -> dt.date | None:
    if not value:
        return None
    try:
        return dt.date.fromisoformat(value[:10])
    except ValueError:
        return None


def classify_date_lifecycle(
    pushed_at: str | None,
    today: dt.date,
    *,
    active_reason: str,
    stale_reason: str,
    archived_reason: str,
    archived: bool = False,
) -> tuple[str, str]:
    """Classify lifecycle status from an ISO date string."""
    if archived:
        return "archived", archived_reason
    parsed = _parse_iso_date(pushed_at)
    if parsed is None:
        return "stale", stale_reason
    age_days = (today - parsed).days
    if age_days <= 365:
        return "active", active_reason
    if age_days <= 730:
        return "stale", stale_reason
    return "archived", archived_reason


def conservative_fallback(
    recorded_date: str | None,
    today: dt.date,
    *,
    prefix: str,
    error_detail: str = "",
) -> ProbeResult:
    """Never misclassify rate-limited or transient failures as dead links."""
    parsed = _parse_iso_date(recorded_date)
    if parsed is not None and (today - parsed).days <= 365:
        return ProbeResult(
            lifecycle="active",
            status_reason=f"{prefix}_recent_record",
            pushed_at=recorded_date,
            transient=True,
            probe_state="unavailable",
            error_detail=error_detail,
            checked_at=today.isoformat(),
        )
    return ProbeResult(
        lifecycle="stale",
        status_reason=f"{prefix}_conservative_stale",
        pushed_at=recorded_date,
        transient=True,
        probe_state="unavailable",
        error_detail=error_detail,
        checked_at=today.isoformat(),
    )


def _sanitize_request_url(url: str) -> str:
    """Percent-encode non-ASCII URL components and IDNA-encode hosts for urllib."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return url
    netloc = parts.netloc
    if any(ord(ch) > 127 for ch in netloc):
        try:
            userinfo, sep, hostport = netloc.rpartition("@")
            if ":" in hostport and not hostport.endswith("]"):
                host, port = hostport.rsplit(":", 1)
                netloc = f"{userinfo}{sep}{host.encode('idna').decode('ascii')}:{port}"
            else:
                netloc = f"{userinfo}{sep}{hostport.encode('idna').decode('ascii')}"
        except (UnicodeError, ValueError):
            pass
    path = urllib.parse.quote(parts.path, safe="/%:@!$&'()*+,;=-._~")
    query = urllib.parse.quote(parts.query, safe="=%&/?:@!$'()*+,;-._~")
    fragment = urllib.parse.quote(parts.fragment, safe="")
    return urllib.parse.urlunsplit((parts.scheme, netloc, path, query, fragment))


def _default_http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
    max_read_bytes: int = 1024 * 1024,
) -> tuple[int, dict[str, str], bytes]:
    """Perform an HTTP request using urllib and return (status, headers, body)."""
    safe_url = _sanitize_request_url(url)
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        for k, v in headers.items():
            if k.lower() == "referer" and any(ord(ch) > 127 for ch in v):
                req_headers[k] = _sanitize_request_url(v)
            else:
                req_headers[k] = v
    req = urllib.request.Request(safe_url, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        body = b"" if method == "HEAD" else resp.read(max_read_bytes)
        return int(status), resp_headers, body


HttpRequestFn = Callable[..., tuple[int, dict[str, str], bytes]]


class AuditCache:
    """Thread-safe JSON checkpoint cache stored under ``.audit-cache/``."""

    def __init__(self, cache_dir: Path, ttl_days: int = 7) -> None:
        self.cache_dir = cache_dir
        self.ttl_days = ttl_days
        self._lock = threading.Lock()
        self._stores: dict[str, dict[str, dict[str, Any]]] = {
            "github": self._load("github.json"),
            "hf": self._load("hf.json"),
            "http": self._load("http.json"),
        }

    def _load(self, name: str) -> dict[str, dict[str, Any]]:
        path = self.cache_dir / name
        if not path.is_file():
            return {}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def get(self, bucket: str, key: str, today: dt.date, *, ignore_ttl: bool = False) -> dict[str, Any] | None:
        with self._lock:
            entry = self._stores.get(bucket, {}).get(key.lower())
        if not isinstance(entry, dict):
            return None
        if not ignore_ttl:
            if entry.get("transient"):
                return None
            checked = _parse_iso_date(entry.get("checked_at"))
            if checked is None or (today - checked).days > self.ttl_days:
                return None
        return dict(entry)

    def put(self, bucket: str, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._stores.setdefault(bucket, {})[key.lower()] = dict(value)

    def save(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            for bucket, data in self._stores.items():
                path = self.cache_dir / f"{bucket}.json"
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
                tmp.replace(path)


def _cached_to_probe(cached: dict[str, Any]) -> ProbeResult:
    return ProbeResult(
        lifecycle=str(cached.get("lifecycle", "stale")),
        status_reason=str(cached.get("status_reason", "cached")),
        stars=cached.get("stars") if isinstance(cached.get("stars"), int) else None,
        pushed_at=cached.get("pushed_at") if isinstance(cached.get("pushed_at"), str) else None,
        archived=bool(cached.get("archived", False)),
        license_id=cached.get("license_id") if isinstance(cached.get("license_id"), str) else None,
        canonical_repo=cached.get("canonical_repo") if isinstance(cached.get("canonical_repo"), str) else None,
        http_status=cached.get("http_status") if isinstance(cached.get("http_status"), int) else None,
        transient=bool(cached.get("transient", False)),
        probe_state=str(cached.get("probe_state", "ok")),
        error_detail=str(cached.get("error_detail", "")),
        checked_at=str(cached.get("checked_at", "")),
    )


def _probe_to_cache(result: ProbeResult) -> dict[str, Any]:
    return {
        "lifecycle": result.lifecycle,
        "status_reason": result.status_reason,
        "stars": result.stars,
        "pushed_at": result.pushed_at,
        "archived": result.archived,
        "license_id": result.license_id,
        "canonical_repo": result.canonical_repo,
        "http_status": result.http_status,
        "transient": result.transient,
        "probe_state": result.probe_state,
        "error_detail": result.error_detail,
        "checked_at": result.checked_at,
    }


def _reclassify_from_cached_metadata(cached: dict[str, Any], recorded_date: str | None, today: dt.date) -> ProbeResult:
    """Apply fresh date cutoffs when reusing a cached GitHub/HF/HTTP metadata record."""
    res = _cached_to_probe(cached)
    if res.probe_state == "dead":
        return res
    if res.probe_state == "unavailable":
        return conservative_fallback(
            recorded_date,
            today,
            prefix=res.status_reason.split("_recent_record")[0].split("_conservative_stale")[0] or "probe_unavailable",
            error_detail=res.error_detail,
        )
    if res.status_reason.startswith("github_"):
        lc, reason = classify_date_lifecycle(
            res.pushed_at,
            today,
            active_reason="github_active_within_365d",
            stale_reason="github_stale_365_to_730d",
            archived_reason="github_archived" if res.archived else "github_inactive_over_730d",
            archived=res.archived,
        )
        res.lifecycle, res.status_reason = lc, reason
    elif res.status_reason.startswith("hf_"):
        lc, reason = classify_date_lifecycle(
            res.pushed_at,
            today,
            active_reason="hf_active_within_365d",
            stale_reason="hf_stale_365_to_730d",
            archived_reason="hf_archived" if res.archived else "hf_inactive_over_730d",
            archived=res.archived,
        )
        res.lifecycle, res.status_reason = lc, reason
    elif res.status_reason.startswith("site_"):
        parsed = _parse_iso_date(recorded_date)
        if parsed is not None and (today - parsed).days <= 365:
            res.lifecycle = "active"
            res.status_reason = "site_alive_recent_record"
        elif parsed is not None:
            res.lifecycle = "stale"
            res.status_reason = "site_alive_no_recent_update"
        else:
            res.lifecycle = "stale"
            res.status_reason = "site_alive_no_update_record"
        res.pushed_at = recorded_date
    return res


def probe_github_repo(
    repo: str,
    recorded_date: str | None,
    today: dt.date,
    *,
    cache: AuditCache,
    offline_cache: bool = False,
    token: str | None = None,
    timeout: float = 10.0,
    http_fn: HttpRequestFn = _default_http_request,
    max_retries: int = 2,
) -> ProbeResult:
    """Probe a GitHub repository via REST API with rate-limit safety."""
    cached = cache.get("github", repo, today, ignore_ttl=offline_cache)
    if cached is not None:
        return _reclassify_from_cached_metadata(cached, recorded_date, today)
    if offline_cache:
        return conservative_fallback(
            recorded_date, today, prefix="github_offline_uncached", error_detail="offline cache miss"
        )

    api_url = f"https://api.github.com/repos/{urllib.parse.quote(repo, safe='/')}"
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_err = ""
    last_code: int | None = None
    for attempt in range(max_retries + 1):
        try:
            status, resp_headers, raw = http_fn(api_url, method="GET", headers=headers, timeout=timeout)
            last_code = status
            if status == 200:
                data = json.loads(raw.decode("utf-8", errors="replace"))
                pushed_raw = str(data.get("pushed_at") or data.get("updated_at") or "")
                pushed_at = pushed_raw[:10] if len(pushed_raw) >= 10 else None
                archived = bool(data.get("archived") or data.get("disabled"))
                stars = data.get("stargazers_count")
                stars_val = int(stars) if isinstance(stars, int) else None
                lic = data.get("license")
                lic_id: str | None = None
                if isinstance(lic, dict):
                    spdx = lic.get("spdx_id")
                    if isinstance(spdx, str) and spdx and spdx != "NOASSERTION":
                        lic_id = spdx
                lc, reason = classify_date_lifecycle(
                    pushed_at,
                    today,
                    active_reason="github_active_within_365d",
                    stale_reason="github_stale_365_to_730d",
                    archived_reason="github_archived" if archived else "github_inactive_over_730d",
                    archived=archived,
                )
                result = ProbeResult(
                    lifecycle=lc,
                    status_reason=reason,
                    stars=stars_val,
                    pushed_at=pushed_at,
                    archived=archived,
                    license_id=lic_id,
                    canonical_repo=str(data.get("full_name") or repo),
                    http_status=200,
                    probe_state="ok",
                    checked_at=today.isoformat(),
                )
                cache.put("github", repo, _probe_to_cache(result))
                return result
            if status in DEAD_HTTP_CODES:
                result = ProbeResult(
                    lifecycle="dead",
                    status_reason=f"github_http_{status}",
                    http_status=status,
                    probe_state="dead",
                    checked_at=today.isoformat(),
                )
                cache.put("github", repo, _probe_to_cache(result))
                return result
            last_err = f"HTTP {status}"
            if status in (403, 429):
                rem = resp_headers.get("x-ratelimit-remaining", "")
                if rem == "0" or status == 403:
                    break
            if attempt < max_retries and status in TRANSIENT_HTTP_CODES:
                time.sleep(0.25 * (attempt + 1))
                continue
            break
        except urllib.error.HTTPError as exc:
            last_code = exc.code
            if exc.code in DEAD_HTTP_CODES:
                result = ProbeResult(
                    lifecycle="dead",
                    status_reason=f"github_http_{exc.code}",
                    http_status=exc.code,
                    probe_state="dead",
                    checked_at=today.isoformat(),
                )
                cache.put("github", repo, _probe_to_cache(result))
                return result
            last_err = f"HTTP {exc.code}"
            rem = exc.headers.get("X-RateLimit-Remaining", "") if exc.headers else ""
            if exc.code in (403, 429) and (rem == "0" or exc.code == 403):
                break
            if attempt < max_retries and exc.code in TRANSIENT_HTTP_CODES:
                time.sleep(0.25 * (attempt + 1))
                continue
            break
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, json.JSONDecodeError) as exc:
            last_err = type(exc).__name__
            if attempt < max_retries:
                time.sleep(0.2 * (attempt + 1))
                continue
            break

    result = conservative_fallback(
        recorded_date, today, prefix="github_probe_unavailable", error_detail=last_err
    )
    result.http_status = last_code
    return result


def probe_hf_repo(
    repo: str,
    kind: str | None,
    recorded_date: str | None,
    today: dt.date,
    *,
    cache: AuditCache,
    offline_cache: bool = False,
    timeout: float = 10.0,
    http_fn: HttpRequestFn = _default_http_request,
    max_retries: int = 2,
) -> ProbeResult:
    """Probe a HuggingFace model, dataset, or space via the Hub API."""
    kinds_to_try = [kind] if kind in {"models", "datasets", "spaces"} else ["models", "datasets", "spaces"]
    cache_key = f"{kinds_to_try[0]}:{repo}"
    cached = cache.get("hf", cache_key, today, ignore_ttl=offline_cache)
    if cached is not None:
        return _reclassify_from_cached_metadata(cached, recorded_date, today)
    if offline_cache:
        return conservative_fallback(
            recorded_date, today, prefix="hf_offline_uncached", error_detail="offline cache miss"
        )

    saw_404 = False
    last_err = ""
    last_code: int | None = None

    for candidate_kind in kinds_to_try:
        api_url = f"https://huggingface.co/api/{candidate_kind}/{urllib.parse.quote(repo, safe='/')}"
        for attempt in range(max_retries + 1):
            try:
                status, _, raw = http_fn(api_url, method="GET", headers={"Accept": "application/json"}, timeout=timeout)
                last_code = status
                if status == 200:
                    data = json.loads(raw.decode("utf-8", errors="replace"))
                    mod_raw = str(data.get("lastModified") or data.get("createdAt") or "")
                    pushed_at = mod_raw[:10] if len(mod_raw) >= 10 else None
                    disabled = bool(data.get("disabled"))
                    card_data = data.get("cardData") if isinstance(data.get("cardData"), dict) else {}
                    lic_val = card_data.get("license")
                    lic_id = lic_val if isinstance(lic_val, str) and lic_val else None
                    lc, reason = classify_date_lifecycle(
                        pushed_at,
                        today,
                        active_reason="hf_active_within_365d",
                        stale_reason="hf_stale_365_to_730d",
                        archived_reason="hf_archived" if disabled else "hf_inactive_over_730d",
                        archived=disabled,
                    )
                    result = ProbeResult(
                        lifecycle=lc,
                        status_reason=reason,
                        pushed_at=pushed_at,
                        archived=disabled,
                        license_id=lic_id,
                        canonical_repo=str(data.get("id") or repo),
                        http_status=200,
                        probe_state="ok",
                        checked_at=today.isoformat(),
                    )
                    cache.put("hf", cache_key, _probe_to_cache(result))
                    return result
                if status in DEAD_HTTP_CODES:
                    saw_404 = True
                    break
                last_err = f"HTTP {status}"
                if attempt < max_retries and status in TRANSIENT_HTTP_CODES:
                    time.sleep(0.2 * (attempt + 1))
                    continue
                break
            except urllib.error.HTTPError as exc:
                last_code = exc.code
                if exc.code in DEAD_HTTP_CODES:
                    saw_404 = True
                    break
                last_err = f"HTTP {exc.code}"
                if attempt < max_retries and exc.code in TRANSIENT_HTTP_CODES:
                    time.sleep(0.2 * (attempt + 1))
                    continue
                break
            except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, json.JSONDecodeError) as exc:
                last_err = type(exc).__name__
                if attempt < max_retries:
                    time.sleep(0.2 * (attempt + 1))
                    continue
                break

    if saw_404 and not last_err:
        result = ProbeResult(
            lifecycle="dead",
            status_reason=f"hf_http_{last_code or 404}",
            http_status=last_code or 404,
            probe_state="dead",
            checked_at=today.isoformat(),
        )
        cache.put("hf", cache_key, _probe_to_cache(result))
        return result

    result = conservative_fallback(recorded_date, today, prefix="hf_probe_unavailable", error_detail=last_err)
    result.http_status = last_code
    return result


def _is_dns_error(exc: BaseException) -> bool:
    if isinstance(exc, socket.gaierror):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, socket.gaierror):
        return True
    return False


def probe_website(
    url: str,
    recorded_date: str | None,
    today: dt.date,
    *,
    cache: AuditCache,
    offline_cache: bool = False,
    timeout: float = 10.0,
    http_fn: HttpRequestFn = _default_http_request,
) -> ProbeResult:
    """Probe a non-GitHub/HF website via HEAD with GET fallback."""
    if not url:
        return ProbeResult(
            lifecycle="stale",
            status_reason="no_url_found",
            pushed_at=recorded_date,
            probe_state="skipped",
            checked_at=today.isoformat(),
        )

    cached = cache.get("http", url, today, ignore_ttl=offline_cache)
    if cached is not None:
        return _reclassify_from_cached_metadata(cached, recorded_date, today)
    if offline_cache:
        return conservative_fallback(
            recorded_date, today, prefix="site_offline_uncached", error_detail="offline cache miss"
        )

    statuses: list[int] = []
    dns_failed = False
    last_err = ""
    headers = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}

    for method in ("HEAD", "GET"):
        req_headers = dict(headers)
        if method == "GET":
            req_headers["Range"] = "bytes=0-1023"
        try:
            status, _, _ = http_fn(url, method=method, headers=req_headers, timeout=timeout, max_read_bytes=1024)
            statuses.append(status)
            if 200 <= status < 400:
                break
            if status in ANTI_BOT_HTTP_CODES and method == "GET":
                break
        except urllib.error.HTTPError as exc:
            statuses.append(exc.code)
            if exc.code in ANTI_BOT_HTTP_CODES and method == "GET":
                break
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            if _is_dns_error(exc):
                dns_failed = True
                last_err = "DNSResolutionError"
                break
            last_err = type(exc).__name__
            if method == "GET":
                break

    if dns_failed:
        result = ProbeResult(
            lifecycle="dead",
            status_reason="site_dns_failed",
            probe_state="dead",
            error_detail=last_err,
            checked_at=today.isoformat(),
        )
        cache.put("http", url, _probe_to_cache(result))
        return result

    if statuses and all(code in DEAD_HTTP_CODES for code in statuses):
        code = statuses[-1]
        result = ProbeResult(
            lifecycle="dead",
            status_reason=f"site_http_{code}",
            http_status=code,
            probe_state="dead",
            checked_at=today.isoformat(),
        )
        cache.put("http", url, _probe_to_cache(result))
        return result

    last_code = statuses[-1] if statuses else None
    if last_code is not None and (200 <= last_code < 400 or last_code in ANTI_BOT_HTTP_CODES):
        parsed = _parse_iso_date(recorded_date)
        if parsed is not None and (today - parsed).days <= 365:
            lc = "active"
            reason = "site_alive_recent_record" if last_code < 400 else "site_anti_bot_recent_record"
        elif parsed is not None:
            lc = "stale"
            reason = "site_alive_no_recent_update"
        else:
            lc = "stale"
            reason = "site_alive_no_update_record"
        result = ProbeResult(
            lifecycle=lc,
            status_reason=reason,
            pushed_at=recorded_date,
            http_status=last_code,
            probe_state="ok",
            checked_at=today.isoformat(),
        )
        cache.put("http", url, _probe_to_cache(result))
        return result

    result = conservative_fallback(
        recorded_date, today, prefix="site_probe_unavailable", error_detail=last_err or f"HTTP {last_code}"
    )
    result.http_status = last_code
    return result


def audit_section(
    section: SectionRecord,
    today: dt.date,
    *,
    cache: AuditCache,
    offline_cache: bool = False,
    github_token: str | None = None,
    timeout: float = 10.0,
    http_fn: HttpRequestFn = _default_http_request,
) -> dict[str, Any]:
    """Probe a single parsed section and return a projects_index.json entry."""
    if section.github_repo:
        probe = probe_github_repo(
            section.github_repo,
            section.recorded_date,
            today,
            cache=cache,
            offline_cache=offline_cache,
            token=github_token,
            timeout=timeout,
            http_fn=http_fn,
        )
    elif section.hf_repo:
        probe = probe_hf_repo(
            section.hf_repo,
            section.hf_kind,
            section.recorded_date,
            today,
            cache=cache,
            offline_cache=offline_cache,
            timeout=timeout,
            http_fn=http_fn,
        )
    else:
        probe = probe_website(
            section.primary_url,
            section.recorded_date,
            today,
            cache=cache,
            offline_cache=offline_cache,
            timeout=timeout,
            http_fn=http_fn,
        )

    entry_id = f"{section.topic.topic_id}::{section.anchor}"
    return {
        "id": entry_id,
        "title": section.title,
        "topic_id": section.topic.topic_id,
        "topic_title_zh": section.topic.title_zh,
        "topic_title_en": section.topic.title_en,
        "module_id": section.topic.module_id,
        "repo_path": section.topic.repo_path,
        "anchor": section.anchor,
        "primary_url": section.primary_url,
        "github_repo": probe.canonical_repo if (section.github_repo and probe.canonical_repo) else section.github_repo,
        "hf_repo": section.hf_repo,
        "open_source": section.open_source,
        "stars": probe.stars,
        "pushed_at": probe.pushed_at,
        "archived": probe.archived,
        "lifecycle": probe.lifecycle,
        "status_reason": probe.status_reason,
        "has_image": section.has_image,
        "image_url": section.image_url,
        "image_source": section.image_source,
        "license": probe.license_id,
        "summary": section.summary,
        "source_channel": section.source_channel,
        "checked_at": probe.checked_at or today.isoformat(),
    }


def build_summary(projects: list[dict[str, Any]]) -> dict[str, int]:
    """Compute aggregate counts for projects_index.json summary block."""
    summary = {
        "total": len(projects),
        "active": 0,
        "stale": 0,
        "archived": 0,
        "dead": 0,
        "with_image": 0,
        "open_source": 0,
    }
    for proj in projects:
        lc = proj.get("lifecycle", "stale")
        if lc in ("active", "stale", "archived", "dead"):
            summary[lc] += 1
        if proj.get("has_image"):
            summary["with_image"] += 1
        if proj.get("open_source"):
            summary["open_source"] += 1
    return summary


def render_dead_links_report(index_data: dict[str, Any]) -> str:
    """Render docs/dead-links-audit.md from an index payload."""
    summary = index_data["summary"]
    projects: list[dict[str, Any]] = index_data["projects"]
    dead = [p for p in projects if p["lifecycle"] == "dead"]
    archived = [p for p in projects if p["lifecycle"] == "archived"]
    stale = [p for p in projects if p["lifecycle"] == "stale"]
    unavailable = [
        p for p in projects if "probe_unavailable" in p.get("status_reason", "") or "offline_uncached" in p.get("status_reason", "")
    ]

    lines = [
        "# AI-Compass 项目生命周期与死链巡检报告",
        "",
        f"> 生成时间：`{index_data['generated_at']}` · 扫描专题：`{index_data['scope_files']}` 份",
        "",
        "## 概览统计",
        "",
        "| 指标 | 数量 |",
        "| --- | ---: |",
        f"| 总条目数 | {summary['total']} |",
        f"| 活跃 (`active`, ≤365 天) | {summary['active']} |",
        f"| 停更 (`stale`, 365–730 天或无近期更新) | {summary['stale']} |",
        f"| 已归档 (`archived`, 归档或 >730 天) | {summary['archived']} |",
        f"| 已失效 (`dead`, 404/410/DNS 失败) | {summary['dead']} |",
        f"| 含预览图 | {summary['with_image']} |",
        f"| 开源条目 | {summary['open_source']} |",
        f"| 限流/网络瞬断保守回退 | {len(unavailable)} |",
        "",
        "## 确认失效链接（`dead`）",
        "",
    ]

    if not dead:
        lines.append("当前未发现确认失效（404/410/DNS 失败）的条目。")
    else:
        lines.extend(
            [
                "| 专题 | 项目 | 链接 | 原因 | 位置 |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for p in dead:
            safe_title = p["title"].replace("|", "\\|")
            url = p.get("primary_url") or "-"
            loc = f"`{p['repo_path']}#{p['anchor']}`"
            lines.append(f"| {p['topic_id']} | {safe_title} | {url} | `{p['status_reason']}` | {loc} |")

    lines.extend(["", "## 已归档或超 2 年未更新（`archived`，前 100 项）", ""])
    if not archived:
        lines.append("当前无归档条目。")
    else:
        lines.extend(["| 专题 | 项目 | 最近提交 | 原因 |", "| --- | --- | --- | --- |"])
        for p in archived[:100]:
            safe_title = p["title"].replace("|", "\\|")
            lines.append(
                f"| {p['topic_id']} | {safe_title} | {p.get('pushed_at') or 'unknown'} | `{p['status_reason']}` |"
            )
        if len(archived) > 100:
            lines.append(f"\n> 另有 {len(archived) - 100} 项归档条目，详见 `content-meta/projects_index.json`。")

    lines.extend(["", "## 停更观察（`stale`，前 100 项）", ""])
    if not stale:
        lines.append("当前无停更条目。")
    else:
        lines.extend(["| 专题 | 项目 | 最近提交 | 原因 |", "| --- | --- | --- | --- |"])
        for p in stale[:100]:
            safe_title = p["title"].replace("|", "\\|")
            lines.append(
                f"| {p['topic_id']} | {safe_title} | {p.get('pushed_at') or 'unknown'} | `{p['status_reason']}` |"
            )
        if len(stale) > 100:
            lines.append(f"\n> 另有 {len(stale) - 100} 项停更条目，详见 `content-meta/projects_index.json`。")

    if unavailable:
        lines.extend(
            [
                "",
                "## 探测受限 / 离线未缓存（未误判为死链）",
                "",
                f"共 {len(unavailable)} 项在本次巡检中因限流、超时或离线缓存未命中走保守回退，建议下次携带 `GITHUB_TOKEN` 在线复跑。",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def run_audit(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    output_json: Path | None = None,
    output_report: Path | None = None,
    cache_dir: Path | None = None,
    offline_cache: bool = False,
    limit: int | None = None,
    topic_filter: set[str] | None = None,
    workers: int = 8,
    timeout: float = 10.0,
    cache_ttl_days: int = 7,
    dry_run: bool = False,
    today: dt.date | None = None,
    http_fn: HttpRequestFn = _default_http_request,
) -> dict[str, Any]:
    """Execute a full or filtered health audit and optionally write outputs."""
    resolved_root = repo_root.expanduser().resolve()
    ref_today = today or dt.datetime.now(dt.timezone.utc).date()
    github_token = os.environ.get("GITHUB_TOKEN") or None
    cache = AuditCache(
        (cache_dir or (resolved_root / DEFAULT_CACHE_DIR)).resolve(),
        ttl_days=cache_ttl_days,
    )

    topics = discover_core_topics(resolved_root)
    if topic_filter:
        topics = [t for t in topics if t.topic_id in topic_filter]

    all_sections: list[SectionRecord] = []
    for topic in topics:
        all_sections.extend(parse_topic_sections(topic, resolved_root))

    if limit is not None and limit >= 0:
        all_sections = all_sections[:limit]

    projects: list[dict[str, Any]] = [{} for _ in all_sections]
    max_workers = max(1, min(workers, 16))
    if offline_cache or max_workers == 1 or len(all_sections) <= 1:
        for idx, sec in enumerate(all_sections):
            projects[idx] = audit_section(
                sec,
                ref_today,
                cache=cache,
                offline_cache=offline_cache,
                github_token=github_token,
                timeout=timeout,
                http_fn=http_fn,
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    audit_section,
                    sec,
                    ref_today,
                    cache=cache,
                    offline_cache=offline_cache,
                    github_token=github_token,
                    timeout=timeout,
                    http_fn=http_fn,
                ): idx
                for idx, sec in enumerate(all_sections)
            }
            for fut in concurrent.futures.as_completed(future_map):
                projects[future_map[fut]] = fut.result()

    topic_stats: dict[str, dict[str, int]] = {}
    for proj in projects:
        st = topic_stats.setdefault(proj["topic_id"], {"total": 0, "active": 0})
        st["total"] += 1
        if proj["lifecycle"] == "active":
            st["active"] += 1

    topics_payload = [
        {
            "topic_id": t.topic_id,
            "module_id": t.module_id,
            "module_title_zh": t.module_title_zh,
            "module_title_en": t.module_title_en,
            "title_zh": t.title_zh,
            "title_en": t.title_en,
            "repo_path": t.repo_path,
            "total": topic_stats.get(t.topic_id, {}).get("total", 0),
            "active": topic_stats.get(t.topic_id, {}).get("active", 0),
        }
        for t in topics
    ]

    generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    index_data: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": generated_at,
        "scope_files": len(topics),
        "summary": build_summary(projects),
        "topics": topics_payload,
        "projects": projects,
    }

    if not dry_run:
        cache.save()
        json_path = (output_json or (resolved_root / DEFAULT_INDEX_PATH)).resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        report_path = (output_report or (resolved_root / DEFAULT_REPORT_PATH)).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_dead_links_report(index_data), encoding="utf-8")

    return index_data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit lifecycle health of projects across core AI-Compass topic files."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-report", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--offline-cache", action="store_true", help="Read .audit-cache only; make zero network calls.")
    parser.add_argument("--limit", type=int, default=None, help="Audit only the first N entries.")
    parser.add_argument("--topic", type=str, default=None, help="Comma-separated topic_id filter.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent probe workers (default: 8).")
    parser.add_argument("--timeout", type=float, default=10.0, help="HTTP timeout in seconds.")
    parser.add_argument("--cache-ttl-days", type=int, default=7, help="Cache freshness TTL in days.")
    parser.add_argument("--dry-run", action="store_true", help="Run audit and print summary without writing files.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    topic_filter = (
        {tok.strip() for tok in args.topic.split(",") if tok.strip()} if args.topic else None
    )
    index_data = run_audit(
        repo_root=args.repo_root,
        output_json=args.output_json,
        output_report=args.output_report,
        cache_dir=args.cache_dir,
        offline_cache=args.offline_cache,
        limit=args.limit,
        topic_filter=topic_filter,
        workers=args.workers,
        timeout=args.timeout,
        cache_ttl_days=args.cache_ttl_days,
        dry_run=args.dry_run,
    )
    summary = {
        "scope_files": index_data["scope_files"],
        "summary": index_data["summary"],
        "dry_run": args.dry_run,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
