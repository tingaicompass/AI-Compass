#!/usr/bin/env python3
"""Audit lifecycle health of curated projects across core AI-Compass topic files.

Scans core topic Markdown files (excluding blogs, code labs, interviews, courses,
competitions, learning platforms, communities, software lists, article collections,
Python basics, indie game labs, weekly archives, docs, and site sources), parses
level-2 entry sections (terminating cleanly at embedded H1 headings), probes
repository / hub / website liveness across three channels (GitHub REST API,
HuggingFace Hub API, HTTP HEAD/GET), caches results incrementally in
``.audit-cache/``, and emits:

1. ``content-meta/projects_index.json`` (structured project index, schema v1)
2. ``docs/dead-links-audit.md`` (human-readable maintenance and dead-link report)
3. ``docs/legacy-h1-audit.md`` (inventory of legacy embedded H1 headings for migration)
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import yaml
except ImportError:  # pragma: no cover - optional fallback when PyYAML is absent
    yaml = None  # type: ignore[assignment]

try:
    import _markdown_contract as _mc
except ImportError:  # pragma: no cover - package import
    from tools import _markdown_contract as _mc  # type: ignore[no-redef]

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_PATH = "content-meta/projects_index.json"
DEFAULT_REPORT_PATH = "docs/dead-links-audit.md"
DEFAULT_H1_REPORT_PATH = "docs/legacy-h1-audit.md"
DEFAULT_CACHE_DIR = ".audit-cache"
DEFAULT_USER_AGENT = "ai-compass-health-audit/1.1 (+https://github.com/tingaicompass/AI-Compass)"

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

# Re-exported SSOT constants from _markdown_contract
PAGE_CHROME_H2 = _mc.PAGE_CHROME_H2
GITHUB_RESERVED_OWNERS = _mc.GITHUB_RESERVED_OWNERS
SELF_GITHUB_REPOS = _mc.SELF_GITHUB_REPOS
FOOTER_START_RE = _mc.FOOTER_START_RE
FENCE_RE = _mc.FENCE_RE
H1_RE = _mc.H1_RE
H2_RE = _mc.H2_RE
HRULE_RE = _mc.HRULE_RE
ANCHOR_TAG_RE = _mc.ANCHOR_TAG_RE
COVER_BLOCK_RE = _mc.COVER_BLOCK_RE
META_COMMENT_RE = _mc.META_COMMENT_RE
BADGE_BLOCK_RE = _mc.BADGE_BLOCK_RE
STATUS_NOTE_BLOCK_RE = _mc.STATUS_NOTE_BLOCK_RE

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
    "12.2": "Procedural Animation & Video Engines",
}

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

ALT_OSS_HOSTS = frozenset({"gitlab.com", "gitee.com", "codeberg.org", "gitcode.com"})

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

NUMBERED_DIR_RE = re.compile(r"^\d+")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
MD_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<url>[^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
HTML_IMG_RE = re.compile(r"""<img\b[^>]*>""", re.IGNORECASE)
IMG_SRC_RE = re.compile(r"""\bsrc=["']([^"']+)["']""", re.IGNORECASE)
IMG_ALT_RE = re.compile(r"""\balt=["']([^"']*)["']""", re.IGNORECASE)
MD_LINK_RE = re.compile(r"(?<!!)\[(?P<label>[^\]]+)\]\((?P<url>https?://[^)\s]+)\)")
BARE_URL_RE = _mc.BARE_URL_TOKEN_RE
WEEKLY_REPORT_DATE_RE = re.compile(r"weekly_report_(\d{4})(\d{2})(\d{2})")
ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
CURATED_YEAR_RE = re.compile(r"curated-(20\d{2})-")
ISSUE_MARKER_RE = re.compile(r"github-issue-resource:\s*#?\d+", re.IGNORECASE)
ISSUE_ANCHOR_RE = re.compile(r"^github-issue-\d+$", re.IGNORECASE)
WEEKLY_ROUTE_RE = re.compile(r"weekly-item-|ai-compass-weekly-highlight-sync:route", re.IGNORECASE)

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

EXPLICIT_REPO_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*)?"
    r"(?:GitHub(?:\s*(?:仓库|地址|项目|项目地址|官方镜像|开源|链接|主页))?|源码|开源项目|开源仓库|开源地址|项目仓库|仓库地址|代码仓库|代码地址|Repo|Repository|Source\s*Code)"
    r"(?:\*\*)?\s*[：:]",
    re.IGNORECASE,
)
EXPLICIT_SITE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*)?"
    r"(?:项目官网|官网|官方网站|产品官网|主页|项目主页|体验地址|在线体验|演示地址|试算工具页|工具页|Official|Website|Homepage|Demo)"
    r"(?:\*\*)?\s*[：:]",
    re.IGNORECASE,
)
SECONDARY_REF_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*)?"
    r"(?:相关|参考|对比|竞品|示例\s*PR|价表读取示例|收录申请|延伸阅读|推荐阅读|关联|参见|调优数据集|数据集|插件|官方插件)"
    r"(?:\*\*)?\s*[：:]",
    re.IGNORECASE,
)
CLOSED_SOURCE_HINT_RE = re.compile(r"(?:服务本身未开源|属闭源商业|属闭源|闭源商业(?:服务|产品|应用|平台|API|云端)|网页免费[^。\n]{0,20}未开源|静态前端[^。\n]{0,20}未开源)")
STANDARD_SECTION_H3_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s*[.、]?\s*)?(?:简介|项目简介|核心功能|核心特性|主要功能|功能特点|核心亮点|技术原理|技术架构|架构设计|应用场景|使用场景|适用场景|开源与使用说明|开源协议|使用说明|安装与使用|快速开始|部署方式|性能表现|评测结果|参考链接|总结|局限性|价格|定价)\s*$"
)
AUX_REPO_HINT_RE = re.compile(r"(?:^awesome-|[-_]dataset$|[-_]demo$|[-_]plugin$|[-_]for[-_])", re.IGNORECASE)

GENERIC_COLLECTION_EXACT = frozenset(
    {
        "优秀开源资源",
        "awesome lists 合集",
        "参考链接",
        "参考资料",
        "参考文献",
        "参考",
        "更多rag评估",
        "项目合集",
        "aistudio项目合集",
        "关系推理",
        "腾讯",
        "资源合集",
        "其他",
        "其它",
        "后续补充",
        "项目推荐",
        "开源资源",
        "数据集",
        "文档级数据集",
        "榜单",
        "行业案例",
        "issue",
        "langchain-chat-github-issue",
        "浏览器与 gui agent 工具链",
    }
)
GENERIC_COLLECTION_TITLE_RE = re.compile(
    r"(?:"
    r"开源项目精选\s*第?\s*\d+\s*期"
    r"|AI\s*开源项目周刊"
    r"|优秀开源资源"
    r"|项目合集$"
    r"|资源合集$"
    r"|^(?:\d+|[一二三四五六七八九十]+)\s*(?:个|款|大|种|套|篇)(?:免费|热门|开源|好用|实用|常用|必看|精选)"
    r")",
    re.IGNORECASE,
)
TITLE_NUMBER_PREFIX_RE = re.compile(r"^\d+(?:\.\d+)*\s*[.、]\s*")

ANTI_BOT_HTTP_CODES = frozenset({401, 403, 405, 406, 429, 503})
TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
DEAD_HTTP_CODES = frozenset({404, 410})
GITHUB_RATE_LIMIT_BODY_HINTS: tuple[str, ...] = (
    "api rate limit exceeded",
    "secondary rate limit",
    "abuse detection",
    "rate limit",
)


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
class LegacyH1Record:
    topic_id: str
    repo_path: str
    line_no: int
    title: str
    has_child_h2: bool
    github_repo: str | None
    primary_url: str
    is_project_candidate: bool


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


class GitHubRateLimitBreaker:
    """Thread-safe global circuit breaker for GitHub API rate-limiting.

    Trips only on genuine rate-limit responses (HTTP 429, or HTTP 403 accompanied
    by ``X-RateLimit-Remaining: 0``, ``Retry-After``, or rate-limit message body).
    Single-repository 403 responses (e.g. DMCA takedown or access restrictions with
    remaining quota > 0) do NOT trip the global breaker.
    """

    def __init__(self, max_inline_wait_seconds: float = 5.0) -> None:
        self._lock = threading.Lock()
        self._tripped = False
        self._tripped_until: float = 0.0
        self._reason = ""
        self.max_inline_wait_seconds = max_inline_wait_seconds

    @staticmethod
    def is_rate_limit_response(
        status: int,
        headers: dict[str, str] | None,
        body: bytes = b"",
    ) -> tuple[bool, float | None, str]:
        """Classify whether an HTTP status/headers/body indicates GitHub rate limiting.

        Returns ``(is_rate_limit, retry_after_seconds, reason)``.
        """
        norm = {k.lower(): str(v).strip() for k, v in (headers or {}).items()}
        rem = norm.get("x-ratelimit-remaining", "")
        retry_raw = norm.get("retry-after", "")
        reset_raw = norm.get("x-ratelimit-reset", "")

        retry_sec: float | None = None
        if retry_raw:
            try:
                retry_sec = max(0.0, float(retry_raw))
            except ValueError:
                retry_sec = None
        elif reset_raw and rem == "0":
            try:
                retry_sec = max(0.0, float(reset_raw) - time.time())
            except ValueError:
                retry_sec = None

        if status == 429:
            return True, retry_sec, "HTTP 429 rate limited"
        if status == 403:
            if rem == "0":
                return True, retry_sec, "HTTP 403 x-ratelimit-remaining=0"
            if retry_raw:
                return True, retry_sec, f"HTTP 403 Retry-After={retry_raw}"
            body_low = body[:1024].decode("utf-8", errors="ignore").lower()
            if any(hint in body_low for hint in GITHUB_RATE_LIMIT_BODY_HINTS):
                return True, retry_sec, "HTTP 403 rate limit message"
        return False, None, ""

    def is_tripped(self) -> tuple[bool, str]:
        with self._lock:
            if not self._tripped:
                return False, ""
            if self._tripped_until > 0 and time.time() >= self._tripped_until:
                self._tripped = False
                self._tripped_until = 0.0
                self._reason = ""
                return False, ""
            return True, self._reason

    def trip(self, reason: str, retry_after_seconds: float | None = None) -> None:
        with self._lock:
            self._tripped = True
            self._reason = reason
            if retry_after_seconds is not None and retry_after_seconds > 0:
                self._tripped_until = time.time() + min(retry_after_seconds, 3600.0)
            else:
                self._tripped_until = 0.0


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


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


def _unique_topic_id(base_id: str, used_ids: set[str], rel_path: str) -> str:
    """Guarantee unique fallback topic_id for unlisted numbered-dir topic files."""
    if base_id not in used_ids:
        used_ids.add(base_id)
        return base_id
    stem_slug = re.sub(r"[^a-zA-Z0-9]+", "-", Path(rel_path).stem.lower()).strip("-")
    if stem_slug:
        cand = f"{base_id}.{stem_slug}"
        if cand not in used_ids:
            used_ids.add(cand)
            return cand
    idx = 2
    while f"{base_id}.{idx}" in used_ids:
        idx += 1
    cand = f"{base_id}.{idx}"
    used_ids.add(cand)
    return cand


def discover_core_topics(repo_root: Path) -> list[TopicSpec]:
    """Discover all core project/model/tool topic Markdown files under repo_root."""
    resolved_root = repo_root.expanduser().resolve()
    topics_yaml = resolved_root / "content-meta" / "topics.yaml"
    specs: list[TopicSpec] = []
    seen_paths: set[str] = set()
    used_topic_ids: set[str] = set()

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
                unique_id = _unique_topic_id(topic_id, used_topic_ids, repo_path)
                module_id = _module_id_for_topic(unique_id, repo_path)
                mod_zh, mod_en = MODULE_TITLES.get(module_id, (title_zh, title_en))
                specs.append(
                    TopicSpec(
                        topic_id=unique_id,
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
            unique_sub_id = _unique_topic_id(sub_id, used_topic_ids, sub_path)
            sub_zh = str(sub.get("title_zh", "")).strip() or _derive_subtopic_title_zh(sub_path, full_sub)
            sub_en = (
                str(sub.get("title_en", "")).strip()
                or SUBTOPIC_TITLES_EN.get(unique_sub_id)
                or str(sub.get("slug", unique_sub_id)).replace("-", " ").title()
            )
            module_id = _module_id_for_topic(unique_sub_id, sub_path)
            mod_zh, mod_en = MODULE_TITLES.get(module_id, (sub_zh, sub_en))
            specs.append(
                TopicSpec(
                    topic_id=unique_sub_id,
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
            raw_topic_id = id_match.group(1) if id_match else Path(rel).parts[0].split(" ", 1)[0]
            topic_id = _unique_topic_id(raw_topic_id, used_topic_ids, rel)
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
    if "/actions/workflows/" in low_url or ("/workflows/" in low_url and "badge" in low_url):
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
    return _mc.clean_trailing_url(url)


def parse_github_repo_strict(url: str) -> _mc.GitHubRepoRef | None:
    """Re-exported strict GitHub URL parser distinguishing root vs subpath scope."""
    return _mc.parse_github_repo_strict(url)


def parse_github_repo(url: str, *, allow_subpath: bool = False) -> str | None:
    """Extract canonical ``owner/repo`` from a GitHub URL, rejecting non-project paths."""
    return _mc.parse_github_repo(url, allow_subpath=allow_subpath)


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
        host = (urllib.parse.urlparse(low).hostname or "").lower()
    except ValueError:
        host = ""
    if host == "t.zsxq.com" or host.endswith(".t.zsxq.com"):
        return True
    return any(pat in low for pat in LOW_PRIORITY_URL_PATTERNS)


def _is_alt_oss_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    return host in ALT_OSS_HOSTS or any(host.endswith("." + h) for h in ALT_OSS_HOSTS)


def _normalize_generic_title(title: str) -> str:
    cleaned = TITLE_NUMBER_PREFIX_RE.sub("", title.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _is_collection_or_generic_section(title: str, cleaned_body: str, root_gh_repos: set[str]) -> bool:
    """Return True for collection/digest/generic sections that must not bind a single repo."""
    if not title:
        return False
    if _mc.is_footer_or_chrome_h2(title):
        return True
    norm = _normalize_generic_title(title)
    if norm in GENERIC_COLLECTION_EXACT:
        return True
    if GENERIC_COLLECTION_TITLE_RE.search(title.strip()):
        return True
    # Multiple distinct sub-project H3 sections (excluding standard prose headings like 简介/核心功能)
    # where each H3 points to a different GitHub repo -> genuine multi-project collection.
    non_standard_h3 = 0
    for ln in cleaned_body.splitlines():
        m = _mc.H3_RE.match(ln)
        if m and not STANDARD_SECTION_H3_RE.match(m.group(1).strip()):
            non_standard_h3 += 1
    if len(root_gh_repos) >= 2 and non_standard_h3 >= 2:
        has_explicit_single_repo = any(EXPLICIT_REPO_LINE_RE.match(ln) for ln in cleaned_body.splitlines())
        has_strong_title_match = any(_repo_title_match_score(r, title) >= 45 for r in root_gh_repos)
        if not has_explicit_single_repo and not has_strong_title_match:
            return True
    return False


def _repo_title_match_score(repo: str, title: str) -> int:
    """Score how strongly ``owner/repo`` matches an entry title (0 = no match)."""
    if not title:
        return 0
    owner, name = repo.split("/", 1)
    core_title = re.split(r"\s+[–—-]\s+|[：:]", TITLE_NUMBER_PREFIX_RE.sub("", title.strip()), maxsplit=1)[0]
    core_compact = re.sub(r"[^a-z0-9]+", "", core_title.lower())
    title_compact = re.sub(r"[^a-z0-9]+", "", title.lower())
    name_compact = re.sub(r"[^a-z0-9]+", "", name.lower())
    owner_compact = re.sub(r"[^a-z0-9]+", "", owner.lower())

    penalty = -25 if AUX_REPO_HINT_RE.search(name) else 0
    if not title_compact:
        return 0
    if core_compact and name_compact == core_compact:
        return 60 + penalty
    if len(name_compact) >= 3 and core_compact and (name_compact in core_compact or core_compact in name_compact):
        return 45 + penalty
    if len(name_compact) >= 3 and name_compact in title_compact:
        return 30 + penalty
    if len(owner_compact) >= 4 and owner_compact in title_compact:
        return 20 + penalty
    name_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", name.lower())
        if tok not in {"open", "app", "tool", "core", "sdk", "cli", "api", "for"}
    ]
    title_tokens = set(re.findall(r"[a-z0-9]{3,}", title.lower()))
    if any(tok in title_tokens for tok in name_tokens):
        return max(0, 15 + penalty)
    return 0


def _extract_links_and_repos(
    body_text: str,
    *,
    title: str = "",
) -> tuple[str, str | None, str | None, str | None, bool]:
    """Extract primary URL, github_repo, hf_repo, hf_kind, and open_source flag."""
    cleaned = body_text
    footer_match = FOOTER_START_RE.search(cleaned)
    if footer_match:
        cleaned = cleaned[: footer_match.start()]
    cleaned = _mc.strip_managed_blocks(cleaned)
    cleaned = _mc.strip_fenced_code_blocks(cleaned)
    cleaned = HTML_COMMENT_RE.sub("", cleaned)
    cleaned = MD_IMAGE_RE.sub("", cleaned)
    cleaned = HTML_IMG_RE.sub("", cleaned)

    # Candidate tuple:
    # (not_low_priority, score, line_kind, label, url, gh_ref)
    candidates: list[tuple[bool, int, str, str, str, _mc.GitHubRepoRef | None]] = []
    seen_urls: set[str] = set()

    def add_candidate(raw_url: str, label: str, base_priority: int, line_kind: str) -> None:
        url = _clean_trailing_url(html.unescape(raw_url.strip()))
        if not url.startswith(("http://", "https://")) or url in seen_urls:
            return
        try:
            parsed = urllib.parse.urlparse(url)
        except ValueError:
            return
        host = (parsed.hostname or "").lower()
        if not host:
            return
        if host in IGNORED_CONTENT_HOSTS or "github.com/tingaicompass/ai-compass" in url.lower():
            return
        if is_badge_or_noise_image(url, "") and parsed.path.lower().endswith(
            (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
        ):
            return
        seen_urls.add(url)
        low_priority = is_low_priority_url(url)
        gh_ref = parse_github_repo_strict(url)
        is_github_host = host in {"github.com", "www.github.com"}
        is_rejected_github_subpath = is_github_host and gh_ref is None and len([p for p in parsed.path.split("/") if p]) >= 3

        score = base_priority
        low_label = label.lower()
        if line_kind == "explicit_repo":
            score += 90
        elif line_kind == "explicit_site":
            score += 80
        elif line_kind == "secondary":
            score -= 60
        if any(kw in low_label for kw in PREFERRED_LABEL_KEYWORDS):
            score += 40

        if gh_ref is not None:
            if gh_ref.scope == "root":
                score += 35 + _repo_title_match_score(gh_ref.repo, title)
            else:
                score += 10
        elif is_rejected_github_subpath:
            # PR / issue / discussion / commit links should never outrank an official homepage.
            score -= 70
        elif host in {"huggingface.co", "www.huggingface.co"} and parse_hf_repo(url)[1]:
            score += 20
        elif "weeklyhighlights" in url.lower():
            score -= 50

        if low_priority:
            score -= 200
        candidates.append((not low_priority, score, line_kind, label, url, gh_ref))

    for line in cleaned.splitlines():
        if EXPLICIT_REPO_LINE_RE.match(line):
            line_kind = "explicit_repo"
        elif EXPLICIT_SITE_LINE_RE.match(line):
            line_kind = "explicit_site"
        elif SECONDARY_REF_LINE_RE.match(line):
            line_kind = "secondary"
        else:
            line_kind = "normal"

        # Extract balanced-paren Markdown links first, then strip them before scanning bare URLs.
        md_links = _mc.extract_markdown_links(line)
        masked_line = line
        for label, url, s_pos, e_pos in reversed(md_links):
            masked_line = masked_line[:s_pos] + (" " * (e_pos - s_pos)) + masked_line[e_pos:]
        for label, url, _, _ in md_links:
            add_candidate(url, label, 50, line_kind)
        for bare_url, _, _ in _mc.extract_bare_urls(masked_line):
            add_candidate(bare_url, "", 15, line_kind)

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    primary_url = candidates[0][4] if candidates else ""

    root_gh_candidates = [c for c in candidates if c[5] is not None and c[5].scope == "root"]
    root_gh_repos = {c[5].repo.lower() for c in root_gh_candidates if c[5] is not None}
    has_subpath_gh = any(c[5] is not None and c[5].scope == "subpath" for c in candidates)

    is_generic = _is_collection_or_generic_section(title, cleaned, root_gh_repos)
    if is_generic:
        return primary_url, None, None, None, False

    github_repo: str | None = None
    has_closed_source_hint = bool(CLOSED_SOURCE_HINT_RE.search(cleaned))
    has_explicit_site = any(c[2] == "explicit_site" for c in candidates)

    for _, _, line_kind, label, url, gh_ref in root_gh_candidates:
        assert gh_ref is not None
        low_label = label.lower()
        is_explicit_repo = line_kind == "explicit_repo" or any(
            kw in low_label for kw in ("github", "源码", "仓库", "代码", "repo", "source", "开源")
        )
        is_primary = url == primary_url
        match_score = _repo_title_match_score(gh_ref.repo, title)
        is_sole_root_gh = len(root_gh_repos) == 1 and line_kind != "secondary"

        if is_explicit_repo:
            github_repo = gh_ref.repo
            break
        if has_closed_source_hint and has_explicit_site:
            continue
        if is_primary or match_score > 0 or is_sole_root_gh:
            github_repo = gh_ref.repo
            break

    hf_repo: str | None = None
    hf_kind: str | None = None
    for _, _, line_kind, _, url, _ in candidates:
        if line_kind == "secondary":
            continue
        kind, hf = parse_hf_repo(url)
        if hf:
            hf_kind, hf_repo = kind, hf
            break

    has_alt_oss = any(_is_alt_oss_url(url) for _, _, _, _, url, _ in candidates)
    open_source = bool(github_repo or hf_repo or has_subpath_gh or has_alt_oss)
    return primary_url, github_repo, hf_repo, hf_kind, open_source


def _extract_existing_image(body_text: str, repo_root: Path, md_path: Path) -> tuple[bool, str, str]:
    """Extract an existing non-badge image reference from a section body.

    Skips fenced code blocks and trailing page footer chrome, and preserves ``site_og``
    identification for external non-GitHub images stored inside managed cover blocks.
    """
    cleaned = body_text
    footer_match = FOOTER_START_RE.search(cleaned)
    if footer_match:
        cleaned = cleaned[: footer_match.start()]
    cleaned = _mc.strip_fenced_code_blocks(cleaned)

    cover_m = COVER_BLOCK_RE.search(cleaned)
    search_order = [(cover_m.group(1), True), (COVER_BLOCK_RE.sub("", cleaned), False)] if cover_m else [(cleaned, False)]

    for chunk, from_cover in search_order:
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
            low_url = url.lower()
            if "opengraph.githubassets.com" in low_url:
                return True, url, "github_og"
            if not url.startswith(("http://", "https://")):
                resolved = (md_path.parent / url).resolve()
                try:
                    rel = resolved.relative_to(repo_root.resolve()).as_posix()
                except ValueError:
                    rel = url
                if rel.startswith("picture/projects/") or from_cover:
                    return True, rel, "local_webp"
                return True, rel, "existing"
            if from_cover:
                if (
                    "raw.githubusercontent.com" in low_url
                    or "user-images.githubusercontent.com" in low_url
                    or ("github.com/" in low_url and "/assets/" in low_url)
                ):
                    return True, url, "github_readme"
                return True, url, "site_og"
            return True, url, "existing"
    return False, "", "none"


def _extract_source_and_date(pre_context: str, body_text: str, anchor: str) -> tuple[str, str | None]:
    """Infer source channel (weekly|issue|curated) and best-effort recorded date."""
    clean_body = body_text
    footer_match = FOOTER_START_RE.search(clean_body)
    if footer_match:
        clean_body = clean_body[: footer_match.start()]
    clean_body = _mc.strip_managed_blocks(clean_body)
    clean_body = _mc.strip_fenced_code_blocks(clean_body)

    combined = pre_context + "\n" + clean_body[:1000]
    if ISSUE_MARKER_RE.search(combined) or ISSUE_ANCHOR_RE.match(anchor) or "收录申请 #" in clean_body:
        explicit_m = re.search(
            r"(?:核验日期|收录日期|更新日期|发布日期|最近更新)[：:\s]*(20\d{2}-\d{2}-\d{2})",
            clean_body[:1600],
        )
        if explicit_m:
            return "issue", explicit_m.group(1)
        date_m = ISO_DATE_RE.search(clean_body[:1400])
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

    date_m = re.search(
        r"(?:核验日期|收录日期|更新日期|发布日期|最近更新)[：:\s]*(20\d{2}-\d{2}-\d{2})",
        clean_body[:1000],
    )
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
    cleaned = body_text
    footer_match = FOOTER_START_RE.search(cleaned)
    if footer_match:
        cleaned = cleaned[: footer_match.start()]
    cleaned = _mc.strip_managed_blocks(cleaned)
    cleaned = _mc.strip_fenced_code_blocks(cleaned)
    cleaned = HTML_COMMENT_RE.sub("", cleaned)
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
            if any(k in line for k in ("周报归档", "原始周报文件", "维护状态", "所属模块")):
                continue
            line = line.lstrip(">").strip()
        if re.match(r"^\[[^\]]+\]\([^)]+\)(?:\s*[·|]\s*\[[^\]]+\]\([^)]+\))*\s*$", line):
            continue
        line = _mc._strip_markdown_links_for_slug(line)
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
    """Inspect lines directly above H2 to locate existing anchors and source comments.

    Walks upward without an arbitrary 8-line cap so multi-route entries retain their full
    anchor and provenance comments.
    """
    collected: list[str] = []
    anchor: str | None = None
    idx = heading_line - 1
    while idx >= 0:
        stripped = lines[idx].strip()
        if not stripped or HRULE_RE.match(stripped):
            idx -= 1
            continue
        if (stripped.startswith("<!--") and stripped.endswith("-->")) or ANCHOR_TAG_RE.fullmatch(stripped):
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


def _trim_section_end(lines: list[str], body_start: int, raw_end: int) -> int:
    """Exclude trailing pre-context lines belonging to the NEXT heading."""
    trim = raw_end - 1
    while trim >= body_start:
        s = lines[trim].strip()
        if (
            not s
            or HRULE_RE.match(s)
            or ANCHOR_TAG_RE.fullmatch(s)
            or (
                s.startswith("<!--")
                and s.endswith("-->")
                and ("github-issue-resource" in s or "ai-compass-weekly-highlight-sync" in s)
            )
        ):
            trim -= 1
            continue
        break
    return trim + 1


def parse_topic_sections(topic: TopicSpec, repo_root: Path) -> list[SectionRecord]:
    """Parse all formal H2 project sections inside a topic Markdown file.

    Section bodies terminate immediately upon encountering the next ``##`` heading,
    any embedded ``# `` H1 heading, or the shared page footer marker, preventing
    cross-section swallowing and metadata contamination.
    """
    md_path = repo_root / topic.repo_path
    text = md_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    doc_headings = _mc.scan_document_heading_slugs(lines)
    # Boundaries that terminate an H2 section: any H1 or H2 outside code fences, or footer.
    boundary_lines: list[tuple[int, int, str, str]] = [
        (idx, lvl, title, slug) for idx, lvl, title, slug in doc_headings if lvl in (1, 2)
    ]
    footer_line: int | None = None
    for idx, line in _mc.iter_non_fenced_lines(lines):
        if FOOTER_START_RE.match(line):
            footer_line = idx
            break

    records: list[SectionRecord] = []
    seen_final_anchors: set[str] = set()

    for pos, (h_idx, level, title, gh_slug) in enumerate(boundary_lines):
        if level != 2:
            continue
        if title in PAGE_CHROME_H2:
            continue
        if footer_line is not None and h_idx >= footer_line:
            break

        body_start = h_idx + 1
        next_boundary = boundary_lines[pos + 1][0] if pos + 1 < len(boundary_lines) else len(lines)
        if footer_line is not None and footer_line < next_boundary:
            raw_end = footer_line
            has_next_heading = False
        else:
            raw_end = next_boundary
            has_next_heading = pos + 1 < len(boundary_lines)

        if has_next_heading:
            body_end_effective = _trim_section_end(lines, body_start, raw_end)
        else:
            body_end_effective = raw_end

        pre_context, pre_anchor = _collect_pre_context(lines, h_idx)
        body_text = "\n".join(lines[body_start:body_end_effective])

        if _mc.is_footer_or_chrome_h2(title) or _mc.is_editorial_or_non_project_h2(
            title, topic.repo_path, body_text
        ):
            continue

        anchor = pre_anchor
        if not anchor:
            post_check = "\n".join(lines[body_start : min(body_end_effective, body_start + 5)])
            am = ANCHOR_TAG_RE.search(post_check)
            if am:
                anchor = am.group(1).strip()
        if not anchor:
            anchor = gh_slug

        # Guarantee uniqueness against the actual finalized anchor set (prevents foo-2 collisions).
        base_anchor = anchor
        suffix = 2
        while anchor in seen_final_anchors:
            anchor = f"{base_anchor}-{suffix}"
            suffix += 1
        seen_final_anchors.add(anchor)

        primary_url, gh_repo, hf_repo, hf_kind, open_source = _extract_links_and_repos(
            body_text, title=title
        )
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


def collect_legacy_h1_entries(topics: list[TopicSpec], repo_root: Path) -> list[LegacyH1Record]:
    """Inventory all legacy embedded H1 headings (after the document's first H1) across core topics."""
    entries: list[LegacyH1Record] = []
    for topic in topics:
        md_path = repo_root / topic.repo_path
        if not md_path.is_file():
            continue
        lines = md_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        doc_headings = _mc.scan_document_heading_slugs(lines)
        h12 = [(idx, lvl, title) for idx, lvl, title, _ in doc_headings if lvl in (1, 2)]

        footer_line: int | None = None
        for idx, line in _mc.iter_non_fenced_lines(lines):
            if FOOTER_START_RE.match(line):
                footer_line = idx
                break

        saw_first_h1 = False
        for pos, (h_idx, lvl, title) in enumerate(h12):
            if lvl != 1:
                continue
            if footer_line is not None and h_idx >= footer_line:
                break
            if not saw_first_h1:
                saw_first_h1 = True
                continue

            next_h1_idx = len(lines)
            has_child_h2 = False
            for j in range(pos + 1, len(h12)):
                j_idx, j_lvl, j_title = h12[j]
                if footer_line is not None and j_idx >= footer_line:
                    break
                if j_lvl == 1:
                    next_h1_idx = j_idx
                    break
                if j_lvl == 2 and j_title not in PAGE_CHROME_H2:
                    has_child_h2 = True

            immediate_end = h12[pos + 1][0] if pos + 1 < len(h12) else len(lines)
            if footer_line is not None and footer_line < immediate_end:
                immediate_end = footer_line
            if footer_line is not None and footer_line < next_h1_idx:
                next_h1_idx = footer_line

            body_text = "\n".join(lines[h_idx + 1 : immediate_end])
            primary_url, gh_repo, _, _, _ = _extract_links_and_repos(body_text, title=title)
            non_empty_chars = len(re.sub(r"\s+", "", _mc.strip_fenced_code_blocks(body_text)))
            is_project = bool((gh_repo or primary_url or non_empty_chars >= 40) and not has_child_h2)
            entries.append(
                LegacyH1Record(
                    topic_id=topic.topic_id,
                    repo_path=topic.repo_path,
                    line_no=h_idx + 1,
                    title=title,
                    has_child_h2=has_child_h2,
                    github_repo=gh_repo,
                    primary_url=primary_url,
                    is_project_candidate=is_project,
                )
            )
    return entries


def render_legacy_h1_audit(entries: list[LegacyH1Record], generated_at: str) -> str:
    """Render docs/legacy-h1-audit.md migration checklist for embedded H1 entries."""
    files_with_h1 = sorted({e.repo_path for e in entries})
    project_candidates = [e for e in entries if e.is_project_candidate]
    with_gh = [e for e in entries if e.github_repo]
    group_containers = [e for e in entries if e.has_child_h2]

    by_file: dict[str, list[LegacyH1Record]] = {}
    for e in entries:
        by_file.setdefault(e.repo_path, []).append(e)

    lines = [
        "# AI-Compass 历史内嵌 H1 项目迁移清单",
        "",
        f"> 生成时间：`{generated_at}` · 涉及专题：`{len(files_with_h1)}` 份",
        ">",
        "> 说明：解析器已在遇到内嵌 `# ` H1 标题时立即终止前一个 `## ` 区块（彻底阻断跨段吞并与元数据错配）。"
        "下表记录全部历史内嵌 H1 标题，供后续独立周期分模块平滑升级为 `## `（保留兼容锚点）并纳入结构化索引。",
        "",
        "## 概览统计",
        "",
        "| 指标 | 数量 |",
        "| --- | ---: |",
        f"| 涉及核心专题文件数 | {len(files_with_h1)} |",
        f"| 内嵌 H1 总数（不含文档主标题） | {len(entries)} |",
        f"| 判定为独立历史项目条目（无子 H2） | {len(project_candidates)} |",
        f"| 其中含 GitHub 主仓库链接 | {len(with_gh)} |",
        f"| 含子 H2 的分组容器 H1 | {len(group_containers)} |",
        "",
        "## 按专题分布汇总",
        "",
        "| 专题 ID | 文件路径 | 内嵌 H1 总数 | 独立项目候选 | 含 GitHub 仓 | 分组容器 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for rp in files_with_h1:
        items = by_file[rp]
        tid = items[0].topic_id
        proj_cnt = sum(1 for x in items if x.is_project_candidate)
        gh_cnt = sum(1 for x in items if x.github_repo)
        grp_cnt = sum(1 for x in items if x.has_child_h2)
        lines.append(f"| {tid} | `{rp}` | {len(items)} | {proj_cnt} | {gh_cnt} | {grp_cnt} |")

    lines.extend(["", "## 完整迁移明细", ""])
    if not entries:
        lines.append("当前核心专题中无历史内嵌 H1 标题。")
    else:
        lines.extend(
            [
                "| 专题 | 文件与行号 | 标题 | 类型 | GitHub 仓库 | 主链接 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for e in entries:
            safe_title = e.title.replace("|", "\\|")
            kind = "分组容器" if e.has_child_h2 else ("独立项目" if e.is_project_candidate else "轻节/空节")
            gh = f"`{e.github_repo}`" if e.github_repo else "-"
            url = e.primary_url or "-"
            lines.append(
                f"| {e.topic_id} | `{e.repo_path}:{e.line_no}` | {safe_title} | {kind} | {gh} | {url} |"
            )

    lines.append("")
    return "\n".join(lines)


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
            snapshot = {bucket: dict(data) for bucket, data in self._stores.items()}
        for bucket, data in snapshot.items():
            path = self.cache_dir / f"{bucket}.json"
            _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))


def _cached_to_probe(cached: dict[str, Any]) -> ProbeResult:
    stars_raw = cached.get("stars")
    http_raw = cached.get("http_status")
    return ProbeResult(
        lifecycle=str(cached.get("lifecycle", "stale")),
        status_reason=str(cached.get("status_reason", "cached")),
        stars=stars_raw if (isinstance(stars_raw, int) and not isinstance(stars_raw, bool)) else None,
        pushed_at=cached.get("pushed_at") if isinstance(cached.get("pushed_at"), str) else None,
        archived=bool(cached.get("archived", False)),
        license_id=cached.get("license_id") if isinstance(cached.get("license_id"), str) else None,
        canonical_repo=cached.get("canonical_repo") if isinstance(cached.get("canonical_repo"), str) else None,
        http_status=http_raw if (isinstance(http_raw, int) and not isinstance(http_raw, bool)) else None,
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
        is_anti_bot = res.status_reason.startswith("site_anti_bot") or (
            res.http_status is not None and res.http_status in ANTI_BOT_HTTP_CODES
        )
        parsed = _parse_iso_date(recorded_date)
        if parsed is not None and (today - parsed).days <= 365:
            res.lifecycle = "active"
            res.status_reason = "site_anti_bot_recent_record" if is_anti_bot else "site_alive_recent_record"
        elif parsed is not None:
            res.lifecycle = "stale"
            res.status_reason = "site_anti_bot_no_recent_update" if is_anti_bot else "site_alive_no_recent_update"
        else:
            res.lifecycle = "stale"
            res.status_reason = "site_anti_bot_no_update_record" if is_anti_bot else "site_alive_no_update_record"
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
    rate_limiter: GitHubRateLimitBreaker | None = None,
) -> ProbeResult:
    """Probe a GitHub repository via REST API with thread-safe rate-limit circuit breaking."""
    cached = cache.get("github", repo, today, ignore_ttl=offline_cache)
    if cached is not None:
        return _reclassify_from_cached_metadata(cached, recorded_date, today)
    if offline_cache:
        return conservative_fallback(
            recorded_date, today, prefix="github_offline_uncached", error_detail="offline cache miss"
        )
    if rate_limiter is not None:
        tripped, trip_reason = rate_limiter.is_tripped()
        if tripped:
            return conservative_fallback(
                recorded_date, today, prefix="github_probe_unavailable", error_detail=f"circuit_open:{trip_reason}"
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
                stars_val = int(stars) if isinstance(stars, int) and not isinstance(stars, bool) else None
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
                canonical = str(data.get("full_name") or repo)
                result = ProbeResult(
                    lifecycle=lc,
                    status_reason=reason,
                    stars=stars_val,
                    pushed_at=pushed_at,
                    archived=archived,
                    license_id=lic_id,
                    canonical_repo=canonical,
                    http_status=200,
                    probe_state="ok",
                    checked_at=today.isoformat(),
                )
                cache_payload = _probe_to_cache(result)
                cache.put("github", repo, cache_payload)
                if canonical.lower() != repo.lower():
                    cache.put("github", canonical, cache_payload)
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
            is_rl, retry_sec, rl_reason = GitHubRateLimitBreaker.is_rate_limit_response(
                status, resp_headers, raw
            )
            if is_rl:
                last_err = rl_reason
                if (
                    retry_sec is not None
                    and rate_limiter is not None
                    and retry_sec <= rate_limiter.max_inline_wait_seconds
                    and attempt < max_retries
                ):
                    time.sleep(min(retry_sec, rate_limiter.max_inline_wait_seconds))
                    continue
                if rate_limiter is not None:
                    rate_limiter.trip(rl_reason, retry_after_seconds=retry_sec)
                break
            if status == 403:
                # Non-rate-limit single-repo 403: do NOT trip global breaker.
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
            exc_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            exc_body = b""
            try:
                if exc.fp is not None:
                    exc_body = exc.read(1024)
            except Exception:
                exc_body = b""
            is_rl, retry_sec, rl_reason = GitHubRateLimitBreaker.is_rate_limit_response(
                exc.code, exc_headers, exc_body
            )
            if is_rl:
                last_err = rl_reason
                if (
                    retry_sec is not None
                    and rate_limiter is not None
                    and retry_sec <= rate_limiter.max_inline_wait_seconds
                    and attempt < max_retries
                ):
                    time.sleep(min(retry_sec, rate_limiter.max_inline_wait_seconds))
                    continue
                if rate_limiter is not None:
                    rate_limiter.trip(rl_reason, retry_after_seconds=retry_sec)
                break
            if exc.code == 403:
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
        parsed_rec = _parse_iso_date(recorded_date)
        if parsed_rec is not None and (today - parsed_rec).days <= 365:
            return ProbeResult(
                lifecycle="active",
                status_reason="recent_record_no_external_url",
                pushed_at=recorded_date,
                probe_state="skipped",
                checked_at=today.isoformat(),
            )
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

    # When GET itself returns 404/410 (even if HEAD returned 405 Method Not Allowed), treat as dead.
    if statuses and (
        all(code in DEAD_HTTP_CODES for code in statuses)
        or (len(statuses) >= 2 and statuses[-1] in DEAD_HTTP_CODES)
    ):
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
        is_anti_bot = last_code in ANTI_BOT_HTTP_CODES
        parsed = _parse_iso_date(recorded_date)
        if parsed is not None and (today - parsed).days <= 365:
            lc = "active"
            reason = "site_anti_bot_recent_record" if is_anti_bot else "site_alive_recent_record"
        elif parsed is not None:
            lc = "stale"
            reason = "site_anti_bot_no_recent_update" if is_anti_bot else "site_alive_no_recent_update"
        else:
            lc = "stale"
            reason = "site_anti_bot_no_update_record" if is_anti_bot else "site_alive_no_update_record"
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
    rate_limiter: GitHubRateLimitBreaker | None = None,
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
            rate_limiter=rate_limiter,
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
    recent_no_url = [p for p in projects if p.get("status_reason") == "recent_record_no_external_url"]
    unavailable = [
        p
        for p in projects
        if "probe_unavailable" in p.get("status_reason", "")
        or "offline_uncached" in p.get("status_reason", "")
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
        f"| ├ 其中：近期收录待补外链 (`recent_record_no_external_url`) | {len(recent_no_url)} |",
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


def _merge_incremental_projects(
    existing_index: dict[str, Any],
    fresh_projects: list[dict[str, Any]],
    all_topics: list[TopicSpec],
    *,
    topic_filter: set[str] | None,
    limit: int | None,
) -> tuple[list[dict[str, Any]], list[TopicSpec]]:
    """Merge partial ``--topic`` or ``--limit`` audit results into existing index safely."""
    existing_projects = existing_index.get("projects")
    if not isinstance(existing_projects, list):
        return fresh_projects, all_topics

    if topic_filter and limit is None:
        # Replace all entries belonging to the re-audited topics while preserving other topics.
        by_topic_fresh: dict[str, list[dict[str, Any]]] = {}
        for proj in fresh_projects:
            by_topic_fresh.setdefault(str(proj.get("topic_id") or ""), []).append(proj)

        merged: list[dict[str, Any]] = []
        inserted_topics: set[str] = set()
        for old_proj in existing_projects:
            tid = str(old_proj.get("topic_id") or "")
            if tid in topic_filter:
                if tid not in inserted_topics:
                    merged.extend(by_topic_fresh.get(tid, []))
                    inserted_topics.add(tid)
                continue
            merged.append(old_proj)
        for tid in sorted(topic_filter - inserted_topics):
            merged.extend(by_topic_fresh.get(tid, []))
        return merged, all_topics

    # Partial --limit merge: update matching IDs in place and append new ones.
    fresh_by_id = {str(p.get("id") or ""): p for p in fresh_projects if p.get("id")}
    merged = []
    seen_ids: set[str] = set()
    for old_proj in existing_projects:
        pid = str(old_proj.get("id") or "")
        if pid in fresh_by_id:
            merged.append(fresh_by_id[pid])
            seen_ids.add(pid)
        else:
            merged.append(old_proj)
    for proj in fresh_projects:
        pid = str(proj.get("id") or "")
        if pid not in seen_ids:
            merged.append(proj)
            seen_ids.add(pid)
    return merged, all_topics


def run_audit(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    output_json: Path | None = None,
    output_report: Path | None = None,
    output_h1_report: Path | None = None,
    cache_dir: Path | None = None,
    offline_cache: bool = False,
    limit: int | None = None,
    topic_filter: set[str] | None = None,
    overwrite_index: bool = False,
    workers: int = 8,
    timeout: float = 10.0,
    cache_ttl_days: int = 7,
    checkpoint_every: int = 50,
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
    rate_limiter = GitHubRateLimitBreaker()

    all_topics = discover_core_topics(resolved_root)
    selected_topics = [t for t in all_topics if t.topic_id in topic_filter] if topic_filter else list(all_topics)

    all_sections: list[SectionRecord] = []
    for topic in selected_topics:
        all_sections.extend(parse_topic_sections(topic, resolved_root))

    if limit is not None and limit >= 0:
        all_sections = all_sections[:limit]

    fresh_projects: list[dict[str, Any]] = [{} for _ in all_sections]
    max_workers = max(1, min(workers, 16))
    save_interval = max(1, checkpoint_every)
    completed = 0

    if offline_cache or max_workers == 1 or len(all_sections) <= 1:
        for idx, sec in enumerate(all_sections):
            fresh_projects[idx] = audit_section(
                sec,
                ref_today,
                cache=cache,
                offline_cache=offline_cache,
                github_token=github_token,
                timeout=timeout,
                http_fn=http_fn,
                rate_limiter=rate_limiter,
            )
            completed += 1
            if not dry_run and completed % save_interval == 0:
                cache.save()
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
                    rate_limiter=rate_limiter,
                ): idx
                for idx, sec in enumerate(all_sections)
            }
            for fut in concurrent.futures.as_completed(future_map):
                fresh_projects[future_map[fut]] = fut.result()
                completed += 1
                if not dry_run and completed % save_interval == 0:
                    cache.save()

    json_path = (output_json or (resolved_root / DEFAULT_INDEX_PATH)).resolve()
    is_partial = bool(topic_filter or limit is not None)
    projects = fresh_projects
    topics_for_payload = selected_topics

    if is_partial and not overwrite_index and json_path.is_file():
        try:
            existing_index = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_index = None
        if isinstance(existing_index, dict) and isinstance(existing_index.get("projects"), list):
            projects, topics_for_payload = _merge_incremental_projects(
                existing_index,
                fresh_projects,
                all_topics,
                topic_filter=topic_filter,
                limit=limit,
            )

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
        for t in topics_for_payload
    ]

    generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    index_data: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": generated_at,
        "scope_files": len(topics_for_payload),
        "summary": build_summary(projects),
        "topics": topics_payload,
        "projects": projects,
    }

    if not dry_run:
        cache.save()
        _atomic_write_text(json_path, json.dumps(index_data, ensure_ascii=False, indent=2) + "\n")

        report_path = (output_report or (resolved_root / DEFAULT_REPORT_PATH)).resolve()
        _atomic_write_text(report_path, render_dead_links_report(index_data))

        if not is_partial or output_h1_report is not None:
            h1_entries = collect_legacy_h1_entries(all_topics if not is_partial else selected_topics, resolved_root)
            h1_report_path = (output_h1_report or (resolved_root / DEFAULT_H1_REPORT_PATH)).resolve()
            _atomic_write_text(h1_report_path, render_legacy_h1_audit(h1_entries, generated_at))

    return index_data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit lifecycle health of projects across core AI-Compass topic files."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-report", type=Path, default=None)
    parser.add_argument("--output-h1-report", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--offline-cache", action="store_true", help="Read .audit-cache only; make zero network calls.")
    parser.add_argument("--limit", type=int, default=None, help="Audit only the first N entries.")
    parser.add_argument("--topic", type=str, default=None, help="Comma-separated topic_id filter.")
    parser.add_argument(
        "--overwrite-index",
        action="store_true",
        help="Overwrite projects_index.json instead of incrementally merging when --topic or --limit is set.",
    )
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
        output_h1_report=args.output_h1_report,
        cache_dir=args.cache_dir,
        offline_cache=args.offline_cache,
        limit=args.limit,
        topic_filter=topic_filter,
        overwrite_index=args.overwrite_index,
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
