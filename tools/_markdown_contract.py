#!/usr/bin/env python3
"""Shared Markdown, slug, GitHub URL, and managed-block contracts for AI-Compass tools.

Single source of truth consumed by:
- ``tools/audit_projects_health.py``
- ``tools/apply_project_annotations.py``
- ``tools/clean_topic_markdown.py``
- ``tools/enrich_project_images.py``

Pure Python standard library only.
"""
from __future__ import annotations

import re
import unicodedata
import urllib.parse
from dataclasses import dataclass
from typing import Iterator, Literal

# ---------------------------------------------------------------------------
# Code fence state machine
# ---------------------------------------------------------------------------

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def fence_transition(
    line: str,
    in_fence: bool,
    fence_char: str,
    fence_len: int,
) -> tuple[bool, bool, str, int]:
    """Advance fenced code block state by one line.

    Returns ``(is_fence_line, new_in_fence, new_fence_char, new_fence_len)``.
    """
    m = FENCE_RE.match(line)
    if not m:
        return False, in_fence, fence_char, fence_len
    marker = m.group(1)
    if not in_fence:
        return True, True, marker[0], len(marker)
    if marker[0] == fence_char and len(marker) >= fence_len:
        # Closing fence must only contain optional trailing whitespace after fence chars.
        rest = line[m.end() :].strip()
        if not rest:
            return True, False, "", 0
    return False, in_fence, fence_char, fence_len


def iter_non_fenced_lines(lines: list[str]) -> Iterator[tuple[int, str]]:
    """Yield ``(line_idx, line)`` for every line outside fenced code blocks."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(lines):
        is_fence, in_fence, fence_char, fence_len = fence_transition(
            line, in_fence, fence_char, fence_len
        )
        if is_fence or in_fence:
            continue
        yield idx, line


def strip_fenced_code_blocks(text: str) -> str:
    """Remove all fenced code blocks from Markdown text safely via state machine."""
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        is_fence, in_fence, fence_char, fence_len = fence_transition(
            line, in_fence, fence_char, fence_len
        )
        if is_fence or in_fence:
            continue
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Managed block ordering protocol: meta -> badge -> status-note -> cover
# ---------------------------------------------------------------------------

MANAGED_SECTION_ORDER: tuple[str, ...] = ("meta", "badge", "status-note", "cover")

META_COMMENT_RE = re.compile(r"<!--\s*ai-compass:meta\b[^>]*-->")
META_LINE_RE = re.compile(r"^\s*<!--\s*ai-compass:meta\b[^>]*-->\s*$")
META_FIELDS_RE = re.compile(
    r"<!--\s*ai-compass:meta\s+"
    r"status=(?P<status>\S+)\s+"
    r"pushed=(?P<pushed>\S+)\s+"
    r"stars=(?P<stars>\S+)\s+"
    r"checked=(?P<checked>\S+)\s*-->"
)

BADGE_START_MARKER = "<!-- ai-compass:badge start -->"
BADGE_END_MARKER = "<!-- ai-compass:badge end -->"
BADGE_BLOCK_RE = re.compile(
    r"<!--\s*ai-compass:badge\s+start\s*-->.*?<!--\s*ai-compass:badge\s+end\s*-->",
    re.DOTALL,
)

STATUS_START_MARKER = "<!-- ai-compass:status-note start -->"
STATUS_END_MARKER = "<!-- ai-compass:status-note end -->"
STATUS_NOTE_BLOCK_RE = re.compile(
    r"<!--\s*ai-compass:status-note\s+start\s*-->.*?<!--\s*ai-compass:status-note\s+end\s*-->",
    re.DOTALL,
)

COVER_START_MARKER = "<!-- ai-compass:cover start -->"
COVER_END_MARKER = "<!-- ai-compass:cover end -->"
COVER_BLOCK_RE = re.compile(
    r"<!--\s*ai-compass:cover\s+start\s*-->(.*?)<!--\s*ai-compass:cover\s+end\s*-->",
    re.DOTALL,
)

TOPIC_STATS_START_MARKER = "<!-- ai-compass:topic-stats start -->"
TOPIC_STATS_END_MARKER = "<!-- ai-compass:topic-stats end -->"
TOPIC_STATS_BLOCK_RE = re.compile(
    r"<!--\s*ai-compass:topic-stats\s+start\s*-->.*?<!--\s*ai-compass:topic-stats\s+end\s*-->",
    re.DOTALL,
)

TOP_PICKS_START_MARKER = "<!-- ai-compass:top-picks start -->"
TOP_PICKS_END_MARKER = "<!-- ai-compass:top-picks end -->"
TOP_PICKS_BLOCK_RE = re.compile(
    r"<!--\s*ai-compass:top-picks\s+start\s*-->.*?<!--\s*ai-compass:top-picks\s+end\s*-->",
    re.DOTALL,
)


def strip_managed_blocks(text: str) -> str:
    """Remove all managed AI-Compass annotation/cover/stats blocks from text."""
    cleaned = BADGE_BLOCK_RE.sub("", text)
    cleaned = STATUS_NOTE_BLOCK_RE.sub("", cleaned)
    cleaned = COVER_BLOCK_RE.sub("", cleaned)
    cleaned = TOPIC_STATS_BLOCK_RE.sub("", cleaned)
    cleaned = TOP_PICKS_BLOCK_RE.sub("", cleaned)
    cleaned = META_COMMENT_RE.sub("", cleaned)
    return cleaned


# ---------------------------------------------------------------------------
# Headings, anchors, and shared chrome/footer exclusions
# ---------------------------------------------------------------------------

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
H1_RE = re.compile(r"^#\s+(.*?)\s*$")
H2_RE = re.compile(r"^##\s+(.*?)\s*$")
H3_RE = re.compile(r"^###\s+(.*?)\s*$")
H4_RE = re.compile(r"^####\s+(.*?)\s*$")
HRULE_RE = re.compile(r"^\s*[-*_]{3,}\s*$")
ANCHOR_TAG_RE = re.compile(
    r"""<a\s+[^>]*\b(?:id|name)=["']([^"']+)["'][^>]*>\s*(?:</a>)?""",
    re.IGNORECASE,
)

PAGE_CHROME_H2 = frozenset({"目录", "💬技术博客", "📍社交媒体"})
FOOTER_START_RE = re.compile(r"^\*\*\[⬆\s*返回.*?README\s*目录", re.MULTILINE)

FOOTER_CHROME_EXACT = frozenset(
    {
        "参考链接",
        "参考资料",
        "参考文献",
        "参考",
        "交流群",
        "技术交流群",
        "微信交流群",
        "加入交流群",
        "赞赏",
        "打赏",
        "支持作者",
        "赞助",
        "免责声明",
        "版权声明",
        "致谢",
        "贡献指南",
        "更新日志",
        "技术博客",
        "社交媒体",
        "关注公众号",
        "联系我们",
    }
)
FOOTER_CHROME_RE = re.compile(
    r"^(?:[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]\s*)*"
    r"(?:技术博客|社交媒体|交流群|赞赏|打赏|支持作者|参考(?:链接|资料|文献)?)\s*$"
)

# Editorial hub/overview files whose H2 headings are guide chapters, not single projects.
EDITORIAL_GUIDE_FILES = frozenset(
    {
        "12.AI游戏开发/AI游戏开发.md",
    }
)

# Known non-project editorial/tutorial H2 headings embedded inside project topic files.
EDITORIAL_GUIDE_EXACT = frozenset(
    {
        "子专题与扩展入口",
        "AI Agent 游戏开发闭环架构",
        "跨专题核心生态速查（Skills / MCP / 资产 / 叙事）",
        "AI 3D 创作与角色动画进引擎全链路实战",
        "游戏叙事、精灵与程序化关卡配套开源工具",
        "商用授权与模型权重许可证核查红线",
        "什么是 Claude Skills？",
        "Skills 的独特优势",
        "如何创建一个 Skill",
        "快速入门推荐",
    }
)

# Numbered section dividers (e.g. "1.2 产品发布与行业动向") that carry no project body of their own.
CATEGORY_DIVIDER_H2_RE = re.compile(r"^\d+(?:\.\d+)+\s+\S")


def is_footer_or_chrome_h2(title: str) -> bool:
    """Return True for non-project chrome or footer headings."""
    stripped = title.strip()
    if stripped in PAGE_CHROME_H2 or stripped in FOOTER_CHROME_EXACT:
        return True
    if FOOTER_CHROME_RE.match(stripped):
        return True
    return False


def is_editorial_or_non_project_h2(
    title: str,
    repo_path: str = "",
    body_text: str = "",
) -> bool:
    """Return True for editorial overview chapters or empty category divider headings.

    Prevents pure guide/overview sections (such as ``12.AI游戏开发/AI游戏开发.md`` chapters,
    intro tutorials in ``11.Skills``, or empty numbered dividers) from being indexed as
    stale projects with ``no_url_found``.
    """
    norm_path = repo_path.replace("\\", "/").strip()
    if norm_path in EDITORIAL_GUIDE_FILES:
        return True
    stripped = title.strip()
    if stripped in EDITORIAL_GUIDE_EXACT:
        return True
    if CATEGORY_DIVIDER_H2_RE.match(stripped):
        cleaned = strip_managed_blocks(body_text)
        cleaned = re.sub(r"<!--.*?-->", "", cleaned, flags=re.DOTALL)
        cleaned = ANCHOR_TAG_RE.sub("", cleaned)
        cleaned = re.sub(r"^\s*[-*_]{3,}\s*$", "", cleaned, flags=re.MULTILINE)
        if not cleaned.strip():
            return True
    return False


# ---------------------------------------------------------------------------
# GFM heading slugger (aligned with github-slugger, shared H1-H6 counter)
# ---------------------------------------------------------------------------

def _strip_markdown_links_for_slug(text: str) -> str:
    """Replace ``[label](url)`` with ``label`` supporting balanced parentheses in URLs."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        if text[pos] == "[":
            parsed = parse_markdown_link_prefix(text[pos:])
            if parsed is not None:
                label, _target, rest = parsed
                out.append(label)
                pos = n - len(rest)
                continue
        out.append(text[pos])
        pos += 1
    return "".join(out)


def github_heading_slug(title: str, seen_counts: dict[str, int] | None = None) -> str:
    """Compute a github-slugger compatible GFM heading anchor with ``-1``/``-2`` dedup."""
    text = _strip_markdown_links_for_slug(title)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("`", "").strip().lower()
    chars: list[str] = []
    for ch in text:
        if ch in ("-", "_"):
            chars.append(ch)
        elif ch == " ":
            chars.append("-")
        elif unicodedata.category(ch)[0] in ("L", "N", "M"):
            chars.append(ch)
    slug = "".join(chars) or "section"
    if seen_counts is None:
        return slug
    prev = seen_counts.get(slug, 0)
    seen_counts[slug] = prev + 1
    return slug if prev == 0 else f"{slug}-{prev}"


def scan_document_heading_slugs(lines: list[str]) -> list[tuple[int, int, str, str]]:
    """Scan all H1-H6 headings outside code fences with a single shared GFM slug counter.

    Returns a list of ``(line_idx, level, title, slug)``.
    """
    seen_counts: dict[str, int] = {}
    results: list[tuple[int, int, str, str]] = []
    for idx, line in iter_non_fenced_lines(lines):
        m = HEADING_RE.match(line)
        if not m:
            continue
        level = len(m.group(1))
        title = m.group(2).strip()
        slug = github_heading_slug(title, seen_counts)
        results.append((idx, level, title, slug))
    return results


# ---------------------------------------------------------------------------
# Balanced-parenthesis Markdown link & URL helpers
# ---------------------------------------------------------------------------

def parse_markdown_link_prefix(text: str) -> tuple[str, str, str] | None:
    """Parse ``[label](target)suffix`` at the start of ``text``, supporting nested parens.

    Returns ``(label, target, suffix)`` or ``None`` if ``text`` does not start with a link.
    """
    if not text.startswith("["):
        return None
    n = len(text)
    i = 1
    label_chars: list[str] = []
    bracket_depth = 0
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            label_chars.append(ch)
            label_chars.append(text[i + 1])
            i += 2
            continue
        if ch == "[":
            bracket_depth += 1
            label_chars.append(ch)
            i += 1
            continue
        if ch == "]":
            if bracket_depth == 0:
                break
            bracket_depth -= 1
            label_chars.append(ch)
            i += 1
            continue
        label_chars.append(ch)
        i += 1
    else:
        return None

    if i + 1 >= n or text[i + 1] != "(":
        return None

    j = i + 2
    paren_depth = 0
    target_chars: list[str] = []
    while j < n:
        ch = text[j]
        if ch == "\\" and j + 1 < n and text[j + 1] in ("(", ")"):
            target_chars.append(text[j + 1])
            j += 2
            continue
        if ch == "(":
            paren_depth += 1
            target_chars.append(ch)
            j += 1
            continue
        if ch == ")":
            if paren_depth == 0:
                raw_target = "".join(target_chars).strip()
                # Strip optional Markdown link title after whitespace: url "title"
                if raw_target.startswith("<") and ">" in raw_target:
                    end_angle = raw_target.find(">")
                    raw_target = raw_target[1:end_angle].strip()
                else:
                    parts = raw_target.split(None, 1)
                    raw_target = parts[0] if parts else ""
                if not raw_target:
                    return None
                return "".join(label_chars), raw_target, text[j + 1 :]
            paren_depth -= 1
            target_chars.append(ch)
            j += 1
            continue
        target_chars.append(ch)
        j += 1
    return None


def extract_markdown_links(text: str) -> list[tuple[str, str, int, int]]:
    """Extract non-image Markdown ``[label](http(s)://...)`` links preserving balanced parens.

    Returns ``(label, url, start_offset, end_offset)``.
    """
    results: list[tuple[str, str, int, int]] = []
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find("[", pos)
        if idx == -1:
            break
        if idx > 0 and text[idx - 1] == "!":
            pos = idx + 1
            continue
        parsed = parse_markdown_link_prefix(text[idx:])
        if parsed is None:
            pos = idx + 1
            continue
        label, target, rest = parsed
        end_pos = n - len(rest)
        if target.startswith(("http://", "https://")):
            results.append((label, target, idx, end_pos))
        pos = end_pos
    return results


def clean_trailing_url(url: str) -> str:
    """Trim trailing punctuation from a raw URL without truncating balanced parentheses."""
    s = url.strip()
    while s:
        last = s[-1]
        if last in ".,;:!?》」】>\"'":
            s = s[:-1]
            continue
        if last == ")" and s.count(")") > s.count("("):
            s = s[:-1]
            continue
        if last == "]" and s.count("]") > s.count("["):
            s = s[:-1]
            continue
        break
    return s


BARE_URL_TOKEN_RE = re.compile(
    r"https?://[^\s<>\"'`，。；：！？、“”‘’（）【】《》\u3000-\u303f\uff00-\uffef\u4e00-\u9fff]+"
)


def extract_bare_urls(text: str) -> list[tuple[str, int, int]]:
    """Extract bare HTTP(S) URLs with balanced trailing parentheses.

    Returns ``(cleaned_url, start_offset, end_offset)``.
    """
    results: list[tuple[str, int, int]] = []
    for m in BARE_URL_TOKEN_RE.finditer(text):
        raw = m.group(0)
        cleaned = clean_trailing_url(raw)
        if cleaned.startswith(("http://", "https://")):
            results.append((cleaned, m.start(), m.start() + len(cleaned)))
    return results


# ---------------------------------------------------------------------------
# Strict GitHub URL parser
# ---------------------------------------------------------------------------

GITHUB_RESERVED_OWNERS = frozenset(
    {
        "about",
        "account",
        "apps",
        "blog",
        "collections",
        "contact",
        "customer-stories",
        "enterprise",
        "events",
        "explore",
        "features",
        "github",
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
        "sessions",
        "settings",
        "signup",
        "site",
        "sponsors",
        "stars",
        "team",
        "topics",
        "trending",
        "users",
    }
)

# Official organization accounts whose two-segment ``org/repo`` URLs are genuine
# open-source repositories (e.g. ``github/spec-kit``, ``github/awesome-copilot``).
GITHUB_ALLOWED_ORG_OWNERS = frozenset({"github"})

SELF_GITHUB_REPOS = frozenset({"tingaicompass/ai-compass"})

GITHUB_REJECTED_SUBPATHS = frozenset(
    {
        "actions",
        "archive",
        "codespaces",
        "commit",
        "commits",
        "compare",
        "deployments",
        "discussions",
        "forks",
        "graphs",
        "issues",
        "labels",
        "milestones",
        "network",
        "packages",
        "projects",
        "pull",
        "pulls",
        "pulse",
        "security",
        "settings",
        "stargazers",
        "watchers",
        "wiki",
    }
)

GITHUB_SUBPATH_SEGMENTS = frozenset({"blob", "tree", "tags", "raw"})

_GITHUB_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class GitHubRepoRef:
    repo: str
    scope: Literal["root", "subpath"]


def parse_github_repo_strict(url: str) -> GitHubRepoRef | None:
    """Strictly parse a GitHub repository reference with root/subpath scope discrimination.

    - Rejects reserved GitHub top-level paths (``apps``, ``users``, ``blog``, ``github``, etc.).
    - Rejects self-repo ``tingaicompass/ai-compass``.
    - Rejects non-project paths (``/pull/``, ``/issues/``, ``/discussions/``, ``/commit/``,
      ``/compare/``, ``/actions/``, ``/wiki/``, etc.).
    - Returns ``scope="subpath"`` for ``/blob/``, ``/tree/``, ``/tags/``, ``/raw/`` links so
      callers do not erroneously inherit parent-repo star counts for individual subpaths.
    - Returns ``scope="root"`` for repository root links (including ``?tab=readme-ov-file``,
      ``#readme``, or ``/releases``).
    """
    raw = url.strip()
    if not raw.startswith(("http://", "https://")):
        return None
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if host not in {"github.com", "www.github.com"}:
        return None

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        return None

    owner = parts[0]
    repo_raw = parts[1]
    if repo_raw.lower().endswith(".git"):
        repo_raw = repo_raw[:-4]
    if not owner or not repo_raw:
        return None
    if not _GITHUB_SEGMENT_RE.fullmatch(owner) or not _GITHUB_SEGMENT_RE.fullmatch(repo_raw):
        return None
    if owner.lower() in GITHUB_RESERVED_OWNERS and owner.lower() not in GITHUB_ALLOWED_ORG_OWNERS:
        return None
    full = f"{owner}/{repo_raw}"
    if full.lower() in SELF_GITHUB_REPOS:
        return None

    if len(parts) == 2:
        return GitHubRepoRef(repo=full, scope="root")

    third = parts[2].lower()
    if third in GITHUB_REJECTED_SUBPATHS:
        return None
    if third in GITHUB_SUBPATH_SEGMENTS:
        return GitHubRepoRef(repo=full, scope="subpath")
    if third == "releases":
        # /releases or /releases/latest points to the repo's releases page; specific tag pages are subpath.
        if len(parts) <= 3 or (len(parts) == 4 and parts[3].lower() == "latest"):
            return GitHubRepoRef(repo=full, scope="root")
        return GitHubRepoRef(repo=full, scope="subpath")
    return None


def parse_github_repo(url: str, *, allow_subpath: bool = False) -> str | None:
    """Return canonical ``owner/repo`` when ``url`` is a valid GitHub project repo link."""
    ref = parse_github_repo_strict(url)
    if ref is None:
        return None
    if ref.scope == "subpath" and not allow_subpath:
        return None
    return ref.repo


# ---------------------------------------------------------------------------
# Merged SAFE_XIN_PREFIXES (85+ words) & strict dirty-prefix stripping
# ---------------------------------------------------------------------------

SAFE_XIN_PREFIXES: tuple[str, ...] = (
    "新一代",
    "新加坡",
    "新智元",
    "新浪",
    "新华",
    "新华三",
    "新闻",
    "新东方",
    "新世界",
    "新范式",
    "新物种",
    "新锐",
    "新星",
    "新程",
    "新词",
    "新茶",
    "新媒",
    "新媒体",
    "新芽",
    "新潮",
    "新基建",
    "新时代",
    "新经济",
    "新质",
    "新兴",
    "新势力",
    "新型",
    "新版",
    "新版本",
    "新功能",
    "新特性",
    "新体验",
    "新升级",
    "新开源",
    "新发布",
    "新上线",
    "新品",
    "新书",
    "新课",
    "新学",
    "新生",
    "新秀",
    "新手",
    "新人",
    "新知",
    "新思",
    "新思科技",
    "新美",
    "新松",
    "新希望",
    "新大陆",
    "新世纪",
    "新纪元",
    "新篇章",
    "新突破",
    "新进展",
    "新视角",
    "新概念",
    "新趋势",
    "新模式",
    "新生态",
    "新能源",
    "新材料",
    "新技术",
    "新产品",
    "新格局",
    "新常态",
    "新动能",
    "新思路",
    "新方向",
    "新标准",
    "新架构",
    "新模型",
    "新方案",
    "新方法",
    "新框架",
    "新工具",
    "新平台",
    "新成员",
    "新年",
    "新春",
    "新疆",
    "新西兰",
    "新泽西",
    "新德里",
)

# Known Chinese brand/product prefixes where leading "新" is unequivocally a dirty badge
# (e.g. "新星火X2-Flash" -> "星火X2-Flash").
DIRTY_XIN_AFTER_PREFIXES: tuple[str, ...] = (
    "星火",
    "讯飞",
    "通义",
    "千问",
    "文心",
    "混元",
    "豆包",
    "可灵",
    "海螺",
    "即梦",
    "智谱",
    "清言",
    "商汤",
    "百川",
    "阶跃",
    "月之暗面",
    "秘塔",
    "扣子",
    "天工",
    "书生",
    "昆仑",
    "面壁",
    "澜舟",
    "零一",
    "元宝",
    "灵光",
    "心流",
    "星流",
    "千帆",
    "飞桨",
    "盘古",
    "昇思",
    "魔搭",
)


def strip_dirty_xin_prefix(title: str) -> tuple[str, bool]:
    """Strip only unequivocal dirty leading ``新`` badges from an entry title.

    Explicitly protects legitimate Chinese compounds (such as ``新体验``, ``新开源``,
    ``新升级``, ``新特性``, ``新程``, ``新词``, ``新一代``) by only stripping when:
    1. The remainder starts with a known brand in ``DIRTY_XIN_AFTER_PREFIXES``
       (e.g. ``新星火X2-Flash``), OR
    2. The title does not start with ``SAFE_XIN_PREFIXES`` AND the character immediately
       after ``新`` is ASCII alphanumeric or whitespace (e.g. ``新GLM-5.1``, ``新Open Code Review``).
    """
    stripped = title.strip()
    if len(stripped) < 2 or not stripped.startswith("新"):
        return stripped, False
    rest = stripped[1:]
    if any(rest.startswith(brand) for brand in DIRTY_XIN_AFTER_PREFIXES):
        cleaned = rest.lstrip()
        return (cleaned, True) if cleaned else (stripped, False)
    if any(stripped.startswith(safe) for safe in SAFE_XIN_PREFIXES):
        return stripped, False
    first_after = rest[0]
    if first_after.isspace() or (first_after.isascii() and first_after.isalnum()):
        cleaned = rest.lstrip()
        return (cleaned, True) if cleaned else (stripped, False)
    return stripped, False
