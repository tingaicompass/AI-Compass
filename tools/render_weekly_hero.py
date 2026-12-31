#!/usr/bin/env python3
"""Render Plan W-A dual-mode (Light Optical Glass + Dark Titanium) Weekly Hero cards.

Zero Playwright: uses local Chrome/Chromium Headless at 2x Retina + Pillow WebP encoding.
Outputs:
  - picture/banners/weekly-latest-light.webp (<= 160 KB)
  - picture/banners/weekly-latest-dark.webp  (<= 160 KB)
  - picture/banners/weekly-hero.meta.json    (deterministic freshness metadata for --check)

Usage:
  python tools/render_weekly_hero.py [--repo-root .] [--issue 72] [--check] [--dry-run]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_WEBP_BYTES = 160 * 1024  # 160 KB hard ceiling per dual-mode card
VIEWPORT_W = 1240
VIEWPORT_H = 396
OUTPUT_W = 1680  # Crisp 2x Retina for GitHub README (~840px content column)
OUTPUT_H = int(round(OUTPUT_W * VIEWPORT_H / VIEWPORT_W))
WEBP_MAGIC_RIFF = b"RIFF"
WEBP_MAGIC_WEBP = b"WEBP"


@dataclass(frozen=True)
class WeeklyTrack:
    index: str
    title: str
    subtitle: str


@dataclass(frozen=True)
class WeeklyHeroData:
    issue: int
    published_at: str
    stats_label: str
    headline: str
    lead: str
    tracks: list[WeeklyTrack]
    light_tags: list[str]
    dark_tags: list[str]
    source_sha256: str


def _strip_matching_quotes(value: str) -> str:
    s = value.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
        return s[1:-1].strip()
    return s


def _parse_frontmatter(text: str) -> dict[str, str]:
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
        k, v = line.split(":", 1)
        meta[k.strip()] = _strip_matching_quotes(v)
    return meta


def _strip_md(text: str) -> str:
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _shorten_project_label(raw: str) -> str:
    """Derive a concise display label from any project/item heading without issue-specific hardcodes."""
    s = _strip_md(raw)
    s = re.sub(r"^\[[^\]]+\]\s*", "", s).strip()
    head = re.split(r"\s+[–—-]\s+|[，：:（(]", s, maxsplit=1)[0].strip()
    # Trim trailing marketing/verb phrases for readability on compact cards
    head = re.sub(r"\s+(?:开源发布|正式开源|发布|推出|披露|上线|实测|演示).*$", "", head).strip()
    candidate = head or s
    if len(candidate) <= 22:
        return candidate.rstrip("· ")
    # Prefer cutting cleanly at whitespace when possible
    clipped = candidate[:22]
    if " " in clipped[6:]:
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip("· ,、")


def _clean_lead_excerpt(lead: str, max_chars: int = 165) -> str:
    """Select complete sentences fitting within `max_chars` without mid-word or unclosed-paren breaks."""
    clean = _strip_md(lead)
    if len(clean) <= max_chars:
        return clean
    # Split on Chinese sentence terminator '。'
    sentences = [seg.strip() + "。" for seg in clean.split("。") if seg.strip()]
    acc = ""
    for sent in sentences:
        cand = acc + sent
        if len(cand) <= max_chars:
            acc = cand
        else:
            break
    if acc and len(acc) >= 48:
        return acc
    # Fall back to clause boundary (； or ，) outside parentheses
    best = ""
    depth = 0
    for idx, ch in enumerate(clean[:max_chars]):
        if ch in "（(":
            depth += 1
        elif ch in "）)":
            depth = max(0, depth - 1)
        elif depth == 0 and ch in "。；，" and idx >= 48:
            best = clean[:idx] + "。"
    return best or (clean[: max_chars - 1].rstrip("（(，、 ") + "。")


def _extract_readme_curated(repo_root: Path, issue: int) -> dict[str, Any] | None:
    """If README.md has curated Plan W-A editorial themes for `issue`, extract them cleanly."""
    readme_path = repo_root / "README.md"
    if not readme_path.is_file():
        return None
    text = readme_path.read_text(encoding="utf-8")
    m_sec = re.search(r"###\s*🔭\s*本期.*?(?=\n-----------------------|\n## 🧭|\Z)", text, re.DOTALL)
    if not m_sec:
        return None
    block = m_sec.group(0)
    m_issue = re.search(r"第\s*(\d+)\s*期", block)
    if not m_issue or int(m_issue.group(1)) != issue:
        return None

    m_date = re.search(r"第\s*\d+\s*期\s*·\s*(\d{4}-\d{2}-\d{2})", block)
    published_at = m_date.group(1) if m_date else ""

    m_stats = re.search(
        r">\s*\*\*(\d+)\*\*\s*条(?:独立内容|收录)\s*·\s*\*\*(\d+)\*\*\s*条(?:核心)?精选[^\n]*?(?:约\s*\*\*(\d+)\*\*\s*分钟|(\d+)\s*分钟)",
        block,
    )
    if m_stats:
        mins = m_stats.group(3) or m_stats.group(4)
        stats_label = f"{m_stats.group(1)} 收录 · {m_stats.group(2)} 精选 · 约 {mins} 分钟"
    else:
        stats_label = ""

    m_theme = re.search(r"####\s*本期主线\s*\n+\*\*([^\n*]+)\*\*\s*\n+([^\n#]+)", block)
    headline = _strip_md(m_theme.group(1)) if m_theme else ""
    lead = _strip_md(m_theme.group(2)) if m_theme else ""

    # Parse 4 curated themes under #### 本期看点
    tracks_raw: list[tuple[str, str]] = []
    m_hl = re.search(r"####\s*本期看点\s*\n(.*?)(?=\n####|\n<details|\Z)", block, re.DOTALL)
    if m_hl:
        for ln in m_hl.group(1).splitlines():
            mt = re.match(r"^\s*(\d{2})\.\s*\*\*([^*]+)\*\*", ln.strip())
            if mt:
                tracks_raw.append((mt.group(1), _strip_md(mt.group(2))))

    # Parse representative project labels under ##### 01..04
    sub_projects: dict[str, list[str]] = {}
    cur_idx = ""
    for ln in block.splitlines():
        mh = re.match(r"^#####\s*(\d{2})\s+", ln.strip())
        if mh:
            cur_idx = mh.group(1)
            sub_projects.setdefault(cur_idx, [])
            continue
        if cur_idx:
            mp = re.match(r"^-\s*\*\*\[([^\]]+)\]\(", ln.strip())
            if mp:
                sub_projects[cur_idx].append(_shorten_project_label(mp.group(1)))

    tracks: list[WeeklyTrack] = []
    for idx, title in tracks_raw[:4]:
        projs = sub_projects.get(idx, [])[:3]
        subtitle = " · ".join(projs) if projs else f"AI Compass Track {idx}"
        short_title = re.sub(r"正在", "", title).strip()
        if len(short_title) > 28:
            # Prefer breaking at a punctuation clause boundary before falling back to char cut
            cut = ""
            for sep in ("，", "；", "、", " "):
                pos = short_title.rfind(sep, 10, 28)
                if pos > 0:
                    cut = short_title[:pos].rstrip("，；、 ")
                    break
            short_title = cut or (short_title[:27].rstrip("，、 与和的") + "…")
        tracks.append(WeeklyTrack(index=idx, title=short_title, subtitle=subtitle))

    if len(tracks) < 4 or not headline:
        return None
    return {
        "published_at": published_at,
        "stats_label": stats_label,
        "headline": headline,
        "lead": lead,
        "tracks": tracks,
    }


def _extract_signal_tags(issue_md: str, tracks: list[WeeklyTrack]) -> tuple[list[str], list[str]]:
    """Extract concise, verifiable signal tags generically from track subtitles and issue metrics."""
    project_pool: list[str] = []
    for tr in tracks:
        for tok in tr.subtitle.split(" · "):
            t = tok.strip()
            if t and t != "AI Compass Weekly" and not t.startswith("AI Compass Track") and t not in project_pool:
                project_pool.append(t[:18])

    # Extract real quantitative tokens present in headings / highlight lines only (avoid hallucinated labels).
    highlight_scope = "\n".join(
        ln for ln in issue_md.splitlines()
        if ln.lstrip().startswith(("#", "-", "*")) and not ln.strip().startswith("- 来源")
    )
    metric_patterns: tuple[tuple[str, str], ...] = (
        (r"\b([A-Za-z][A-Za-z0-9._-]{1,12}\s+\d+(?:\.\d+)?%)\b", "{0}"),
        (r"\b(\d+(?:\.\d+)?ms)\b", "{0} 延迟"),
        (r"\b(\d+(?:\.\d+)?[BM]-A\d+(?:\.\d+)?B)\b", "MoE {0}"),
        (r"\b(\d+(?:\.\d+)?[MTK]\s*(?:上下文|context))\b", "{0}"),
        (r"\b(Apache\s*2\.0|MIT|BSD-3-Clause)\b", "{0} 开源"),
    )
    metric_pool: list[str] = []
    for pat, tmpl in metric_patterns:
        for m in re.finditer(pat, highlight_scope, re.IGNORECASE):
            val = re.sub(r"\s+", " ", m.group(1)).strip()
            tag = tmpl.format(val)[:18]
            if tag and tag not in metric_pool and tag not in project_pool:
                metric_pool.append(tag)
            if len(metric_pool) >= 6:
                break
        if len(metric_pool) >= 6:
            break

    light_tags: list[str] = []
    for cand in project_pool[:3] + metric_pool + project_pool[3:]:
        if cand not in light_tags:
            light_tags.append(cand)
        if len(light_tags) >= 4:
            break

    dark_tags: list[str] = []
    for cand in metric_pool[:3] + project_pool + metric_pool[3:]:
        if cand not in dark_tags:
            dark_tags.append(cand)
        if len(dark_tags) >= 4:
            break

    for bucket in (light_tags, dark_tags):
        while len(bucket) < 4:
            bucket.append("AI Compass Weekly")

    return light_tags[:4], dark_tags[:4]


def extract_weekly_hero_data(repo_root: Path, *, issue_override: int | None = None) -> WeeklyHeroData:
    """Parse weeklyHighlights/latest.md + weeklyHighlights/<N>.md into Plan W-A card data."""
    resolved = repo_root.expanduser().resolve()
    latest_path = resolved / "weeklyHighlights" / "latest.md"
    if not latest_path.is_file():
        raise FileNotFoundError(f"Missing pointer file: {latest_path}")

    latest_text = latest_path.read_text(encoding="utf-8")
    fm = _parse_frontmatter(latest_text)
    if issue_override is not None:
        issue = int(issue_override)
    else:
        raw_issue = fm.get("latest_issue", "")
        if not raw_issue.isdigit():
            raise ValueError(f"Unable to parse latest_issue from {latest_path}")
        issue = int(raw_issue)

    issue_path = resolved / "weeklyHighlights" / f"{issue}.md"
    if not issue_path.is_file():
        raise FileNotFoundError(f"Missing weekly issue file: {issue_path}")

    issue_text = issue_path.read_text(encoding="utf-8")
    published_at = fm.get("published_at") or fm.get("last_updated") or ""
    if not published_at:
        m_issue_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", issue_text[:600])
        published_at = m_issue_date.group(1) if m_issue_date else ""

    # Default parsing straight from weeklyHighlights/<issue>.md
    h1_match = re.search(r"^#\s+(.+)$", issue_text, re.MULTILINE)
    raw_h1 = _strip_md(h1_match.group(1)) if h1_match else f"AI Compass 第 {issue} 期前沿速览"
    headline = re.sub(r"^AI[- ]Compass前沿速览[：:]\s*", "", raw_h1).strip()

    lead = ""
    m_main = re.search(r"##\s*本期主线\s*\n+(.+?)(?=\n##|\Z)", issue_text, re.DOTALL)
    if m_main:
        lead = _strip_md(m_main.group(1))

    stats_label = ""
    m_ov = re.search(r"##\s*本期概览\s*\n+-\s*([^\n]+)", issue_text)
    if m_ov:
        raw_stats = _strip_md(m_ov.group(1))
        m_nums = re.search(r"(\d+)\s*条独立内容\s*·\s*(\d+)\s*条精选.*?约\s*(\d+\s*分钟)", raw_stats)
        if m_nums:
            stats_label = f"{m_nums.group(1)} 收录 · {m_nums.group(2)} 精选 · 约 {m_nums.group(3)}"
        else:
            stats_label = raw_stats[:40]
    if not stats_label:
        stats_label = f"Issue #{issue} · AI Compass Weekly"

    # Extract fallback tracks from ## 本期看点
    fallback_tracks: list[WeeklyTrack] = []
    m_hl = re.search(r"##\s*本期看点\s*\n(.*?)(?=\n#|\Z)", issue_text, re.DOTALL)
    if m_hl:
        for ln in m_hl.group(1).splitlines():
            mi = re.match(r"^(\d{2})\.\s+\[([^\]]+)\]\([^)]+\)\s*·\s*`([^`]+)`", ln.strip())
            if mi:
                t_title = _strip_md(mi.group(2))
                if len(t_title) > 25:
                    t_title = t_title[:24].rstrip("，、 ") + "…"
                cat = mi.group(3).split("/")[-1].strip()
                fallback_tracks.append(
                    WeeklyTrack(
                        index=mi.group(1),
                        title=t_title,
                        subtitle=f"{_shorten_project_label(mi.group(2))} · {cat}",
                    )
                )
            if len(fallback_tracks) >= 4:
                break

    tracks = fallback_tracks[:4]
    curated = _extract_readme_curated(resolved, issue)
    if curated:
        if curated["published_at"]:
            published_at = curated["published_at"]
        if curated["stats_label"]:
            stats_label = curated["stats_label"]
        if curated["headline"]:
            headline = curated["headline"]
        if curated["lead"]:
            lead = curated["lead"]
        tracks = curated["tracks"]

    while len(tracks) < 4:
        idx = f"{len(tracks) + 1:02d}"
        tracks.append(WeeklyTrack(index=idx, title=f"第 {issue} 期前沿信号", subtitle="AI Compass Weekly"))

    # Keep lead crisp and complete on 2-3 clean lines (never cutting mid-word or leaving open parens)
    lead = _clean_lead_excerpt(lead, max_chars=172)

    light_tags, dark_tags = _extract_signal_tags(issue_text, tracks)

    # Deterministic fingerprint of the weekly content inputs
    digest_payload = json.dumps(
        {
            "issue": issue,
            "published_at": published_at,
            "stats_label": stats_label,
            "headline": headline,
            "lead": lead,
            "tracks": [asdict(t) for t in tracks],
            "light_tags": light_tags,
            "dark_tags": dark_tags,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    source_sha = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16]

    return WeeklyHeroData(
        issue=issue,
        published_at=published_at,
        stats_label=stats_label,
        headline=headline,
        lead=lead,
        tracks=tracks,
        light_tags=light_tags,
        dark_tags=dark_tags,
        source_sha256=source_sha,
    )


def _data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = {
        "webp": "image/webp",
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "woff2": "font/woff2",
        "ttf": "font/ttf",
    }[ext]
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _optional_font_css() -> str:
    """Optionally embed local custom web fonts when AI_COMPASS_FONTS_DIR is provided."""
    fonts_env = os.environ.get("AI_COMPASS_FONTS_DIR", "").strip()
    if not fonts_env:
        return ""
    fdir = Path(fonts_env)
    if not fdir.is_dir():
        return ""
    rules: list[str] = []
    mapping = [
        ("HarmonySans", 400, "HarmonyOS_Sans_SC_Regular.woff2", "woff2"),
        ("HarmonySans", 500, "HarmonyOS_Sans_SC_Medium.woff2", "woff2"),
        ("HarmonySans", 700, "HarmonyOS_Sans_SC_Bold.woff2", "woff2"),
        ("JBMono", 400, "JetBrainsMono-Regular.ttf", "truetype"),
    ]
    for fam, weight, fname, fmt in mapping:
        fpath = fdir / fname
        if fpath.is_file():
            rules.append(
                f"@font-face {{ font-family: '{fam}'; src: url('{_data_uri(fpath)}') format('{fmt}'); font-weight: {weight}; }}"
            )
    return "\n".join(rules)


def build_hero_html(data: WeeklyHeroData, *, mode: str, art_path: Path) -> str:
    """Build standalone Plan W-A HTML document for `light` or `dark` mode."""
    assert mode in {"light", "dark"}
    art_uri = _data_uri(art_path)
    tags = data.light_tags if mode == "light" else data.dark_tags
    art_kicker = (
        f"WEEKLY SIGNAL SNAPSHOT · ISSUE #{data.issue}"
        if mode == "light"
        else f"FRONTIER ENGINEERING DIGEST · #{data.issue}"
    )

    # Smart natural line break on Chinese comma when headline is two-part
    if "，" in data.headline and len(data.headline) > 22:
        p1, p2 = data.headline.split("，", 1)
        headline_html = f"{html.escape(p1)}，<br/>{html.escape(p2)}"
    else:
        headline_html = html.escape(data.headline)

    track_cards = []
    for idx, tr in enumerate(data.tracks[:4], start=1):
        track_cards.append(
            f'<div class="track">'
            f'<span class="num n{idx}">{html.escape(tr.index)}</span>'
            f'<div><div class="t-title">{html.escape(tr.title)}</div>'
            f'<div class="t-sub">{html.escape(tr.subtitle)}</div></div>'
            f"</div>"
        )

    tag_spans = "".join(f'<span class="art-tag">{html.escape(t)}</span>' for t in tags)
    custom_fonts = _optional_font_css()

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<style>
{custom_fonts}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {VIEWPORT_W}px;
  height: {VIEWPORT_H}px;
  overflow: hidden;
  background: {"#FFFFFF" if mode == "light" else "#070B13"};
  font-family: 'HarmonySans', -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif;
  -webkit-font-smoothing: antialiased;
}}
.panel {{
  width: {VIEWPORT_W}px;
  height: {VIEWPORT_H}px;
  padding: 26px 28px;
  display: grid;
  grid-template-columns: 1.50fr 0.90fr;
  gap: 24px;
  align-items: stretch;
  border-radius: 20px;
  position: relative;
  overflow: hidden;
}}
.light {{
  background: linear-gradient(118deg, #FFFFFF 0%, #F8FBFF 54%, #EDF4FC 100%);
  color: #0F172A;
  border: 1.5px solid rgba(15, 23, 42, 0.09);
}}
.dark {{
  background: linear-gradient(118deg, #070A12 0%, #0B111F 55%, #070B13 100%);
  color: #F8FAFC;
  border: 1.5px solid rgba(148, 163, 184, 0.20);
}}
.left-col {{
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  min-width: 0;
}}
.eyebrow-row {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 11px;
}}
.chip {{
  font-family: 'JBMono', ui-monospace, 'SFMono-Regular', Menlo, Monaco, Consolas, monospace;
  font-size: 11px;
  padding: 4px 10px;
  border-radius: 999px;
  font-weight: 600;
  letter-spacing: 0.03em;
}}
.light .chip-main {{
  background: rgba(2, 132, 199, 0.10);
  color: #0369A1;
  border: 1px solid rgba(2, 132, 199, 0.24);
}}
.light .chip-stat {{
  background: #F1F5F9;
  color: #475569;
  border: 1px solid rgba(15, 23, 42, 0.06);
}}
.dark .chip-main {{
  background: rgba(56, 189, 248, 0.14);
  color: #38BDF8;
  border: 1px solid rgba(56, 189, 248, 0.30);
}}
.dark .chip-stat {{
  background: rgba(22, 31, 51, 0.92);
  color: #94A3B8;
  border: 1px solid rgba(148, 163, 184, 0.16);
}}
.headline {{
  font-size: 24px;
  line-height: 1.29;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin-bottom: 10px;
}}
.lead {{
  font-size: 13px;
  line-height: 1.62;
  margin-bottom: 14px;
}}
.light .lead {{ color: #334155; }}
.dark .lead {{ color: #CBD5E1; }}
.tracks {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}}
.track {{
  padding: 10px 12px;
  border-radius: 13px;
  display: flex;
  gap: 10px;
  align-items: flex-start;
}}
.light .track {{
  background: rgba(255, 255, 255, 0.90);
  border: 1px solid rgba(15, 23, 42, 0.08);
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.035);
}}
.dark .track {{
  background: rgba(15, 21, 36, 0.90);
  border: 1px solid rgba(148, 163, 184, 0.16);
}}
.num {{
  font-family: 'JBMono', ui-monospace, 'SFMono-Regular', Menlo, monospace;
  font-size: 11px;
  font-weight: 700;
  padding: 3px 6.5px;
  border-radius: 7px;
  flex-shrink: 0;
  margin-top: 1px;
}}
.n1 {{ background: rgba(2, 132, 199, 0.14); color: #0284C7; }}
.n2 {{ background: rgba(67, 56, 202, 0.14); color: #4F46E5; }}
.n3 {{ background: rgba(217, 119, 6, 0.14); color: #D97706; }}
.n4 {{ background: rgba(5, 150, 105, 0.14); color: #059669; }}
.dark .n1 {{ background: rgba(56, 189, 248, 0.16); color: #38BDF8; }}
.dark .n2 {{ background: rgba(129, 140, 248, 0.16); color: #818CF8; }}
.dark .n3 {{ background: rgba(251, 191, 36, 0.16); color: #FBBF24; }}
.dark .n4 {{ background: rgba(52, 211, 153, 0.16); color: #34D399; }}
.t-title {{
  font-size: 12.5px;
  font-weight: 700;
  line-height: 1.36;
  margin-bottom: 3px;
}}
.t-sub {{
  font-size: 11px;
  opacity: 0.74;
  font-family: 'JBMono', ui-monospace, 'SFMono-Regular', Menlo, monospace;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 280px;
}}
.art-col {{
  border-radius: 18px;
  overflow: hidden;
  position: relative;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
}}
.light .art-col {{
  border: 1px solid rgba(15, 23, 42, 0.10);
  background: #0F172A;
}}
.dark .art-col {{
  border: 1px solid rgba(148, 163, 184, 0.22);
  background: #050810;
}}
.art-col img {{
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
}}
.art-overlay {{
  position: relative;
  z-index: 2;
  padding: 16px 16px 15px;
  background: linear-gradient(180deg, rgba(7,11,19,0.0) 0%, rgba(7,11,19,0.82) 52%, rgba(7,11,19,0.96) 100%);
  color: #F8FAFC;
}}
.art-kicker {{
  font-family: 'JBMono', ui-monospace, 'SFMono-Regular', Menlo, monospace;
  font-size: 10.5px;
  color: #38BDF8;
  letter-spacing: 0.06em;
  margin-bottom: 7px;
  font-weight: 600;
}}
.art-tags {{
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}}
.art-tag {{
  font-size: 11px;
  font-weight: 600;
  padding: 3.5px 8.5px;
  border-radius: 7px;
  background: rgba(255, 255, 255, 0.13);
  border: 1px solid rgba(255, 255, 255, 0.20);
  color: #F8FAFC;
}}
</style>
</head>
<body>
  <div class="panel {mode}">
    <div class="left-col">
      <div>
        <div class="eyebrow-row">
          <span class="chip chip-main">AI COMPASS WEEKLY · ISSUE {data.issue}</span>
          {f'<span class="chip chip-stat">{html.escape(data.published_at)}</span>' if data.published_at else ''}
          <span class="chip chip-stat">{html.escape(data.stats_label)}</span>
        </div>
        <div class="headline">{headline_html}</div>
        <div class="lead">{html.escape(data.lead)}</div>
      </div>
      <div class="tracks">
        {''.join(track_cards)}
      </div>
    </div>
    <div class="art-col">
      <img src="{art_uri}" alt="AI Compass Weekly Visual" />
      <div class="art-overlay">
        <div class="art-kicker">{html.escape(art_kicker)}</div>
        <div class="art-tags">{tag_spans}</div>
      </div>
    </div>
  </div>
</body>
</html>
"""


def _find_chrome_binary() -> str:
    candidates = [
        os.environ.get("CHROME_BIN", ""),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError("Local Chrome/Chromium binary not found (set CHROME_BIN to override).")


def _render_html_to_webp(html_doc: str, out_webp: Path, chrome_bin: str) -> tuple[int, int, int]:
    from PIL import Image

    out_webp.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="weekly_hero_") as tmpdir:
        tmp = Path(tmpdir)
        html_path = tmp / "card.html"
        png_path = tmp / "card.png"
        html_path.write_text(html_doc, encoding="utf-8")

        last_err = ""
        for attempt in range(2):
            profile_dir = tmp / f"chrome-profile-{attempt}"
            if png_path.exists():
                png_path.unlink(missing_ok=True)
            proc = subprocess.run(
                [
                    chrome_bin,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--use-mock-keychain",
                    "--password-store=basic",
                    "--hide-scrollbars",
                    f"--user-data-dir={profile_dir}",
                    f"--window-size={VIEWPORT_W},{VIEWPORT_H}",
                    "--force-device-scale-factor=2",
                    f"--screenshot={png_path}",
                    html_path.as_uri(),
                ],
                check=False,
                timeout=60,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            if proc.returncode == 0 and png_path.is_file() and png_path.stat().st_size > 0:
                break
            last_err = (proc.stderr or "").strip()[-400:]
            if attempt == 0:
                time.sleep(0.5)
        else:
            raise RuntimeError(
                f"Headless Chrome failed to render weekly hero after retry: {last_err or 'empty output'}"
            )

        with Image.open(png_path) as img:
            base_rgb = img.convert("RGB")
            # Try full 2x Retina width first, then gracefully downscale if WebP still exceeds MAX_WEBP_BYTES.
            resize_tiers: tuple[tuple[int, tuple[int, ...]], ...] = (
                (OUTPUT_W, (86, 82, 78, 72, 66, 60)),
                (1440, (74, 68, 60, 52)),
                (1240, (68, 60, 52, 46)),
                (1040, (64, 56, 48, 42)),
            )
            last_size = 0
            for target_w, qualities in resize_tiers:
                if base_rgb.width > target_w:
                    target_h = int(round(target_w * VIEWPORT_H / VIEWPORT_W))
                    candidate = base_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
                else:
                    candidate = base_rgb
                width, height = candidate.size
                for quality in qualities:
                    candidate.save(out_webp, format="WEBP", quality=quality, method=6)
                    last_size = out_webp.stat().st_size
                    if last_size <= MAX_WEBP_BYTES:
                        return last_size, width, height

            raise RuntimeError(f"{out_webp.name} exceeds {MAX_WEBP_BYTES} bytes ({last_size} bytes)")


def is_valid_webp(path: Path) -> bool:
    if not path.is_file():
        return False
    header = path.read_bytes()[:12]
    return len(header) == 12 and header[:4] == WEBP_MAGIC_RIFF and header[8:12] == WEBP_MAGIC_WEBP


def check_weekly_hero(repo_root: Path, *, issue_override: int | None = None) -> dict[str, Any]:
    """Deterministically validate rendered dual-mode WebP assets and freshness metadata."""
    resolved = repo_root.expanduser().resolve()
    data = extract_weekly_hero_data(resolved, issue_override=issue_override)
    banners_dir = resolved / "picture" / "banners"
    light_path = banners_dir / "weekly-latest-light.webp"
    dark_path = banners_dir / "weekly-latest-dark.webp"
    meta_path = banners_dir / "weekly-hero.meta.json"

    issues: list[str] = []
    sizes: dict[str, int] = {}
    for label, p in (("light", light_path), ("dark", dark_path)):
        if not is_valid_webp(p):
            issues.append(f"Missing or invalid WebP: {p.relative_to(resolved)}")
            continue
        sz = p.stat().st_size
        sizes[label] = sz
        if sz > MAX_WEBP_BYTES:
            issues.append(f"{p.name} is {sz} bytes (> {MAX_WEBP_BYTES} bytes ceiling)")

    if not meta_path.is_file():
        issues.append(f"Missing metadata file: {meta_path.relative_to(resolved)}")
    else:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            issues.append(f"Invalid JSON in {meta_path.name}: {exc}")
        else:
            if int(meta.get("issue", -1)) != data.issue:
                issues.append(
                    f"Hero metadata issue mismatch: meta={meta.get('issue')} vs current={data.issue}"
                )
            if meta.get("source_sha256") != data.source_sha256:
                issues.append(
                    f"Hero metadata digest stale: meta={meta.get('source_sha256')} vs current={data.source_sha256}"
                )

    return {
        "passed": len(issues) == 0,
        "issue": data.issue,
        "published_at": data.published_at,
        "source_sha256": data.source_sha256,
        "sizes_bytes": sizes,
        "issues": issues,
    }


def render_weekly_hero(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    issue_override: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Parse weekly highlights and render both light and dark Plan W-A WebP cards."""
    resolved = repo_root.expanduser().resolve()
    data = extract_weekly_hero_data(resolved, issue_override=issue_override)

    assets_dir = resolved / "site" / "public" / "assets"
    light_art = assets_dir / "editorial-frontier-loop.webp"
    dark_art = assets_dir / "editorial-agent-sandbox.webp"
    for art in (light_art, dark_art):
        if not art.is_file():
            raise FileNotFoundError(f"Required editorial artwork missing: {art}")

    if dry_run:
        return {
            "dry_run": True,
            "data": {
                **asdict(data),
                "tracks": [asdict(t) for t in data.tracks],
            },
        }

    chrome_bin = _find_chrome_binary()
    banners_dir = resolved / "picture" / "banners"
    light_out = banners_dir / "weekly-latest-light.webp"
    dark_out = banners_dir / "weekly-latest-dark.webp"
    meta_out = banners_dir / "weekly-hero.meta.json"

    light_html = build_hero_html(data, mode="light", art_path=light_art)
    dark_html = build_hero_html(data, mode="dark", art_path=dark_art)

    light_bytes, width, height = _render_html_to_webp(light_html, light_out, chrome_bin)
    dark_bytes, _, _ = _render_html_to_webp(dark_html, dark_out, chrome_bin)

    meta = {
        "schema": "ai-compass-weekly-hero-v1",
        "issue": data.issue,
        "published_at": data.published_at,
        "source_sha256": data.source_sha256,
        "width": width,
        "height": height,
        "light_bytes": light_bytes,
        "dark_bytes": dark_bytes,
        "max_bytes_limit": MAX_WEBP_BYTES,
    }
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"rendered": True, **meta}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render dual-mode Plan W-A Weekly Hero WebP cards from weeklyHighlights/latest.md."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--issue", type=int, default=None, help="Explicit issue number to render/check.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify weekly-latest-{light,dark}.webp exist, are <= 160 KB, and match latest issue digest.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Parse weekly issue without rendering images.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.check:
            report = check_weekly_hero(args.repo_root, issue_override=args.issue)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["passed"] else 1
        report = render_weekly_hero(
            args.repo_root,
            issue_override=args.issue,
            dry_run=args.dry_run,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:  # pragma: no cover - CLI error handling
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
