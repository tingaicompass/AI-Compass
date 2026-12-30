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


def _parse_frontmatter(text: str) -> dict[str, str]:
    if not text.startswith("---\n"):
        return {}
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta


def _strip_md(text: str) -> str:
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _shorten_project_label(raw: str) -> str:
    s = _strip_md(raw)
    # Extract canonical concise project/model name whenever recognized
    canonical_patterns = [
        (r"GLM-[\d.]+", lambda m: m.group(0)),
        (r"Hy[\d.]+\s*flash", lambda m: m.group(0)),
        (r"Hy World \d+", lambda m: m.group(0)),
        (r"SenseNova Decision \d+B", lambda m: "Decision " + m.group(0).split()[-1]),
        (r"Agent-Venus", lambda m: "Agent-Venus"),
        (r"MiniCPM-o\s*[\d.]+", lambda m: m.group(0)),
        (r"Ling-Harness", lambda m: "Ling-Harness"),
        (r"Freefall", lambda m: "Freefall"),
        (r"/batch", lambda m: "/batch"),
        (r"Inkling \d+", lambda m: m.group(0)),
        (r"JFrog.*?(Qwen\d+)", lambda m: f"JFrog {m.group(1)}"),
        (r"METR", lambda m: "METR 85%"),
        (r"WiREBench", lambda m: "WiREBench"),
        (r"Lean\s*(?:4\s*)?黄金库", lambda _m: "Lean 4 黄金库"),
    ]
    for pat, fn in canonical_patterns:
        m = re.search(pat, s)
        if m:
            return fn(m)
    s = re.split(r"\s+[–—-]\s+|，|：", s, maxsplit=1)[0].strip()
    return s[:15].rstrip("· ")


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
    m_sec = re.search(r"###\s*🔭本期.*?(?=\n-----------------------|\n## 🧭|\Z)", text, re.DOTALL)
    if not m_sec:
        return None
    block = m_sec.group(0)
    m_issue = re.search(r"第\s*(\d+)\s*期", block)
    if not m_issue or int(m_issue.group(1)) != issue:
        return None

    m_date = re.search(r"第\s*\d+\s*期\s*·\s*(\d{4}-\d{2}-\d{2})", block)
    published_at = m_date.group(1) if m_date else ""

    m_stats = re.search(r">\s*\*\*(\d+)\*\*\s*条收录\s*·\s*\*\*(\d+)\*\*\s*条精选[^\n]*约\s*\*\*(\d+)\*\*\s*分钟", block)
    stats_label = (
        f"{m_stats.group(1)} 收录 · {m_stats.group(2)} 精选 · 约 {m_stats.group(3)} 分钟"
        if m_stats
        else ""
    )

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
        # Keep title crisp and complete without mid-phrase ellipsis
        short_title = (
            title.replace("正在", "")
            .replace("开源模型的成本—能力前沿", "成本前沿")
            .replace("智能体安全推向训练期与供应链双前线", "安全推向双前线")
            .replace("拓展 AI 在空间与科研的工程边界", "拓展工程边界")
        )
        if len(short_title) > 28:
            short_title = short_title[:27].rstrip("，、 与和的") + "…"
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
    """Extract concise, verifiable signal metric tags from the issue text."""
    light_tags: list[str] = []
    dark_tags: list[str] = []

    patterns_light = [
        (r"(\d+B)[^。\n]{0,20}GLM-5\.4|GLM-5\.4[^。\n]{0,20}(\d+B)", lambda m: f"GLM-5.4 · {m.group(1) or m.group(2)} Loop"),
        (r"OSWorld\s*2\.1[^0-9]{0,12}(\d+(?:\.\d+)?%)", lambda m: f"OSWorld {m.group(1)}"),
        (r"(?:41ms/)?(\d+ms)[^。；\n]{0,12}", lambda m: f"{m.group(1)} 视觉决策"),
        (r"(\d+%)\s*未被自动拦截", lambda m: f"METR {m.group(1)} 盲区"),
    ]
    for pat, fmt in patterns_light:
        m = re.search(pat, issue_md)
        if m:
            light_tags.append(fmt(m))

    patterns_dark = [
        (r"(\d+B)[^。\n]{0,20}GLM-5\.4|GLM-5\.4[^。\n]{0,20}(\d+B)", lambda m: f"GLM-5.4 · {m.group(1) or m.group(2)} Loop"),
        (r"OSWorld\s*2\.1[^0-9]{0,12}(\d+(?:\.\d+)?%)", lambda m: f"OSWorld {m.group(1)}"),
        (r"GGUF|chat_template", lambda _m: "GGUF 模板校验"),
        (r"沙箱|物理隔离|权限", lambda _m: "动作物理隔离"),
    ]
    for pat, fmt in patterns_dark:
        m = re.search(pat, issue_md)
        if m:
            dark_tags.append(fmt(m))

    # Deterministic fallback from track subtitles if an issue uses different topics
    fallback_pool: list[str] = []
    for tr in tracks:
        for tok in tr.subtitle.split(" · "):
            t = tok.strip()
            if t and t not in fallback_pool:
                fallback_pool.append(t[:18])

    for bucket in (light_tags, dark_tags):
        for fb in fallback_pool:
            if len(bucket) >= 4:
                break
            if fb not in bucket:
                bucket.append(fb)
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
    published_at = fm.get("published_at") or fm.get("last_updated") or "2026-12-25"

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
        else f"AGENT SECURITY & FRONTIER LOOP · #{data.issue}"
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
          <span class="chip chip-stat">{html.escape(data.published_at)}</span>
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

        subprocess.run(
            [
                chrome_bin,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--use-mock-keychain",
                "--password-store=basic",
                "--hide-scrollbars",
                f"--window-size={VIEWPORT_W},{VIEWPORT_H}",
                "--force-device-scale-factor=2",
                f"--screenshot={png_path}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        with Image.open(png_path) as img:
            rgb = img.convert("RGB")
            if rgb.width > OUTPUT_W:
                rgb = rgb.resize((OUTPUT_W, OUTPUT_H), Image.Resampling.LANCZOS)
            width, height = rgb.size

            # Encode WebP with adaptive quality ensuring <= MAX_WEBP_BYTES (160 KB)
            for quality in (86, 82, 78, 72, 66, 60):
                rgb.save(out_webp, format="WEBP", quality=quality, method=6)
                size = out_webp.stat().st_size
                if size <= MAX_WEBP_BYTES:
                    return size, width, height

            size = out_webp.stat().st_size
            raise RuntimeError(f"{out_webp.name} exceeds {MAX_WEBP_BYTES} bytes ({size} bytes)")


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
