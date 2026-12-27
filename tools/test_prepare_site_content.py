"""Tests for tools/prepare_site_content.py (AST weekly splitting, sanitized profiles, interview & bilingual video catalog)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import prepare_site_content as mod  # noqa: E402


def test_markdown_ast_respects_code_fences_and_tracks_exact_line_numbers() -> None:
    sample = (
        "# Issue 99\n"
        "## 本期主线\n"
        "主线说明。\n"
        "# 1. 每周大新闻\n"
        "## 1.1 模型与前沿研究\n"
        '<a id="item-demo"></a>\n'
        "### 1.1.1 Demo Model\n"
        "#### 1.1.1.1 简介\n"
        "演示代码：\n"
        "```python\n"
        "# 1.1.2 Not a heading inside code fence\n"
        "## Fake heading\n"
        "print('ok')\n"
        "```\n"
        "* 项目官网：https://example.com/demo?utm_source=noise&ref=1\n"
    )
    roots = mod.parse_markdown_ast(sample)
    assert len(roots) == 2
    part1 = roots[1]
    assert len(part1.children) == 1
    sec = part1.children[0]
    assert sec.title == "1.1 模型与前沿研究"
    assert sec.start_line == 5
    assert len(sec.children) == 1
    item = sec.children[0]
    assert item.anchor_id == "item-demo"
    assert item.start_line == 6
    assert item.end_line == 15

    details = mod._extract_item_summary_and_details(item)
    assert details["sources"] == [{"label": "项目官网", "url": "https://example.com/demo?ref=1"}]


def test_real_repo_issue_71_ast_split_and_github_line_backlinks(tmp_path: Path) -> None:
    out_dir = tmp_path / "generated"
    summary = mod.prepare_site_content(repo_root=REPO_ROOT, out_dir=out_dir)

    assert summary["weekly"]["issue_71_subpages"] == 6
    assert summary["weekly"]["total_weekly_overviews_zh"] >= 72
    assert summary["weekly"]["total_weekly_overviews_en"] >= 5
    assert summary["interview"]["zh_count"] == 30
    assert summary["interview"]["en_count"] == 5
    assert summary["videos"]["total_works"] == 4
    assert summary["videos"]["featured_on_root_count"] == 2
    assert summary["videos"]["zh_embeddable_count"] == 4
    assert summary["videos"]["en_embeddable_count"] == 4

    weekly = json.loads((out_dir / "weekly_pages.json").read_text(encoding="utf-8"))
    ov_71 = next(o for o in weekly["zh_overviews"] if o["slug"] == "issue-71")
    assert ov_71["is_ast_split"] is True
    assert ov_71["file_size_bytes"] > 350_000
    assert len(ov_71["subpages"]) == 6
    assert ov_71["total_items"] >= 150

    sp_71 = [s for s in weekly["zh_subpages"] if s["parent_slug"] == "issue-71"]
    assert len(sp_71) == 6
    raw_71_lines = (REPO_ROOT / "weeklyHighlights" / "71.md").read_text(encoding="utf-8").splitlines()
    for sp in sp_71:
        assert sp["title"].startswith("第 71 期专题：")
        assert sp["summary"]
        assert "#L" in sp["github_url"]
        assert raw_71_lines[sp["start_line"] - 1].startswith("## ")
        assert sp["end_line"] >= sp["start_line"]
        assert any(it["sources"] for it in sp["items"])

    for en_ov in weekly["en_overviews"]:
        blob = en_ov["title"] + " " + en_ov["summary"] + " " + " ".join(en_ov["key_themes"])
        assert not any("\u4e00" <= ch <= "\u9fff" for ch in blob), f"Chinese leak in {en_ov['slug']}"


def test_bilingual_video_catalog_splits_domestic_zh_and_overseas_en(tmp_path: Path) -> None:
    out_dir = tmp_path / "generated"
    mod.prepare_site_content(repo_root=REPO_ROOT, out_dir=out_dir)

    raw_video_text = (out_dir / "video_pages.json").read_text(encoding="utf-8")
    raw_meta_text = (out_dir / "site_meta.json").read_text(encoding="utf-8")

    # Enforce zero sensitive / transcript / placeholder leakage in generated JSON
    forbidden_fragments = [
        "cleaned_transcript",
        "transcript_cues",
        "downgrade_reason",
        "M7lc1" + "UVf-VE",
        "paid_" + "users",
        "creator_backend_" + "url",
        "wemedia_" + "id",
    ]
    for frag in forbidden_fragments:
        assert frag not in raw_video_text
        assert frag not in raw_meta_text

    videos = json.loads(raw_video_text)
    assert len(videos["zh_videos"]) == 4
    assert len(videos["en_videos"]) == 4

    featured = [v["slug"] for v in videos["zh_videos"] if v["featured_on_root"]]
    assert featured == ["agent-skill-supply-chain-defense", "muse-glimmer-15-vram-audit"]

    for zh in videos["zh_videos"]:
        assert zh["embed_platform"] == "bilibili"
        assert zh["embed_url"].startswith("https://player.bilibili.com/player.html?bvid=BV")
        assert zh["schema_type"] == "VideoObject"
        assert zh["include_in_video_sitemap"] is True
        assert 3 <= len(zh["chapters"]) <= 6
        assert all(
            any(host in lnk["url"] for host in ("bilibili.com", "douyin.com", "kuaishou.com"))
            for lnk in zh["platform_links"]
        )

    for en in videos["en_videos"]:
        assert en["embed_platform"] == "youtube"
        assert en["embed_url"].startswith("https://www.youtube-nocookie.com/embed/")
        assert en["schema_type"] == "VideoObject"
        assert en["include_in_video_sitemap"] is True
        assert 3 <= len(en["chapters"]) <= 6
        platforms = {lnk["platform"] for lnk in en["platform_links"]}
        assert "X (Twitter)" in platforms
        assert "TikTok" in platforms
        assert any("YouTube" in p for p in platforms)
        text_blob = (
            en["title"]
            + " "
            + en["description"]
            + " "
            + " ".join(c["title"] + " " + c["summary"] for c in en["chapters"])
        )
        assert not any("\u4e00" <= ch <= "\u9fff" for ch in text_blob), f"Chinese leak in {en['slug']}"


def test_sanitize_public_profiles_strips_internal_fields() -> None:
    dirty = {
        "schema_version": "1.0",
        "updated_at": "2026-12-27",
        "profiles": {
            "zhihu": {
                "platform": "知乎",
                "category": "blog_and_qa",
                "display_name": "汀丶人工智能",
                "url": "https://www.zhihu.com/people/tingaicompass?utm_source=bad",
                "status": "verified",
                "paid_columns": {
                    "Demo": {
                        "url": "https://www.zhihu.com/column/c_123",
                        "article_count": 10,
                        "paid_" + "users": 99,
                        "note": "专栏",
                    }
                },
            },
            "sohu": {
                "platform": "搜狐号",
                "category": "social",
                "display_name": "汀丶人工智能",
                "url": "https://mp.sohu.com/profile?xpt=abc",
                "media_" + "id": "999999",
                "creator_backend_" + "url": "https://mp." + "sohu.com/mpfe/v4/home",
                "status": "verified",
            },
        },
    }
    clean = mod.sanitize_public_profiles(dirty)
    assert clean["profiles"]["zhihu"]["url"] == "https://www.zhihu.com/people/tingaicompass"
    assert ("paid_" + "users") not in clean["profiles"]["zhihu"]["paid_columns"]["Demo"]
    assert ("media_" + "id") not in clean["profiles"]["sohu"]
    assert ("creator_backend_" + "url") not in clean["profiles"]["sohu"]


def test_video_catalog_rejects_backend_url_and_placeholder_id(tmp_path: Path) -> None:
    bad_catalog = tmp_path / "bad_catalog.yaml"
    bad_url = "https://" + "creator." + "douyin.com" + "/creator-micro/content/manage"
    bad_catalog.write_text(
        "schema_version: '1.0'\n"
        "videos:\n"
        "  - slug: demo-bad\n"
        "    duration_sec: 60\n"
        "    zh:\n"
        "      title: 测试\n"
        "      summary: 简介\n"
        "      embed:\n"
        "        platform: bilibili\n"
        "        bvid: BV1oPSxzuENV\n"
        "      links:\n"
        "        - platform: 抖音\n"
        "          label: 后台\n"
        f"          url: {bad_url}\n"
        "    en:\n"
        "      title: Demo\n"
        "      summary: Summary\n"
        "      embed:\n"
        "        platform: youtube\n"
        "        youtube_id: A3NKZHA0vuo\n"
        "      links:\n"
        "        - platform: YouTube\n"
        "          label: Watch\n"
        "          url: https://www.youtube.com/watch?v=A3NKZHA0vuo\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden private/admin URL"):
        mod.prepare_video_pages_from_catalog(repo_root=REPO_ROOT, git_map={}, catalog_path=bad_catalog)


def test_prepare_interview_pages_honors_explicit_classic_track_above_order_11(tmp_path: Path) -> None:
    """Explicit `track: classic` must classify classic 11..25 as classic while modern 12..15 stay modern."""
    out_dir = tmp_path / "generated"
    mod.prepare_site_content(repo_root=REPO_ROOT, out_dir=out_dir)

    interviews = json.loads((out_dir / "interview_pages.json").read_text(encoding="utf-8"))
    zh = interviews["zh_articles"]
    modern = [a for a in zh if a["track"] == "modern"]
    overview = [a for a in zh if a["track"] == "overview"]
    classic = [a for a in zh if a["track"] == "classic"]

    assert len(modern) == 4
    assert [a["slug"] for a in modern] == [
        "llm-12-agent-architecture",
        "llm-13-mcp-protocol-engineering",
        "llm-14-agent-skills-governance",
        "llm-15-reasoning-test-time-scaling",
    ]
    assert len(overview) == 1
    assert len(classic) == 25
    assert [a["order"] for a in classic] == list(range(1, 26))
    assert classic[10]["slug"] == "llm-classic-11-emergent-abilities"
    assert classic[17]["slug"] == "llm-classic-18-grpo-algorithm"
    assert classic[24]["slug"] == "llm-classic-25-transformer-attention"
