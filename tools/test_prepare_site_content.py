"""Tests for tools/prepare_site_content.py (AST weekly splitting, sidecar metadata, interview & video companion pipeline)."""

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
    assert len(roots) == 2  # Issue 99 + # 1. 每周大新闻
    part1 = roots[1]
    assert len(part1.children) == 1
    sec = part1.children[0]
    assert sec.title == "1.1 模型与前沿研究"
    assert sec.start_line == 5
    assert len(sec.children) == 1
    item = sec.children[0]
    assert item.anchor_id == "item-demo"
    assert item.start_line == 6  # Includes preceding <a id> line
    assert item.end_line == 15

    details = mod._extract_item_summary_and_details(item)
    assert details["sources"] == [{"label": "项目官网", "url": "https://example.com/demo?ref=1"}]


def test_real_repo_issue_71_ast_split_and_github_line_backlinks(tmp_path: Path) -> None:
    out_dir = tmp_path / "generated"
    summary = mod.prepare_site_content(repo_root=REPO_ROOT, out_dir=out_dir)

    assert summary["weekly"]["issue_71_subpages"] == 6
    assert summary["weekly"]["total_weekly_overviews_zh"] >= 72
    assert summary["weekly"]["total_weekly_overviews_en"] >= 5
    assert summary["interview"]["zh_count"] == 15
    assert summary["interview"]["en_count"] == 5
    assert summary["videos"]["total_works"] == 2
    assert summary["videos"]["embeddable_video_object_count"] == 1
    assert summary["videos"]["honest_tech_article_downgrade_count"] == 1

    weekly = json.loads((out_dir / "weekly_pages.json").read_text(encoding="utf-8"))
    ov_71 = next(o for o in weekly["zh_overviews"] if o["slug"] == "issue-71")
    assert ov_71["is_ast_split"] is True
    assert ov_71["file_size_bytes"] > 350_000
    assert len(ov_71["subpages"]) == 6
    assert ov_71["total_items"] >= 150

    sp_71 = [s for s in weekly["zh_subpages"] if s["parent_slug"] == "issue-71"]
    assert len(sp_71) == 6
    # Verify exact line backlinks against actual weeklyHighlights/71.md
    raw_71_lines = (REPO_ROOT / "weeklyHighlights" / "71.md").read_text(encoding="utf-8").splitlines()
    for sp in sp_71:
        assert sp["title"].startswith("第 71 期专题：")
        assert sp["summary"]
        assert "#L" in sp["github_url"]
        assert raw_71_lines[sp["start_line"] - 1].startswith("## ")
        assert sp["end_line"] >= sp["start_line"]
        # At least one empirical source URL per split cluster
        assert any(it["sources"] for it in sp["items"])

    # Verify English weekly digests contain zero Chinese characters
    for en_ov in weekly["en_overviews"]:
        blob = en_ov["title"] + " " + en_ov["summary"] + " " + " ".join(en_ov["key_themes"])
        assert not any("\u4e00" <= ch <= "\u9fff" for ch in blob), f"Chinese leak in {en_ov['slug']}"


def test_video_companion_pipeline_distinguishes_real_embed_vs_honest_downgrade(tmp_path: Path) -> None:
    out_dir = tmp_path / "generated"
    mod.prepare_site_content(repo_root=REPO_ROOT, out_dir=out_dir)

    videos = json.loads((out_dir / "video_pages.json").read_text(encoding="utf-8"))
    by_slug_zh = {v["slug"]: v for v in videos["zh_videos"]}
    by_slug_en = {v["slug"]: v for v in videos["en_videos"]}

    # 1. Real YouTube embed -> VideoObject + video-sitemap included + ?t= chapter anchors
    yt_zh = by_slug_zh["mcp-sandbox-architecture-walkthrough"]
    yt_en = by_slug_en["mcp-sandbox-architecture-walkthrough"]
    assert yt_zh["has_real_embeddable_player"] is True
    assert yt_zh["schema_type"] == "VideoObject"
    assert yt_zh["include_in_video_sitemap"] is True
    assert yt_zh["embed_url"] == "https://www.youtube.com/embed/M7lc1UVf-VE"
    assert [c["start_sec"] for c in yt_zh["chapters"]] == [0, 20, 46, 72]
    assert all(c["anchor_href"].startswith("?t=") for c in yt_zh["chapters"])
    assert "JSON-RPC" in yt_zh["cleaned_transcript"]
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in yt_en["cleaned_transcript"])

    # 2. Non-embeddable domestic platform only -> Honest TechArticle downgrade, excluded from video-sitemap
    closed_zh = by_slug_zh["agent-skills-supply-chain-defense"]
    closed_en = by_slug_en["agent-skills-supply-chain-defense"]
    assert closed_zh["has_real_embeddable_player"] is False
    assert closed_zh["schema_type"] == "TechArticle"
    assert closed_zh["include_in_video_sitemap"] is False
    assert closed_zh["embed_url"] is None
    assert closed_zh["downgrade_reason"]
    assert [c["start_sec"] for c in closed_zh["chapters"]] == [0, 24, 56]
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in closed_en["cleaned_transcript"])


def test_video_pipeline_cli_custom_vdm_and_receipt_dirs(tmp_path: Path) -> None:
    vdm_dir = tmp_path / "vdm"
    receipt_dir = tmp_path / "receipts"
    out_dir = tmp_path / "out"
    vdm_dir.mkdir()
    receipt_dir.mkdir()

    (vdm_dir / "custom.zh.json").write_text(
        json.dumps(
            {
                "schema_version": "video_distribution_metadata.v1",
                "content_id": "custom-eval-walkthrough",
                "edition_id": "zh-CN",
                "cut_id": "cut-1",
                "locale": "zh-Hans",
                "aspect_ratio": "16:9",
                "duration_ms": 60000,
                "title": "自定义评估流水线演示",
                "description": "评估流水线与边界测试实操。",
                "tags": ["Evaluation", "AI-Compass"],
                "chapters": [
                    {"start_ms": 0, "end_ms": 20000, "title": "问题定义"},
                    {"start_ms": 20000, "end_ms": 40000, "title": "沙盒运行"},
                    {"start_ms": 40000, "end_ms": 60000, "title": "结果复盘"},
                ],
                "manual_chapters_enabled": True,
                "subtitles": [],
                "is_short": False,
                "null_reasons": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (receipt_dir / "custom.douyin.json").write_text(
        json.dumps(
            {
                "schema_version": "publication_receipt.v1",
                "receipt_id": "rcpt-custom-1",
                "content_id": "custom-eval-walkthrough",
                "edition_id": "zh-CN",
                "platform": "douyin",
                "slot_id": "douyin_video",
                "published_url": "https://www.douyin.com/video/123456789",
                "published_at": "2026-12-25T12:00:00Z",
                "fields": {},
                "null_reasons": {},
            }
        ),
        encoding="utf-8",
    )

    rc = mod.main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--out-dir",
            str(out_dir),
            "--vdm-dir",
            str(vdm_dir),
            "--receipt-dir",
            str(receipt_dir),
        ]
    )
    assert rc == 0
    videos = json.loads((out_dir / "video_pages.json").read_text(encoding="utf-8"))
    assert len(videos["zh_videos"]) == 1
    # Douyin URL is NOT a public embeddable iframe -> must downgrade honestly to TechArticle
    assert videos["zh_videos"][0]["has_real_embeddable_player"] is False
    assert videos["zh_videos"][0]["schema_type"] == "TechArticle"
