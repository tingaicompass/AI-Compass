"""Tests for tools/prepare_site_content.py (AST weekly splitting, sanitized profiles, interview & bilingual video catalog)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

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
    assert summary["interview"]["en_count"] == 10
    assert summary["deep_dives"]["total_articles"] >= 5
    assert summary["videos"]["total_works"] >= 12
    assert summary["videos"]["featured_on_root_count"] == 2
    assert summary["videos"]["zh_embeddable_count"] >= 12
    assert summary["videos"]["en_embeddable_count"] >= 7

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
    assert len(videos["zh_videos"]) >= 12
    assert len(videos["en_videos"]) >= 8

    featured = [v["slug"] for v in videos["zh_videos"] if v["featured_on_root"]]
    assert featured == ["muse-glimmer-15-vram-audit", "agent-skill-supply-chain-defense"]

    # Strict descending (published_at, slug) ordering on both locales
    for bucket_name in ("zh_videos", "en_videos"):
        keys = [
            (mod._normalize_video_published_sort_key(v["published_at"]), v["slug"])
            for v in videos[bucket_name]
        ]
        assert keys == sorted(keys, reverse=True), f"{bucket_name} not sorted descending by published_at"

    zh_by_slug = {v["slug"]: v for v in videos["zh_videos"]}
    en_by_slug = {v["slug"]: v for v in videos["en_videos"]}

    # Verify W53 Studio flagship trio and preserved legacy curated chapters
    for w53_slug in ("ling-harness", "glm54-loop-transformer", "agent-reward-seeking"):
        assert w53_slug in zh_by_slug
        assert w53_slug in en_by_slug
        assert zh_by_slug[w53_slug]["source_kind"] == "studio"
        assert zh_by_slug[w53_slug]["local_cover_path"] == f"/video-covers/{w53_slug}.webp"
        assert len(zh_by_slug[w53_slug]["chapters"]) >= 4

    for legacy_slug in ("muse-glimmer-15-vram-audit", "agent-skill-supply-chain-defense"):
        assert 4 <= len(zh_by_slug[legacy_slug]["chapters"]) <= 6
        assert 4 <= len(en_by_slug[legacy_slug]["chapters"]) <= 6

    source_kinds = {v["source_kind"] for v in videos["zh_videos"]}
    assert {"studio", "clipper", "remixer"}.issubset(source_kinds)

    domestic_hosts = (
        "bilibili.com",
        "douyin.com",
        "kuaishou.com",
        "sohu.com",
        "weibo.com",
        "zhihu.com",
        "xiaohongshu.com",
    )
    overseas_hosts = ("youtube.com", "youtu.be", "x.com", "twitter.com", "tiktok.com")

    for zh in videos["zh_videos"]:
        assert zh["source_kind"] in mod.VALID_VIDEO_SOURCE_KINDS
        assert isinstance(zh["pin_on_root"], bool)
        assert zh["thumbnail_url"].startswith("https://")
        if zh["has_real_embeddable_player"]:
            assert zh["embed_platform"] == "bilibili"
            assert zh["embed_url"].startswith("https://player.bilibili.com/player.html?bvid=BV")
            assert zh["schema_type"] == "VideoObject"
            assert zh["include_in_video_sitemap"] is True
        else:
            assert zh["embed_platform"] is None
            assert zh["embed_url"] is None
            assert zh["schema_type"] == "TechArticle"
            assert zh["include_in_video_sitemap"] is False
        assert zh["platform_links"]
        for lnk in zh["platform_links"]:
            assert not mod.is_blocked_video_admin_url(lnk["url"])
            assert any(host in lnk["url"] for host in domestic_hosts), f"Unexpected ZH link host: {lnk['url']}"

    for en in videos["en_videos"]:
        assert en["source_kind"] in mod.VALID_VIDEO_SOURCE_KINDS
        assert isinstance(en["pin_on_root"], bool)
        assert en["thumbnail_url"].startswith("https://")
        if en["has_real_embeddable_player"]:
            assert en["embed_platform"] == "youtube"
            assert en["embed_url"].startswith("https://www.youtube-nocookie.com/embed/")
            assert en["schema_type"] == "VideoObject"
            assert en["include_in_video_sitemap"] is True
        else:
            assert en["embed_platform"] is None
            assert en["embed_url"] is None
            assert en["schema_type"] == "TechArticle"
            assert en["include_in_video_sitemap"] is False
        assert en["platform_links"]
        for lnk in en["platform_links"]:
            assert not mod.is_blocked_video_admin_url(lnk["url"])
            assert any(host in lnk["url"] for host in overseas_hosts), f"Unexpected EN link host: {lnk['url']}"
        text_blob = (
            en["title"]
            + " "
            + en["description"]
            + " "
            + " ".join(c["title"] + " " + c["summary"] for c in en["chapters"])
            + " "
            + " ".join(l["platform"] + " " + l["label"] for l in en["platform_links"])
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


def test_deep_dive_empty_catalog_builds_cleanly(tmp_path: Path) -> None:
    empty_catalog = tmp_path / "catalog.yaml"
    empty_catalog.write_text('schema_version: "1.0"\narticles: []\n', encoding="utf-8")
    out_dir = tmp_path / "generated"
    summary = mod.prepare_site_content(
        repo_root=REPO_ROOT, out_dir=out_dir, deep_dive_catalog=empty_catalog
    )

    assert summary["deep_dives"] == {
        "total_articles": 0,
        "with_faq_count": 0,
        "linked_weekly_count": 0,
        "with_interactive_demo_count": 0,
    }
    dd_data = json.loads((out_dir / "deep_dive_pages.json").read_text(encoding="utf-8"))
    assert dd_data["zh_articles"] == []
    assert dd_data["en_articles"] == []

    weekly = json.loads((out_dir / "weekly_pages.json").read_text(encoding="utf-8"))
    assert all(ov["related_deep_dives"] == [] for ov in weekly["zh_overviews"])
    assert all(ov["related_deep_dives"] == [] for ov in weekly["en_overviews"])

    site_meta = json.loads((out_dir / "site_meta.json").read_text(encoding="utf-8"))
    assert isinstance(site_meta["latest_weekly_entities"], list)
    assert len(site_meta["latest_weekly_entities"]) > 0


def test_deep_dive_catalog_with_faq_toc_and_bidirectional_weekly_links(tmp_path: Path) -> None:
    dd_dir = tmp_path / "deep-dives"
    dd_dir.mkdir()
    md_file = dd_dir / "sample-loop-model.md"
    md_file.write_text(
        "# 示例循环架构拆解\n\n"
        "首段直接给出核心结论：双轮循环与稀疏激活可在固定显存下扩展深度推理。\n\n"
        "## 1. 架构原理\n\n"
        "| 组件 | 参数规模 |\n"
        "| --- | --- |\n"
        "| Core | 754B |\n\n"
        "### 1.1 门控更新\n\n"
        "```python\n"
        "# Not a heading\n"
        "print('ok')\n"
        "```\n",
        encoding="utf-8",
    )
    catalog = dd_dir / "catalog.yaml"
    catalog.write_text(
        'schema_version: "1.0"\n'
        "articles:\n"
        "  - slug: sample-loop-model\n"
        '    episode_id: "2026W53-01-sample"\n'
        '    title_zh: "示例循环架构深度拆解"\n'
        '    title_en: "Sample Loop Architecture Deep-Dive"\n'
        '    summary_zh: "解析双轮循环架构与稀疏 MoE 的推理成本取舍。"\n'
        '    summary_en: "Analyzes looped Transformer depth and sparse MoE inference trade-offs."\n'
        '    published_at: "2026-12-27T08:00:00Z"\n'
        '    updated_at: "2026-12-27T09:00:00Z"\n'
        "    entities:\n"
        '      - "GLM-5.4"\n'
        '      - "Loop Transformer"\n'
        "    related_weekly_issue: 72\n"
        '    markdown_file: "sample-loop-model.md"\n'
        "    key_takeaways:\n"
        '      - "中文核心结论"\n'
        '      - "Dual-loop layers increase depth without linear parameter bloat."\n'
        "    faq:\n"
        '      - question: "如何评估显存开销？"\n'
        '        answer: "结合权重精度、KV 缓存与并发批次测算。"\n'
        "    primary_sources:\n"
        '      - label: "Official Repo"\n'
        '        url: "https://github.com/example/sample-loop?utm_source=noise"\n'
        "    platform_links:\n"
        '      - platform: "知乎"\n'
        '        label: "阅读全文"\n'
        '        url: "https://www.zhihu.com/question/12345?spm=bad"\n',
        encoding="utf-8",
    )

    out_dir = tmp_path / "generated"
    summary = mod.prepare_site_content(
        repo_root=REPO_ROOT, out_dir=out_dir, deep_dive_catalog=catalog
    )
    assert summary["deep_dives"] == {
        "total_articles": 1,
        "with_faq_count": 1,
        "linked_weekly_count": 1,
        "with_interactive_demo_count": 0,
    }

    dd_data = json.loads((out_dir / "deep_dive_pages.json").read_text(encoding="utf-8"))
    zh_art = dd_data["zh_articles"][0]
    en_art = dd_data["en_articles"][0]

    assert zh_art["slug"] == "sample-loop-model"
    assert zh_art["related_weekly_url"] == "/zh/weekly/issue-72/"
    assert len(zh_art["faq"]) == 1
    assert len(zh_art["toc"]) == 2
    assert f'id="{zh_art["toc"][0]["id"]}"' in zh_art["body_html"]
    assert zh_art["primary_sources"][0]["url"] == "https://github.com/example/sample-loop"
    assert zh_art["platform_links"][0]["url"] == "https://www.zhihu.com/question/12345"

    # English entry stays CJK-clean and skips CJK-only FAQ so FAQPage stays honest
    assert en_art["related_weekly_url"] == "/en/weekly/issue-72/"
    assert en_art["faq"] == []
    assert en_art["key_takeaways"] == [
        "Dual-loop layers increase depth without linear parameter bloat."
    ]
    en_blob = " ".join(
        [en_art["title"], en_art["summary"]]
        + en_art["entities"]
        + en_art["key_takeaways"]
        + [s["label"] for s in en_art["primary_sources"]]
        + [p["platform"] + " " + p["label"] for p in en_art["platform_links"]]
    )
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in en_blob)

    weekly = json.loads((out_dir / "weekly_pages.json").read_text(encoding="utf-8"))
    ov_72_zh = next(o for o in weekly["zh_overviews"] if o["slug"] == "issue-72")
    ov_72_en = next(o for o in weekly["en_overviews"] if o["slug"] == "issue-72")
    assert ov_72_zh["related_deep_dives"][0]["url"] == "/zh/deep-dives/sample-loop-model/"
    assert ov_72_en["related_deep_dives"][0]["url"] == "/en/deep-dives/sample-loop-model/"


def test_deep_dive_catalog_rejects_path_traversal_and_private_urls(tmp_path: Path) -> None:
    dd_dir = tmp_path / "deep-dives"
    dd_dir.mkdir()
    outside = tmp_path / "secret.md"
    outside.write_text("# Outside\n", encoding="utf-8")

    traversal_catalog = dd_dir / "traversal.yaml"
    traversal_catalog.write_text(
        'schema_version: "1.0"\n'
        "articles:\n"
        "  - slug: escape-test\n"
        '    title_zh: "越界测试"\n'
        '    summary_zh: "摘要"\n'
        '    markdown_file: "../secret.md"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes catalog directory"):
        mod.prepare_deep_dive_pages(
            repo_root=REPO_ROOT, git_map={}, catalog_path=traversal_catalog
        )

    valid_md = dd_dir / "ok.md"
    valid_md.write_text("# Ok\n\nContent.\n", encoding="utf-8")
    bad_url = "https://" + "creator." + "douyin.com" + "/creator-micro/content/manage"
    bad_catalog = dd_dir / "bad_url.yaml"
    bad_catalog.write_text(
        'schema_version: "1.0"\n'
        "articles:\n"
        "  - slug: bad-url-test\n"
        '    title_zh: "违规链接测试"\n'
        '    summary_zh: "摘要"\n'
        '    markdown_file: "ok.md"\n'
        "    platform_links:\n"
        '      - platform: "抖音"\n'
        '        label: "后台"\n'
        f"        url: {bad_url}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden private/admin URL"):
        mod.prepare_deep_dive_pages(
            repo_root=REPO_ROOT, git_map={}, catalog_path=bad_catalog
        )


def test_brand_profile_new_bilingual_deep_dives_and_ten_en_interviews(tmp_path: Path) -> None:
    """Verify brand_profile single source of truth, 2 new bilingual deep-dives, and 10 CJK-clean EN interviews."""
    out_dir = tmp_path / "generated"
    summary = mod.prepare_site_content(repo_root=REPO_ROOT, out_dir=out_dir)
    assert summary["interview"]["en_count"] == 10
    assert summary["deep_dives"]["total_articles"] >= 5

    site_meta = json.loads((out_dir / "site_meta.json").read_text(encoding="utf-8"))
    bp = site_meta["brand_profile"]
    assert bp["metrics"]["curated_entries_label"] == "5,500+"
    assert bp["metrics"]["repo_sections_label"] == "5,500+"
    assert bp["metrics"]["core_topics"] == 55
    assert bp["metrics"]["scope_files"] == 57
    assert bp["metrics"]["active_main_slots"] == 56
    assert bp["metrics"]["active_total_slots"] == 58
    assert bp["metrics"]["total_slots"] == 63
    assert bp["metrics"]["independent_platforms"] == 35
    assert bp["metrics"]["latest_weekly_issue"] == 72
    assert bp["metrics"]["interview_guides_total"] == 30
    for tier in ("long", "medium", "short", "showcase", "en"):
        assert bp["bios"][tier]

    gh_meta = site_meta["github_repository_metadata"]
    assert "2,800+" in gh_meta["description_zh"] and "5,500+" in gh_meta["description_zh"]
    assert "2,800+" in gh_meta["description_en"] and "5,500+" in gh_meta["description_en"]
    assert "3,900+" not in json.dumps(site_meta, ensure_ascii=False)
    assert "5,100+" not in json.dumps(site_meta, ensure_ascii=False)

    profiles = site_meta["profiles"]["profiles"]
    assert profiles["huaweicloud"]["url"] == "https://huaweicloud.atomgit.com/u/sinat_39620217"
    assert profiles["huaweicloud"]["status"] == "active"
    assert profiles["infoq"]["status"] == "active"
    for key in ("xiaobot", "oschina", "jianshu", "woshipm", "douban", "cosmoplat", "zsxq"):
        assert key in profiles

    dd = json.loads((out_dir / "deep_dive_pages.json").read_text(encoding="utf-8"))
    en_dd_by_slug = {a["slug"]: a for a in dd["en_articles"]}
    assert len(en_dd_by_slug) >= 5
    for slug in (
        "agentic-rag-engineering",
        "qdrant-vs-milvus-vs-pgvector",
        "ling-harness",
        "glm54-loop-transformer",
        "skill-supply-chain",
    ):
        assert slug in en_dd_by_slug
        art = en_dd_by_slug[slug]
        assert art["has_full_body"] is True
        assert len(art["body_html"]) > 2000
        assert len(art["faq"]) >= 3
        blob = art["title"] + " " + art["summary"] + " " + art["body_html"]
        assert not any("\u4e00" <= ch <= "\u9fff" for ch in blob), f"Chinese leak in EN deep-dive {slug}"

    iv = json.loads((out_dir / "interview_pages.json").read_text(encoding="utf-8"))
    assert len(iv["en_articles"]) == 10
    for art in iv["en_articles"]:
        blob = art["title"] + " " + art["summary"] + " " + art["body_html"]
        assert not any("\u4e00" <= ch <= "\u9fff" for ch in blob), f"Chinese leak in EN interview {art['slug']}"


def test_single_sided_video_companions_and_registration_cli(tmp_path: Path) -> None:
    """Verify single-sided ZH/EN companions (VideoObject & TechArticle) and idempotent registration CLI."""
    import register_video_companion as reg  # noqa: E402

    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        "schema_version: '1.0'\n"
        "updated_at: '2026-12-30'\n"
        "videos: []\n"
        "companions:\n"
        "  - slug: zh-douyin-only-demo\n"
        "    duration_sec: 75\n"
        "    aspect_ratio: '9:16'\n"
        "    tags: ['AI Agent']\n"
        "    zh:\n"
        "      title: '抖音单端实测伴生页'\n"
        "      summary: '仅包含公开抖音观看链接，绝不伪造 B 站或 YouTube ID。'\n"
        "      links:\n"
        "        - platform: '抖音'\n"
        "          label: '在抖音观看'\n"
        "          url: 'https://www.douyin.com/video/7722109062611012900'\n",
        encoding="utf-8",
    )

    # 1. Register single-sided ZH Bilibili companion
    res1 = reg.register_video_companion(
        {
            "slug": "bili-single-companion",
            "locale": "zh",
            "title": "B 站单端伴生页示例",
            "summary": "拿到真实 BVID 后自动注册，未发海外端时不伪造 YouTube。",
            "duration_sec": 120,
            "aspect_ratio": "16:9",
            "bvid": "BV1oPSxzuENV",
            "tags": ["Coding Agent"],
        },
        catalog_path=catalog,
        repo_root=REPO_ROOT,
    )
    assert res1["status"] == "registered"
    assert res1["locales"] == ["zh"]
    assert res1["has_bilingual_twin"] is False
    assert res1["schema_types"] == {"zh": "VideoObject"}

    # 2. Idempotent re-registration produces unchanged
    res2 = reg.register_video_companion(
        {
            "slug": "bili-single-companion",
            "locale": "zh",
            "title": "B 站单端伴生页示例",
            "summary": "拿到真实 BVID 后自动注册，未发海外端时不伪造 YouTube。",
            "duration_sec": 120,
            "aspect_ratio": "16:9",
            "bvid": "BV1oPSxzuENV",
            "tags": ["Coding Agent"],
        },
        catalog_path=catalog,
        repo_root=REPO_ROOT,
    )
    assert res2["status"] == "unchanged"

    # 3. Register single-sided EN YouTube companion
    res3 = reg.register_video_companion(
        {
            "slug": "yt-single-companion",
            "locale": "en",
            "title": "YouTube Single-Sided Companion Walkthrough",
            "summary": "Registered with a real YouTube ID without fabricating any Bilibili BVID.",
            "duration_sec": 95,
            "aspect_ratio": "16:9",
            "youtube_id": "A3NKZHA0vuo",
            "tags": ["LLM Infra"],
        },
        catalog_path=catalog,
        repo_root=REPO_ROOT,
    )
    assert res3["status"] == "registered"
    assert res3["locales"] == ["en"]
    assert res3["has_bilingual_twin"] is False
    assert res3["schema_types"] == {"en": "VideoObject"}

    # 4. Upgrade bili-single-companion by adding EN YouTube later -> becomes bilingual
    res4 = reg.register_video_companion(
        {
            "slug": "bili-single-companion",
            "locale": "en",
            "title": "Bilibili Companion Upgraded to Bilingual",
            "summary": "Now includes a verified YouTube ID alongside the existing Bilibili entry.",
            "youtube_id": "KFxowT9xYK4",
        },
        catalog_path=catalog,
        repo_root=REPO_ROOT,
    )
    assert res4["status"] == "updated"
    assert res4["locales"] == ["zh", "en"]
    assert res4["has_bilingual_twin"] is True
    assert res4["schema_types"] == {"zh": "VideoObject", "en": "VideoObject"}

    # 5. Prepare video bundle from updated catalog and verify all invariants
    bundle = mod.prepare_video_pages_from_catalog(repo_root=REPO_ROOT, git_map={}, catalog_path=catalog)
    zh_by_slug = {v["slug"]: v for v in bundle["zh_videos"]}
    en_by_slug = {v["slug"]: v for v in bundle["en_videos"]}

    assert bundle["stats"]["companions_count"] == 3
    assert bundle["stats"]["total_works"] == 3

    # Non-embeddable Douyin-only companion emits TechArticle, no embed_url, no fake video-sitemap entry
    douyin = zh_by_slug["zh-douyin-only-demo"]
    assert douyin["schema_type"] == "TechArticle"
    assert douyin["has_real_embeddable_player"] is False
    assert douyin["embed_url"] is None
    assert douyin["include_in_video_sitemap"] is False
    assert douyin["has_bilingual_twin"] is False
    assert "zh-douyin-only-demo" not in en_by_slug

    # Single-sided EN YouTube companion has real player & no zh twin
    yt_only = en_by_slug["yt-single-companion"]
    assert yt_only["schema_type"] == "VideoObject"
    assert yt_only["has_real_embeddable_player"] is True
    assert yt_only["include_in_video_sitemap"] is True
    assert yt_only["has_bilingual_twin"] is False
    assert "yt-single-companion" not in zh_by_slug

    # Upgraded companion is now bilingual
    assert zh_by_slug["bili-single-companion"]["has_bilingual_twin"] is True
    assert en_by_slug["bili-single-companion"]["has_bilingual_twin"] is True

    # 6. Reject placeholder YouTube ID & creator admin URL without corrupting catalog
    before_bytes = catalog.read_bytes()
    with pytest.raises(ValueError, match="placeholder"):
        reg.register_video_companion(
            {
                "slug": "bad-placeholder",
                "locale": "en",
                "title": "Bad Placeholder",
                "summary": "Should be rejected.",
                "duration_sec": 60,
                "youtube_id": "M7lc1" + "UVf-VE",
            },
            catalog_path=catalog,
            repo_root=REPO_ROOT,
        )
    assert catalog.read_bytes() == before_bytes


def test_prepare_projects_explorer_empty_fallback(tmp_path: Path) -> None:
    """When content-meta/projects_index.json is missing, explorer outputs a clean empty skeleton."""
    meta_dir = tmp_path / "generated"
    data_dir = tmp_path / "public" / "data"
    media_dir = tmp_path / "public" / "projects-media"
    meta = mod.prepare_projects_explorer(
        repo_root=tmp_path,
        meta_out_dir=meta_dir,
        public_data_out_dir=data_dir,
        public_media_out_dir=media_dir,
        site_base="/AI-Compass/",
    )
    assert meta["summary"] == {
        "total": 0,
        "active": 0,
        "stale": 0,
        "archived": 0,
        "dead": 0,
        "with_image": 0,
        "open_source": 0,
    }
    assert meta["topics"] == []
    assert meta["data_path"] == "/AI-Compass/data/projects_explorer.json"
    assert not media_dir.exists()

    payload = json.loads((data_dir / "projects_explorer.json").read_text(encoding="utf-8"))
    assert payload["projects"] == []
    assert payload["summary"]["total"] == 0


def test_prepare_projects_explorer_syncs_local_media_and_sanitizes_urls(tmp_path: Path) -> None:
    """Local picture/projects images sync to projects-media/ with base-prefixed URLs and unsafe URLs are dropped."""
    pic_dir = tmp_path / "picture" / "projects"
    pic_dir.mkdir(parents=True)
    (pic_dir / "demo-preview.webp").write_bytes(b"RIFFdemoWEBP")
    (pic_dir / "ignore.txt").write_text("skip", encoding="utf-8")

    meta_src = tmp_path / "content-meta"
    meta_src.mkdir(parents=True)
    index_data = {
        "schema_version": 1,
        "generated_at": "2026-12-30T12:00:00Z",
        "scope_files": 58,
        "topics": [
            {
                "topic_id": "3.2.1",
                "module_id": "3",
                "module_title_zh": "Agent",
                "module_title_en": "Agents",
                "title_zh": "编程 Agent",
                "title_en": "Coding Agents",
                "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
                "total": 3,
                "active": 1,
            }
        ],
        "projects": [
            {
                "id": "3.2.1::local-img",
                "title": "LocalImgTool",
                "topic_id": "3.2.1",
                "topic_title_zh": "编程 Agent",
                "topic_title_en": "Coding Agents",
                "module_id": "3",
                "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
                "anchor": "local-img",
                "primary_url": "https://github.com/example/local-img",
                "github_repo": "example/local-img",
                "open_source": True,
                "stars": 1500,
                "pushed_at": "2026-12-28",
                "archived": False,
                "lifecycle": "active",
                "has_image": True,
                "image_url": "picture/projects/demo-preview.webp",
                "image_source": "local_webp",
                "license": "MIT",
                "summary": "Demo active tool with local WebP preview.",
            },
            {
                "id": "3.2.1::unsafe-url",
                "title": "UnsafeUrlTool",
                "topic_id": "3.2.1",
                "module_id": "3",
                "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
                "anchor": "unsafe-url",
                "primary_url": "javascript:alert(1)",
                "open_source": False,
                "lifecycle": "stale",
                "has_image": True,
                "image_url": "../picture/projects/missing.webp",
                "summary": "Should drop invalid URLs and missing local image.",
            },
            {
                "id": "3.2.1::traversal",
                "title": "TraversalTool",
                "topic_id": "3.2.1",
                "module_id": "3",
                "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
                "anchor": "traversal",
                "primary_url": "https://example.org/app",
                "open_source": False,
                "lifecycle": "archived",
                "has_image": True,
                "image_url": "picture/projects/sub/secret.webp",
                "summary": "Should reject nested path traversal.",
            },
        ],
    }
    (meta_src / "projects_index.json").write_text(json.dumps(index_data), encoding="utf-8")

    meta_out = tmp_path / "generated"
    data_out = tmp_path / "public" / "data"
    media_out = tmp_path / "public" / "projects-media"
    media_out.mkdir(parents=True)
    (media_out / "stale.webp").write_bytes(b"old")

    meta = mod.prepare_projects_explorer(
        repo_root=tmp_path,
        meta_out_dir=meta_out,
        public_data_out_dir=data_out,
        public_media_out_dir=media_out,
        site_base="/AI-Compass/",
    )
    assert meta["summary"] == {
        "total": 3,
        "active": 1,
        "stale": 1,
        "archived": 1,
        "dead": 0,
        "with_image": 1,
        "open_source": 1,
    }
    assert meta["media_copied_count"] == 1
    assert (media_out / "demo-preview.webp").read_bytes() == b"RIFFdemoWEBP"
    assert not (media_out / "stale.webp").exists()
    assert not (media_out / "ignore.txt").exists()

    payload = json.loads((data_out / "projects_explorer.json").read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in payload["projects"]}
    assert by_id["3.2.1::local-img"]["image_url"] == "/AI-Compass/projects-media/demo-preview.webp"
    assert by_id["3.2.1::unsafe-url"].get("primary_url", "") == ""
    assert by_id["3.2.1::unsafe-url"].get("image_url") is None
    assert not by_id["3.2.1::unsafe-url"].get("has_image")
    assert by_id["3.2.1::traversal"].get("image_url") is None
    assert not by_id["3.2.1::traversal"].get("has_image")
    # Verify slim row schema omits duplicated topic metadata, unused audit fields, and default falsy values
    row = by_id["3.2.1::local-img"]
    for dropped_key in (
        "topic_title_zh",
        "topic_title_en",
        "module_id",
        "repo_path",
        "image_source",
        "source_channel",
        "checked_at",
        "archived",
        "anchor",
        "primary_url",
        "has_image",
        "status_reason",
    ):
        assert dropped_key not in row


def test_render_markdown_strips_html_comments_outside_fences_only() -> None:
    md = (
        "# Title\n\n"
        "<!-- Reviewed: 2026-12-01 -->\n\n"
        "Visible paragraph <!-- inline note --> end.\n\n"
        "<!--\nmulti-line\ncomment\n-->\n\n"
        "```html\n"
        "<!-- keep comment inside code block -->\n"
        "<div>ok</div>\n"
        "```\n"
    )
    rendered = mod.render_markdown_to_html(md)
    assert "Reviewed:" not in rendered
    assert "inline note" not in rendered
    assert "multi-line" not in rendered
    assert "Visible paragraph" in rendered
    assert "&lt;!-- keep comment inside code block --&gt;" in rendered


def test_classic_21_image_is_outside_code_fence() -> None:
    path = REPO_ROOT / "11.blog" / "3.LLM_Interview" / "classic-21-后训练词表扩充指南.md"
    in_fence = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            assert "![" not in line, f"Found markdown image inside code fence: {line}"


def test_prepare_projects_explorer_cleans_titles_blocks_http_img_and_skips_orphans(tmp_path: Path) -> None:
    pic_dir = tmp_path / "picture" / "projects"
    pic_dir.mkdir(parents=True)
    (pic_dir / "used.webp").write_bytes(b"RIFFusedWEBP")
    (pic_dir / "orphan.webp").write_bytes(b"RIFForphWEBP")

    meta_src = tmp_path / "content-meta"
    meta_src.mkdir(parents=True)
    (meta_src / "projects_index.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-12-30T12:00:00Z",
                "scope_files": 57,
                "topics": [
                    {
                        "topic_id": "8.7.2",
                        "module_id": "8",
                        "module_title_zh": "数据",
                        "module_title_en": "Data",
                        "title_zh": ".开源图谱技术工具",
                        "title_en": "KG Tools",
                        "repo_path": "8.7/a.md",
                        "total": 1,
                        "active": 1,
                    },
                    {
                        "topic_id": "10.paddle.2",
                        "module_id": "10",
                        "module_title_zh": "企业",
                        "module_title_en": "Enterprise",
                        "title_zh": "paddle2",
                        "title_en": "Baidu PaddlePaddle (Part 2)",
                        "repo_path": "10.paddle/paddle2.md",
                        "total": 1,
                        "active": 0,
                    },
                ],
                "projects": [
                    {
                        "id": "8.7.2::ok",
                        "title": "UsedLocal",
                        "topic_id": "8.7.2",
                        "topic_title_zh": ".开源图谱技术工具",
                        "module_id": "8",
                        "repo_path": "8.7/a.md",
                        "anchor": "ok",
                        "primary_url": "https://example.org",
                        "open_source": True,
                        "lifecycle": "active",
                        "status_reason": "recent_record_no_external_url",
                        "has_image": True,
                        "image_url": "picture/projects/used.webp",
                    },
                    {
                        "id": "10.paddle.2::http-img",
                        "title": "InsecureImg",
                        "topic_id": "10.paddle.2",
                        "anchor": "http-img",
                        "primary_url": "http://legacy.example.org",
                        "open_source": False,
                        "lifecycle": "stale",
                        "status_reason": "site_alive_no_update_record",
                        "has_image": True,
                        "image_url": "http://legacy.example.org/banner.png",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    meta_out = tmp_path / "generated"
    data_out = tmp_path / "public" / "data"
    media_out = tmp_path / "public" / "projects-media"

    meta = mod.prepare_projects_explorer(
        repo_root=tmp_path,
        meta_out_dir=meta_out,
        public_data_out_dir=data_out,
        public_media_out_dir=media_out,
        site_base="/custom/",
    )
    assert meta["data_path"] == "/custom/data/projects_explorer.json"
    assert meta["media_copied_count"] == 1
    assert (media_out / "used.webp").is_file()
    assert not (media_out / "orphan.webp").exists()

    topics_by_id = {t["topic_id"]: t for t in meta["topics"]}
    assert topics_by_id["8.7.2"]["title_zh"] == "开源图谱技术工具"
    assert topics_by_id["10.paddle.2"]["title_zh"] == "飞桨 PaddlePaddle（下）"

    payload = json.loads((data_out / "projects_explorer.json").read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in payload["projects"]}
    assert by_id["8.7.2::ok"]["image_url"] == "/custom/projects-media/used.webp"
    assert by_id["8.7.2::ok"]["status_reason"] == "recent_record_no_external_url"
    assert by_id["10.paddle.2::http-img"].get("image_url") is None
    assert not by_id["10.paddle.2::http-img"].get("has_image")
    assert by_id["10.paddle.2::http-img"]["primary_url"] == "http://legacy.example.org"


def test_prepare_site_content_forwards_site_base_to_explorer(tmp_path: Path) -> None:
    _write_site_metadata(tmp_path)
    pic_dir = tmp_path / "picture" / "projects"
    pic_dir.mkdir(parents=True)
    (pic_dir / "item.webp").write_bytes(b"RIFFitemWEBP")
    (tmp_path / "content-meta" / "projects_index.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": "2026-12-30T00:00:00Z",
                "scope_files": 1,
                "topics": [{"topic_id": "1.1", "module_id": "1", "title_zh": "T", "title_en": "T", "repo_path": "1/a.md", "total": 1, "active": 1}],
                "projects": [{"id": "1.1::a", "title": "A", "topic_id": "1.1", "anchor": "a", "primary_url": "https://example.org", "lifecycle": "active", "has_image": True, "image_url": "picture/projects/item.webp"}],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "generated"
    mod.prepare_site_content(repo_root=tmp_path, out_dir=out_dir, site_base="/sub/")
    meta = json.loads((out_dir / "projects_explorer_meta.json").read_text(encoding="utf-8"))
    payload = json.loads((out_dir / "public" / "data" / "projects_explorer.json").read_text(encoding="utf-8"))
    assert meta["data_path"] == "/sub/data/projects_explorer.json"
    assert payload["projects"][0]["image_url"] == "/sub/projects-media/item.webp"


def test_seo_uniqueness_and_agent_reward_seeking_deep_dive(tmp_path: Path) -> None:
    """Verify unique weekly/interview summaries, disambiguated EN titles, and bilingual W53-03 deep-dive."""
    out_dir = tmp_path / "generated"
    summary = mod.prepare_site_content(repo_root=REPO_ROOT, out_dir=out_dir)
    assert summary["deep_dives"]["total_articles"] >= 6

    weekly = json.loads((out_dir / "weekly_pages.json").read_text(encoding="utf-8"))
    zh_weekly_summaries = [ov["summary"] for ov in weekly["zh_overviews"]] + [
        sp["summary"] for sp in weekly["zh_subpages"]
    ]
    assert len(zh_weekly_summaries) == len(set(zh_weekly_summaries)), "Duplicate ZH weekly summary detected"
    en_weekly_summaries = [ov["summary"] for ov in weekly["en_overviews"]]
    assert len(en_weekly_summaries) == len(set(en_weekly_summaries)), "Duplicate EN weekly summary detected"
    zero_item_issues = [ov["slug"] for ov in weekly["zh_overviews"] if ov["total_items"] <= 0]
    assert zero_item_issues == [], f"Zero-item legacy issues remain: {zero_item_issues}"

    interviews = json.loads((out_dir / "interview_pages.json").read_text(encoding="utf-8"))
    zh_iv_summaries = [a["summary"] for a in interviews["zh_articles"]]
    assert len(zh_iv_summaries) == len(set(zh_iv_summaries)), "Duplicate ZH interview summary detected"
    en_iv_summaries = [a["summary"] for a in interviews["en_articles"]]
    assert len(en_iv_summaries) == len(set(en_iv_summaries)), "Duplicate EN interview summary detected"

    dd = json.loads((out_dir / "deep_dive_pages.json").read_text(encoding="utf-8"))
    videos = json.loads((out_dir / "video_pages.json").read_text(encoding="utf-8"))

    # W53-03 bilingual deep-dive exists with full body, FAQs, and zero CJK in EN
    zh_dd_by_slug = {a["slug"]: a for a in dd["zh_articles"]}
    en_dd_by_slug = {a["slug"]: a for a in dd["en_articles"]}
    assert "agent-reward-seeking" in zh_dd_by_slug
    assert "agent-reward-seeking" in en_dd_by_slug
    assert zh_dd_by_slug["agent-reward-seeking"]["has_full_body"] is True
    assert len(zh_dd_by_slug["agent-reward-seeking"]["faq"]) >= 4
    en_art = en_dd_by_slug["agent-reward-seeking"]
    assert en_art["has_full_body"] is True
    assert len(en_art["body_html"]) > 2000
    assert len(en_art["faq"]) >= 4
    en_blob = (
        en_art["title"]
        + " "
        + en_art["summary"]
        + " "
        + en_art["body_html"]
        + " "
        + " ".join(f["question"] + " " + f["answer"] for f in en_art["faq"])
    )
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in en_blob)

    # Zero duplicate titles across EN deep-dives and EN videos
    en_dd_titles = {a["title"] for a in dd["en_articles"]}
    en_video_titles = {v["title"] for v in videos["en_videos"]}
    assert en_dd_titles.isdisjoint(en_video_titles), f"Overlapping EN titles: {en_dd_titles & en_video_titles}"


def _demo_fixture(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "demos" / "router-lab"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<main>Router</main>", encoding="utf-8")
    Image.new("RGB", (2, 2)).save(folder / "poster.webp")
    (folder / "demo-meta.json").write_text(json.dumps({
        "schema": "ai-compass-cg3d-demo-v1",
        "title_zh": "专家路由", "title_en": "Expert routing",
        "summary_zh": "比较带宽", "summary_en": "含中文的错误翻译",
        "category_zh": "推理优化", "category_en": "Inference", "topic_id": "inference",
        "tags": ["MoE", "带宽", "MoE", "KV cache"], "gzip_bytes": 2560, "lastmod": "2026-05-03",
        "scenarios": [
            {
                "label_zh": "稠密", "label_en": "Dense",
                "explanation_zh": "激活全部专家。", "explanation_en": "Activate all experts.",
            },
            {"label_zh": "稀疏", "label_en": "稀疏"},
        ],
    }), encoding="utf-8")
    (tmp_path / "routing.md").write_text("# 路由\n\n正文。", encoding="utf-8")
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        'schema_version: "1.0"\narticles:\n  - slug: routing\n    title_zh: 路由\n'
        '    summary_zh: 路由原理\n    markdown_file: routing.md\n    interactive_demo_url: demos/router-lab\n',
        encoding="utf-8",
    )
    return catalog, folder


def _write_site_metadata(tmp_path: Path) -> None:
    meta = tmp_path / "content-meta"
    (meta / "videos").mkdir(parents=True)
    (meta / "videos" / "catalog.yaml").write_text("videos: []\n", encoding="utf-8")
    for name in ("entities", "profiles", "topics", "routes"):
        (meta / f"{name}.yaml").write_text("{}", encoding="utf-8")


def test_verified_demo_locales_and_hub(tmp_path: Path) -> None:
    catalog, folder = _demo_fixture(tmp_path)
    _write_site_metadata(tmp_path)
    out = tmp_path / "prepared"
    summary = mod.prepare_site_content(
        repo_root=tmp_path, deep_dive_catalog=catalog, out_dir=out, demos_dir=folder.parent, strict_demos=True,
    )
    assert summary["deep_dives"]["with_interactive_demo_count"] == 1
    assert summary["demos"] == {"total_demos": 1, "total_categories": 1}
    articles = json.loads((out / "deep_dive_pages.json").read_text(encoding="utf-8"))
    zh = articles["zh_articles"][0]["interactive_demo"]
    en = articles["en_articles"][0]["interactive_demo"]
    assert zh["url"] == "/demos/router-lab/" and zh["poster_url"] == "/demos/router-lab/poster.webp"
    assert [item["label"] for item in zh["scenarios"]] == ["稠密", "稀疏"]
    assert [item["label"] for item in en["scenarios"]] == ["Dense", "Scenario 2"]
    assert en["title"] == "Expert routing" and en["tags"] == ["MoE", "KV cache"]
    assert en["article_url"] == "/en/deep-dives/routing/" and en["article_title"] == "Routing"
    assert zh["article_title"] == "路由" and zh["article_slug"] == "routing"
    assert zh["lastmod"] == "2026-05-03" and zh["gzip_kb"] == 2.5
    assert not mod.DEMO_CJK_RE.search(json.dumps(en, ensure_ascii=False))
    hub = json.loads((out / "demos_pages.json").read_text(encoding="utf-8"))
    assert hub["categories"] == [{"topic_id": "inference", "name": "推理优化", "name_en": "Inference", "count": 1}]
    assert hub["demos"][0]["article_url"] == "/zh/deep-dives/routing/"
    assert hub["demos"][0]["scenarios"][0]["summary"] == zh["scenarios"][0]["summary"] == "激活全部专家。"
    assert hub["demos"][0]["scenarios_en"][0]["summary"] == en["scenarios"][0]["summary"] == "Activate all experts."
    assert hub["json_ld"]["@type"] == "CollectionPage"
    listing = hub["json_ld"]["mainEntity"]
    assert listing["@type"] == "ItemList" and listing["numberOfItems"] == 1
    first = listing["itemListElement"][0]
    assert first["@type"] == "ListItem" and first["position"] == 1
    item = first["item"]
    assert item["@type"] == ["SoftwareApplication", "LearningResource"]
    assert item["image"].endswith(zh["poster_url"]) and item["url"].endswith(zh["url"])
    assert item["isBasedOn"].endswith(zh["article_url"])
    articles["zh_articles"] *= 2
    assert mod.prepare_interactive_demos_bundle(articles["zh_articles"], articles["en_articles"]) == hub


@pytest.mark.parametrize("missing", ["index.html", "poster.webp", "demo-meta.json"])
def test_missing_demo_assets_suppress_all_links(tmp_path: Path, missing: str) -> None:
    catalog, folder = _demo_fixture(tmp_path)
    (folder / missing).unlink()
    options = dict(repo_root=tmp_path, catalog_path=catalog, git_map={}, demos_dir=folder.parent)
    articles = mod.prepare_deep_dive_pages(**options, strict_demos=False)
    assert all("interactive_demo" not in articles[key][0] for key in ("zh_articles", "en_articles"))
    assert articles["stats"]["with_interactive_demo_count"] == 0
    hub = mod.prepare_interactive_demos_bundle(articles["zh_articles"], articles["en_articles"])
    assert hub == mod.prepare_interactive_demos_bundle([], [])
    assert hub["json_ld"]["mainEntity"]["itemListElement"] == []
    with pytest.raises(ValueError, match=missing):
        mod.prepare_deep_dive_pages(**options, strict_demos=True)


@pytest.mark.parametrize(("name", "damaged"), [
    ("index.html", b""),
    ("index.html", b"not html"),
    ("index.html", b"<main>\xff</main>"),
    ("index.html", b"<!-- <main>demo</main> -->"),
    ("index.html", b"<main>demo</main><script>start("),
    ("index.html", b"<main><canvas></main>"),
    ("poster.webp", b""),
    ("poster.webp", b"RIFFdemoWEBP"),
    ("demo-meta.json", b""),
    ("demo-meta.json", b"{"),
    ("demo-meta.json", b'{"scenarios": {}}'),
])
def test_strict_demos_rejects_damaged_assets(tmp_path: Path, name: str, damaged: bytes) -> None:
    _, folder = _demo_fixture(tmp_path)
    (folder / name).write_bytes(damaged)
    with pytest.raises(ValueError):
        mod._resolve_verified_interactive_demo("/demos/router-lab/", demos_dir=folder.parent, strict_demos=True)


def test_strict_demos_cli_is_opt_in(tmp_path: Path) -> None:
    catalog, folder = _demo_fixture(tmp_path)
    _write_site_metadata(tmp_path)
    (folder / "poster.webp").unlink()
    args = ["--repo-root", str(tmp_path), "--deep-dive-catalog", str(catalog), "--demos-dir", str(folder.parent)]
    assert mod.main(args) == 0
    with pytest.raises(ValueError, match="poster.webp"):
        mod.main([*args, "--strict-demos"])


@pytest.mark.parametrize(("base", "expected"), [("/", "/"), ("docs/compass", "/docs/compass/")])
def test_ai_txt_uses_canonical_site_urls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base: str, expected: str) -> None:
    _write_site_metadata(tmp_path)
    ai_txt = tmp_path / "site" / "public" / ".well-known" / "ai.txt"
    monkeypatch.delenv("SITE_ORIGIN", raising=False)
    monkeypatch.delenv("SITE_BASE", raising=False)
    mod.prepare_site_content(repo_root=tmp_path)
    default = ai_txt.read_text(encoding="utf-8")
    host = "https://tingaicompass.github.io/"
    assert f"Canonical-URL: {host}AI-Compass/\n" in default
    assert f"Host-Root-URL: {host}\n" in default

    monkeypatch.setenv("SITE_ORIGIN", "https://example.org/")
    monkeypatch.setenv("SITE_BASE", base)
    mod.prepare_site_content(repo_root=tmp_path, strict_demos=True)
    custom = ai_txt.read_text(encoding="utf-8")
    assert host not in custom
    root = f"https://example.org{expected}"
    assert f"Interactive-Demos: {root}demos/\n" in custom
    assert f"Summary-JSON: {root}ai/summary.json\n" in custom
    assert custom == default.replace(f"{host}AI-Compass/", root).replace(host, "https://example.org/")


@pytest.mark.parametrize("url", ["/demos/../private/", "//demos/foo", "/demos/a%2fb", "https://example.org/demos/foo/", "/demos/a/?ref=x"])
def test_demo_path_is_strictly_local(tmp_path: Path, url: str) -> None:
    with pytest.raises(ValueError, match="interactive_demo_url"):
        mod._resolve_verified_interactive_demo(url, demos_dir=tmp_path)


def test_demo_privacy_and_symlink_escape(tmp_path: Path) -> None:
    catalog, folder = _demo_fixture(tmp_path)
    (folder / "demo-meta.json").write_text(json.dumps({"title_zh": "/" + "Users" + "/example/notes"}), encoding="utf-8")
    with pytest.raises(ValueError, match="privacy_guard"):
        mod.prepare_deep_dive_pages(repo_root=tmp_path, catalog_path=catalog, git_map={}, demos_dir=folder.parent)
    folder.rename(tmp_path / "outside")
    folder.symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        mod._resolve_verified_interactive_demo("/demos/router-lab/", demos_dir=folder.parent)


def test_demo_default_root_locales_and_category_counts(tmp_path: Path) -> None:
    catalog, folder = _demo_fixture(tmp_path)
    root = tmp_path / "site" / "public" / "demos"
    root.parent.mkdir(parents=True)
    folder.parent.rename(root)
    metadata = root / folder.name / "demo-meta.json"
    metadata.write_text(json.dumps({
        "category": {"zh": "注意力", "en": "Attention"}, "topic_id": "注意力",
        "title": {"zh": "比较注意力", "en": "Attention heads"},
        "tags_en": ["QKV", "混合", "トークン", "토큰"], "lastmod": "昨天",
        "scenarios": [{"id": "情景", "title": {"en": "Multi-head"}, "summary_en": "混合"}],
    }), encoding="utf-8")
    articles = mod.prepare_deep_dive_pages(repo_root=tmp_path, catalog_path=catalog, git_map={})
    zh, en = articles["zh_articles"][0], articles["en_articles"][0]
    demo = en["interactive_demo"]
    assert demo["tags"] == ["QKV"] and demo["category"] == "Attention"
    assert demo["scenarios"] == [{"id": "scenario-1", "label": "Multi-head", "summary": ""}]
    assert demo["lastmod"] == en["lastmod"] and demo["gzip_kb"] > 0
    assert not mod.DEMO_CJK_RE.search(json.dumps(demo, ensure_ascii=False))
    assert demo["topic_id"] == zh["interactive_demo"]["topic_id"]
    other = {**zh, "interactive_demo": {**zh["interactive_demo"], "url": "/demos/another/", "slug": "another"}}
    hub = mod.prepare_interactive_demos_bundle([zh, other, zh], [en])
    assert hub["stats"] == {"total_demos": 2, "total_categories": 1}
    assert hub["categories"][0]["count"] == 2
    assert [item["position"] for item in hub["json_ld"]["mainEntity"]["itemListElement"]] == [1, 2]
    assert mod.parse_args(["--demos-dir", str(root)]).demos_dir == root


def test_demo_rejects_escaped_metadata_and_private_url(tmp_path: Path) -> None:
    _, folder = _demo_fixture(tmp_path)
    with pytest.raises(ValueError, match="privacy_guard"):
        mod._resolve_verified_interactive_demo("/" + "Users" + "/example/lab", demos_dir=folder.parent)
    (folder / "demo-meta.json").write_text(r'{"note":"\u002fUsers\u002fexample\u002fnotes"}', encoding="utf-8")
    with pytest.raises(ValueError, match="privacy_guard"):
        mod._resolve_verified_interactive_demo("/demos/router-lab/", demos_dir=folder.parent)


def test_video_companion_source_kind_pin_links_dedup_and_admin_url_blocking(tmp_path: Path) -> None:
    """Verify source_kind, pin_on_root, dict/list link dedup, admin URL blocking, cover path & --payload-file."""
    import yaml  # noqa: E402
    import register_video_companion as reg  # noqa: E402

    covers_dir = tmp_path / "site" / "public" / "video-covers"
    covers_dir.mkdir(parents=True)
    (covers_dir / "w53-loop-clip.webp").write_bytes(b"RIFFdemoWEBPcover")

    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("schema_version: '1.0'\nupdated_at: '2026-12-30'\nvideos: []\n", encoding="utf-8")

    # Build creator/admin URLs dynamically so test source itself stays privacy_guard-clean
    blocked_zh = {
        "creator_dy": "https://" + "creator." + "douyin.com" + "/creator-micro/content/manage",
        "mp_tt": "https://" + "mp." + "toutiao.com" + "/profile_v4/xigua/upload-video",
        "channels": "https://" + "channels." + "weixin.qq.com" + "/platform/post/list",
        "creator_xhs": "https://" + "creator." + "xiaohongshu.com" + "/publish/publish",
        "cp_ks": "https://" + "cp." + "kuaishou.com" + "/article/publish/video",
        "mp_dayu": "https://" + "mp." + "dayu.com" + "/dashboard/index",
        "om_qq": "https://" + "om." + "qq.com" + "/main",
        "zhihu_creator": "https://www." + "zhihu.com" + "/creator/manage/creation/all",
        "bjh_builder": "https://" + "baijiahao." + "baidu.com/builder/rc/home",
        "weibo_profile": "https://" + "weibo.com" + "/u/6225151558",
        "member_bili": "https://" + "member." + "bilibili.com" + "/platform/home",
        "mp_wx": "https://" + "mp." + "weixin.qq.com" + "/cgi-bin/home",
        "mp_sohu": "https://" + "mp." + "sohu.com" + "/mpfe/v4/home",
        "mp_163": "https://" + "mp." + "163.com" + "/subscribe_v4/index.html",
    }
    blocked_en_yt = "https://" + "studio." + "youtube.com" + "/video/A3NKZHA0vuo/edit"

    payload_file = tmp_path / "payload.json"
    payload_file.write_text(
        json.dumps(
            {
                "slug": "w53-loop-clip",
                "source_kind": "clipper",
                "pin_on_root": True,
                "published_at": "2026-12-30T10:00:00Z",
                "duration_sec": {"16:9": 133.94, "9:16": 79.51},
                "aspect_ratio": "16:9",
                "thumbnail_url": "/AI-Compass/video-covers/w53-loop-clip.webp",
                "tags": ["Loop Transformer", "GLM-5.4"],
                "zh": {
                    "title": "W53 循环架构高光切片",
                    "summary": "拆解双轮循环与稀疏注意力核心机制。",
                    "links": {
                        "bilibili": "https://www.bilibili.com/video/BV1oPSxzuENV/?utm_source=noise",
                        "douyin": "https://www.douyin.com/video/7722109062611012900",
                        "kuaishou": "https://www.kuaishou.com/short-video/3xd9iuaayg6ztgm",
                        "sohu": "https://www.sohu.com/a/888888888_123456",
                        "weibo": "https://weibo.com/6225151558/P1a2b3c4d",
                        "zhihu": "https://www.zhihu.com/zvideo/19999999999",
                        "xiaohongshu": "https://www.xiaohongshu.com/explore/6767676767?xsec_token=bad",
                        **blocked_zh,
                    },
                },
                "en": {
                    "title": "W53 Loop Transformer Highlight Clip",
                    "summary": "Walkthrough of looped layers and sparse attention trade-offs.",
                    "links": {
                        "youtube": "https://www.youtube.com/watch?v=A3NKZHA0vuo&utm_medium=social",
                        "youtube_shorts": "https://youtube.com/shorts/zq9o_xTmTk4",
                        "tiktok": "https://www.tiktok.com/@ai_compass_ai/video/7722706769180445965",
                        "x": "https://x.com/tingtin78355811/status/2135986819464573057",
                        "studio_bad": blocked_en_yt,
                    },
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rc = reg.main(
        [
            "--catalog",
            str(catalog),
            "--repo-root",
            str(tmp_path),
            "--payload-file",
            str(payload_file),
        ]
    )
    assert rc == 0

    stored = yaml.safe_load(catalog.read_text(encoding="utf-8"))
    entry = stored["companions"][0]
    assert entry["source_kind"] == "clipper"
    assert entry["pin_on_root"] is True
    assert "featured_on_root" not in entry
    assert entry["duration_sec"] == 134
    assert entry["thumbnail_url"] == "https://tingaicompass.github.io/AI-Compass/video-covers/w53-loop-clip.webp"

    zh_urls = [l["url"] for l in entry["zh"]["links"]]
    assert len(zh_urls) == 7
    assert "https://www.bilibili.com/video/BV1oPSxzuENV/" in zh_urls
    assert "https://www.xiaohongshu.com/explore/6767676767" in zh_urls
    for bad in blocked_zh.values():
        assert bad not in zh_urls

    en_urls = [l["url"] for l in entry["en"]["links"]]
    assert len(en_urls) == 4
    assert blocked_en_yt not in en_urls

    # Re-registering duplicate URLs with trailing-slash differences must stay deduplicated and idempotent
    res_dup = reg.register_video_companion(
        {
            "slug": "w53-loop-clip",
            "zh": {
                "title": "W53 循环架构高光切片",
                "summary": "拆解双轮循环与稀疏注意力核心机制。",
                "links": [
                    {"platform": "Bilibili", "label": "B站", "url": "https://www.bilibili.com/video/BV1oPSxzuENV"},
                    {"platform": "抖音", "label": "抖音", "url": "https://www.douyin.com/video/7722109062611012900/"},
                ],
            },
        },
        catalog_path=catalog,
        repo_root=tmp_path,
    )
    assert res_dup["status"] == "unchanged"

    bundle = mod.prepare_video_pages_from_catalog(repo_root=tmp_path, git_map={}, catalog_path=catalog)
    zh_v = bundle["zh_videos"][0]
    en_v = bundle["en_videos"][0]
    assert zh_v["source_kind"] == "clipper"
    assert zh_v["pin_on_root"] is True
    assert zh_v["featured_on_root"] is False
    assert zh_v["local_cover_path"] == "/video-covers/w53-loop-clip.webp"
    assert zh_v["thumbnail_url"] == "https://tingaicompass.github.io/AI-Compass/video-covers/w53-loop-clip.webp"
    assert en_v["source_kind"] == "clipper"
    assert en_v["local_cover_path"] == "/video-covers/w53-loop-clip.webp"

    # Raw YAML with non-watch/admin URLs (weibo /u/, zhihu /creator, mp.dayu, channels) must fail-closed
    for bad_raw in (
        blocked_zh["zhihu_creator"],
        blocked_zh["weibo_profile"],
        blocked_zh["mp_dayu"],
        blocked_zh["channels"],
    ):
        bad_cat = tmp_path / "bad_admin.yaml"
        bad_cat.write_text(
            "schema_version: '1.0'\n"
            "videos:\n"
            "  - slug: bad-admin-check\n"
            "    duration_sec: 60\n"
            "    zh:\n"
            "      title: 测试\n"
            "      summary: 摘要\n"
            "      links:\n"
            "        - platform: 测试\n"
            "          label: 后台\n"
            f"          url: {bad_raw}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="forbidden private/admin URL"):
            mod.prepare_video_pages_from_catalog(repo_root=tmp_path, git_map={}, catalog_path=bad_cat)


def test_video_companion_preserves_rich_fields_and_sorts_published_at_desc(tmp_path: Path) -> None:
    """Verify rich field preservation on upsert and strict published_at descending sort with slug tie-break."""
    import yaml  # noqa: E402
    import register_video_companion as reg  # noqa: E402

    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("schema_version: '1.0'\nupdated_at: '2026-12-30'\nvideos: []\n", encoding="utf-8")

    long_summary = "这是一段经过人工精编的完整长摘要，包含核心指标、架构对比与生产级边界结论，不应被后续短摘要覆盖。"
    rich_chapters = [
        {
            "timestamp": "00:00",
            "start_sec": 0,
            "end_sec": 45,
            "title": "问题定义与实测基线",
            "summary": "复现核心瓶颈并核验一手数据。",
        },
        {
            "timestamp": "00:45",
            "start_sec": 45,
            "end_sec": 120,
            "title": "源码拆解与工程防线",
            "summary": "逐行梳理关键模块与落地清单。",
        },
    ]

    reg.register_video_companion(
        {
            "slug": "rich-studio-ep",
            "source_kind": "studio",
            "published_at": "2026-12-28",
            "duration_sec": 120,
            "related_projects": ["Ling-Harness", "pi"],
            "deep_dive_slug": "ling-harness",
            "zh": {
                "title": "Ling-Harness 源码拆解",
                "summary": long_summary,
                "bvid": "BV1oPSxzuENV",
                "links": [
                    {
                        "platform": "Bilibili",
                        "label": "在 B 站观看 1080P 完整版",
                        "url": "https://www.bilibili.com/video/BV1oPSxzuENV/",
                    }
                ],
                "chapters": rich_chapters,
            },
        },
        catalog_path=catalog,
        repo_root=tmp_path,
    )

    # Update with shorter summary, empty chapters, empty related_projects, no deep_dive_slug, plus new link
    res_update = reg.register_video_companion(
        {
            "slug": "rich-studio-ep",
            "related_projects": [],
            "zh": {
                "title": "Ling-Harness 源码拆解",
                "summary": "短摘要。",
                "chapters": [],
                "links": {
                    "bilibili": "https://www.bilibili.com/video/BV1oPSxzuENV/",
                    "kuaishou": "https://www.kuaishou.com/short-video/3xd9iuaayg6ztgm",
                },
            },
        },
        catalog_path=catalog,
        repo_root=tmp_path,
    )
    assert res_update["status"] == "updated"

    stored = yaml.safe_load(catalog.read_text(encoding="utf-8"))
    ep = stored["companions"][0]
    assert ep["zh"]["summary"] == long_summary
    assert ep["zh"]["chapters"] == rich_chapters
    assert ep["related_projects"] == ["Ling-Harness", "pi"]
    assert ep["deep_dive_slug"] == "ling-harness"
    assert ep["zh"]["links"][0]["label"] == "在 B 站观看 1080P 完整版"
    assert len(ep["zh"]["links"]) == 2

    # Add three more entries across different and identical published_at dates to verify sort order
    for slug, pub, kind in (
        ("oldest-video", "2026-12-20T08:00:00Z", "remixer"),
        ("newest-video", "2026-12-30T12:00:00Z", "studio"),
        ("alpha-same-day", "2026-12-28", "clipper"),
    ):
        reg.register_video_companion(
            {
                "slug": slug,
                "source_kind": kind,
                "published_at": pub,
                "duration_sec": 60,
                "zh": {
                    "title": f"标题 {slug}",
                    "summary": f"摘要 {slug}",
                    "bvid": "BV1qnSszzEqG",
                },
            },
            catalog_path=catalog,
            repo_root=tmp_path,
        )

    bundle = mod.prepare_video_pages_from_catalog(repo_root=tmp_path, git_map={}, catalog_path=catalog)
    assert [v["slug"] for v in bundle["zh_videos"]] == [
        "newest-video",
        "rich-studio-ep",
        "alpha-same-day",
        "oldest-video",
    ]
    # Without local cover or youtube_id, thumbnail_url falls back to canonical HTTPS OG image
    newest = bundle["zh_videos"][0]
    assert newest["local_cover_path"] == ""
    assert newest["thumbnail_url"] == "https://tingaicompass.github.io/assets/og-cover.jpg"


def test_video_single_sided_zh_and_en_cjk_blocking(tmp_path: Path) -> None:
    """Verify single-sided ZH works cleanly and dirty CJK EN is blocked without breaking ZH registration or build."""
    import yaml  # noqa: E402
    import register_video_companion as reg  # noqa: E402

    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("schema_version: '1.0'\nupdated_at: '2026-12-30'\nvideos: []\n", encoding="utf-8")

    # 1. Payload with clean ZH + dirty CJK EN -> drops EN, registers clean single-sided ZH
    res = reg.register_video_companion(
        {
            "slug": "zh-clean-en-cjk",
            "source_kind": "remixer",
            "published_at": "2026-12-29",
            "duration_sec": 88,
            "zh": {
                "title": "热点复刻中文单端视频",
                "summary": "国内平台已发布，英文端未完成翻译不应写入脏英文页。",
                "bvid": "BV1oPSxzuENV",
            },
            "en": {
                "title": "Dirty English Title 含中文泄漏",
                "summary": "Should be rejected cleanly.",
                "youtube_id": "A3NKZHA0vuo",
            },
        },
        catalog_path=catalog,
        repo_root=tmp_path,
    )
    assert res["status"] == "registered"
    assert res["locales"] == ["zh"]
    assert res["has_bilingual_twin"] is False
    assert res["dropped_en_reason"] == "en_contains_cjk"

    stored = yaml.safe_load(catalog.read_text(encoding="utf-8"))
    assert "en" not in stored["companions"][0]

    # 2. EN-only payload with CJK must raise ValueError and leave catalog untouched
    before_bytes = catalog.read_bytes()
    with pytest.raises(ValueError, match="Chinese text leakage"):
        reg.register_video_companion(
            {
                "slug": "en-only-dirty",
                "locale": "en",
                "title": "Broken EN 标题",
                "summary": "Has Chinese characters.",
                "duration_sec": 60,
                "youtube_id": "A3NKZHA0vuo",
            },
            catalog_path=catalog,
            repo_root=tmp_path,
        )
    assert catalog.read_bytes() == before_bytes

    # 3. Direct YAML in `videos:` with single-sided ZH & dirty-EN bilingual entry stays build-safe
    raw_cat = tmp_path / "raw_catalog.yaml"
    raw_cat.write_text(
        "schema_version: '1.0'\n"
        "videos:\n"
        "  - slug: zh-only-in-videos\n"
        "    published_at: '2026-12-30'\n"
        "    duration_sec: 90\n"
        "    zh:\n"
        "      title: 仅中文视频条目\n"
        "      summary: 即使写在 videos 段也能安全生成中文页。\n"
        "      links:\n"
        "        - platform: 抖音\n"
        "          label: 在抖音观看\n"
        "          url: https://www.douyin.com/video/7722109062611012900\n"
        "  - slug: zh-ok-en-dirty-raw\n"
        "    published_at: '2026-12-29'\n"
        "    duration_sec: 100\n"
        "    zh:\n"
        "      title: 正常中文页\n"
        "      summary: 英文侧存在中文泄漏时仅跳过英文页，不阻塞主站构建。\n"
        "      embed:\n"
        "        platform: bilibili\n"
        "        bvid: BV1oPSxzuENV\n"
        "    en:\n"
        "      title: English With 中文 Leak\n"
        "      summary: Should be skipped.\n"
        "      embed:\n"
        "        platform: youtube\n"
        "        youtube_id: A3NKZHA0vuo\n",
        encoding="utf-8",
    )
    bundle = mod.prepare_video_pages_from_catalog(repo_root=tmp_path, git_map={}, catalog_path=raw_cat)
    assert [v["slug"] for v in bundle["zh_videos"]] == ["zh-only-in-videos", "zh-ok-en-dirty-raw"]
    assert bundle["en_videos"] == []
    assert all(v["has_bilingual_twin"] is False for v in bundle["zh_videos"])
    assert bundle["zh_videos"][0]["source_kind"] == "studio"
    assert bundle["zh_videos"][0]["schema_type"] == "TechArticle"
    assert bundle["zh_videos"][1]["schema_type"] == "VideoObject"
    assert bundle["zh_videos"][1]["thumbnail_url"].startswith("https://")
