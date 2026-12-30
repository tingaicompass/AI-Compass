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
    assert summary["interview"]["en_count"] == 10
    assert summary["deep_dives"]["total_articles"] >= 5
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
    assert bp["metrics"]["curated_entries_label"] == "5,100+"
    assert bp["metrics"]["latest_weekly_issue"] == 72
    assert bp["metrics"]["interview_guides_total"] == 30
    for tier in ("long", "medium", "short", "showcase", "en"):
        assert bp["bios"][tier]

    gh_meta = site_meta["github_repository_metadata"]
    assert "5,100+" in gh_meta["description_zh"]
    assert "5,100+" in gh_meta["description_en"]
    assert "3,900+" not in json.dumps(site_meta, ensure_ascii=False)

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
    assert by_id["3.2.1::local-img"]["has_image"] is True
    assert by_id["3.2.1::unsafe-url"]["primary_url"] == ""
    assert by_id["3.2.1::unsafe-url"]["image_url"] is None
    assert by_id["3.2.1::unsafe-url"]["has_image"] is False
    assert by_id["3.2.1::traversal"]["image_url"] is None
    assert by_id["3.2.1::traversal"]["has_image"] is False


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
    (folder / "poster.webp").write_bytes(b"RIFFdemoWEBP")
    (folder / "demo-meta.json").write_text(json.dumps({
        "schema": "ai-compass-cg3d-demo-v1",
        "title_zh": "专家路由", "title_en": "Expert routing",
        "summary_zh": "比较带宽", "summary_en": "含中文的错误翻译",
        "category_zh": "推理优化", "category_en": "Inference", "topic_id": "inference",
        "tags": ["MoE", "带宽", "MoE", "KV cache"], "gzip_bytes": 2560, "lastmod": "2026-05-03",
        "scenarios": [{"label_zh": "稠密", "label_en": "Dense"}, {"label_zh": "稀疏", "label_en": "稀疏"}],
    }), encoding="utf-8")
    (tmp_path / "routing.md").write_text("# 路由\n\n正文。", encoding="utf-8")
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        'schema_version: "1.0"\narticles:\n  - slug: routing\n    title_zh: 路由\n'
        '    summary_zh: 路由原理\n    markdown_file: routing.md\n    interactive_demo_url: demos/router-lab\n',
        encoding="utf-8",
    )
    return catalog, folder


def test_verified_demo_locales_and_hub(tmp_path: Path) -> None:
    catalog, folder = _demo_fixture(tmp_path)
    out = tmp_path / "prepared"
    meta = tmp_path / "content-meta"
    (meta / "videos").mkdir(parents=True)
    (meta / "videos" / "catalog.yaml").write_text("videos: []\n", encoding="utf-8")
    for name in ("entities", "profiles", "topics", "routes"):
        (meta / f"{name}.yaml").write_text("{}", encoding="utf-8")
    summary = mod.prepare_site_content(repo_root=tmp_path, deep_dive_catalog=catalog, out_dir=out, demos_dir=folder.parent)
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
    articles = mod.prepare_deep_dive_pages(repo_root=tmp_path, catalog_path=catalog, git_map={}, demos_dir=folder.parent)
    assert all("interactive_demo" not in articles[key][0] for key in ("zh_articles", "en_articles"))
    assert articles["stats"]["with_interactive_demo_count"] == 0
    hub = mod.prepare_interactive_demos_bundle(articles["zh_articles"], articles["en_articles"])
    assert hub == mod.prepare_interactive_demos_bundle([], [])
    assert hub["json_ld"]["mainEntity"]["itemListElement"] == []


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
