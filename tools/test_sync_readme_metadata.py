from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import sync_readme_metadata as mod  # noqa: E402
import render_weekly_hero as hero_mod  # noqa: E402

# Minimal valid 1x1 PNG bytes (67 bytes, < 100KB).
MINIMAL_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?"
    b"\x00\x05\xfe\x02\xfe\xa7V\xbd\xfa\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_h2_doc(count: int) -> str:
    return "# Title\n\n" + "\n\n".join(f"## Item {idx}\n\nBody {idx}." for idx in range(1, count + 1)) + "\n"


def _seed_governance_assets(repo: Path) -> None:
    (repo / "picture" / "main").mkdir(parents=True, exist_ok=True)
    (repo / "picture" / "main" / "wx.png").write_bytes(MINIMAL_PNG_BYTES)
    meta_dir = repo / "content-meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "brand_profile.yaml").write_text("schema_version: '1.0'\n", encoding="utf-8")
    (meta_dir / "entities.yaml").write_text("schema_version: '1.0'\n", encoding="utf-8")
    (meta_dir / "profiles.yaml").write_text("schema_version: '1.0'\nprofiles: {}\n", encoding="utf-8")
    (meta_dir / "topics.yaml").write_text("schema_version: '1.0'\ntopics_catalog: []\n", encoding="utf-8")
    (meta_dir / "routes.yaml").write_text("schema_version: '1.0'\ntopics: []\n", encoding="utf-8")
    (repo / "CITATION.cff").write_text("cff-version: 1.2.0\ntitle: AI-Compass\n", encoding="utf-8")
    (repo / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    (repo / "THIRD_PARTY_NOTICES.md").write_text("# Third-Party Notices\n", encoding="utf-8")
    (repo / "llms.txt").write_text("# AI-Compass\n", encoding="utf-8")


def _create_fixture_repo(tmp_path: Path, issue: int = 71) -> Path:
    weekly_dir = tmp_path / "weeklyHighlights"
    weekly_dir.mkdir(parents=True)
    (weekly_dir / "latest.md").write_text(
        "---\n"
        "id: weekly-highlights-latest\n"
        "type: pointer\n"
        f"latest_issue: {issue}\n"
        f"latest_file: ./{issue}.md\n"
        "latest_title: Test Weekly\n"
        "published_at: 2026-12-21\n"
        "last_updated: 2026-12-21\n"
        "---\n",
        encoding="utf-8",
    )

    topic_specs = {
        "1.4 LLM合集-多模态/多模态.md": 630,
        "1.3 LLM合集-语言/1.LLM合集-语言.md": 150,
        "2.1 LLM训练框架/2.大模型训练框架.md": 18,
        "2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md": 61,
        "2.3 LLM评估框架/2.LLM模型评估.md": 62,
        "3.0 MCP+A2A/3.MCP+A2A.md": 17,
        "3.1 RAG+workflow/3.RAG+workflow.md": 23,
        "3.2 Agent/3.Agent.md": 310,
        "3.7 AI Robot/3.AIRobot.md": 29,
        "4.AI 应用/4.AI应用.md": 140,
        "5.AI产品/5.AI产品.md": 180,
        "7.AI项目推荐/7.AI项目推荐.md": 135,
        "11.Skills/11.skills.md": 21,
        "11.blog/1.coding/sample.md": 2250,
    }
    for rel_path, count in topic_specs.items():
        target = tmp_path / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_make_h2_doc(count), encoding="utf-8")

    _seed_governance_assets(tmp_path)

    # Total H2 across numbered dirs = 4026 -> 4,000+
    (tmp_path / "README.md").write_text(
        "Header untouched.\n"
        "<!-- AUTO:WEEKLY_BADGE_ZH -->old<!-- /AUTO:WEEKLY_BADGE_ZH -->\n"
        "<!-- AUTO:ENTRIES_BADGE_ZH -->old<!-- /AUTO:ENTRIES_BADGE_ZH -->\n"
        "<!-- AUTO:LATEST_NAV_ZH -->old<!-- /AUTO:LATEST_NAV_ZH -->\n"
        "第 <!-- AUTO:ISSUE_NUM -->70<!-- /AUTO:ISSUE_NUM --> 期 / "
        "上期 <!-- AUTO:PREV_ISSUE_NUM -->69<!-- /AUTO:PREV_ISSUE_NUM --> / "
        "又一处 <!-- AUTO:ISSUE_NUM -->70<!-- /AUTO:ISSUE_NUM -->\n"
        "总条目 <!-- AUTO:TOTAL_ENTRIES -->3,900+<!-- /AUTO:TOTAL_ENTRIES -->\n"
        "多模态 <!-- AUTO:COUNT_ZH:1.4 -->622 条<!-- /AUTO:COUNT_ZH:1.4 -->\n"
        "智能体 <!-- AUTO:COUNT_ZH:3.2 -->303 条<!-- /AUTO:COUNT_ZH:3.2 -->\n"
        "Skills <!-- AUTO:COUNT_ZH:11.skills -->19 条<!-- /AUTO:COUNT_ZH:11.skills -->\n"
        "未知标记 <!-- AUTO:UNKNOWN_TAG -->keep-me<!-- /AUTO:UNKNOWN_TAG -->\n"
        "缺失专题 <!-- AUTO:COUNT_ZH:1.1 -->keep-1.1<!-- /AUTO:COUNT_ZH:1.1 -->\n"
        "Footer untouched.\n",
        encoding="utf-8",
    )

    (tmp_path / "README-EN.md").write_text(
        "EN Header untouched.\n"
        "<!-- AUTO:WEEKLY_BADGE_EN -->old<!-- /AUTO:WEEKLY_BADGE_EN -->\n"
        "<!-- AUTO:ENTRIES_BADGE_EN -->old<!-- /AUTO:ENTRIES_BADGE_EN -->\n"
        "<!-- AUTO:LATEST_NAV_EN -->old<!-- /AUTO:LATEST_NAV_EN -->\n"
        "## 📅 Weekly Highlights\n\n"
        "Issues 1–<!-- AUTO:PREV_ISSUE_NUM -->69<!-- /AUTO:PREV_ISSUE_NUM -->\n"
        "<!-- AUTO:EN_LATEST_WEEKLY_START -->\n"
        "Current Issue <!-- AUTO:ISSUE_NUM -->70<!-- /AUTO:ISSUE_NUM --> English digest.\n"
        "<!-- AUTO:EN_LATEST_WEEKLY_END -->\n\n"
        "## Overview\n"
        "Total <!-- AUTO:TOTAL_ENTRIES -->3,900+<!-- /AUTO:TOTAL_ENTRIES -->\n"
        "Apps <!-- AUTO:COUNT_EN:4.apps -->136 entries<!-- /AUTO:COUNT_EN:4.apps -->\n"
        "Products <!-- AUTO:COUNT_EN:5.products -->177 entries<!-- /AUTO:COUNT_EN:5.products -->\n"
        "Projects <!-- AUTO:COUNT_EN:7.projects -->129 entries<!-- /AUTO:COUNT_EN:7.projects -->\n"
        "EN Footer untouched.\n",
        encoding="utf-8",
    )
    return tmp_path


def test_format_total_entries_label_rounding() -> None:
    assert mod.format_total_entries_label(3919) == "3,900+"
    assert mod.format_total_entries_label(4000) == "4,000+"
    assert mod.format_total_entries_label(105) == "100+"
    assert mod.format_total_entries_label(42) == "42+"
    assert mod.format_total_entries_label(0) == "0+"


def test_sync_replaces_all_contract_markers_and_is_idempotent(tmp_path: Path) -> None:
    repo = _create_fixture_repo(tmp_path, issue=71)

    report = mod.sync_readme_metadata(repo)

    assert report["latest_issue"] == 71
    assert report["prev_issue"] == 70
    assert report["total_entries_raw"] == 4026
    assert report["total_entries_label"] == "4,000+"
    assert report["needs_update"] is True
    assert report["changed_files"] == ["README.md", "README-EN.md"]
    assert report["validation"]["passed"] is True

    zh = (repo / "README.md").read_text(encoding="utf-8")
    assert (
        '<!-- AUTO:WEEKLY_BADGE_ZH --><a href="./weeklyHighlights/latest.md">'
        '<img src="https://img.shields.io/badge/Weekly-Issue%2071-0EA5E9'
        '?style=flat-square&logo=rss&logoColor=white" alt="Weekly Issue 71" /></a>'
        "<!-- /AUTO:WEEKLY_BADGE_ZH -->"
    ) in zh
    assert (
        '<!-- AUTO:ENTRIES_BADGE_ZH --><a href="#-五大模块全景导航">'
        '<img src="https://img.shields.io/badge/Curated%20Entries-4%2C000%2B-4F46E5'
        '?style=flat-square&logo=bookstack&logoColor=white" alt="4,000+ Curated Entries" /></a>'
        "<!-- /AUTO:ENTRIES_BADGE_ZH -->"
    ) in zh
    assert (
        '<!-- AUTO:LATEST_NAV_ZH --><a href="./weeklyHighlights/latest.md">'
        "最新周报（第 71 期）</a><!-- /AUTO:LATEST_NAV_ZH -->"
    ) in zh
    assert zh.count("<!-- AUTO:ISSUE_NUM -->71<!-- /AUTO:ISSUE_NUM -->") == 2
    assert "<!-- AUTO:PREV_ISSUE_NUM -->70<!-- /AUTO:PREV_ISSUE_NUM -->" in zh
    assert "<!-- AUTO:TOTAL_ENTRIES -->4,000+<!-- /AUTO:TOTAL_ENTRIES -->" in zh
    assert "<!-- AUTO:COUNT_ZH:1.4 -->630 条<!-- /AUTO:COUNT_ZH:1.4 -->" in zh
    assert "<!-- AUTO:COUNT_ZH:3.2 -->310 条<!-- /AUTO:COUNT_ZH:3.2 -->" in zh
    assert "<!-- AUTO:COUNT_ZH:11.skills -->21 条<!-- /AUTO:COUNT_ZH:11.skills -->" in zh
    assert "<!-- AUTO:UNKNOWN_TAG -->keep-me<!-- /AUTO:UNKNOWN_TAG -->" in zh
    assert "<!-- AUTO:COUNT_ZH:1.1 -->keep-1.1<!-- /AUTO:COUNT_ZH:1.1 -->" in zh
    assert zh.startswith("Header untouched.\n")
    assert zh.endswith("Footer untouched.\n")

    en = (repo / "README-EN.md").read_text(encoding="utf-8")
    assert "<!-- AUTO:COUNT_EN:4.apps -->140 entries<!-- /AUTO:COUNT_EN:4.apps -->" in en
    assert "<!-- AUTO:COUNT_EN:5.products -->180 entries<!-- /AUTO:COUNT_EN:5.products -->" in en
    assert "<!-- AUTO:COUNT_EN:7.projects -->135 entries<!-- /AUTO:COUNT_EN:7.projects -->" in en
    assert en.startswith("EN Header untouched.\n")
    assert en.endswith("EN Footer untouched.\n")

    # Second run must be a complete no-op.
    second_report = mod.sync_readme_metadata(repo)
    assert second_report["needs_update"] is False
    assert second_report["changed_files"] == []
    assert second_report["files"]["README.md"]["replacements"] == 0
    assert second_report["files"]["README-EN.md"]["replacements"] == 0


def test_cli_check_and_dry_run_do_not_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _create_fixture_repo(tmp_path, issue=71)
    before_zh = (repo / "README.md").read_text(encoding="utf-8")
    before_en = (repo / "README-EN.md").read_text(encoding="utf-8")

    # --dry-run exits 0 and writes nothing
    exit_code = mod.main(["--repo-root", str(repo), "--dry-run"])
    assert exit_code == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["dry_run"] is True
    assert dry_payload["needs_update"] is True
    assert (repo / "README.md").read_text(encoding="utf-8") == before_zh
    assert (repo / "README-EN.md").read_text(encoding="utf-8") == before_en

    # --check exits 1 when out of sync and writes nothing
    exit_code = mod.main(["--repo-root", str(repo), "--check"])
    assert exit_code == 1
    check_payload = json.loads(capsys.readouterr().out)
    assert check_payload["check"] is True
    assert check_payload["needs_update"] is True
    assert (repo / "README.md").read_text(encoding="utf-8") == before_zh

    # Real run writes changes and subsequent --check exits 0
    assert mod.main(["--repo-root", str(repo)]) == 0
    capsys.readouterr()
    assert mod.main(["--repo-root", str(repo), "--check"]) == 0
    clean_payload = json.loads(capsys.readouterr().out)
    assert clean_payload["needs_update"] is False
    assert clean_payload["validation"]["passed"] is True


def test_hygiene_gates_catch_all_violations(tmp_path: Path) -> None:
    repo = _create_fixture_repo(tmp_path, issue=71)
    assert mod.main(["--repo-root", str(repo)]) == 0

    # 1. Chinese leak in README-EN.md Weekly Highlights
    en_path = repo / "README-EN.md"
    en_orig = en_path.read_text(encoding="utf-8")
    en_path.write_text(en_orig.replace("English digest.", "本周中文泄漏。"), encoding="utf-8")
    res = mod.validate_repo_hygiene(repo)
    assert res["checks"]["en_weekly_no_cjk"]["passed"] is False
    en_path.write_text(en_orig, encoding="utf-8")

    # 2. Dirty tracking params
    zh_path = repo / "README.md"
    zh_orig = zh_path.read_text(encoding="utf-8")
    zh_path.write_text(zh_orig + "\n[bad](https://www.xiaohongshu.com/user/profile/1?xsec_token=abc)\n", encoding="utf-8")
    res = mod.validate_repo_hygiene(repo)
    assert res["checks"]["no_dirty_tracking_params"]["passed"] is False
    zh_path.write_text(zh_orig, encoding="utf-8")

    # 3. Oversized or non-PNG wx.png
    wx_path = repo / "picture" / "main" / "wx.png"
    wx_path.write_bytes(b"BM" + b"\x00" * (120 * 1024))
    res = mod.validate_repo_hygiene(repo)
    assert res["checks"]["wx_png_under_100kb"]["passed"] is False
    wx_path.write_bytes(MINIMAL_PNG_BYTES)

    # 4. Mis-directed 3.Agent.md fragment link
    zh_path.write_text(zh_orig + "\n[bad](./3.2%20Agent/3.Agent.md#openbb)\n", encoding="utf-8")
    res = mod.validate_repo_hygiene(repo)
    assert res["checks"]["core_links_and_agent_routes"]["passed"] is False
    assert res["checks"]["core_links_and_agent_routes"]["bad_agent_anchor_count"] == 1
    zh_path.write_text(zh_orig, encoding="utf-8")

    # 5. Missing governance file
    (repo / "CITATION.cff").unlink()
    res = mod.validate_repo_hygiene(repo)
    assert res["checks"]["required_governance_files"]["passed"] is False
    assert "CITATION.cff" in res["checks"]["required_governance_files"]["missing"]


def test_issue_override_works_without_modifying_latest_md(tmp_path: Path) -> None:
    repo = _create_fixture_repo(tmp_path, issue=70)
    report = mod.sync_readme_metadata(repo, issue_override=72, dry_run=True)

    assert report["latest_issue"] == 72
    assert report["prev_issue"] == 71
    assert report["needs_update"] is True


def test_missing_latest_md_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        mod.parse_latest_issue(tmp_path)


def test_real_repo_calibration_and_hygiene_pass() -> None:
    """Verify deterministic counts, D3-A dual metrics, and all hygiene gates against the live AI-Compass repo."""
    repo_root = TOOLS_DIR.parent
    metadata = mod.collect_repo_metadata(repo_root)

    assert metadata.latest_issue >= 70
    assert metadata.prev_issue == metadata.latest_issue - 1
    assert metadata.repo_markdown_sections_total >= 4500
    assert metadata.total_entries_raw == metadata.repo_markdown_sections_total
    assert metadata.total_entries_label.endswith("+")
    assert metadata.indexed_projects_total >= 2000
    assert metadata.non_empty_topics >= 50
    assert metadata.scope_files >= metadata.non_empty_topics
    for required_key in (
        "1.1",
        "1.2",
        "1.3",
        "1.4",
        "2.0",
        "2.1",
        "2.2",
        "2.3",
        "2.4",
        "3.0",
        "3.1",
        "3.2",
        "3.3",
        "3.4",
        "3.5",
        "3.6",
        "3.7",
        "4.apps",
        "5.products",
        "7.projects",
        "10.datawhale",
        "10.huawei",
        "10.tencent",
        "10.ali",
        "10.paddle",
        "11.skills",
        "12.gamedev",
    ):
        assert required_key in metadata.topic_counts
        assert metadata.topic_counts[required_key] > 0

    hygiene = mod.validate_repo_hygiene(repo_root)
    assert hygiene["passed"] is True, hygiene["issues"]


def test_count_markdown_h2_skips_code_fences_and_page_chrome(tmp_path: Path) -> None:
    doc = tmp_path / "sample.md"
    doc.write_text(
        "# Top\n\n"
        "## 目录\n\n"
        "## Real Item 1\n\n"
        "```markdown\n"
        "## Fake Heading Inside Backtick Fence\n"
        "```\n\n"
        "~~~\n"
        "## Fake Heading Inside Tilde Fence\n"
        "~~~\n\n"
        "## Real Item 2\n\n"
        "## 💬技术博客\n\n"
        "## 📍社交媒体\n",
        encoding="utf-8",
    )
    assert mod.count_markdown_h2(doc) == 2


def test_multi_file_topics_and_dual_metric_markers(tmp_path: Path) -> None:
    repo = _create_fixture_repo(tmp_path, issue=72)
    (repo / "10.paddle").mkdir(parents=True, exist_ok=True)
    (repo / "10.paddle" / "paddle1.md").write_text(_make_h2_doc(3) + "\n## 目录\n", encoding="utf-8")
    (repo / "10.paddle" / "paddle2.md").write_text(_make_h2_doc(5) + "\n## 💬技术博客\n", encoding="utf-8")
    (repo / "12.AI游戏开发").mkdir(parents=True, exist_ok=True)
    (repo / "12.AI游戏开发" / "AI游戏开发.md").write_text(_make_h2_doc(2) + "\n## 目录\n", encoding="utf-8")
    (repo / "12.AI游戏开发" / "12.1 主流游戏引擎与3D基建.md").write_text(_make_h2_doc(4) + "\n## 目录\n", encoding="utf-8")
    (repo / "12.AI游戏开发" / "12.2 程序化动画与视频引擎.md").write_text(_make_h2_doc(3) + "\n## 目录\n", encoding="utf-8")
    (repo / "weeklyHighlights" / "72.md").write_text("# Issue 72\n\n## 主线\n\nText\n\n## 概览\n", encoding="utf-8")

    (repo / "content-meta" / "projects_index.json").write_text(
        json.dumps(
            {
                "scope_files": 57,
                "topics": [
                    {"topic_id": "1.1", "total": 10},
                    {"topic_id": "empty", "total": 0},
                ],
                "projects": [{"id": f"p-{i}"} for i in range(123)],
            }
        ),
        encoding="utf-8",
    )
    readme = repo / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8")
        + "\n<!-- AUTO:INDEXED_PROJECTS -->0<!-- /AUTO:INDEXED_PROJECTS -->"
        + "\n<!-- AUTO:NON_EMPTY_TOPICS -->0<!-- /AUTO:NON_EMPTY_TOPICS -->"
        + "\n<!-- AUTO:SCOPE_FILES -->0<!-- /AUTO:SCOPE_FILES -->"
        + "\n<!-- AUTO:REPO_SECTIONS -->0<!-- /AUTO:REPO_SECTIONS -->"
        + "\n<!-- AUTO:COUNT_ZH:10.paddle -->0 条<!-- /AUTO:COUNT_ZH:10.paddle -->"
        + "\n<!-- AUTO:COUNT_ZH:12.gamedev -->0 条<!-- /AUTO:COUNT_ZH:12.gamedev -->\n",
        encoding="utf-8",
    )

    report = mod.sync_readme_metadata(repo)
    assert report["topic_counts"]["10.paddle"] == 8
    assert report["topic_counts"]["12.gamedev"] == 9
    assert report["indexed_projects_total"] == 123
    assert report["non_empty_topics"] == 1
    assert report["scope_files"] == 57
    assert report["weekly_sections_total"] == 2
    assert report["repo_markdown_sections_total"] == report["numbered_sections_total"] + 2

    updated = readme.read_text(encoding="utf-8")
    assert "<!-- AUTO:INDEXED_PROJECTS -->123<!-- /AUTO:INDEXED_PROJECTS -->" in updated
    assert "<!-- AUTO:NON_EMPTY_TOPICS -->1<!-- /AUTO:NON_EMPTY_TOPICS -->" in updated
    assert "<!-- AUTO:SCOPE_FILES -->57<!-- /AUTO:SCOPE_FILES -->" in updated
    assert "<!-- AUTO:COUNT_ZH:10.paddle -->8 条<!-- /AUTO:COUNT_ZH:10.paddle -->" in updated
    assert "<!-- AUTO:COUNT_ZH:12.gamedev -->9 条<!-- /AUTO:COUNT_ZH:12.gamedev -->" in updated
    assert "Verified%20Projects-100%2B" in updated


def test_hygiene_extended_checks_and_yaml_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _create_fixture_repo(tmp_path, issue=71)
    assert mod.main(["--repo-root", str(repo)]) == 0
    zh_path = repo / "README.md"
    zh_orig = zh_path.read_text(encoding="utf-8")

    # Single-quoted href with query string pointing to nonexistent local file
    zh_path.write_text(zh_orig + "\n<a href='./missing-page.md?tab=readme#top'>x</a>\n", encoding="utf-8")
    res = mod.validate_repo_hygiene(repo)
    assert res["checks"]["core_links_and_agent_routes"]["passed"] is False

    # Missing local <img> src
    zh_path.write_text(zh_orig + "\n<img src='./picture/missing-banner.png?v=1' alt='x' />\n", encoding="utf-8")
    res = mod.validate_repo_hygiene(repo)
    assert res["checks"]["local_img_assets"]["passed"] is False
    assert res["checks"]["local_img_assets"]["broken_img_count"] == 1

    # Unclosed AUTO marker
    zh_path.write_text(zh_orig + "\n<!-- AUTO:ISSUE_NUM -->71\n", encoding="utf-8")
    res = mod.validate_repo_hygiene(repo)
    assert res["checks"]["auto_markers_closed"]["passed"] is False

    # Missing PyYAML emits explicit warning
    zh_path.write_text(zh_orig, encoding="utf-8")
    monkeypatch.setattr(mod, "yaml", None)
    res = mod.validate_repo_hygiene(repo)
    assert res["checks"]["required_governance_files"]["yaml_available"] is False
    assert res["warning_count"] >= 1


def test_sync_handles_missing_chrome_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _create_fixture_repo(tmp_path, issue=72)
    (repo / "weeklyHighlights" / "72.md").write_text("# Issue 72\n", encoding="utf-8")
    (repo / "README.md").write_text(
        (repo / "README.md").read_text(encoding="utf-8")
        + "\n<!-- AUTO:WEEKLY_HERO_ZH -->stale<!-- /AUTO:WEEKLY_HERO_ZH -->\n",
        encoding="utf-8",
    )

    def _raise_no_chrome(*args, **kwargs):
        raise FileNotFoundError("Chrome not installed")

    monkeypatch.setattr(hero_mod, "render_weekly_hero", _raise_no_chrome)
    report = mod.sync_readme_metadata(repo, render_hero=True)
    assert "weekly_hero_warning" in report
    assert "Chrome not installed" in report["weekly_hero_warning"]


def test_frontmatter_crlf_quotes_and_generic_hero_extraction(tmp_path: Path) -> None:
    fm = mod.parse_frontmatter('---\r\nlatest_issue: "73"\r\npublished_at: \'2026-12-31\'\r\n---\r\nBody')
    assert fm["latest_issue"] == "73"
    assert fm["published_at"] == "2026-12-31"

    weekly_dir = tmp_path / "weeklyHighlights"
    weekly_dir.mkdir(parents=True)
    (weekly_dir / "latest.md").write_text(
        '---\r\nlatest_issue: "73"\r\n---\r\n',
        encoding="utf-8",
    )
    (weekly_dir / "73.md").write_text(
        "# AI Compass前沿速览：AlphaTool 与 BetaEngine\n\n"
        "## 本期主线\n\n"
        "全新开源框架提升推理吞吐，降低显存占用。\n\n"
        "## 本期概览\n\n"
        "- **20** 条独立内容 · **8** 条精选 · **4** 个主题 · 约 **6 分钟**精读\n\n"
        "## 本期看点\n\n"
        "01. [AlphaTool – 开源推理加速框架](#a) · `每周项目推荐 / Infra`\n"
        "02. [BetaEngine – 轻量化代理运行时](#b) · `每周项目推荐 / Agent`\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "### 🔭 本期\n\n"
        "> 第 73 期 · 2026-12-31 · AI Compass Weekly\n"
        "> **20** 条收录 · **8** 条精选 · **4** 个主题 · 约 **6** 分钟精读\n\n"
        "#### 本期主线\n\n"
        "**AlphaTool 与 BetaEngine 领衔开源基础设施更新**\n\n"
        "本周两个开源项目在延迟与内存效率上取得进展。\n\n"
        "#### 本期看点\n\n"
        "01. **推理加速持续演进**\n"
        "02. **端侧运行时日趋轻量**\n"
        "03. **工具调用边界更加清晰**\n"
        "04. **基准评测覆盖真实工作流**\n\n"
        "##### 01 推理加速\n- **[AlphaTool – 开源推理加速框架](./weeklyHighlights/73.md#a)**\n"
        "##### 02 端侧运行时\n- **[BetaEngine – 轻量化代理运行时](./weeklyHighlights/73.md#b)**\n"
        "##### 03 安全边界\n- **[GammaSDK – 安全策略框架](./weeklyHighlights/73.md#c)**\n"
        "##### 04 基准评测\n- **[DeltaBench – 端到端评测基准](./weeklyHighlights/73.md#d)**\n\n"
        "-----------------------\n",
        encoding="utf-8",
    )
    data = hero_mod.extract_weekly_hero_data(tmp_path)
    assert data.issue == 73
    assert data.published_at == "2026-12-31"
    assert data.published_at != "2026-12-25"
    assert "AlphaTool" in data.tracks[0].subtitle
    assert "8 精选" in data.stats_label
    assert "GLM-5.4" not in " ".join(data.light_tags + data.dark_tags)
    assert "OSWorld" not in " ".join(data.light_tags + data.dark_tags)


def test_render_weekly_hero_html_omits_empty_date_and_generic_kicker(tmp_path: Path) -> None:
    art = tmp_path / "art.webp"
    art.write_bytes(b"RIFF1234WEBP")
    data = hero_mod.WeeklyHeroData(
        issue=80,
        published_at="",
        stats_label="20 收录 · 8 精选 · 约 6 分钟",
        headline="测试主题，验证无硬编码渲染",
        lead="正文摘要。",
        tracks=[
            hero_mod.WeeklyTrack("01", "Track 1", "ProjA"),
            hero_mod.WeeklyTrack("02", "Track 2", "ProjB"),
            hero_mod.WeeklyTrack("03", "Track 3", "ProjC"),
            hero_mod.WeeklyTrack("04", "Track 4", "ProjD"),
        ],
        light_tags=["ProjA", "ProjB", "ProjC", "ProjD"],
        dark_tags=["ProjA", "ProjB", "ProjC", "ProjD"],
        source_sha256="deadbeef",
    )
    dark_html = hero_mod.build_hero_html(data, mode="dark", art_path=art)
    assert "AGENT SECURITY &amp; FRONTIER LOOP" not in dark_html
    assert "FRONTIER ENGINEERING DIGEST · #80" in dark_html
    assert "2026-12-25" not in dark_html


def test_split_topics_aggregate_sub_topic_files(tmp_path: Path) -> None:
    """1.4 / 3.2 counts aggregate sibling sub-topic pages without counting their page chrome."""
    repo = _create_fixture_repo(tmp_path, issue=71)
    chrome = "## 目录\n\n1. x\n\n## 💬技术博客\n\n## 📍社交媒体\n"
    index = repo / "1.4 LLM合集-多模态" / "多模态.md"
    index.write_text(chrome, encoding="utf-8")
    (index.parent / "1.4.1 图像生成与编辑.md").write_text(_make_h2_doc(5) + chrome, encoding="utf-8")
    (index.parent / "1.4.2 视频生成.md").write_text(_make_h2_doc(7) + chrome, encoding="utf-8")
    agent_index = repo / "3.2 Agent" / "3.Agent.md"
    agent_index.write_text(chrome, encoding="utf-8")
    (agent_index.parent / "3.2.1 编程Agent.md").write_text(_make_h2_doc(4) + chrome, encoding="utf-8")

    metadata = mod.collect_repo_metadata(repo)

    assert metadata.topic_counts["1.4"] == 5 + 7
    assert metadata.topic_counts["3.2"] == 4
    assert metadata.topic_counts["1.3"] == 150


def test_total_entries_excludes_sub_page_chrome(tmp_path: Path) -> None:
    """The repository total must not count the repeated page chrome H2s on sub-topic pages."""
    repo = _create_fixture_repo(tmp_path, issue=71)
    chrome = "## 目录\n\n1. x\n\n## 💬技术博客\n\n## 📍社交媒体\n"
    index = repo / "1.4 LLM合集-多模态" / "多模态.md"
    index.write_text(chrome, encoding="utf-8")
    (index.parent / "1.4.1 图像生成与编辑.md").write_text(_make_h2_doc(5) + chrome, encoding="utf-8")
    (index.parent / "1.4.2 视频生成.md").write_text(_make_h2_doc(7) + chrome, encoding="utf-8")

    with_subpages = mod.collect_repo_metadata(repo).total_entries_raw
    (index.parent / "1.4.1 图像生成与编辑.md").unlink()
    (index.parent / "1.4.2 视频生成.md").unlink()
    without_subpages = mod.collect_repo_metadata(repo).total_entries_raw

    assert with_subpages - without_subpages == 5 + 7


def test_weekly_hero_markers_and_render_check() -> None:
    """Verify Plan W-A weekly hero extraction, WebP check, and README dual-mode <picture> sync."""
    repo_root = TOOLS_DIR.parent
    data = hero_mod.extract_weekly_hero_data(repo_root)
    assert data.issue >= 72
    assert len(data.tracks) == 4
    assert len(data.light_tags) == 4
    assert len(data.dark_tags) == 4
    assert not data.lead.endswith("（")

    check_res = hero_mod.check_weekly_hero(repo_root)
    assert check_res["passed"] is True, check_res["issues"]
    assert check_res["sizes_bytes"]["light"] <= hero_mod.MAX_WEBP_BYTES
    assert check_res["sizes_bytes"]["dark"] <= hero_mod.MAX_WEBP_BYTES

    meta = mod.collect_repo_metadata(repo_root)
    repl = mod.build_simple_replacements(meta)
    assert "weekly-latest-dark.webp" in repl["WEEKLY_HERO_ZH"]
    assert "weekly-latest-light.webp" in repl["WEEKLY_HERO_EN"]
    assert not mod.CJK_CHAR_PATTERN.search(repl["WEEKLY_HERO_EN"])
