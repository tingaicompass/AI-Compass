from __future__ import annotations

import json
import re
from pathlib import Path

from tools import apply_project_annotations as apa


def _setup_repo(tmp_path: Path, statuses: dict[str, str]) -> tuple[Path, Path]:
    topics_yaml = tmp_path / "content-meta" / "topics.yaml"
    topics_yaml.parent.mkdir(parents=True)
    topics_yaml.write_text(
        """
topics_catalog:
  - id: "3.2.1"
    title_zh: "编程Agent"
    title_en: "Coding Agents"
    repo_path: "3.2 Agent/3.2.1 编程Agent.md"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    md_path = tmp_path / "3.2 Agent" / "3.2.1 编程Agent.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(
        """# 3.2.1 编程Agent

Intro paragraph for coding agents.

## 目录

1. [Alpha Coder](#curated-2026-alpha) <!-- ai-compass-weekly-highlight-sync:route x.md::a -->
2. Beta Stale
3. [Gamma Archived](#github-issue-9) <!-- github-issue-resource: #9 -->
4. [Delta Dead](#weekly-item-50-delta) <!-- ai-compass-weekly-highlight-sync:route y.md::d -->
5. [External Related](../other/file.md#ext-1)（关联） <!-- github-issue-resource: related #1 -->

<a id="curated-2026-alpha"></a>
## Alpha Coder
<!-- github-issue-resource: #1 -->

Alpha body.

## Beta Stale

Beta body.

<!-- github-issue-resource: #9 -->
<a id="github-issue-9"></a>
## Gamma Archived

Gamma body.

<a id="weekly-item-50-delta"></a>
## Delta Dead

Delta body.

## 💬技术博客
""",
        encoding="utf-8",
    )
    projects = [
        {
            "id": "3.2.1::curated-2026-alpha",
            "title": "Alpha Coder",
            "topic_id": "3.2.1",
            "module_id": "3",
            "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
            "anchor": "curated-2026-alpha",
            "lifecycle": statuses["alpha"],
            "open_source": True,
            "has_image": True,
            "primary_url": "https://github.com/org/alpha-coder",
            "github_repo": "org/alpha-coder",
            "pushed_at": "2026-12-28",
            "stars": 1200,
            "summary": "面向大型代码库的开源智能编程代理，支持多文件重构与自动化测试闭环验证，开箱即用。",
            "checked_at": "2026-12-30",
        },
        {
            "id": "3.2.1::beta-stale",
            "title": "Beta Stale",
            "topic_id": "3.2.1",
            "module_id": "3",
            "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
            "anchor": "beta-stale",
            "lifecycle": statuses["beta"],
            "open_source": True,
            "has_image": False,
            "primary_url": "https://huggingface.co/org/beta-stale",
            "github_repo": None,
            "pushed_at": "2025-05-12",
            "stars": 42,
            "summary": "轻量代码补全模型 | 支持本地运行与快速微调。",
            "checked_at": "2026-12-30",
        },
        {
            "id": "3.2.1::github-issue-9",
            "title": "Gamma Archived",
            "topic_id": "3.2.1",
            "module_id": "3",
            "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
            "anchor": "github-issue-9",
            "lifecycle": statuses["gamma"],
            "open_source": False,
            "has_image": False,
            "primary_url": "https://arxiv.org/abs/2501.12345",
            "github_repo": None,
            "pushed_at": "2023-11-04",
            "stars": None,
            "summary": "研究早期终端编程智能体评测基准与沙箱执行策略。",
            "checked_at": "2026-12-30",
        },
        {
            "id": "3.2.1::weekly-item-50-delta",
            "title": "Delta Dead",
            "topic_id": "3.2.1",
            "module_id": "3",
            "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
            "anchor": "weekly-item-50-delta",
            "lifecycle": statuses["delta"],
            "open_source": False,
            "has_image": False,
            "primary_url": "https://example.com/delta",
            "github_repo": None,
            "pushed_at": None,
            "stars": None,
            "summary": "历史编程助手产品链接已失效。",
            "checked_at": "2026-12-30",
        },
    ]
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.write_text(
        json.dumps({"generated_at": "2026-12-30T15:00:00Z", "projects": projects}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return md_path, idx_path


def _extract_anchor_targets(text: str) -> set[str]:
    ids = set(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)["\']', text, re.I))
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*$", line)
        if m:
            ids.add(apa.github_heading_slug(m.group(1)))
    return ids


def test_apply_annotations_idempotent_and_preserves_anchors(tmp_path: Path) -> None:
    md_path, idx_path = _setup_repo(
        tmp_path,
        {"alpha": "active", "beta": "stale", "gamma": "archived", "delta": "dead"},
    )
    original_text = md_path.read_text(encoding="utf-8")

    # Dry-run does not mutate disk.
    dry = apa.apply_annotations(tmp_path, index_path=idx_path, dry_run=True)
    assert dry["updated_files"] == 1
    assert dry["badges_updated"] == 4
    assert dry["toc_links_upgraded"] == 1
    assert dry["topic_stats_updated"] == 1
    assert dry["top_picks_updated"] == 1
    assert md_path.read_text(encoding="utf-8") == original_text

    # First real run inserts meta comments, badges, status notes, clickable TOC, stats, top-picks.
    res1 = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res1["updated_files"] == 1
    text1 = md_path.read_text(encoding="utf-8")

    assert "<!-- ai-compass:meta status=active pushed=2026-12-28 stars=1200 checked=2026-12-30 -->" in text1
    assert "<!-- ai-compass:meta status=stale pushed=2025-05-12 stars=42 checked=2026-12-30 -->" in text1
    assert "<!-- ai-compass:meta status=archived pushed=2023-11-04 stars=na checked=2026-12-30 -->" in text1
    assert "<!-- ai-compass:meta status=dead pushed=unknown stars=na checked=2026-12-30 -->" in text1

    # Visible single-line badges match formatting rules.
    assert (
        "<!-- ai-compass:badge start -->\n"
        "> 🟢 **活跃** · 🔓 开源 · ⭐ 1.2k · 🕒 2026-12-28 · 🔗 [GitHub](https://github.com/org/alpha-coder)\n"
        "<!-- ai-compass:badge end -->"
    ) in text1
    assert (
        "> ⏳ **停更** · 🔓 开源 · ⭐ 42 · 🕒 2025-05-12 · 🔗 [Hugging Face](https://huggingface.co/org/beta-stale)"
        in text1
    )
    assert "> 📦 **已归档** · 🕒 2023-11-04 · 🔗 [arXiv](https://arxiv.org/abs/2501.12345)" in text1
    assert "> ⚠️ **已失效** · 🔗 [官网/文档](https://example.com/delta)" in text1

    # Preserved anchors and comments remain intact.
    assert "<!-- github-issue-resource: #1 -->" in text1
    assert "<!-- github-issue-resource: #9 -->" in text1
    assert '<a id="curated-2026-alpha"></a>' in text1
    assert '<a id="beta-stale"></a>' in text1
    assert '<a id="weekly-item-50-delta"></a>' in text1

    # Status callouts present for non-active items.
    assert "超过 1 年未更新（最近提交：2025-05）" in text1
    assert "项目已归档或超过 2 年未更新（最近提交：2023-11）" in text1
    assert "原始链接当前无法访问（404/失效，巡检日期：2026-12-30）" in text1

    # Topic stats bar placed before managed top-picks and ## 目录.
    expected_stats = (
        "> 📊 **专题健康度**：收录 **4** 项 · 🟢 活跃 **1** 项（25%）"
        " · 🔓 开源 **2** 项 · 🖼️ 活跃图文覆盖 **100%**"
        " · 🕒 巡检 **2026-12-30** · [🔍 交互式筛选全部项目](https://tingaicompass.github.io/AI-Compass/zh/explore/)"
    )
    assert expected_stats in text1
    assert text1.index("<!-- ai-compass:topic-stats start -->") < text1.index("<!-- ai-compass:top-picks start -->")
    assert text1.index("<!-- ai-compass:top-picks end -->") < text1.index("## 目录")

    # Managed top-picks matrix uses ### heading and only includes active entries.
    assert "<!-- ai-compass:top-picks start -->\n### ⚡ 核心选型速查矩阵" in text1
    assert "| [Alpha Coder](#curated-2026-alpha) | 开源 ⭐1.2k |" in text1
    assert "| [Beta Stale]" not in text1.split("<!-- ai-compass:top-picks end -->")[0]

    # TOC links upgraded, suffixes preserved before HTML comments, cross-file link kept, no extra H2s.
    assert "1. [Alpha Coder](#curated-2026-alpha) <!-- ai-compass-weekly-highlight-sync:route x.md::a -->" in text1
    assert "2. [Beta Stale](#beta-stale) [停更]" in text1
    assert "3. [Gamma Archived](#github-issue-9) [已归档] <!-- github-issue-resource: #9 -->" in text1
    assert "4. [Delta Dead](#weekly-item-50-delta) [已失效] <!-- ai-compass-weekly-highlight-sync:route y.md::d -->" in text1
    assert "5. [External Related](../other/file.md#ext-1)（关联）" in text1
    assert text1.count("\n## ") == original_text.count("\n## ")

    # Second run (and dry-run) is strictly idempotent.
    dry2 = apa.apply_annotations(tmp_path, index_path=idx_path, dry_run=True)
    assert dry2["updated_files"] == 0
    res2 = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res2["updated_files"] == 0
    assert md_path.read_text(encoding="utf-8") == text1


def test_revived_active_project_removes_status_note_and_toc_tag(tmp_path: Path) -> None:
    md_path, idx_path = _setup_repo(
        tmp_path,
        {"alpha": "active", "beta": "stale", "gamma": "active", "delta": "active"},
    )
    apa.apply_annotations(tmp_path, index_path=idx_path)
    assert "2. [Beta Stale](#beta-stale) [停更]" in md_path.read_text(encoding="utf-8")

    # Revive Beta Stale -> active.
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    for p in idx["projects"]:
        if p["title"] == "Beta Stale":
            p["lifecycle"] = "active"
            p["pushed_at"] = "2026-12-29"
    idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")

    res = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res["notes_removed"] == 1
    after = md_path.read_text(encoding="utf-8")
    assert "超过 1 年未更新" not in after
    assert "2. [Beta Stale](#beta-stale)\n" in after
    assert "<!-- ai-compass:meta status=active pushed=2026-12-29 stars=42 checked=2026-12-30 -->" in after
    assert "> 🟢 **活跃** · 🔓 开源 · ⭐ 42 · 🕒 2026-12-29" in after
    # Pipe inside Beta Stale summary is escaped cleanly inside top-picks table.
    assert r"\|" in after.split("<!-- ai-compass:top-picks end -->")[0]


def test_preserves_hand_curated_top_picks_matrix(tmp_path: Path) -> None:
    md_path = tmp_path / "1.3 LLM" / "1.LLM.md"
    md_path.parent.mkdir(parents=True)
    manual_matrix = (
        "### ⚡ 核心选型速查矩阵\n\n"
        "> 手工精校版，严禁覆写。\n\n"
        "| 典型场景 | 首选推荐 |\n"
        "| --- | --- |\n"
        "| 通用 | **Model A** |\n"
    )
    md_path.write_text(f"# LLM\n\nIntro.\n\n{manual_matrix}\n## 目录\n\n1. Model A\n\n## Model A\n\nBody.\n", encoding="utf-8")
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(
        json.dumps(
            {
                "projects": [
                    {
                        "id": "1.3::model-a",
                        "title": "Model A",
                        "topic_id": "1.3",
                        "module_id": "1",
                        "repo_path": "1.3 LLM/1.LLM.md",
                        "anchor": "model-a",
                        "lifecycle": "active",
                        "open_source": True,
                        "has_image": True,
                        "primary_url": "https://github.com/org/model-a",
                        "stars": 5000,
                        "pushed_at": "2026-12-29",
                        "summary": "通用大语言模型基座。",
                        "checked_at": "2026-12-30",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    res = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res["top_picks_preserved_manual"] == 1
    assert res["top_picks_updated"] == 0
    text = md_path.read_text(encoding="utf-8")
    assert manual_matrix in text
    assert "<!-- ai-compass:top-picks start -->" not in text
    assert text.index("<!-- ai-compass:topic-stats start -->") < text.index("### ⚡ 核心选型速查矩阵")


def test_generates_missing_toc_and_skips_empty_top_picks(tmp_path: Path) -> None:
    md_path = tmp_path / "0.AI导航" / "0.nav.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(
        "# 0.AI导航\n\n导航导语。\n\n## 工具甲\n\n说明甲。\n\n## 工具乙\n\n说明乙。\n\n## 交流群\n\n群聊。\n\n## 参考链接\n\n参考。\n",
        encoding="utf-8",
    )
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(
        json.dumps(
            {
                "projects": [
                    {
                        "id": "0::tool-a",
                        "title": "工具甲",
                        "topic_id": "0",
                        "module_id": "0",
                        "repo_path": "0.AI导航/0.nav.md",
                        "anchor": "tool-a",
                        "lifecycle": "stale",
                        "open_source": False,
                        "has_image": False,
                        "primary_url": "https://tool-a.example.com",
                        "stars": None,
                        "pushed_at": "2024-01-01",
                        "summary": "导航工具甲。",
                        "checked_at": "2026-12-30",
                    },
                    {
                        "id": "0::tool-b",
                        "title": "工具乙",
                        "topic_id": "0",
                        "module_id": "0",
                        "repo_path": "0.AI导航/0.nav.md",
                        "anchor": "tool-b",
                        "lifecycle": "archived",
                        "open_source": False,
                        "has_image": False,
                        "primary_url": "https://tool-b.example.com",
                        "stars": None,
                        "pushed_at": None,
                        "summary": "导航工具乙。",
                        "checked_at": "2026-12-30",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    res = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res["toc_generated_files"] == 1
    assert res["toc_missing_added"] == 2
    text = md_path.read_text(encoding="utf-8")
    assert "## 目录\n\n1. [工具甲](#tool-a) [停更]\n2. [工具乙](#tool-b) [已归档]" in text
    assert "交流群" not in text.split("## 目录")[1].split("## 工具甲")[0]
    assert "参考链接" not in text.split("## 目录")[1].split("## 工具甲")[0]
    # 0 active entries -> no empty top-picks matrix generated.
    assert "<!-- ai-compass:top-picks start -->" not in text
    assert "### ⚡ 核心选型速查矩阵" not in text
    # Second run strictly idempotent.
    assert apa.apply_annotations(tmp_path, index_path=idx_path)["updated_files"] == 0


def test_toc_backfill_dedup_and_colliding_anchor_safety(tmp_path: Path) -> None:
    file_a = tmp_path / "3.0 MCP" / "3.mcp.md"
    file_b = tmp_path / "3.2 Agent" / "3.2.1 coding.md"
    file_a.parent.mkdir(parents=True)
    file_b.parent.mkdir(parents=True)

    file_a.write_text(
        "# MCP\n\n## 目录\n\n"
        "1. 腾讯研究院推出《AI Coding 观察报告 2.0》\n"
        "2. 腾讯研究院推出《AI Coding 观察报告 2.0》\n"
        "3. [跨专题条目](../3.2%20Agent/3.2.1%20coding.md#unique-b)（关联）\n\n"
        "## 腾讯研究院推出《AI Coding 观察报告 2.0》\n\n报告正文。\n\n"
        "## 新增未入目录项目\n\n新增正文。\n\n"
        "## 赞赏\n\n感谢。\n",
        encoding="utf-8",
    )
    file_b.write_text(
        "# Coding\n\n## 目录\n\n"
        "1. 腾讯研究院推出《AI Coding 观察报告 2.0》\n"
        "2. [Unique B](#unique-b)\n\n"
        "## 腾讯研究院推出《AI Coding 观察报告 2.0》\n\n报告正文。\n\n"
        '<a id="unique-b"></a>\n'
        "## Unique B\n\nUnique body.\n",
        encoding="utf-8",
    )
    projects = [
        {
            "id": "3.0::ai-coding-2-0",
            "title": "腾讯研究院推出《AI Coding 观察报告 2.0》",
            "topic_id": "3.0",
            "module_id": "3",
            "repo_path": "3.0 MCP/3.mcp.md",
            "anchor": "ai-coding-2-0",
            "lifecycle": "active",
            "open_source": False,
            "has_image": False,
            "primary_url": "https://example.com/report-a",
            "stars": None,
            "pushed_at": "2026-12-01",
            "summary": "深度分析 AI Coding 从代码编写向规格定义迁移的核心趋势。",
            "checked_at": "2026-12-30",
        },
        {
            "id": "3.0::new-proj",
            "title": "新增未入目录项目",
            "topic_id": "3.0",
            "module_id": "3",
            "repo_path": "3.0 MCP/3.mcp.md",
            "anchor": "new-proj",
            "lifecycle": "active",
            "open_source": True,
            "has_image": True,
            "primary_url": "https://github.com/org/new-proj",
            "stars": 512,
            "pushed_at": "2026-12-20",
            "summary": "补充进目录的新开源项目。",
            "checked_at": "2026-12-30",
        },
        {
            "id": "3.2.1::ai-coding-2-0",
            "title": "腾讯研究院推出《AI Coding 观察报告 2.0》",
            "topic_id": "3.2.1",
            "module_id": "3",
            "repo_path": "3.2 Agent/3.2.1 coding.md",
            "anchor": "ai-coding-2-0",
            "lifecycle": "active",
            "open_source": False,
            "has_image": False,
            "primary_url": "https://example.com/report-b",
            "stars": None,
            "pushed_at": "2026-12-01",
            "summary": "深度分析 AI Coding 从代码编写向规格定义迁移的核心趋势。",
            "checked_at": "2026-12-30",
        },
        {
            "id": "3.2.1::unique-b",
            "title": "Unique B",
            "topic_id": "3.2.1",
            "module_id": "3",
            "repo_path": "3.2 Agent/3.2.1 coding.md",
            "anchor": "unique-b",
            "lifecycle": "active",
            "open_source": True,
            "has_image": True,
            "primary_url": "https://github.com/org/unique-b",
            "stars": 800,
            "pushed_at": "2026-12-25",
            "summary": "唯一锚点示例。",
            "checked_at": "2026-12-30",
        },
    ]
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(json.dumps({"projects": projects}, ensure_ascii=False), encoding="utf-8")

    res = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res["toc_duplicates_removed"] == 1
    assert res["toc_missing_added"] == 1

    text_a = file_a.read_text(encoding="utf-8")
    text_b = file_b.read_text(encoding="utf-8")

    # Colliding anchor must NOT be injected as <a id="ai-coding-2-0"></a> in either file.
    assert 'id="ai-coding-2-0"' not in text_a
    assert 'id="ai-coding-2-0"' not in text_b
    # Instead, TOC & top-picks fall back to clickable GitHub heading slug.
    expected_slug = "腾讯研究院推出ai-coding-观察报告-20"
    assert f"1. [腾讯研究院推出《AI Coding 观察报告 2.0》](#{expected_slug})" in text_a
    assert f"1. [腾讯研究院推出《AI Coding 观察报告 2.0》](#{expected_slug})" in text_b
    assert text_a.count("腾讯研究院推出《AI Coding 观察报告 2.0》](#") == 2  # top-picks + 1 TOC entry
    # Cross-file link preserved, missing project backfilled, footer excluded.
    assert "3. [跨专题条目](../3.2%20Agent/3.2.1%20coding.md#unique-b)（关联）" in text_a
    assert "4. [新增未入目录项目](#new-proj)" in text_a
    assert "赞赏" not in text_a.split("## 目录")[1].split("## 腾讯研究院")[0]
    # Stars < 1000 render as exact integer.
    assert "⭐ 512" in text_a

    # All internal #links in TOC and top-picks resolve cleanly to real <a id> or GitHub heading slug.
    for text in (text_a, text_b):
        targets = _extract_anchor_targets(text)
        for frag in re.findall(r"\]\(#([^)]+)\)", text):
            assert frag in targets, f"Broken internal anchor #{frag}"


def test_feature_opt_out_flags(tmp_path: Path) -> None:
    md_path, idx_path = _setup_repo(
        tmp_path,
        {"alpha": "active", "beta": "stale", "gamma": "archived", "delta": "dead"},
    )
    res = apa.apply_annotations(
        tmp_path,
        index_path=idx_path,
        include_badges=False,
        include_toc_links=False,
        include_topic_stats=False,
        include_top_picks=False,
    )
    assert res["updated_files"] == 1
    text = md_path.read_text(encoding="utf-8")
    assert "<!-- ai-compass:meta " in text
    assert "<!-- ai-compass:badge start -->" not in text
    assert "<!-- ai-compass:topic-stats start -->" not in text
    assert "<!-- ai-compass:top-picks start -->" not in text
    assert "2. Beta Stale [停更]" in text
    assert '<a id="beta-stale"></a>' not in text


def test_cli_flags_parsed() -> None:
    args = apa.parse_args(
        ["--dry-run", "--no-badges", "--no-toc-links", "--no-topic-stats", "--no-top-picks"]
    )
    assert args.dry_run is True
    assert args.no_badges is True
    assert args.no_toc_links is True
    assert args.no_topic_stats is True
    assert args.no_top_picks is True


def test_escaped_brackets_h1_toc_and_positioning_idempotency(tmp_path: Path) -> None:
    md_path = tmp_path / "4.AI 应用" / "4.app.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(
        "# AI 应用\n\n导语。\n\n## 目录\n\n"
        "1. 0.Learning Prompt\n"
        "2. FLUX.1 Krea [dev] – 文生图模型\n"
        "3. 分类总览\n\n"
        "# 0.Learning Prompt\n\n旧版 H1 正文。\n\n"
        "## FLUX.1 Krea [dev] – 文生图模型\n\n模型正文。\n\n"
        "## 分类总览\n\n分类说明。\n",
        encoding="utf-8",
    )
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(
        json.dumps(
            {
                "projects": [
                    {
                        "id": "4::flux-krea",
                        "title": "FLUX.1 Krea [dev] – 文生图模型",
                        "topic_id": "4",
                        "module_id": "4",
                        "repo_path": "4.AI 应用/4.app.md",
                        "anchor": "flux-1-krea-dev",
                        "lifecycle": "active",
                        "open_source": True,
                        "has_image": True,
                        "primary_url": "https://github.com/org/flux-krea",
                        "stars": 3200,
                        "pushed_at": "2026-12-20",
                        "summary": "FLUX.1 Krea [dev] 是一个专注于高写实审美与摄影级光影控制的开源文生图基础模型，适合创意设计工作流。",
                        "checked_at": "2026-12-30",
                    },
                    {
                        "id": "4::cat",
                        "title": "分类总览",
                        "topic_id": "4",
                        "module_id": "4",
                        "repo_path": "4.AI 应用/4.app.md",
                        "anchor": "cat-overview",
                        "lifecycle": "active",
                        "open_source": False,
                        "has_image": False,
                        "primary_url": "https://example.com/cat",
                        "stars": None,
                        "pushed_at": "2026-12-21",
                        "summary": "分类：分类总览",
                        "checked_at": "2026-12-30",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    res1 = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res1["updated_files"] == 1
    text1 = md_path.read_text(encoding="utf-8")
    assert "1. [0.Learning Prompt](#0learning-prompt)" in text1
    assert r"2. [FLUX.1 Krea \[dev\] – 文生图模型](#flux-1-krea-dev)" in text1
    # Redundant leading project name is stripped so positioning fits cleanly without ugly truncation.
    tp = text1.split("<!-- ai-compass:top-picks end -->")[0].split("<!-- ai-compass:top-picks start -->")[1]
    assert "专注于高写实审美与摄影级光影控制的开源文生图基础模型" in tp
    # Real project ranks ahead of category header.
    assert tp.index("FLUX.1 Krea") < tp.index("分类总览")
    # Strict idempotency even with escaped brackets in TOC label.
    res2 = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res2["updated_files"] == 0
    assert md_path.read_text(encoding="utf-8") == text1


def test_toc_dirty_xin_strip_dedup_whitelist_and_route_dup_count(tmp_path: Path) -> None:
    md_path = tmp_path / "1.3 LLM" / "1.xin.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(
        "# LLM\n\n导语。\n\n## 目录\n\n"
        "1. 新Claude Mythos – Anthropic推出的最新AI模型\n"
        "2. [Claude Mythos – Anthropic推出的最新AI模型](#claude-mythos) <!-- ai-compass-weekly-highlight-sync:route w70.md::c -->\n"
        "3. 新星火X2.5 – 科大讯飞旗舰模型\n"
        "4. 新程智能体 – 正规词保留\n"
        "5. 新词工坊 – 正规词保留\n\n"
        '<a id="claude-mythos"></a>\n'
        "## Claude Mythos – Anthropic推出的最新AI模型\n\n正文1。\n\n"
        "## 星火X2.5 – 科大讯飞旗舰模型\n\n正文2。\n\n"
        "## 新程智能体 – 正规词保留\n\n正文3。\n\n"
        "## 新词工坊 – 正规词保留\n\n正文4。\n",
        encoding="utf-8",
    )
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(
        json.dumps(
            {
                "projects": [
                    {
                        "id": "1.3::claude-mythos",
                        "title": "Claude Mythos – Anthropic推出的最新AI模型",
                        "topic_id": "1.3",
                        "module_id": "1",
                        "repo_path": "1.3 LLM/1.xin.md",
                        "anchor": "claude-mythos",
                        "lifecycle": "active",
                        "open_source": False,
                        "has_image": False,
                        "primary_url": "https://anthropic.com/mythos",
                        "stars": None,
                        "pushed_at": "2026-12-20",
                        "summary": "Anthropic 最新旗舰模型。",
                        "checked_at": "2026-12-30",
                    },
                    {
                        "id": "1.3::spark-x25",
                        "title": "星火X2.5 – 科大讯飞旗舰模型",
                        "topic_id": "1.3",
                        "module_id": "1",
                        "repo_path": "1.3 LLM/1.xin.md",
                        "anchor": "spark-x25",
                        "lifecycle": "active",
                        "open_source": False,
                        "has_image": False,
                        "primary_url": "https://xinghuo.xfyun.cn",
                        "stars": None,
                        "pushed_at": "2026-12-21",
                        "summary": "科大讯飞通用大模型。",
                        "checked_at": "2026-12-30",
                    },
                    {
                        "id": "1.3::xincheng",
                        "title": "新程智能体 – 正规词保留",
                        "topic_id": "1.3",
                        "module_id": "1",
                        "repo_path": "1.3 LLM/1.xin.md",
                        "anchor": "xincheng",
                        "lifecycle": "active",
                        "open_source": False,
                        "has_image": False,
                        "primary_url": "https://example.com/xincheng",
                        "stars": None,
                        "pushed_at": "2026-12-22",
                        "summary": "白名单新程保留前缀。",
                        "checked_at": "2026-12-30",
                    },
                    {
                        "id": "1.3::xinci",
                        "title": "新词工坊 – 正规词保留",
                        "topic_id": "1.3",
                        "module_id": "1",
                        "repo_path": "1.3 LLM/1.xin.md",
                        "anchor": "xinci",
                        "lifecycle": "active",
                        "open_source": False,
                        "has_image": False,
                        "primary_url": "https://example.com/xinci",
                        "stars": None,
                        "pushed_at": "2026-12-23",
                        "summary": "白名单新词保留前缀。",
                        "checked_at": "2026-12-30",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    res = apa.apply_annotations(tmp_path, index_path=idx_path)
    # Dropping the earlier plain-text duplicate in favor of the route-commented row must be counted.
    assert res["toc_duplicates_removed"] == 1
    assert res["toc_missing_added"] == 0
    text = md_path.read_text(encoding="utf-8")
    toc = text.split("## 目录")[1].split("## Claude Mythos")[0]
    assert toc.count("#claude-mythos") == 1
    assert "2. [Claude Mythos – Anthropic推出的最新AI模型](#claude-mythos) <!-- ai-compass-weekly-highlight-sync:route w70.md::c -->" in toc
    assert "新Claude Mythos" not in toc
    assert "3. [星火X2.5 – 科大讯飞旗舰模型](#spark-x25)" in toc
    assert "新星火" not in toc
    assert "4. [新程智能体 – 正规词保留](#xincheng)" in toc
    assert "5. [新词工坊 – 正规词保留](#xinci)" in toc
    assert apa.apply_annotations(tmp_path, index_path=idx_path)["updated_files"] == 0


def test_stale_status_reason_wording_distinction(tmp_path: Path) -> None:
    no_url = {
        "lifecycle": "stale",
        "status_reason": "no_url_found",
        "pushed_at": "2026-12-20",
        "stars": None,
        "open_source": False,
        "primary_url": "",
        "checked_at": "2026-12-30",
    }
    no_date = {
        "lifecycle": "stale",
        "status_reason": "site_alive_no_update_record",
        "pushed_at": None,
        "stars": None,
        "open_source": False,
        "primary_url": "https://example.com/alive",
        "checked_at": "2026-12-30",
    }
    old_repo = {
        "lifecycle": "stale",
        "status_reason": "github_stale_365_to_730d",
        "pushed_at": "2025-05-12",
        "stars": 120,
        "open_source": True,
        "primary_url": "https://github.com/org/old-repo",
        "checked_at": "2026-12-30",
    }

    assert "> ℹ️ **待核验** · 🕒 2026-12-20" in apa.format_badge_block(no_url)
    assert "> ℹ️ **维护状态**：当前条目暂缺可直达官网/仓库链接，待补充核验。" in (apa.format_status_note(no_url) or "")
    assert "超过 1 年未更新" not in (apa.format_status_note(no_url) or "")

    assert "> ⏳ **停更** · 🔗 [官网/文档](https://example.com/alive)" in apa.format_badge_block(no_date)
    assert "> ⏳ **维护状态**：官网可访问但暂未识别到近 1 年公开更新日期，技术选型时建议结合最新动态复核。" in (
        apa.format_status_note(no_date) or ""
    )
    assert "超过 1 年未更新" not in (apa.format_status_note(no_date) or "")

    assert "> ⏳ **停更** · 🔓 开源 · ⭐ 120 · 🕒 2025-05-12" in apa.format_badge_block(old_repo)
    assert "超过 1 年未更新（最近提交：2025-05）" in (apa.format_status_note(old_repo) or "")


def test_checked_at_frozen_when_no_semantic_change(tmp_path: Path) -> None:
    md_path, idx_path = _setup_repo(
        tmp_path,
        {"alpha": "active", "beta": "stale", "gamma": "archived", "delta": "dead"},
    )
    res1 = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res1["updated_files"] == 1
    first_text = md_path.read_text(encoding="utf-8")

    # Advance checked_at and generated_at ONLY without changing semantic status/stars/pushed_at
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    idx["generated_at"] = "2027-01-31T15:00:00Z"
    for p in idx["projects"]:
        p["checked_at"] = "2027-01-31"
    idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")

    res2 = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res2["updated_files"] == 0
    assert md_path.read_text(encoding="utf-8") == first_text


def test_unclosed_managed_top_block_fails_closed_and_cli_check_mode(tmp_path: Path) -> None:
    md_path, idx_path = _setup_repo(
        tmp_path,
        {"alpha": "active", "beta": "stale", "gamma": "archived", "delta": "dead"},
    )
    # --check returns exit code 1 before annotations are applied
    assert apa.main(["--repo-root", str(tmp_path), "--index", str(idx_path), "--check"]) == 1
    # After applying, --check returns exit code 0
    assert apa.main(["--repo-root", str(tmp_path), "--index", str(idx_path)]) == 0
    assert apa.main(["--repo-root", str(tmp_path), "--index", str(idx_path), "--check"]) == 0

    # Corrupt file by removing topic-stats end marker -> fail-closed ValueError
    broken = md_path.read_text(encoding="utf-8").replace("<!-- ai-compass:topic-stats end -->", "")
    md_path.write_text(broken, encoding="utf-8")
    try:
        apa.apply_annotations(tmp_path, index_path=idx_path)
        assert False, "expected ValueError on unclosed managed top block"
    except ValueError as exc:
        assert "Unclosed managed block" in str(exc)


def test_escape_trailing_backslash_paren_toc_balanced_summary_and_hf_dedup(tmp_path: Path) -> None:
    assert apa._escape_link_label("Foo\\") == "Foo\\\\"
    assert apa._escape_link_label("Foo [bar]\\") == r"Foo \[bar\]\\"

    # Top-picks positioning must never leave unclosed Chinese or ASCII parentheses
    for summary in (
        "Kimodo（Kinematic Motion Diffusion Model）是面向全身动作合成的高保真扩散基础模型，支持多模态控制。",
        "使用 Rust 语言从零构建的现代数据驱动开源游戏引擎（GitHub 5 万+ Star 社区生态，支持全平台）",
        "阿里巴巴通义团队开源的第三代旗舰大语言模型家族，同时发布稠密（Dense）与混合专家（MoE）架构。",
    ):
        pos = apa._distill_positioning({"title": "Demo", "summary": summary})
        assert pos.count("（") == pos.count("）"), f"Unclosed CJK paren in: {pos}"
        assert pos.count("(") == pos.count(")"), f"Unclosed ASCII paren in: {pos}"

    # Recent no-external-url active badge renders cleanly without status-note
    recent = {
        "lifecycle": "active",
        "status_reason": "recent_record_no_external_url",
        "pushed_at": "2026-12-20",
        "stars": None,
        "open_source": False,
        "primary_url": "",
        "checked_at": "2026-12-31",
    }
    assert "📝 **近期收录 · 待补外链**" in apa.format_badge_block(recent)
    assert apa.format_status_note(recent) is None

    # Shared H1-H6 slug counter + paren URL in TOC + hf_repo dedup in top-picks
    md_path = tmp_path / "1.3 LLM" / "1.shared.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(
        "# Demo\n\n## 目录\n\n"
        "1. [Wiki Entry](https://en.wikipedia.org/wiki/AI_(term))\n"
        "2. [Model One](#m1)\n"
        "3. [Model Two](#m2)\n\n"
        "### Overview\n\nSubheading.\n\n"
        "## Overview\n\nCollides with H3 Overview.\n\n"
        '<a id="m1"></a>\n'
        "## Model One\n\nDesc one.\n\n"
        '<a id="m2"></a>\n'
        "## Model Two\n\nDesc two.\n",
        encoding="utf-8",
    )
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(
        json.dumps(
            {
                "projects": [
                    {
                        "id": "1.3::overview-1",
                        "title": "Overview",
                        "topic_id": "1.3",
                        "module_id": "1",
                        "repo_path": "1.3 LLM/1.shared.md",
                        "anchor": "overview-1",
                        "lifecycle": "active",
                        "open_source": False,
                        "has_image": False,
                        "primary_url": "https://example.com/overview",
                        "stars": None,
                        "pushed_at": "2026-12-20",
                        "summary": "Shared H1-H6 slug collision verification section.",
                        "checked_at": "2026-12-31",
                    },
                    {
                        "id": "1.3::m1",
                        "title": "Model One",
                        "topic_id": "1.3",
                        "module_id": "1",
                        "repo_path": "1.3 LLM/1.shared.md",
                        "anchor": "m1",
                        "lifecycle": "active",
                        "open_source": True,
                        "has_image": True,
                        "primary_url": "https://huggingface.co/acme/shared-hf",
                        "github_repo": None,
                        "hf_repo": "acme/shared-hf",
                        "stars": None,
                        "pushed_at": "2026-12-25",
                        "summary": "First model pointing to shared HF repo.",
                        "checked_at": "2026-12-31",
                    },
                    {
                        "id": "1.3::m2",
                        "title": "Model Two",
                        "topic_id": "1.3",
                        "module_id": "1",
                        "repo_path": "1.3 LLM/1.shared.md",
                        "anchor": "m2",
                        "lifecycle": "active",
                        "open_source": True,
                        "has_image": True,
                        "primary_url": "https://huggingface.co/acme/shared-hf",
                        "github_repo": None,
                        "hf_repo": "acme/shared-hf",
                        "stars": None,
                        "pushed_at": "2026-12-24",
                        "summary": "Second model pointing to same HF repo.",
                        "checked_at": "2026-12-31",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    apa.apply_annotations(tmp_path, index_path=idx_path)
    out = md_path.read_text(encoding="utf-8")
    # External paren URL in TOC preserved intact
    assert "1. [Wiki Entry](https://en.wikipedia.org/wiki/AI_(term))" in out
    # H2 Overview gets slug overview-1 because H3 Overview already claimed overview
    assert "[Overview](#overview-1)" in out
    # hf_repo dedup keeps only one of Model One / Model Two in top-picks
    tp = out.split("<!-- ai-compass:top-picks start -->")[1].split("<!-- ai-compass:top-picks end -->")[0]
    assert ("Model One" in tp) != ("Model Two" in tp)
