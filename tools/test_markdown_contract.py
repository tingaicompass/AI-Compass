from __future__ import annotations

from tools import _markdown_contract as mc


def test_fence_state_machine_and_strip_fenced_blocks() -> None:
    md = (
        "# Title\n"
        "Outside 1\n"
        "```markdown\n"
        "## Fake H2 inside backtick fence\n"
        "~~~\n"
        "```\n"
        "Outside 2\n"
        "~~~~python\n"
        "# Fake H1 inside tilde fence\n"
        "~~~\n"
        "~~~~\n"
        "Outside 3\n"
    )
    stripped = mc.strip_fenced_code_blocks(md)
    assert "Outside 1" in stripped
    assert "Outside 2" in stripped
    assert "Outside 3" in stripped
    assert "Fake H2" not in stripped
    assert "Fake H1" not in stripped


def test_scan_document_heading_slugs_shares_counter_across_h1_to_h6() -> None:
    lines = [
        "# Overview",
        "## Overview",
        "### Overview",
        "```md",
        "## Overview",
        "```",
        "## 腾讯研究院推出《AI Coding 观察报告 2.0》",
        "### 腾讯研究院推出《AI Coding 观察报告 2.0》",
    ]
    scanned = mc.scan_document_heading_slugs(lines)
    assert [(lvl, slug) for _, lvl, _, slug in scanned] == [
        (1, "overview"),
        (2, "overview-1"),
        (3, "overview-2"),
        (2, "腾讯研究院推出ai-coding-观察报告-20"),
        (3, "腾讯研究院推出ai-coding-观察报告-20-1"),
    ]


def test_parse_github_repo_strict_scopes_and_rejections() -> None:
    # Valid root repos (including query/fragment and official github org repos)
    assert mc.parse_github_repo_strict("https://github.com/acme/project") == mc.GitHubRepoRef("acme/project", "root")
    assert mc.parse_github_repo_strict("https://github.com/acme/project.git") == mc.GitHubRepoRef("acme/project", "root")
    assert mc.parse_github_repo_strict("https://github.com/acme/project?tab=readme-ov-file") == mc.GitHubRepoRef("acme/project", "root")
    assert mc.parse_github_repo_strict("https://github.com/acme/project/releases/latest") == mc.GitHubRepoRef("acme/project", "root")
    assert mc.parse_github_repo_strict("https://github.com/github/spec-kit") == mc.GitHubRepoRef("github/spec-kit", "root")
    assert mc.parse_github_repo("https://github.com/acme/project") == "acme/project"

    # Subpath links must return scope="subpath" and NOT bind as root repo
    for subpath_url in (
        "https://github.com/PaddlePaddle/Research/blob/master/KG/ACL2021_GRAN/README.md",
        "https://github.com/PaddlePaddle/PaddleNLP/tree/develop/examples/demo",
        "https://github.com/acme/project/tags/v1.0.0",
        "https://github.com/acme/project/raw/main/README.md",
    ):
        ref = mc.parse_github_repo_strict(subpath_url)
        assert ref is not None and ref.scope == "subpath"
        assert mc.parse_github_repo(subpath_url) is None
        assert mc.parse_github_repo(subpath_url, allow_subpath=True) == ref.repo

    # Rejected non-project subpaths
    for rejected in (
        "https://github.com/howardpen9/awesome-ai-api-proxy/pull/470/files",
        "https://github.com/acme/project/issues/42",
        "https://github.com/acme/project/discussions/10",
        "https://github.com/acme/project/commit/abc1234",
        "https://github.com/acme/project/compare/v1...v2",
        "https://github.com/acme/project/actions/runs/99",
        "https://github.com/acme/project/wiki/Home",
    ):
        assert mc.parse_github_repo_strict(rejected) is None

    # Reserved owners & self-repo rejections
    for reserved in ("apps", "users", "blog", "issues", "pulls", "readme", "security", "site", "team", "enterprise", "customer-stories", "join", "new"):
        assert reserved in mc.GITHUB_RESERVED_OWNERS
        assert mc.parse_github_repo_strict(f"https://github.com/{reserved}/something") is None
    assert "github" in mc.GITHUB_RESERVED_OWNERS
    assert mc.parse_github_repo_strict("https://github.com/tingaicompass/AI-Compass") is None
    assert mc.parse_github_repo_strict("https://github.com/tingaicompass/ai-compass") is None


def test_balanced_parenthesis_link_and_url_extraction() -> None:
    line = "参见 [AI词条](https://en.wikipedia.org/wiki/Artificial_intelligence_(AI)) 与 (https://example.com/foo_(bar))"
    md_links = mc.extract_markdown_links(line)
    assert len(md_links) == 1
    assert md_links[0][0] == "AI词条"
    assert md_links[0][1] == "https://en.wikipedia.org/wiki/Artificial_intelligence_(AI)"

    bare = mc.extract_bare_urls("(https://example.com/foo_(bar))，说明")
    assert [u for u, _, _ in bare] == ["https://example.com/foo_(bar)"]


def test_safe_xin_prefixes_and_strict_stripping() -> None:
    assert len(mc.SAFE_XIN_PREFIXES) >= 82
    # Must NOT strip legitimate Chinese words
    for safe_title in (
        "新体验 – 全新对话工作台",
        "新开源模型评测基准",
        "新升级的语音合成引擎",
        "新特性解读指南",
        "新程Alpha – 认知模型",
        "新词雷达 – 新词监测工具",
        "新一代多模态模型",
        "新加坡开源实验室",
        "新质生产力分析平台",
    ):
        cleaned, changed = mc.strip_dirty_xin_prefix(safe_title)
        assert cleaned == safe_title
        assert changed is False

    # Must strip unequivocal dirty crawler badges
    for dirty, expected in (
        ("新GLM-5.1 – 智谱开源模型", "GLM-5.1 – 智谱开源模型"),
        ("新Open Code Review – 代码审查 CLI", "Open Code Review – 代码审查 CLI"),
        ("新星火X2-Flash – 科大讯飞模型", "星火X2-Flash – 科大讯飞模型"),
        ("新混元Image 3.0", "混元Image 3.0"),
        ("新2.0版发布", "2.0版发布"),
    ):
        cleaned, changed = mc.strip_dirty_xin_prefix(dirty)
        assert cleaned == expected
        assert changed is True


def test_is_editorial_or_non_project_h2() -> None:
    assert mc.is_editorial_or_non_project_h2("子专题与扩展入口", "12.AI游戏开发/AI游戏开发.md") is True
    assert mc.is_editorial_or_non_project_h2("任意导读标题", "12.AI游戏开发/AI游戏开发.md") is True
    assert mc.is_editorial_or_non_project_h2("什么是 Claude Skills？", "11.Skills/11.skills.md") is True
    assert mc.is_editorial_or_non_project_h2(
        "1.2 产品发布与行业动向",
        "2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md",
        "<!-- ai-compass:meta status=stale pushed=unknown stars=na checked=2026-12-30 -->\n",
    ) is True
    # Real project with body content must NOT be skipped
    assert mc.is_editorial_or_non_project_h2(
        "Godot Engine – 完全开源游戏引擎",
        "12.AI游戏开发/12.1 主流游戏引擎与3D基建.md",
        "https://github.com/godotengine/godot",
    ) is False
