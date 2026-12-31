from __future__ import annotations

import datetime as dt
import json
import socket
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from tools import audit_projects_health as aph


def _write_fixture_repo(tmp_path: Path) -> Path:
    topics_yaml = tmp_path / "content-meta" / "topics.yaml"
    topics_yaml.parent.mkdir(parents=True)
    topics_yaml.write_text(
        """
schema_version: "1.0"
topics_catalog:
  - id: "3.2"
    slug: "ai-agents"
    title_zh: "Agent"
    title_en: "AI Agents"
    repo_path: "3.2 Agent/3.Agent.md"
    status: "active"
    subtopics:
      - id: "3.2.1"
        slug: "coding-agents"
        repo_path: "3.2 Agent/3.2.1 编程Agent.md"
  - id: "9.interview"
    slug: "ai-interview"
    title_zh: "AI 面试"
    title_en: "AI Interviews"
    repo_path: "9.面试/面试.md"
    status: "reference"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "3.2 Agent").mkdir(parents=True)
    (tmp_path / "3.2 Agent" / "3.Agent.md").write_text(
        "# 3.2 Agent\n\n## 目录\n\n## 💬技术博客\n\n## 📍社交媒体\n",
        encoding="utf-8",
    )
    (tmp_path / "3.2 Agent" / "3.2.1 编程Agent.md").write_text(
        """# 3.2.1 编程Agent

## 目录

1. [Alpha Coder](#curated-2026-alpha)
2. [Beta Model](#weekly-item-70-item-beta)
3. [Gamma Cloud](#github-issue-42)

<a id="curated-2026-alpha"></a>
## Alpha Coder

Alpha Coder is an open-source terminal coding agent.

[GitHub](https://github.com/acme/alpha-coder)

```markdown
## Fake Heading Inside Fence
```

<!-- ai-compass-weekly-highlight-sync:route weekly_report_20261210_090000.md::item-beta -->
<a id="weekly-item-70-item-beta"></a>
------------------------------------------------------------

## Beta Model

> 周报归档：第 70 期 · 条目 item-beta · 2026-12-10 · [回看原周报](../weeklyHighlights/70.md)
> 原始周报文件：`weekly_report_20261210_090000.md`

Beta Model is a fast open-weight coding model on HuggingFace.

[HuggingFace](https://huggingface.co/acme/beta-model)

![demo](https://example.com/beta-preview.png)

<!-- github-issue-resource: #42 -->
<a id="github-issue-42"></a>

## Gamma Cloud

Gamma Cloud is a hosted AI IDE product.

[官网](https://gamma.example.com/) · [收录申请 #42](https://github.com/tingaicompass/AI-Compass/issues/42)

## 💬技术博客

## 📍社交媒体
""",
        encoding="utf-8",
    )
    # Excluded directory should never be scanned.
    (tmp_path / "9.面试").mkdir(parents=True)
    (tmp_path / "9.面试" / "面试.md").write_text("## 面试题\n\n[官网](https://interview.example.com)\n", encoding="utf-8")
    (tmp_path / "11.blog").mkdir(parents=True)
    (tmp_path / "11.blog" / "post.md").write_text("## 博客文章\n\n[官网](https://blog.example.com)\n", encoding="utf-8")
    return tmp_path


def test_discover_and_parse_excludes_non_project_dirs_and_fences(tmp_path: Path) -> None:
    repo = _write_fixture_repo(tmp_path)
    topics = aph.discover_core_topics(repo)
    assert [t.topic_id for t in topics] == ["3.2", "3.2.1"]

    sections = aph.parse_topic_sections(topics[1], repo)
    assert [s.title for s in sections] == ["Alpha Coder", "Beta Model", "Gamma Cloud"]
    assert sections[0].anchor == "curated-2026-alpha"
    assert sections[0].github_repo == "acme/alpha-coder"
    assert sections[0].open_source is True
    assert sections[0].has_image is False

    assert sections[1].hf_repo == "acme/beta-model"
    assert sections[1].source_channel == "weekly"
    assert sections[1].recorded_date == "2026-12-10"
    assert sections[1].has_image is True
    assert sections[1].image_url == "https://example.com/beta-preview.png"

    assert sections[2].github_repo is None
    assert sections[2].open_source is False
    assert sections[2].source_channel == "issue"
    assert sections[2].primary_url == "https://gamma.example.com/"


def test_probe_github_lifecycle_thresholds_and_rate_limit(tmp_path: Path) -> None:
    today = dt.date(2026, 12, 30)
    cache = aph.AuditCache(tmp_path / ".audit-cache")

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        if "active-repo" in url:
            body = json.dumps(
                {
                    "full_name": "acme/active-repo",
                    "stargazers_count": 2500,
                    "pushed_at": "2026-12-20T00:00:00Z",
                    "archived": False,
                    "license": {"spdx_id": "MIT"},
                }
            ).encode()
            return 200, {}, body
        if "stale-repo" in url:
            body = json.dumps(
                {
                    "full_name": "acme/stale-repo",
                    "stargazers_count": 120,
                    "pushed_at": "2025-06-01T00:00:00Z",
                    "archived": False,
                }
            ).encode()
            return 200, {}, body
        if "archived-repo" in url:
            body = json.dumps(
                {
                    "full_name": "acme/archived-repo",
                    "stargazers_count": 500,
                    "pushed_at": "2026-10-01T00:00:00Z",
                    "archived": True,
                }
            ).encode()
            return 200, {}, body
        if "old-repo" in url:
            body = json.dumps(
                {
                    "full_name": "acme/old-repo",
                    "stargazers_count": 88,
                    "pushed_at": "2024-01-01T00:00:00Z",
                    "archived": False,
                }
            ).encode()
            return 200, {}, body
        if "dead-repo" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]
        if "limited-repo" in url:
            return 403, {"x-ratelimit-remaining": "0"}, b""
        raise AssertionError(f"unexpected url: {url}")

    r_active = aph.probe_github_repo("acme/active-repo", None, today, cache=cache, http_fn=fake_http)
    assert r_active.lifecycle == "active"
    assert r_active.stars == 2500
    assert r_active.license_id == "MIT"

    r_stale = aph.probe_github_repo("acme/stale-repo", None, today, cache=cache, http_fn=fake_http)
    assert r_stale.lifecycle == "stale"

    r_arch = aph.probe_github_repo("acme/archived-repo", None, today, cache=cache, http_fn=fake_http)
    assert r_arch.lifecycle == "archived"
    assert r_arch.archived is True

    r_old = aph.probe_github_repo("acme/old-repo", None, today, cache=cache, http_fn=fake_http)
    assert r_old.lifecycle == "archived"
    assert r_old.status_reason == "github_inactive_over_730d"

    r_dead = aph.probe_github_repo("acme/dead-repo", None, today, cache=cache, http_fn=fake_http)
    assert r_dead.lifecycle == "dead"

    r_lim_recent = aph.probe_github_repo("acme/limited-repo", "2026-12-01", today, cache=cache, http_fn=fake_http)
    assert r_lim_recent.lifecycle == "active"
    assert "unavailable" in r_lim_recent.status_reason

    r_lim_old = aph.probe_github_repo("acme/limited-repo", None, today, cache=cache, http_fn=fake_http)
    assert r_lim_old.lifecycle == "stale"
    assert r_lim_old.lifecycle != "dead"


def test_probe_hf_and_website_and_offline_cache(tmp_path: Path) -> None:
    today = dt.date(2026, 12, 30)
    cache = aph.AuditCache(tmp_path / ".audit-cache")

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        if "huggingface.co/api/models/acme/live" in url:
            return 200, {}, json.dumps({"id": "acme/live", "lastModified": "2026-11-15T00:00:00Z"}).encode()
        if "huggingface.co/api/models/acme/gone" in url:
            return 404, {}, b""
        if url == "https://bot.example.com/":
            return 403, {}, b""
        if url == "https://dead.example.com/":
            return 404, {}, b""
        if url == "https://dns.example.com/":
            raise urllib.error.URLError(socket.gaierror("name not resolved"))
        if url == "https://spa.example.com/":
            return (404, {}, b"") if kwargs.get("method") == "HEAD" else (200, {}, b"<html></html>")
        raise AssertionError(f"unexpected url: {url}")

    assert aph.probe_hf_repo("acme/live", "models", None, today, cache=cache, http_fn=fake_http).lifecycle == "active"
    assert aph.probe_hf_repo("acme/gone", "models", None, today, cache=cache, http_fn=fake_http).lifecycle == "dead"

    # Anti-bot 403 should NOT be flagged dead.
    bot_res = aph.probe_website("https://bot.example.com/", "2026-10-01", today, cache=cache, http_fn=fake_http)
    assert bot_res.lifecycle == "active"
    assert bot_res.status_reason == "site_anti_bot_recent_record"

    assert aph.probe_website("https://dead.example.com/", None, today, cache=cache, http_fn=fake_http).lifecycle == "dead"
    assert aph.probe_website("https://dns.example.com/", None, today, cache=cache, http_fn=fake_http).lifecycle == "dead"
    assert aph.probe_website("https://spa.example.com/", "2026-11-01", today, cache=cache, http_fn=fake_http).lifecycle == "active"

    # Save and reload cache in --offline-cache mode with zero network calls.
    cache.save()
    reloaded = aph.AuditCache(tmp_path / ".audit-cache")

    def boom_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        raise AssertionError("network must not be called in offline mode")

    cached_hf = aph.probe_hf_repo("acme/live", "models", None, today, cache=reloaded, offline_cache=True, http_fn=boom_http)
    assert cached_hf.lifecycle == "active"
    uncached = aph.probe_github_repo("acme/uncached", None, today, cache=reloaded, offline_cache=True, http_fn=boom_http)
    assert uncached.lifecycle == "stale"


def test_run_audit_writes_schema_and_report(tmp_path: Path) -> None:
    repo = _write_fixture_repo(tmp_path)

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        if "api.github.com/repos/acme/alpha-coder" in url:
            return 200, {}, json.dumps(
                {
                    "full_name": "acme/alpha-coder",
                    "stargazers_count": 321,
                    "pushed_at": "2026-12-28T00:00:00Z",
                    "archived": False,
                    "license": {"spdx_id": "Apache-2.0"},
                }
            ).encode()
        if "huggingface.co/api/models/acme/beta-model" in url:
            return 200, {}, json.dumps({"id": "acme/beta-model", "lastModified": "2026-12-10T00:00:00Z"}).encode()
        if url == "https://gamma.example.com/":
            return 404, {}, b""
        raise AssertionError(f"unexpected url: {url}")

    data = aph.run_audit(repo_root=repo, today=dt.date(2026, 12, 30), workers=2, http_fn=fake_http)
    assert data["schema_version"] == 1
    assert data["scope_files"] == 2
    assert data["summary"]["total"] == 3
    assert data["summary"]["active"] == 2
    assert data["summary"]["dead"] == 1
    assert data["summary"]["with_image"] == 1
    assert data["summary"]["open_source"] == 2

    index_file = repo / "content-meta" / "projects_index.json"
    report_file = repo / "docs" / "dead-links-audit.md"
    assert index_file.is_file()
    assert report_file.is_file()
    report_text = report_file.read_text(encoding="utf-8")
    assert "Gamma Cloud" in report_text
    assert "site_http_404" in report_text
    assert (repo / ".audit-cache" / "github.json").is_file()


def test_is_badge_or_noise_image() -> None:
    assert aph.is_badge_or_noise_image("https://img.shields.io/badge/license-MIT-blue.svg") is True
    assert aph.is_badge_or_noise_image("https://api.star-history.com/svg?repos=a/b") is True
    assert aph.is_badge_or_noise_image("https://example.com/assets/icon-badge.svg", "badge") is True
    assert aph.is_badge_or_noise_image("https://raw.githubusercontent.com/a/b/main/docs/hero.png", "Hero") is False


def test_extract_links_handles_fullwidth_punctuation_and_bad_netloc() -> None:
    body = "体验地址：https://www.example.com：https://backup.example.com/demo，详见[说明](https://[invalid)"
    primary, gh, hf, _, oss = aph._extract_links_and_repos(body)
    assert primary == "https://www.example.com"
    assert gh is None
    assert hf is None
    assert oss is False


def test_sanitize_request_url_handles_non_ascii() -> None:
    raw = "https://example.com/图片/预览.png?q=测试&x=1×2"
    sanitized = aph._sanitize_request_url(raw)
    assert sanitized.isascii()
    assert "%E5%9B%BE%E7%89%87" in sanitized
    assert "x=1%C3%972" in sanitized


def test_extract_links_skips_low_priority_community_and_footer_links() -> None:
    body = """项目介绍内容。

* GitHub 仓库：https://github.com/acme/real-project
* [社区讨论](https://t.zsxq.com/xe6tt)
* [作者主页](https://blog.csdn.net/sinat_39620217/article/details/12345)
* [头条主页](https://www.toutiao.com/c/user/token/abc123/)
* [仓库说明](https://github.com/tingaicompass/ai-compass/blob/main/README.md)
"""
    primary, gh, hf, _, oss = aph._extract_links_and_repos(body)
    assert primary == "https://github.com/acme/real-project"
    assert gh == "acme/real-project"
    assert hf is None
    assert oss is True

    # Even when community link is a Markdown link before a bare official URL, official wins.
    body_bare_official = """[加入社区](https://t.zsxq.com/xe6tt)

官网：https://official.example.com/
"""
    primary2, _, _, _, _ = aph._extract_links_and_repos(body_bare_official)
    assert primary2 == "https://official.example.com/"

    # Footer starting at back-to-README marker is stripped before extraction.
    body_with_footer = """说明文字

* 官网：https://tool.example.com/

------------------------------------------------------------

**[⬆ 返回README目录](../README.md#目录)**

* [知识星球](https://t.zsxq.com/xe6tt)
* [优惠说明](https://github.com/tingaicompass/AI-Compass/blob/main/picture/minor/KnowledgePlanet.md)
"""
    primary3, _, _, _, _ = aph._extract_links_and_repos(body_with_footer)
    assert primary3 == "https://tool.example.com/"


def test_extract_links_falls_back_to_community_only_when_no_other_candidate() -> None:
    only_community = "[社区](https://t.zsxq.com/only-link)"
    primary, gh, hf, _, oss = aph._extract_links_and_repos(only_community)
    assert primary == "https://t.zsxq.com/only-link"
    assert gh is None
    assert hf is None
    assert oss is False

    # Self-repo links stay excluded even when alone.
    only_self = "[说明](https://github.com/tingaicompass/ai-compass/blob/main/picture/minor/KnowledgePlanet.md)"
    primary_self, gh_self, _, _, oss_self = aph._extract_links_and_repos(only_self)
    assert primary_self == ""
    assert gh_self is None
    assert oss_self is False


def test_is_low_priority_url() -> None:
    assert aph.is_low_priority_url("https://t.zsxq.com/xe6tt") is True
    assert aph.is_low_priority_url("https://blog.csdn.net/sinat_39620217/article/details/1") is True
    assert aph.is_low_priority_url("https://www.toutiao.com/c/user/token/xyz/") is True
    assert aph.is_low_priority_url("https://github.com/tingaicompass/AI-Compass") is True
    assert aph.is_low_priority_url("https://github.com/acme/project") is False
    assert aph.is_low_priority_url("https://huggingface.co/acme/model") is False


def test_extract_source_date_and_summary_ignore_managed_blocks() -> None:
    body = """<!-- ai-compass:meta status=stale pushed=unknown stars=na checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> ⏳ **停更** · 🌐 官方/文档 · 🕒 2026-12-30 · 🔗 [官网/文档](https://example.com/)
<!-- ai-compass:badge end -->
<!-- ai-compass:status-note start -->
> ⏳ **维护状态**：超过 1 年未更新（巡检日期：2026-12-30）。
<!-- ai-compass:status-note end -->

面向开发者的无日期老项目说明。
官网：https://example.com/
"""
    channel, rec_date = aph._extract_source_and_date("", body, "old-tool")
    assert channel == "curated"
    assert rec_date is None
    summary = aph._extract_summary(body)
    assert "停更" not in summary
    assert "面向开发者的无日期老项目说明" in summary


def test_parse_sections_terminates_at_embedded_h1_and_emits_legacy_h1_audit(tmp_path: Path) -> None:
    topics_yaml = tmp_path / "content-meta" / "topics.yaml"
    topics_yaml.parent.mkdir(parents=True)
    topics_yaml.write_text(
        'topics_catalog:\n  - id: "1.3"\n    title_zh: "语言模型"\n    title_en: "LLMs"\n    repo_path: "1.3 LLM/1.llm.md"\n',
        encoding="utf-8",
    )
    md = tmp_path / "1.3 LLM" / "1.llm.md"
    md.parent.mkdir(parents=True)
    md.write_text(
        "# 1.3 语言模型\n\n"
        '<a id="seed-oss"></a>\n'
        "## Seed-OSS – 字节开源大模型\n\n"
        "字节开源推理模型。\n"
        "* 开源项目：https://github.com/ByteDance-Seed/seed-oss\n\n"
        "# 1.DeepSeek-R1\n\n"
        "被内嵌为 H1 的经典项目。\n"
        "[DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1)\n"
        "![r1](https://example.com/r1.png)\n\n"
        '<a id="recapo"></a>\n'
        "## Recapo.ai\n\n"
        "* 项目官网：https://recapo.example.com/\n\n"
        "# 2.Whisper\n\n"
        "[Whisper](https://github.com/openai/whisper)\n",
        encoding="utf-8",
    )
    topics = aph.discover_core_topics(tmp_path)
    sections = aph.parse_topic_sections(topics[0], tmp_path)
    assert [s.title for s in sections] == ["Seed-OSS – 字节开源大模型", "Recapo.ai"]
    assert sections[0].github_repo == "ByteDance-Seed/seed-oss"
    assert sections[0].has_image is False  # must NOT swallow DeepSeek-R1 image
    assert sections[1].github_repo is None  # must NOT swallow Whisper repo
    assert sections[1].open_source is False
    assert sections[1].primary_url == "https://recapo.example.com/"

    h1_entries = aph.collect_legacy_h1_entries(topics, tmp_path)
    assert [e.title for e in h1_entries] == ["1.DeepSeek-R1", "2.Whisper"]
    assert h1_entries[0].github_repo == "deepseek-ai/DeepSeek-R1"
    report = aph.render_legacy_h1_audit(h1_entries, "2026-12-31T00:00:00Z")
    assert "1.DeepSeek-R1" in report
    assert "2.Whisper" in report


def test_generic_collection_pr_and_subpath_repo_binding_guard() -> None:
    # PR link must NOT mark closed-source gateway as open-source
    body_pr = (
        "属闭源商业服务。\n"
        "* 项目官网：https://tokenlynk.online/\n"
        "* 价表读取示例 PR：https://github.com/howardpen9/awesome-ai-api-proxy/pull/470/files\n"
    )
    url, gh, hf, _, oss = aph._extract_links_and_repos(body_pr, title="飞梁API（TokenLynk）")
    assert url == "https://tokenlynk.online/"
    assert gh is None
    assert hf is None
    assert oss is False

    # Subpath (/blob/ /tree/ /tags/) must NOT inherit parent-repo github_repo & stars
    body_subpath = "- [GRAN](https://github.com/PaddlePaddle/Research/blob/master/KG/ACL2021_GRAN/README.md)\n"
    url_sp, gh_sp, _, _, oss_sp = aph._extract_links_and_repos(body_subpath, title="GRAN 算法")
    assert url_sp.endswith("/README.md")
    assert gh_sp is None
    assert oss_sp is True

    # Generic / collection titles must NEVER bind a single repo
    for generic_title in ("优秀开源资源", "参考链接", "开源项目精选第 2 期 – 热门项目", "更多rag评估", "腾讯"):
        body_col = "- [Super](https://github.com/obra/superpowers)\n- [Skills](https://github.com/anthropics/skills)\n"
        _, gh_c, _, _, oss_c = aph._extract_links_and_repos(body_col, title=generic_title)
        assert gh_c is None
        assert oss_c is False

    # Paren URL preserved & has_alt_oss checks hostname (not path substring)
    body_paren = (
        "参见 [Wiki](https://en.wikipedia.org/wiki/Artificial_intelligence_(AI)) "
        "与 https://example.com/mirror/gitlab.com/not-oss\n"
    )
    url_p, gh_p, _, _, oss_p = aph._extract_links_and_repos(body_paren, title="Wiki Entry")
    assert url_p == "https://en.wikipedia.org/wiki/Artificial_intelligence_(AI)"
    assert gh_p is None
    assert oss_p is False


def test_pre_context_uncapped_final_anchor_dedup_and_site_og_preserved(tmp_path: Path) -> None:
    md = tmp_path / "1.1 Prompt" / "1.1.md"
    md.parent.mkdir(parents=True)
    # 12 comment lines above H2 (exceeds old 8-line cap) + colliding anchor names + site_og in cover + fenced image
    pre_comments = "\n".join(
        f"<!-- ai-compass-weekly-highlight-sync:route weekly_report_2026120{i}.md::item-{i} -->"
        for i in range(1, 10)
    )
    md.write_text(
        "# Prompt\n\n"
        '<a id="dup-2"></a>\n'
        "## First\n\nBody.\n\n"
        '<a id="dup"></a>\n'
        "## Second\n\nBody.\n\n"
        f"{pre_comments}\n"
        '<a id="dup"></a>\n'
        "## Third\n"
        "<!-- ai-compass:cover start -->\n"
        '<p align="center"><img src="https://cdn.example.com/og-card.png" alt="Third" /></p>\n'
        "<!-- ai-compass:cover end -->\n"
        "```markdown\n"
        "![fake](https://evil.example.com/fenced.png)\n"
        "核验日期：2026-12-31\n"
        "```\n"
        "Body.\n",
        encoding="utf-8",
    )
    topic = aph.TopicSpec("1.1", "1", "M", "M", "T", "T", "1.1 Prompt/1.1.md")
    secs = aph.parse_topic_sections(topic, tmp_path)
    # Anchors must be strictly unique even when "dup-2" already existed before duplicate "dup"
    assert len({s.anchor for s in secs}) == 3
    assert secs[2].anchor == "dup-3"
    assert "weekly_report_20261201.md" in secs[2].pre_context
    assert secs[2].image_source == "site_og"
    assert secs[2].image_url == "https://cdn.example.com/og-card.png"
    assert secs[2].recorded_date == "2026-12-01"


def test_head_405_get_404_dead_anti_bot_cache_and_recent_no_url_d2a(tmp_path: Path) -> None:
    today = dt.date(2026, 12, 31)
    cache = aph.AuditCache(tmp_path / ".audit-cache")

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        method = kwargs.get("method", "GET")
        if url == "https://dead405.example.com/":
            return (405, {}, b"") if method == "HEAD" else (404, {}, b"")
        if url == "https://antibot.example.com/":
            return 403, {}, b""
        if "api.github.com/repos/oldorg/oldname" in url:
            return 200, {}, json.dumps(
                {
                    "full_name": "neworg/newname",
                    "stargazers_count": 777,
                    "pushed_at": "2026-12-20T00:00:00Z",
                    "archived": False,
                }
            ).encode()
        raise AssertionError(f"unexpected url: {url}")

    # HEAD=405 + GET=404 must be classified as dead
    res_dead = aph.probe_website("https://dead405.example.com/", "2026-12-01", today, cache=cache, http_fn=fake_http)
    assert res_dead.lifecycle == "dead"
    assert res_dead.status_reason == "site_http_404"

    # site_anti_bot must survive cache reuse without degrading to site_alive
    res_bot1 = aph.probe_website("https://antibot.example.com/", "2026-12-01", today, cache=cache, http_fn=fake_http)
    assert res_bot1.status_reason == "site_anti_bot_recent_record"
    res_bot2 = aph.probe_website("https://antibot.example.com/", "2026-12-01", today, cache=cache, http_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should hit cache")))
    assert res_bot2.status_reason == "site_anti_bot_recent_record"

    # Repo rename writes canonical_repo to cache too
    r_ren = aph.probe_github_repo("oldorg/oldname", None, today, cache=cache, http_fn=fake_http)
    assert r_ren.canonical_repo == "neworg/newname"
    r_canon = aph.probe_github_repo("neworg/newname", None, today, cache=cache, offline_cache=True)
    assert r_canon.stars == 777

    # D2-A: No external URL + recent recorded date (<=365d) -> active + recent_record_no_external_url
    r_recent_no_url = aph.probe_website("", "2026-11-15", today, cache=cache)
    assert r_recent_no_url.lifecycle == "active"
    assert r_recent_no_url.status_reason == "recent_record_no_external_url"
    r_old_no_url = aph.probe_website("", None, today, cache=cache)
    assert r_old_no_url.lifecycle == "stale"
    assert r_old_no_url.status_reason == "no_url_found"


def test_incremental_merge_overwrite_and_rate_limit_breaker(tmp_path: Path) -> None:
    repo = _write_fixture_repo(tmp_path)
    # Add a second populated topic
    (repo / "0.AI导航").mkdir(parents=True)
    (repo / "0.AI导航" / "0.nav.md").write_text(
        "# 0.AI导航\n\n<a id=\"nav-a\"></a>\n## Nav Tool\n\n* 项目官网：https://nav.example.com/\n* 核验日期：2026-12-20\n",
        encoding="utf-8",
    )

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        if "alpha-coder" in url:
            return 200, {}, json.dumps({"full_name": "acme/alpha-coder", "stargazers_count": 100, "pushed_at": "2026-12-20T00:00:00Z", "archived": False}).encode()
        if "beta-model" in url:
            return 200, {}, json.dumps({"id": "acme/beta-model", "lastModified": "2026-12-10T00:00:00Z"}).encode()
        return 200, {}, b"<html>ok</html>"

    full = aph.run_audit(repo_root=repo, today=dt.date(2026, 12, 31), workers=1, http_fn=fake_http)
    assert full["summary"]["total"] == 4

    # Partial --topic run merges incrementally by default (keeps other topics intact!)
    partial = aph.run_audit(repo_root=repo, topic_filter={"0"}, today=dt.date(2026, 12, 31), workers=1, http_fn=fake_http)
    assert partial["summary"]["total"] == 4
    assert any(p["topic_id"] == "3.2.1" for p in partial["projects"])

    # Explicit --overwrite-index overwrites with only selected topic
    overwritten = aph.run_audit(
        repo_root=repo, topic_filter={"0"}, overwrite_index=True, today=dt.date(2026, 12, 31), workers=1, http_fn=fake_http
    )
    assert overwritten["summary"]["total"] == 1

    # Rate limit circuit breaker distinguishes single-repo 403 vs global x-ratelimit-remaining=0
    breaker = aph.GitHubRateLimitBreaker(max_inline_wait_seconds=0.0)
    cache = aph.AuditCache(tmp_path / ".rl-cache")
    calls: list[str] = []

    def rl_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        calls.append(url)
        if "dmca-repo" in url:
            return 403, {"x-ratelimit-remaining": "4999"}, b'{"message":"Repository access blocked"}'
        if "trip-repo" in url:
            return 403, {"x-ratelimit-remaining": "0", "retry-after": "60"}, b'{"message":"API rate limit exceeded"}'
        return 200, {}, json.dumps({"full_name": "acme/ok", "stargazers_count": 5, "pushed_at": "2026-12-20T00:00:00Z"}).encode()

    # Single-repo 403 must NOT trip global breaker
    aph.probe_github_repo("acme/dmca-repo", None, dt.date(2026, 12, 31), cache=cache, http_fn=rl_http, rate_limiter=breaker)
    assert breaker.is_tripped()[0] is False
    # Genuine rate limit trips breaker and short-circuits subsequent calls
    aph.probe_github_repo("acme/trip-repo", None, dt.date(2026, 12, 31), cache=cache, http_fn=rl_http, rate_limiter=breaker)
    assert breaker.is_tripped()[0] is True
    calls_before = len(calls)
    res_short = aph.probe_github_repo("acme/after-trip", "2026-12-20", dt.date(2026, 12, 31), cache=cache, http_fn=rl_http, rate_limiter=breaker)
    assert len(calls) == calls_before  # zero HTTP calls while tripped
    assert res_short.lifecycle == "active"
    assert "circuit_open" in res_short.error_detail
