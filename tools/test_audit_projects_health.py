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
