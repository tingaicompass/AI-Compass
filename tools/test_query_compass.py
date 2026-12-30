from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import query_compass as qc


def _sample_index() -> dict:
    return {
        "schema_version": 1,
        "generated_at": "2026-12-30T00:00:00Z",
        "scope_files": 57,
        "summary": {"total": 4, "active": 2, "stale": 1, "archived": 1, "dead": 0},
        "projects": [
            {
                "id": "3.2.1::alpha",
                "title": "Alpha Coding Agent",
                "topic_id": "3.2.1",
                "topic_title_zh": "编程Agent",
                "topic_title_en": "Coding Agents",
                "module_id": "3",
                "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
                "anchor": "alpha",
                "primary_url": "https://github.com/acme/alpha",
                "github_repo": "acme/alpha",
                "hf_repo": None,
                "open_source": True,
                "stars": 5000,
                "pushed_at": "2026-12-20",
                "lifecycle": "active",
                "has_image": True,
                "summary": "Fast terminal coding agent for teams.",
            },
            {
                "id": "3.2.2::beta",
                "title": "Beta SaaS IDE",
                "topic_id": "3.2.2",
                "topic_title_zh": "GUI Agent",
                "topic_title_en": "GUI Agents",
                "module_id": "3",
                "repo_path": "3.2 Agent/3.2.2 GUI与浏览器操作Agent.md",
                "anchor": "beta",
                "primary_url": "https://beta.example.com",
                "github_repo": None,
                "hf_repo": None,
                "open_source": False,
                "stars": None,
                "pushed_at": "2026-12-29",
                "lifecycle": "active",
                "has_image": False,
                "summary": "Browser-based coding agent workbench.",
            },
            {
                "id": "1.3::gamma",
                "title": "Gamma Stale LLM",
                "topic_id": "1.3",
                "topic_title_zh": "语言模型",
                "topic_title_en": "Language Models",
                "module_id": "1",
                "repo_path": "1.3 LLM合集-语言/1.LLM合集-语言.md",
                "anchor": "gamma",
                "primary_url": "https://github.com/acme/gamma",
                "github_repo": "acme/gamma",
                "hf_repo": None,
                "open_source": True,
                "stars": 9000,
                "pushed_at": "2025-05-01",
                "lifecycle": "stale",
                "has_image": True,
                "summary": "Older coding LLM weights.",
            },
            {
                "id": "3.2.1::delta",
                "title": "Delta Archived",
                "topic_id": "3.2.1",
                "topic_title_zh": "编程Agent",
                "topic_title_en": "Coding Agents",
                "module_id": "3",
                "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
                "anchor": "delta",
                "primary_url": "https://github.com/acme/delta",
                "github_repo": "acme/delta",
                "hf_repo": None,
                "open_source": True,
                "stars": 12000,
                "pushed_at": "2023-02-01",
                "lifecycle": "archived",
                "has_image": False,
                "summary": "Legacy agent archived.",
            },
        ],
    }


def test_query_defaults_to_active_only() -> None:
    res = qc.query_projects(_sample_index())
    assert res["total_matched"] == 2
    assert [p["anchor"] for p in res["results"]] == ["alpha", "beta"]


def test_query_filters_and_sorting() -> None:
    data = _sample_index()

    with_stale = qc.query_projects(data, include_stale=True, sort_by="stars")
    assert [p["anchor"] for p in with_stale["results"]] == ["gamma", "alpha", "beta"]

    by_topic_prefix = qc.query_projects(data, topic="3.2", status="all", sort_by="pushed")
    assert [p["anchor"] for p in by_topic_prefix["results"]] == ["beta", "alpha", "delta"]

    oss_min = qc.query_projects(data, open_source_only=True, min_stars=1000, has_image=True)
    assert [p["anchor"] for p in oss_min["results"]] == ["alpha"]

    kw = qc.query_projects(data, query="coding agent", status="all", sort_by="relevance")
    assert kw["results"][0]["anchor"] == "alpha"
    assert [p["anchor"] for p in kw["results"]] == ["alpha", "beta", "delta"]


def test_query_cli_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    idx = tmp_path / "projects_index.json"
    idx.write_text(json.dumps(_sample_index(), ensure_ascii=False), encoding="utf-8")

    rc = qc.main(["--index", str(idx), "--module", "3", "--open-source-only", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_matched"] == 1
    assert payload["results"][0]["title"] == "Alpha Coding Agent"


def test_query_cli_missing_index_fails_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = qc.main(["--index", str(tmp_path / "missing.json")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err.lower()
