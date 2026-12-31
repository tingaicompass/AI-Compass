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
        "summary": {"total": 5, "active": 3, "stale": 1, "archived": 1, "dead": 0},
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
                "status_reason": "github_active_within_365d",
                "license": "MIT",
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
                "status_reason": "site_alive_recent_record",
                "license": None,
                "has_image": False,
                "summary": "Browser-based coding agent workbench.",
            },
            {
                "id": "3.2.2::recent-weekly",
                "title": "Recent Weekly Digest Entry",
                "topic_id": "3.2.2",
                "topic_title_zh": "GUI Agent",
                "topic_title_en": "GUI Agents",
                "module_id": "3",
                "repo_path": "3.2 Agent/3.2.2 GUI与浏览器操作Agent.md",
                "anchor": "recent-weekly",
                "primary_url": "",
                "github_repo": None,
                "hf_repo": None,
                "open_source": False,
                "stars": True,  # malicious bool masquerading as int must be ignored
                "pushed_at": "2026-12-15",
                "lifecycle": "active",
                "status_reason": "recent_record_no_external_url",
                "license": None,
                "has_image": False,
                "summary": "Recent weekly note awaiting external URL.",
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
                "status_reason": "github_stale_365_to_730d",
                "license": "Apache-2.0",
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
                "status_reason": "github_archived",
                "license": "MIT",
                "has_image": False,
                "summary": "Legacy agent archived.",
            },
        ],
    }


def test_query_defaults_to_active_only_including_recent_no_url() -> None:
    res = qc.query_projects(_sample_index())
    assert res["total_matched"] == 3
    assert [p["anchor"] for p in res["results"]] == ["alpha", "beta", "recent-weekly"]


def test_query_filters_and_sorting() -> None:
    data = _sample_index()

    with_stale = qc.query_projects(data, include_stale=True, sort_by="stars")
    assert [p["anchor"] for p in with_stale["results"]] == ["gamma", "alpha", "beta", "recent-weekly"]

    by_topic_prefix = qc.query_projects(data, topic="3.2", status="all", sort_by="pushed")
    assert [p["anchor"] for p in by_topic_prefix["results"]] == ["beta", "alpha", "recent-weekly", "delta"]

    oss_min = qc.query_projects(data, open_source_only=True, min_stars=1000, has_image=True)
    assert [p["anchor"] for p in oss_min["results"]] == ["alpha"]

    kw = qc.query_projects(data, query="coding agent", status="all", sort_by="relevance")
    assert kw["results"][0]["anchor"] == "alpha"
    assert [p["anchor"] for p in kw["results"]] == ["alpha", "beta", "delta"]


def test_query_validation_and_new_reason_license_filters(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = _sample_index()

    # Reject non-positive limit and bool masquerading as int
    with pytest.raises(ValueError, match="limit"):
        qc.query_projects(data, limit=0)
    with pytest.raises(ValueError, match="limit"):
        qc.query_projects(data, limit=-5)
    with pytest.raises(ValueError, match="limit"):
        qc.query_projects(data, limit=True)
    with pytest.raises(ValueError, match="min_stars"):
        qc.query_projects(data, min_stars=True)

    # Reject empty status string
    with pytest.raises(ValueError, match="status"):
        qc.query_projects(data, status="")
    with pytest.raises(ValueError, match="status"):
        qc.query_projects(data, status=" , ")

    # Bool stars in project payload must not pass min_stars=1 or render as ★1
    min1 = qc.query_projects(data, min_stars=1)
    assert [p["anchor"] for p in min1["results"]] == ["alpha"]
    rendered = qc.format_text_output(qc.query_projects(data, status_reason="recent_record_no_external_url"))
    assert "n/a" in rendered
    assert "★1" not in rendered

    # New --status-reason and --license filters
    by_reason = qc.query_projects(data, status="all", status_reason="recent_record_no_external_url")
    assert [p["anchor"] for p in by_reason["results"]] == ["recent-weekly"]

    by_license = qc.query_projects(data, status="all", license_filter="mit")
    assert {p["anchor"] for p in by_license["results"]} == {"alpha", "delta"}

    idx = tmp_path / "projects_index.json"
    idx.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert qc.main(["--index", str(idx), "--limit", "-3"]) == 1
    assert "limit" in capsys.readouterr().err.lower()
    assert qc.main(["--index", str(idx), "--status", ""]) == 1
    assert "status" in capsys.readouterr().err.lower()
    assert qc.main(["--index", str(idx), "--status", "all", "--license", "Apache-2.0", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [p["anchor"] for p in out["results"]] == ["gamma"]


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
