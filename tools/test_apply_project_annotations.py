from __future__ import annotations

import json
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
            "pushed_at": "2026-12-28",
            "stars": 1200,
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
            "pushed_at": "2025-05-12",
            "stars": 42,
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
            "pushed_at": "2023-11-04",
            "stars": None,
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
            "pushed_at": None,
            "stars": None,
            "checked_at": "2026-12-30",
        },
    ]
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.write_text(json.dumps({"projects": projects}, ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path, idx_path


def test_apply_annotations_idempotent_and_preserves_anchors(tmp_path: Path) -> None:
    md_path, idx_path = _setup_repo(
        tmp_path,
        {"alpha": "active", "beta": "stale", "gamma": "archived", "delta": "dead"},
    )
    original_text = md_path.read_text(encoding="utf-8")

    # Dry-run does not mutate disk.
    dry = apa.apply_annotations(tmp_path, index_path=idx_path, dry_run=True)
    assert dry["updated_files"] == 1
    assert md_path.read_text(encoding="utf-8") == original_text

    # First real run inserts meta comments, status notes, and TOC suffixes.
    res1 = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res1["updated_files"] == 1
    text1 = md_path.read_text(encoding="utf-8")

    assert "<!-- ai-compass:meta status=active pushed=2026-12-28 stars=1200 checked=2026-12-30 -->" in text1
    assert "<!-- ai-compass:meta status=stale pushed=2025-05-12 stars=42 checked=2026-12-30 -->" in text1
    assert "<!-- ai-compass:meta status=archived pushed=2023-11-04 stars=na checked=2026-12-30 -->" in text1
    assert "<!-- ai-compass:meta status=dead pushed=unknown stars=na checked=2026-12-30 -->" in text1

    # Preserved anchors and comments remain intact.
    assert "<!-- github-issue-resource: #1 -->" in text1
    assert "<!-- github-issue-resource: #9 -->" in text1
    assert '<a id="curated-2026-alpha"></a>' in text1
    assert '<a id="weekly-item-50-delta"></a>' in text1

    # Status callouts present for non-active items.
    assert "超过 1 年未更新（最近提交：2025-05）" in text1
    assert "项目已归档或超过 2 年未更新（最近提交：2023-11）" in text1
    assert "原始链接当前无法访问（404/失效，巡检日期：2026-12-30）" in text1

    # TOC suffixes placed before trailing HTML comment, links preserved, no extra H2s.
    assert "1. [Alpha Coder](#curated-2026-alpha) <!-- ai-compass-weekly-highlight-sync:route x.md::a -->" in text1
    assert "2. Beta Stale [停更]" in text1
    assert "3. [Gamma Archived](#github-issue-9) [已归档] <!-- github-issue-resource: #9 -->" in text1
    assert "4. [Delta Dead](#weekly-item-50-delta) [已失效] <!-- ai-compass-weekly-highlight-sync:route y.md::d -->" in text1
    assert "5. [External Related](../other/file.md#ext-1)（关联）" in text1
    assert text1.count("\n## ") == original_text.count("\n## ")

    # Second run is strictly idempotent.
    res2 = apa.apply_annotations(tmp_path, index_path=idx_path)
    assert res2["updated_files"] == 0
    assert md_path.read_text(encoding="utf-8") == text1


def test_revived_active_project_removes_status_note_and_toc_tag(tmp_path: Path) -> None:
    md_path, idx_path = _setup_repo(
        tmp_path,
        {"alpha": "active", "beta": "stale", "gamma": "active", "delta": "active"},
    )
    apa.apply_annotations(tmp_path, index_path=idx_path)
    assert "2. Beta Stale [停更]" in md_path.read_text(encoding="utf-8")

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
    assert "2. Beta Stale\n" in after
    assert "<!-- ai-compass:meta status=active pushed=2026-12-29 stars=42 checked=2026-12-30 -->" in after
