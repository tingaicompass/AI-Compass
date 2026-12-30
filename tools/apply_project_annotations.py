#!/usr/bin/env python3
"""Idempotently apply lifecycle annotations and TOC status tags to topic Markdown files.

Reads ``content-meta/projects_index.json`` and updates each entry section in-place:
1. Inserts or updates a single-line metadata HTML comment immediately below the H2
   heading (after any preserved anchor/source HTML comments):
   ``<!-- ai-compass:meta status=<lifecycle> pushed=<YYYY-MM-DD|unknown> stars=<int|na> checked=<YYYY-MM-DD> -->``
2. Inserts or updates a managed status callout block for ``stale``, ``archived``, or
   ``dead`` entries, and removes it automatically when an entry returns to ``active``.
3. Appends, updates, or clears ``[停更]`` / ``[已归档]`` / ``[已失效]`` tags in the
   ``## 目录`` table of contents without modifying link anchors or adding H2 headings.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

try:
    import audit_projects_health as _aph
except ImportError:  # pragma: no cover - fallback when imported as package
    from tools import audit_projects_health as _aph  # type: ignore[no-redef]

DEFAULT_REPO_ROOT = _aph.DEFAULT_REPO_ROOT
DEFAULT_INDEX_PATH = _aph.DEFAULT_INDEX_PATH

META_LINE_RE = re.compile(r"^\s*<!--\s*ai-compass:meta\b[^>]*-->\s*$")
STATUS_START_MARKER = "<!-- ai-compass:status-note start -->"
STATUS_END_MARKER = "<!-- ai-compass:status-note end -->"
STATUS_NOTE_BLOCK_RE = re.compile(
    r"\n*<!--\s*ai-compass:status-note\s+start\s*-->.*?<!--\s*ai-compass:status-note\s+end\s*-->",
    re.DOTALL,
)

TOC_STATUS_TAGS: dict[str, str] = {
    "stale": "[停更]",
    "archived": "[已归档]",
    "dead": "[已失效]",
}
TOC_TAG_STRIP_RE = re.compile(r"(?:\s*\[(?:停更|已归档|已失效)\])+")
TOC_LINE_RE = re.compile(r"^(?P<prefix>\s*(?:\d+\.|[-*])\s+)(?P<body>.+?)(?P<comment>\s*<!--.*?-->)?\s*$")
TOC_LINK_RE = re.compile(r"^\[(?P<label>[^\]]+)\]\((?P<target>[^)]+)\)(?P<suffix>.*)$")


def format_meta_comment(project: dict[str, Any]) -> str:
    """Format the canonical single-line ai-compass:meta HTML comment."""
    status = str(project.get("lifecycle") or "stale")
    pushed = str(project.get("pushed_at") or "unknown")
    if len(pushed) >= 10 and pushed != "unknown":
        pushed = pushed[:10]
    stars_raw = project.get("stars")
    stars = str(stars_raw) if isinstance(stars_raw, int) else "na"
    checked = str(project.get("checked_at") or "unknown")[:10]
    return f"<!-- ai-compass:meta status={status} pushed={pushed} stars={stars} checked={checked} -->"


def format_status_note(project: dict[str, Any]) -> str | None:
    """Return managed status callout block for non-active projects, else None."""
    lifecycle = str(project.get("lifecycle") or "active")
    if lifecycle == "active":
        return None
    pushed = str(project.get("pushed_at") or "").strip()
    pushed_label = pushed[:7] if len(pushed) >= 7 else (pushed or "未知")
    checked = str(project.get("checked_at") or "未知")[:10]

    if lifecycle == "stale":
        quote = (
            f"> ⏳ **维护状态**：超过 1 年未更新（最近提交：{pushed_label}），"
            "技术选型时建议优先参考本专题活跃项目。"
        )
    elif lifecycle == "archived":
        quote = (
            f"> 📦 **维护状态**：项目已归档或超过 2 年未更新（最近提交：{pushed_label}），"
            "仅供历史参考。"
        )
    elif lifecycle == "dead":
        quote = (
            f"> ⚠️ **维护状态**：原始链接当前无法访问（404/失效，巡检日期：{checked}），"
            "已登记至维护清理清单。"
        )
    else:
        return None
    return f"{STATUS_START_MARKER}\n{quote}\n{STATUS_END_MARKER}"


def _normalize_title_key(text: str) -> str:
    cleaned = TOC_TAG_STRIP_RE.sub("", text).strip()
    cleaned = re.sub(r"^\d+(?:\.\d+)*[.、]\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _update_toc_block(
    lines: list[str],
    projects_by_anchor: dict[str, dict[str, Any]],
    projects_by_title: dict[str, dict[str, Any]],
) -> tuple[list[str], int]:
    """Update lifecycle suffix tags inside the ``## 目录`` section idempotently."""
    toc_start: int | None = None
    toc_end = len(lines)
    for idx, line in enumerate(lines):
        hm = _aph.H2_RE.match(line)
        if not hm:
            continue
        title = hm.group(1).strip()
        if title == "目录":
            toc_start = idx + 1
            continue
        if toc_start is not None:
            toc_end = idx
            break

    if toc_start is None:
        return lines, 0

    changed = 0
    updated = list(lines)
    for idx in range(toc_start, toc_end):
        raw_line = updated[idx]
        m = TOC_LINE_RE.match(raw_line)
        if not m:
            continue
        prefix = m.group("prefix")
        body = m.group("body")
        comment = m.group("comment") or ""

        matched: dict[str, Any] | None = None
        lm = TOC_LINK_RE.match(body)
        if lm:
            target = lm.group("target").strip()
            suffix = lm.group("suffix")
            # Only tag entries belonging to this file (skip cross-file related links).
            if target.startswith("#"):
                frag = target[1:]
                matched = projects_by_anchor.get(frag)
                if matched is None:
                    matched = projects_by_title.get(_normalize_title_key(lm.group("label")))
            else:
                continue
            clean_suffix = TOC_TAG_STRIP_RE.sub("", suffix).rstrip()
            base_body = f"[{lm.group('label')}]({target}){clean_suffix}"
        else:
            clean_body = TOC_TAG_STRIP_RE.sub("", body).rstrip()
            matched = projects_by_title.get(_normalize_title_key(clean_body))
            base_body = clean_body

        if matched is None:
            continue

        tag = TOC_STATUS_TAGS.get(str(matched.get("lifecycle") or "active"))
        new_line = f"{prefix}{base_body} {tag}{comment}" if tag else f"{prefix}{base_body}{comment}"
        if new_line != raw_line:
            updated[idx] = new_line
            changed += 1

    return updated, changed


def _rewrite_section_header(
    section_lines: list[str],
    project: dict[str, Any],
) -> tuple[list[str], int, int, int]:
    """Update meta comment and status note block inside one H2 section's lines.

    Returns ``(new_lines, meta_updated, note_added_or_updated, note_removed)``.
    """
    # Section starts at line 0 == `## Title`.
    insert_offset = _aph.find_header_insert_offset(section_lines, 1, len(section_lines))
    preserved_head = section_lines[:insert_offset]
    tail = section_lines[insert_offset:]

    # Strip existing leading meta comment and status-note block from tail.
    tail_text = "\n".join(tail)
    old_meta_match = re.match(r"^(?:\s*\n)*([ \t]*<!--\s*ai-compass:meta\b[^>]*-->)[ \t]*(?:\n|$)", tail_text)
    old_meta_line = old_meta_match.group(1).strip() if old_meta_match else None
    if old_meta_match:
        tail_text = tail_text[old_meta_match.end() :]

    old_note_match = re.match(
        r"^(?:\s*\n)*(<!--\s*ai-compass:status-note\s+start\s*-->.*?<!--\s*ai-compass:status-note\s+end\s*-->)[ \t]*(?:\n|$)",
        tail_text,
        re.DOTALL,
    )
    old_note_block = old_note_match.group(1).strip() if old_note_match else None
    if old_note_match:
        tail_text = tail_text[old_note_match.end() :]

    # Keep body starting cleanly without leading excessive blank lines.
    tail_text = tail_text.lstrip("\n")

    new_meta_line = format_meta_comment(project)
    new_note_block = format_status_note(project)

    meta_updated = 1 if new_meta_line != old_meta_line else 0
    note_added = 0
    note_removed = 0
    if new_note_block and new_note_block != old_note_block:
        note_added = 1
    elif not new_note_block and old_note_block:
        note_removed = 1

    # Preserve spacing cleanly between preserved_head and new_meta_line.
    clean_head = list(preserved_head)
    while clean_head and not clean_head[-1].strip():
        clean_head.pop()

    out_lines = clean_head + [new_meta_line]
    if new_note_block:
        out_lines.extend(new_note_block.splitlines())
    if tail_text:
        out_lines.append("")
        out_lines.extend(tail_text.splitlines())

    return out_lines, meta_updated, note_added, note_removed


def apply_annotations_to_text(
    text: str,
    topic: _aph.TopicSpec,
    topic_projects: list[dict[str, Any]],
    repo_root: Path,
) -> tuple[str, dict[str, int]]:
    """Apply lifecycle annotations and TOC tags to a topic Markdown string."""
    newline = "\r\n" if "\r\n" in text and text.count("\r\n") >= text.count("\n") // 2 else "\n"
    trailing_newline = text.endswith(("\n", "\r\n"))
    lines = text.splitlines()

    projects_by_anchor: dict[str, dict[str, Any]] = {}
    projects_by_title: dict[str, dict[str, Any]] = {}
    for proj in topic_projects:
        anc = str(proj.get("anchor") or "").strip()
        if anc:
            projects_by_anchor[anc] = proj
        t_key = _normalize_title_key(str(proj.get("title") or ""))
        if t_key and t_key not in projects_by_title:
            projects_by_title[t_key] = proj

    # Locate all non-chrome H2 sections respecting code fences.
    headings: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(lines):
        fm = _aph.FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue
        if in_fence:
            continue
        hm = _aph.H2_RE.match(line)
        if hm:
            headings.append((idx, hm.group(1).strip()))

    stats = {"meta_updated": 0, "notes_added": 0, "notes_removed": 0, "toc_updated": 0}
    used_anchors: dict[str, int] = {}

    # Resolve section bounds and deduplicated anchors top-to-bottom to match audit_projects_health.
    resolved_sections: list[tuple[int, int, str, str]] = []
    for pos, (h_idx, title) in enumerate(headings):
        if title in _aph.PAGE_CHROME_H2:
            continue
        end_idx = headings[pos + 1][0] if pos + 1 < len(headings) else len(lines)
        sec_end = end_idx
        if pos + 1 < len(headings):
            trim = end_idx - 1
            while trim > h_idx:
                s = lines[trim].strip()
                if not s or _aph.HRULE_RE.match(s) or _aph.ANCHOR_TAG_RE.fullmatch(s) or (
                    s.startswith("<!--")
                    and s.endswith("-->")
                    and ("github-issue-resource" in s or "ai-compass-weekly-highlight-sync" in s)
                ):
                    trim -= 1
                    continue
                break
            sec_end = trim + 1

        _, pre_anchor = _aph._collect_pre_context(lines, h_idx)
        anchor = pre_anchor
        if not anchor:
            post_check = "\n".join(lines[h_idx + 1 : min(sec_end, h_idx + 6)])
            am = _aph.ANCHOR_TAG_RE.search(post_check)
            if am:
                anchor = am.group(1).strip()
        if not anchor:
            anchor = _aph.slugify_title(title)

        count = used_anchors.get(anchor, 0) + 1
        used_anchors[anchor] = count
        if count > 1:
            anchor = f"{anchor}-{count}"
        resolved_sections.append((h_idx, sec_end, title, anchor))

    # Rebuild from bottom to top so line offsets remain valid.
    new_lines = list(lines)
    for h_idx, sec_end, title, anchor in reversed(resolved_sections):
        # Match project by deduplicated anchor first, then normalized title.
        project = projects_by_anchor.get(anchor)
        if project is None:
            project = projects_by_title.get(_normalize_title_key(title))
        if project is None:
            continue

        sec_slice = new_lines[h_idx:sec_end]
        rewritten, m_upd, n_add, n_rem = _rewrite_section_header(sec_slice, project)
        stats["meta_updated"] += m_upd
        stats["notes_added"] += n_add
        stats["notes_removed"] += n_rem
        if rewritten != sec_slice:
            new_lines[h_idx:sec_end] = rewritten

    # Update TOC once section anchors are known (line count changes don't affect TOC above body).
    new_lines, toc_changed = _update_toc_block(new_lines, projects_by_anchor, projects_by_title)
    stats["toc_updated"] += toc_changed

    result = newline.join(new_lines)
    if trailing_newline:
        result += newline
    return result, stats


def apply_annotations(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    index_path: Path | None = None,
    topic_filter: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Read projects_index.json and idempotently annotate matching topic Markdown files."""
    resolved_root = repo_root.expanduser().resolve()
    resolved_index = (index_path or (resolved_root / DEFAULT_INDEX_PATH)).resolve()
    if not resolved_index.is_file():
        raise FileNotFoundError(f"Projects index not found: {resolved_index}")

    index_data = json.loads(resolved_index.read_text(encoding="utf-8"))
    projects: list[dict[str, Any]] = index_data.get("projects", [])

    by_repo_path: dict[str, list[dict[str, Any]]] = {}
    for proj in projects:
        if topic_filter and proj.get("topic_id") not in topic_filter:
            continue
        rp = str(proj.get("repo_path") or "").replace("\\", "/")
        if rp:
            by_repo_path.setdefault(rp, []).append(proj)

    topics_by_path = {t.repo_path: t for t in _aph.discover_core_topics(resolved_root)}
    totals = {
        "updated_files": 0,
        "meta_updated": 0,
        "notes_added": 0,
        "notes_removed": 0,
        "toc_updated": 0,
    }
    changed_files: list[str] = []

    for repo_path, topic_projects in sorted(by_repo_path.items()):
        md_path = resolved_root / repo_path
        if not md_path.is_file():
            continue
        topic = topics_by_path.get(repo_path)
        if topic is None:
            sample = topic_projects[0]
            topic = _aph.TopicSpec(
                topic_id=str(sample.get("topic_id", "")),
                module_id=str(sample.get("module_id", "")),
                module_title_zh="",
                module_title_en="",
                title_zh=str(sample.get("topic_title_zh", "")),
                title_en=str(sample.get("topic_title_en", "")),
                repo_path=repo_path,
            )
        original = md_path.read_text(encoding="utf-8")
        updated, stats = apply_annotations_to_text(original, topic, topic_projects, resolved_root)
        totals["meta_updated"] += stats["meta_updated"]
        totals["notes_added"] += stats["notes_added"]
        totals["notes_removed"] += stats["notes_removed"]
        totals["toc_updated"] += stats["toc_updated"]
        if updated != original:
            changed_files.append(repo_path)
            totals["updated_files"] += 1
            if not dry_run:
                md_path.write_text(updated, encoding="utf-8", newline="")

    return {
        "repo_root": str(resolved_root),
        "index_path": str(resolved_index),
        "dry_run": dry_run,
        "changed_files": changed_files,
        **totals,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply idempotent lifecycle comments, status notes, and TOC tags to topic Markdown files."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--index", type=Path, default=None, help="Path to projects_index.json.")
    parser.add_argument("--topic", type=str, default=None, help="Comma-separated topic_id filter.")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    topic_filter = (
        {tok.strip() for tok in args.topic.split(",") if tok.strip()} if args.topic else None
    )
    try:
        report = apply_annotations(
            repo_root=args.repo_root,
            index_path=args.index,
            topic_filter=topic_filter,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
