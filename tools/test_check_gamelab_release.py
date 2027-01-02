"""Tests for tools/check_gamelab_release.py (read-only GameLab release health check)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_gamelab_release as mod  # noqa: E402


def _make_webp(path: Path, size: tuple[int, int] = (160, 90)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(12, 64, 128)).save(path, format="WEBP")


def test_check_gamelab_release_classifies_ready_warn_and_block(tmp_path: Path) -> None:
    root = tmp_path / "games_root"
    public_repo = tmp_path / "public_repo"
    public_repo.mkdir()

    # 1. READY game: non-template README, valid WebP cover, clean ATTRIBUTION.md (with negated QAL mention), GitHub remote
    g_ready = root / "ai-compass-ready-3d"
    g_ready.mkdir(parents=True)
    (g_ready / "package.json").write_text('{"name":"ai-compass-ready-3d"}', encoding="utf-8")
    (g_ready / "README.md").write_text("# 彩虹造桥大师\n\n完整说明。\n", encoding="utf-8")
    _make_webp(g_ready / "cover.webp")
    (g_ready / "ATTRIBUTION.md").write_text(
        "# Attribution\n\nQuaternius CC0-1.0（2022-12 版本，**非**后期 QAL 协议）。\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=str(g_ready), check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://github.com/tingaicompass/ai-compass-ready-3d.git"],
        cwd=str(g_ready),
        check=True,
    )

    # 2. WARN game: clean README & ATTRIBUTION.md, but missing cover.webp and missing git remote
    g_warn = root / "ai-compass-warn-3d"
    g_warn.mkdir(parents=True)
    (g_warn / "package.json").write_text('{"name":"ai-compass-warn-3d"}', encoding="utf-8")
    (g_warn / "README.md").write_text("# 云端奇观塔\n\n玩法说明。\n", encoding="utf-8")
    (g_warn / "ATTRIBUTION.md").write_text("# Attribution\n\nAll models CC0-1.0 / MIT.\n", encoding="utf-8")

    # 3. BLOCK game: template title, oversized cover, non-commercial CC-BY-NC term
    g_block = root / "ai-compass-block-3d"
    g_block.mkdir(parents=True)
    (g_block / "package.json").write_text('{"name":"ai-compass-block-3d"}', encoding="utf-8")
    (g_block / "README.md").write_text("# <游戏名称>（`game-XX-block`）\n", encoding="utf-8")
    (g_block / "cover.webp").write_bytes(b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * (305 * 1024))
    (g_block / "ATTRIBUTION.md").write_text("# Attribution\n\nMusic uses CC-BY-NC-4.0 (禁止商用).\n", encoding="utf-8")

    report = mod.run_release_check(gamelab_root=root, repo_root=public_repo, check_site=False)
    assert report["passed"] is False
    assert report["summary"] == {"total_games": 3, "ready": 1, "warn": 1, "block": 1}

    by_slug = {g["slug"]: g for g in report["games"]}
    assert by_slug["ai-compass-ready-3d"]["status"] == "READY"
    assert by_slug["ai-compass-warn-3d"]["status"] == "WARN"
    assert by_slug["ai-compass-block-3d"]["status"] == "BLOCK"
    block_checks = {c["name"]: c["status"] for c in by_slug["ai-compass-block-3d"]["checks"]}
    assert block_checks["README 非模板标题"] == "BLOCK"
    assert block_checks["WebP 封面 (<=300KB)"] == "BLOCK"
    assert block_checks["ATTRIBUTION.md 与禁商词"] == "BLOCK"

    rendered = mod.format_chinese_report(report)
    assert "AI-Compass GameLab 发布前一键只读体检报告" in rendered
    assert "标准发布收口步骤指引" in rendered


def test_check_site_and_cli_strict_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "public_site_repo"
    dist = repo / "site" / "dist"
    (dist / "demos").mkdir(parents=True)
    (dist / "en" / "demos").mkdir(parents=True)
    (dist / "ai").mkdir(parents=True)
    for rel in ("demos/index.html", "en/demos/index.html", "sitemap.xml", "llms.txt", "llms-full.txt", "ai/summary.json"):
        (dist / rel).write_text("ok\n", encoding="utf-8")

    gen_dir = repo / "site" / "src" / "data" / "generated"
    gen_dir.mkdir(parents=True)
    (gen_dir / "games_pages.json").write_text(json.dumps({"total_games": 0, "games": []}), encoding="utf-8")

    rc = mod.main(["--repo-root", str(repo), "--check-site", "--json", "--strict"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["site_check"]["status"] == "PASS"

    # Inject a privacy violation inside site/dist and ensure --strict returns 1
    (dist / "demos" / "leak.txt").write_text("path = '/" + "Users" + "/alice/secret'\n", encoding="utf-8")
    rc_bad = mod.main(["--repo-root", str(repo), "--check-site", "--json", "--strict"])
    assert rc_bad == 1


def test_starter_template_title_is_blocked(tmp_path: Path) -> None:
    root = tmp_path / "starter_root"
    g = root / "ai-compass-sample-3d"
    g.mkdir(parents=True)
    (g / "package.json").write_text('{"name":"ai-compass-sample-3d"}', encoding="utf-8")
    (g / "README.md").write_text("# 潮汐航线 · ai-compass-sample-3d\n", encoding="utf-8")
    (g / "ATTRIBUTION.md").write_text("# Attribution\n\nCC0-1.0\n", encoding="utf-8")
    res = mod.check_single_game(g, repo_root=tmp_path)
    checks = {c.name: c.status for c in res.checks}
    assert checks["README 非模板标题"] == "BLOCK"
    assert checks["ATTRIBUTION.md 与禁商词"] == "PASS"
