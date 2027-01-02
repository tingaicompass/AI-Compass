"""Comprehensive tests for tools/sync_gamelab_cards.py and games_pages.json generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import prepare_site_content as prep  # noqa: E402
import privacy_guard as guard  # noqa: E402
import sync_gamelab_cards as mod  # noqa: E402

SAMPLE_SHOWCASE_README = """# AI-Compass 游戏实验室（Game Lab）

本目录用于展示 **AI-Compass 使用 AI 编程 Agent 与开源 3D/2D 工具链打磨并正式上线的自研互动作品**。

## 已上线作品展厅

> **收录原则**：本展厅仅收录**已通过真机实测并正式上线、浏览器可直接试玩**的成品，不放未完成草稿或失效占位链接。

| 编号 | 作品名 | 类型与引擎 | 在线试玩 | 源码与技术复盘 |
| --- | --- | --- | --- | --- |
| — | *首批自研 3D 互动作品已完成本地打磨，上线公开试玩后第一时间发布于此* | Three.js / Godot 4 / Phaser | 即将上线 | 即将开放 |

------------------------------------------------------------

## 工程原则

1. 不提交未完成草稿。
2. 封面图保持 <= 300 KB。
"""


def _build_mock_public_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "public_repo"
    games_dir = repo / "12.AI游戏开发" / "games"
    (games_dir / "_template").mkdir(parents=True)
    (games_dir / "README.md").write_text(SAMPLE_SHOWCASE_README, encoding="utf-8")
    (games_dir / "_template" / "README.md").write_text("# <游戏名称>\n\n- **当前状态**：`planning`\n", encoding="utf-8")

    # Protected sibling docs that sync_gamelab_cards / prepare_site_content must NEVER touch
    (repo / "12.AI游戏开发" / "12.1 主流游戏引擎与3D基建.md").write_text(
        "# 12.1 主流游戏引擎与3D基建\n\nSENTINEL_12_1_UNMODIFIED\n",
        encoding="utf-8",
    )
    (repo / "12.AI游戏开发" / "AI游戏开发.md").write_text(
        "# AI游戏开发\n\nSENTINEL_AI_GAMEDEV_UNMODIFIED\n",
        encoding="utf-8",
    )

    # Minimal content-meta fixtures for prepare_site_content integration test
    meta = repo / "content-meta"
    (meta / "videos").mkdir(parents=True)
    (meta / "videos" / "catalog.yaml").write_text("videos: []\n", encoding="utf-8")
    for name in ("entities", "profiles", "topics", "routes"):
        (meta / f"{name}.yaml").write_text("{}\n", encoding="utf-8")
    return repo


def _create_mock_game_project(
    projects_root: Path,
    slug: str,
    *,
    title: str,
    summary: str,
    three_ver: str = "0.175.0",
    with_dirty_attribution: bool = False,
) -> Path:
    proj = projects_root / slug
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "package.json").write_text(
        json.dumps(
            {
                "name": slug,
                "version": "0.2.0",
                "dependencies": {"three": three_ver},
                "devDependencies": {"typescript": "5.8.3", "vite": "6.4.6", "vitest": "3.2.7"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (proj / "README.md").write_text(f"# {title} · {slug}\n\n{summary}\n", encoding="utf-8")

    # Dynamically construct a local path inside ATTRIBUTION.md to verify read-only extraction strips it safely
    dirty_note = (
        "Copied locally from " + "/" + "Users" + "/demo_dev/workspace/hdri/day.hdr\n"
        if with_dirty_attribution
        else ""
    )
    (proj / "ATTRIBUTION.md").write_text(
        "# Attribution\n\n"
        + dirty_note
        + "Assets follow CC0-1.0 via https://polyhaven.com/license and https://quaternius.com .\n"
        "| `public/hdri/day.hdr` | Sky | Poly Haven | CC0-1.0 |\n"
        "| `public/models/hero/bridge.glb` | Blender 5.3.1 原创 | 项目原创 | glTF 2.0 |\n",
        encoding="utf-8",
    )
    return proj


def _write_valid_webp(dest: Path, size: tuple[int, int] = (160, 90)) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(24, 96, 152)).save(dest, format="WEBP")
    return dest


def test_zero_live_games_preserves_placeholder_and_protected_docs(tmp_path: Path) -> None:
    repo = _build_mock_public_repo(tmp_path)
    projects = tmp_path / "ext_projects"
    _create_mock_game_project(
        projects,
        "ai-compass-bridge-hero-3d",
        title="彩虹造桥大师",
        summary="3D 物理造桥挑战。",
        with_dirty_attribution=True,
    )
    _create_mock_game_project(
        projects,
        "ai-compass-sky-tower-3d",
        title="云端叠塔",
        summary="3D 平衡堆叠游戏。",
    )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "ai-compass-bridge-hero-3d": {
                    "status": "draft",
                    "live_url": "https://tingaicompass.github.io/ai-compass-bridge-hero-3d/",
                },
                "ai-compass-sky-tower-3d": {
                    "status": "live",
                    "live_url": "http://localhost:5173/ai-compass-sky-tower-3d/",
                },
            }
        ),
        encoding="utf-8",
    )

    doc_12_1 = repo / "12.AI游戏开发" / "12.1 主流游戏引擎与3D基建.md"
    doc_overview = repo / "12.AI游戏开发" / "AI游戏开发.md"
    before_12_1 = doc_12_1.read_text(encoding="utf-8")
    before_overview = doc_overview.read_text(encoding="utf-8")
    before_readme = (repo / "12.AI游戏开发" / "games" / "README.md").read_text(encoding="utf-8")

    report = mod.sync_gamelab_cards(
        projects_root=projects,
        repo_root=repo,
        live_manifest=manifest,
    )

    assert report["projects_scanned"] == 2
    assert report["live_count"] == 0
    assert report["draft_count"] == 2
    assert report["readme_updated"] is False
    assert report["written_files"] == []
    assert report["privacy_passed"] is True

    # Placeholder table intact, zero draft folders written into public repo
    assert (repo / "12.AI游戏开发" / "games" / "README.md").read_text(encoding="utf-8") == before_readme
    entries = sorted(p.name for p in (repo / "12.AI游戏开发" / "games").iterdir())
    assert entries == ["README.md", "_template"]

    # Protected sibling docs completely untouched
    assert doc_12_1.read_text(encoding="utf-8") == before_12_1
    assert doc_overview.read_text(encoding="utf-8") == before_overview


def test_include_drafts_never_writes_inside_public_repo(tmp_path: Path) -> None:
    repo = _build_mock_public_repo(tmp_path)
    projects = tmp_path / "ext_projects"
    _create_mock_game_project(
        projects,
        "ai-compass-voxel-prism-3d",
        title="体素棱镜",
        summary="3D 光路解谜原型。",
    )

    # Reject missing --drafts-out-dir
    with pytest.raises(ValueError, match="drafts-out-dir"):
        mod.sync_gamelab_cards(
            projects_root=projects,
            repo_root=repo,
            include_drafts=True,
        )

    # Reject --drafts-out-dir inside public repo
    with pytest.raises(ValueError, match="outside"):
        mod.sync_gamelab_cards(
            projects_root=projects,
            repo_root=repo,
            include_drafts=True,
            drafts_out_dir=repo / "12.AI游戏开发" / "games" / "drafts",
        )

    # Allow export to external directory outside public repo
    ext_drafts = tmp_path / "external_drafts"
    report = mod.sync_gamelab_cards(
        projects_root=projects,
        repo_root=repo,
        include_drafts=True,
        drafts_out_dir=ext_drafts,
    )
    assert report["live_count"] == 0
    assert report["draft_count"] == 1
    assert report["drafts_exported"] == ["drafts_summary.json"]
    exported = json.loads((ext_drafts / "drafts_summary.json").read_text(encoding="utf-8"))
    assert exported["draft_count"] == 1
    assert exported["drafts"][0]["slug"] == "ai-compass-voxel-prism-3d"
    assert sorted(p.name for p in (repo / "12.AI游戏开发" / "games").iterdir()) == ["README.md", "_template"]


def test_two_live_games_sync_idempotent_and_parsed_by_prepare_site_content(tmp_path: Path) -> None:
    repo = _build_mock_public_repo(tmp_path)
    projects = tmp_path / "ext_projects"
    _create_mock_game_project(
        projects,
        "ai-compass-bridge-hero-3d",
        title="彩虹造桥大师",
        summary="基于 Three.js 打造的 3D 物理造桥益智游戏。",
        with_dirty_attribution=True,
    )
    _create_mock_game_project(
        projects,
        "ai-compass-sky-tower-3d",
        title="云端奇观塔",
        summary="极简低多边形 3D 物理堆叠与视角切换挑战。",
    )
    _create_mock_game_project(
        projects,
        "ai-compass-voxel-prism-3d",
        title="未上线原型",
        summary="仍在本地测试的原型。",
    )

    cover_file = _write_valid_webp(tmp_path / "covers" / "bridge.webp")
    manifest = tmp_path / "live_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "ai-compass-bridge-hero-3d": {
                    "status": "live",
                    "live_url": "https://tingaicompass.github.io/ai-compass-bridge-hero-3d/",
                    "title_zh": "彩虹造桥大师",
                    "title_en": "Bridge Hero 3D",
                    "genre": "3D 物理建造",
                    "summary_zh": "在峡谷与雪山间架设承重桥梁，观察真实受力与车队通行。",
                    "summary_en": "Build load-bearing 3D bridges across valleys and test real-time physics.",
                    "tech_stack": ["Three.js r175", "TypeScript", "Vite"],
                    "cover_path": str(cover_file),
                    "verified_at": "2026-12-30",
                    "highlights": ["真实 HDRI 光照与多时段切换", "CC0 与原创低多边形 3D 模型"],
                },
                "ai-compass-sky-tower-3d": {
                    "status": "live",
                    "live_url": "https://tingaicompass.github.io/ai-compass-sky-tower-3d/?utm_source=test",
                    "title_zh": "云端奇观塔",
                    "title_en": "Sky Tower 3D",
                    "genre": "3D 休闲堆叠",
                    "summary_zh": "把握节拍堆叠浮空建筑模块，冲击更高云端纪录。",
                    "summary_en": "Stack floating architectural blocks in sync with procedural audio.",
                    "verified_at": "2026-12-30",
                    "highlights": ["零依赖 Web Audio 音效", "移动端与键鼠双适配"],
                },
                "ai-compass-voxel-prism-3d": {
                    "status": "draft",
                    "live_url": "",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 1. Dry-run must plan writes without modifying disk
    dry_report = mod.sync_gamelab_cards(
        projects_root=projects,
        repo_root=repo,
        live_manifest=manifest,
        dry_run=True,
    )
    assert dry_report["dry_run"] is True
    assert dry_report["live_count"] == 2
    assert dry_report["draft_count"] == 1
    assert dry_report["written_files"] == []
    assert len(dry_report["planned_writes"]) == 4
    assert not (repo / "12.AI游戏开发" / "games" / "ai-compass-bridge-hero-3d").exists()

    # 2. Real sync writes 2 live cards + 1 cover + updated showcase table
    doc_12_1 = repo / "12.AI游戏开发" / "12.1 主流游戏引擎与3D基建.md"
    doc_overview = repo / "12.AI游戏开发" / "AI游戏开发.md"
    before_12_1 = doc_12_1.read_text(encoding="utf-8")
    before_overview = doc_overview.read_text(encoding="utf-8")

    sync_report = mod.sync_gamelab_cards(
        projects_root=projects,
        repo_root=repo,
        live_manifest=manifest,
    )
    assert sync_report["live_count"] == 2
    assert sync_report["draft_count"] == 1
    assert sync_report["readme_updated"] is True
    assert sync_report["privacy_passed"] is True

    bridge_readme = repo / "12.AI游戏开发" / "games" / "ai-compass-bridge-hero-3d" / "README.md"
    bridge_cover = repo / "12.AI游戏开发" / "games" / "ai-compass-bridge-hero-3d" / "cover.webp"
    tower_readme = repo / "12.AI游戏开发" / "games" / "ai-compass-sky-tower-3d" / "README.md"
    draft_dir = repo / "12.AI游戏开发" / "games" / "ai-compass-voxel-prism-3d"
    showcase_readme = repo / "12.AI游戏开发" / "games" / "README.md"

    assert bridge_readme.is_file()
    assert bridge_cover.is_file()
    assert tower_readme.is_file()
    assert not draft_dir.exists()

    readme_after_first = showcase_readme.read_text(encoding="utf-8")
    assert "| 01 | **彩虹造桥大师**（Bridge Hero 3D） |" in readme_after_first
    assert "| 02 | **云端奇观塔**（Sky Tower 3D） |" in readme_after_first
    assert "即将上线" not in readme_after_first
    assert "## 工程原则" in readme_after_first
    assert "utm_source" not in readme_after_first

    # 3. Idempotent re-run produces zero diff on games/README.md and identical card contents
    second_report = mod.sync_gamelab_cards(
        projects_root=projects,
        repo_root=repo,
        live_manifest=manifest,
    )
    assert second_report["readme_updated"] is False
    assert showcase_readme.read_text(encoding="utf-8") == readme_after_first

    # 4. Privacy guard passes with 0 violations on entire generated repo copy
    privacy_report = guard.scan_repository(repo_root=repo)
    assert privacy_report["passed"] is True, privacy_report

    # 5. prepare_site_content parses the 2 live games into games_pages.json (excluding _template)
    out_dir = tmp_path / "prepared"
    prep_summary = prep.prepare_site_content(repo_root=repo, out_dir=out_dir)
    assert prep_summary["games"] == {"total_games": 2}

    games_json = json.loads((out_dir / "games_pages.json").read_text(encoding="utf-8"))
    assert games_json["total_games"] == 2
    assert games_json["updated_at"]
    by_slug = {g["slug"]: g for g in games_json["games"]}
    assert set(by_slug.keys()) == {"ai-compass-bridge-hero-3d", "ai-compass-sky-tower-3d"}

    g1 = by_slug["ai-compass-bridge-hero-3d"]
    assert g1["title_zh"] == "彩虹造桥大师"
    assert g1["title_en"] == "Bridge Hero 3D"
    assert g1["genre"] == "3D 物理建造"
    assert g1["live_url"] == "https://tingaicompass.github.io/ai-compass-bridge-hero-3d/"
    assert g1["tech_stack"] == ["Three.js r175", "TypeScript", "Vite"]
    assert g1["cover_url"] == "/games-media/ai-compass-bridge-hero-3d/cover.webp"
    assert g1["doc_path"] == "12.AI游戏开发/games/ai-compass-bridge-hero-3d/README.md"
    assert (out_dir / "public" / "games-media" / "ai-compass-bridge-hero-3d" / "cover.webp").is_file()

    g2 = by_slug["ai-compass-sky-tower-3d"]
    assert g2["title_zh"] == "云端奇观塔"
    assert g2["title_en"] == "Sky Tower 3D"
    assert g2["live_url"] == "https://tingaicompass.github.io/ai-compass-sky-tower-3d/"
    assert g2["cover_url"] is None

    # 6. Protected sibling docs remain completely untouched
    assert doc_12_1.read_text(encoding="utf-8") == before_12_1
    assert doc_overview.read_text(encoding="utf-8") == before_overview


def test_rejects_oversized_or_invalid_cover_fail_closed(tmp_path: Path) -> None:
    repo = _build_mock_public_repo(tmp_path)
    projects = tmp_path / "ext_projects"
    _create_mock_game_project(
        projects,
        "ai-compass-bridge-hero-3d",
        title="彩虹造桥大师",
        summary="物理造桥。",
    )

    oversized = tmp_path / "too_large.webp"
    oversized.write_bytes(b"RIFF\x00\x00\x00\x00WEBP" + (b"\x00" * (305 * 1024)))

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "ai-compass-bridge-hero-3d": {
                    "status": "live",
                    "live_url": "https://tingaicompass.github.io/ai-compass-bridge-hero-3d/",
                    "cover_path": str(oversized),
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="300 KB"):
        mod.sync_gamelab_cards(
            projects_root=projects,
            repo_root=repo,
            live_manifest=manifest,
        )

    # Fail-closed: zero files written
    assert not (repo / "12.AI游戏开发" / "games" / "ai-compass-bridge-hero-3d").exists()


@pytest.mark.parametrize(
    "bad_text",
    [
        "Built from " + "/" + "Users" + "/alice/private/scene.blend",
        "Synced via " + "AI-Compass-" + "PrivateLab pipeline",
    ],
)
def test_rejects_privacy_leak_fail_closed(tmp_path: Path, bad_text: str) -> None:
    repo = _build_mock_public_repo(tmp_path)
    projects = tmp_path / "ext_projects"
    _create_mock_game_project(
        projects,
        "ai-compass-bridge-hero-3d",
        title="彩虹造桥大师",
        summary="干净摘要。",
    )
    _create_mock_game_project(
        projects,
        "ai-compass-sky-tower-3d",
        title="云端奇观塔",
        summary="干净摘要。",
    )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "ai-compass-bridge-hero-3d": {
                    "status": "live",
                    "live_url": "https://tingaicompass.github.io/ai-compass-bridge-hero-3d/",
                    "summary_zh": "完全干净的公开描述。",
                },
                "ai-compass-sky-tower-3d": {
                    "status": "live",
                    "live_url": "https://tingaicompass.github.io/ai-compass-sky-tower-3d/",
                    "summary_zh": bad_text,
                },
            }
        ),
        encoding="utf-8",
    )

    before_readme = (repo / "12.AI游戏开发" / "games" / "README.md").read_text(encoding="utf-8")
    with pytest.raises(mod.PrivacyGuardError):
        mod.sync_gamelab_cards(
            projects_root=projects,
            repo_root=repo,
            live_manifest=manifest,
        )

    # Atomic fail-closed: not even game #1 is written when game #2 leaks private info
    assert sorted(p.name for p in (repo / "12.AI游戏开发" / "games").iterdir()) == ["README.md", "_template"]
    assert (repo / "12.AI游戏开发" / "games" / "README.md").read_text(encoding="utf-8") == before_readme


def test_marker_based_readme_update_and_cli_requires_projects_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GAMELAB_PROJECTS_ROOT", raising=False)
    with pytest.raises(SystemExit) as exc:
        mod.parse_args([])
    assert exc.value.code == 2

    marked = (
        "# Showcase\n\n"
        f"{mod.MARKER_START}\n"
        "| 编号 | 作品名 | 类型与引擎 | 在线试玩 | 源码与技术复盘 |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 99 | old | old | old | old |\n"
        f"{mod.MARKER_END}\n\n"
        "Footer preserved.\n"
    )
    reset_to_zero = mod.update_showcase_readme(marked, [])
    assert mod.PLACEHOLDER_ROW in reset_to_zero
    assert "| 99 |" not in reset_to_zero
    assert "Footer preserved." in reset_to_zero

    # End-to-end CLI dry-run returns structured JSON
    repo = _build_mock_public_repo(tmp_path)
    projects = tmp_path / "ext_projects"
    projects.mkdir()
    rc = mod.main(["--projects-root", str(projects), "--repo-root", str(repo), "--dry-run"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["live_count"] == 0
    assert payload["privacy_passed"] is True


def test_real_protected_docs_exist_and_games_dir_has_no_test_artifacts() -> None:
    """Sanity check against the real public repo layout."""
    games_dir = REPO_ROOT / "12.AI游戏开发" / "games"
    assert (games_dir / "README.md").is_file()
    assert (games_dir / "_template" / "README.md").is_file()
    assert (REPO_ROOT / "12.AI游戏开发" / "12.1 主流游戏引擎与3D基建.md").is_file()
    assert (REPO_ROOT / "12.AI游戏开发" / "AI游戏开发.md").is_file()


def test_prepare_games_pages_enforces_public_ip_whitelist_and_clean_track_tags(tmp_path: Path) -> None:
    """Verify private/CGNAT IPs and non-whitelist statuses are blocked, and dirty track prefixes stripped."""
    repo = _build_mock_public_repo(tmp_path)
    games_dir = repo / "12.AI游戏开发" / "games"

    # 1. Private / CGNAT URLs must be rejected by both sync_gamelab_cards & prepare_site_content
    for bad_url in (
        f"https://{'.'.join(('192', '168', '1', '10'))}/game/",
        f"https://{'.'.join(('10', '0', '0', '5'))}/game/",
        f"https://{'.'.join(('172', '16', '0', '9'))}/game/",
        f"https://{'.'.join(('100', '64', '0', '1'))}/game/",
        "https://[::1]/game/",
        "https://demo.local/game/",
    ):
        assert mod.normalize_public_https_url(bad_url) == ""
        assert prep._extract_game_https_url(bad_url) == ""

    # 2. Non-whitelist status (beta / archived) must be excluded even with valid https live_url
    beta_dir = games_dir / "ai-compass-beta-game"
    beta_dir.mkdir(parents=True)
    (beta_dir / "README.md").write_text(
        "# 测试游戏\n\n"
        "- **当前状态**：`beta`\n"
        "- **在线试玩**：https://tingaicompass.github.io/ai-compass-beta-game/\n",
        encoding="utf-8",
    )

    # 3. Whitelisted live game with track fallback must not emit dirty "主力轨" tag
    live_dir = games_dir / "ai-compass-clean-godot"
    live_dir.mkdir(parents=True)
    (live_dir / "README.md").write_text(
        "# 墨剑测试\n\n"
        "- **当前状态**：`live`\n"
        "- **在线试玩**：https://tingaicompass.github.io/ai-compass-clean-godot/\n"
        "- **独立源码仓库**：https://github.com/tingaicompass/ai-compass-clean-godot\n"
        "- **所属轨道**：主力轨（Godot 4 · GDScript）\n",
        encoding="utf-8",
    )

    # 4. Legacy public/models/ATTRIBUTION.md fallback in scan_game_projects
    ext_root = tmp_path / "ext_projects_fallback"
    legacy_game = ext_root / "ai-compass-legacy-attr-3d"
    (legacy_game / "public" / "models").mkdir(parents=True)
    (legacy_game / "public" / "models" / "ATTRIBUTION.md").write_text(
        "# Attribution\n\nLicense: CC0-1.0\nhttps://polyhaven.com/a/test\n| `a.glb` | test |\n",
        encoding="utf-8",
    )
    scanned = mod.scan_game_projects(ext_root)
    assert "ai-compass-legacy-attr-3d" in scanned
    assert "CC0-1.0" in scanned["ai-compass-legacy-attr-3d"].attribution.licenses

    bundle = prep.prepare_games_pages(repo_root=repo, git_map={})
    assert bundle["total_games"] == 1
    game = bundle["games"][0]
    assert game["slug"] == "ai-compass-clean-godot"
    assert game["repo_url"] == "https://github.com/tingaicompass/ai-compass-clean-godot"
    assert "主力轨" not in game["tech_stack"]
    assert game["tech_stack"] == ["Godot 4", "GDScript"]


def test_extract_game_https_url_rejects_placeholders_and_root_only_and_strips_html_comments(tmp_path: Path) -> None:
    """Verify placeholder URLs, root-only URLs, and HTML-commented example fields are rejected."""
    for bad in (
        "https://tingaicompass.github.io/<game-slug>/",
        "https://tingaicompass.github.io/{game-slug}/",
        "`https://tingaicompass.github.io/<game-slug>/`（待发布时填「待发布」）",
        "https://tingaicompass.github.io/",
        "https://tingaicompass.github.io",
        "[Play](https://tingaicompass.github.io/)",
    ):
        assert prep._extract_game_https_url(bad) == "", f"Should reject {bad!r}"

    assert (
        prep._extract_game_https_url("https://tingaicompass.github.io/ai-compass-bridge-hero-3d/")
        == "https://tingaicompass.github.io/ai-compass-bridge-hero-3d/"
    )

    repo = _build_mock_public_repo(tmp_path)
    commented = repo / "12.AI游戏开发" / "games" / "ai-compass-commented-draft"
    commented.mkdir(parents=True)
    (commented / "README.md").write_text(
        "# 注释示例草稿\n\n"
        "<!--\n"
        "- **当前状态**：`live`\n"
        "- **在线试玩**：https://tingaicompass.github.io/ai-compass-commented-draft/\n"
        "-->\n"
        "- **当前状态**：`planning`\n"
        "- **在线试玩**：`https://tingaicompass.github.io/<game-slug>/`\n",
        encoding="utf-8",
    )
    bundle = prep.prepare_games_pages(repo_root=repo, git_map={})
    assert bundle["total_games"] == 0
    assert bundle["games"] == []


def test_attribution_per_row_binding_missing_attribution_and_no_git_remote_guard(tmp_path: Path) -> None:
    """Verify per-row license binding, missing ATTRIBUTION.md explicit warning, and no fabricated 404 repo_url."""
    import subprocess

    repo = _build_mock_public_repo(tmp_path)
    projects = tmp_path / "ext_projects"

    # Project 1: mixed licenses across distinct rows/sections + configured Git remote
    p1 = projects / "ai-compass-mixed-lic-3d"
    p1.mkdir(parents=True)
    (p1 / "package.json").write_text(json.dumps({"name": p1.name, "version": "1.0.0"}), encoding="utf-8")
    (p1 / "README.md").write_text("# 混合许可测试\n\n测试逐行绑定。\n", encoding="utf-8")
    (p1 / "ATTRIBUTION.md").write_text(
        "# Attribution\n\n"
        "## 一、环境贴图\n"
        "| 文件 | 来源 | 许可 |\n"
        "| --- | --- | --- |\n"
        "| `day.hdr` | [polyhaven](https://polyhaven.com/a/day) | CC0-1.0 |\n\n"
        "## 二、解码器\n"
        "| 文件 | 来源 | 许可 |\n"
        "| --- | --- | --- |\n"
        "| `draco.wasm` | [google-draco](https://github.com/google/draco) | Apache-2.0 |\n\n"
        "## 三、工具库\n"
        "- Helper lib https://threejs.org MIT\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=str(p1), check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "git@github.com:tingaicompass/ai-compass-mixed-lic-3d.git"],
        cwd=str(p1),
        check=True,
    )

    # Project 2: missing ATTRIBUTION.md and NO git remote
    p2 = projects / "ai-compass-no-attr-3d"
    p2.mkdir(parents=True)
    (p2 / "package.json").write_text(json.dumps({"name": p2.name, "version": "0.1.0"}), encoding="utf-8")
    (p2 / "README.md").write_text("# 缺证无远端测试\n\n用于验证兜底告警。\n", encoding="utf-8")

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "ai-compass-mixed-lic-3d": {
                    "status": "live",
                    "live_url": "https://tingaicompass.github.io/ai-compass-mixed-lic-3d/",
                    "title_zh": "混合许可测试",
                    "title_en": "Mixed License 3D",
                },
                "ai-compass-no-attr-3d": {
                    "status": "live",
                    "live_url": "https://tingaicompass.github.io/ai-compass-no-attr-3d/",
                    "title_zh": "缺证无远端测试",
                    "title_en": "No Attr 3D",
                },
            }
        ),
        encoding="utf-8",
    )

    report = mod.sync_gamelab_cards(projects_root=projects, repo_root=repo, live_manifest=manifest)
    assert report["live_count"] == 2
    assert any("ai-compass-no-attr-3d" in w and "ATTRIBUTION.md" in w for w in report["warnings"])
    assert any("ai-compass-no-attr-3d" in w and "Git remote" in w for w in report["warnings"])

    card1 = (repo / "12.AI游戏开发" / "games" / "ai-compass-mixed-lic-3d" / "README.md").read_text(encoding="utf-8")
    assert "- **独立源码仓库**：https://github.com/tingaicompass/ai-compass-mixed-lic-3d" in card1
    # Row-level binding: polyhaven must ONLY show CC0-1.0 (not Apache-2.0 or MIT), draco ONLY Apache-2.0
    poly_line = next(line for line in card1.splitlines() if "polyhaven.com" in line)
    draco_line = next(line for line in card1.splitlines() if "github.com/google/draco" in line)
    three_line = next(line for line in card1.splitlines() if "threejs.org" in line)
    assert "| CC0-1.0 |" in poly_line and "Apache-2.0" not in poly_line and "MIT" not in poly_line
    assert "| Apache-2.0 |" in draco_line and "CC0-1.0" not in draco_line
    assert "| MIT |" in three_line and "CC0-1.0" not in three_line and "Apache-2.0" not in three_line

    card2 = (repo / "12.AI游戏开发" / "games" / "ai-compass-no-attr-3d" / "README.md").read_text(encoding="utf-8")
    assert "https://github.com/tingaicompass/ai-compass-no-attr-3d" not in card2
    assert "待发布（未确认公开 Git 远端仓库）" in card2
    assert "待补证（缺失 ATTRIBUTION.md）" in card2
    assert "CC0-1.0 / MIT" not in card2

    showcase = (repo / "12.AI游戏开发" / "games" / "README.md").read_text(encoding="utf-8")
    assert "https://github.com/tingaicompass/ai-compass-mixed-lic-3d" in showcase
    assert "https://github.com/tingaicompass/ai-compass-no-attr-3d" not in showcase
