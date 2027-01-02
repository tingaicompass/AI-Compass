"""Tests for tools/privacy_guard.py."""

from __future__ import annotations

import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import privacy_guard as guard  # noqa: E402


def test_privacy_guard_blocks_all_leak_categories() -> None:
    samples = [
        ("local_home_path", "path = '" + "/" + "Users" + "/alice/code/demo'\n"),
        ("local_home_path", "win = 'C:\\\\" + "Users\\\\alice\\\\repo'\n"),
        ("private_sibling_repo", "repo = '" + "AI-Compass-" + "InternalTool'\n"),
        ("private_sibling_repo", "repo = '" + "AI-Compass-" + "Studio'\n"),
        ("private_sibling_repo", "repo = '" + "AI-Compass-" + "Clipper'\n"),
        ("private_sibling_repo", "repo = '" + "AI-Compass-" + "Remixer'\n"),
        ("private_sibling_repo", "repo = '" + "AI-Compass-" + "Assets'\n"),
        ("private_sibling_repo", "repo = '" + "AI-Compass-" + "GEO'\n"),
        ("private_sibling_repo", "repo = '" + "AI-Compass-" + "Media-Kit'\n"),
        ("private_sibling_repo", "skill = '" + "ai-compass-" + "studio'\n"),
        ("private_sibling_repo", "skill = '" + "ai-compass-" + "studio-publish-orchestrator'\n"),
        ("private_sibling_repo", "skill = '" + "ai-compass-" + "remixer'\n"),
        ("private_sibling_repo", "skill = '" + "ai-compass-" + "assets'\n"),
        ("private_sibling_repo", "from " + "ai_compass_" + "internal import helper\n"),
        ("private_cloud_endpoint_or_lan", "host = 'demo.cn-beijing." + "maas." + "aliyuncs.com'\n"),
        ("private_cloud_endpoint_or_lan", "dns = '" + "192.168." + "5.1'\n"),
        ("creator_admin_url", "url: https://" + "creator." + "douyin.com" + "/manage\n"),
        ("creator_admin_url", "url: https://" + "studio." + "youtube.com" + "/channel/demo\n"),
        ("creator_admin_url", "url: https://" + "member." + "bilibili.com" + "/platform/home\n"),
        ("creator_admin_url", "url: https://" + "mp." + "weixin.qq.com/cgi-bin/home\n"),
        ("internal_metadata_key", "  " + "paid_" + "users: 9\n"),
        ("internal_metadata_key", '{"x":{"' + "paid_" + 'users":42,"media_' + 'id":"123"}}\n'),
        ("internal_metadata_key", "  " + "creator_backend_" + "url: https://example.com\n"),
        ("internal_metadata_key", "  " + "wemedia_" + "id: W123\n"),
        ("secret_token_prefix", "key = '" + "sk-" + "A" * 24 + "'\n"),
        ("blocked_internal_workspace_ref", "ref: `" + "Moss" + "Dev/1.coding`\n"),
        ("blocked_internal_workspace_ref", "dir: `my_" + "moss" + "dev_backup/file.py`\n"),
        ("blocked_placeholder_video_id", "vid = '" + "M7lc1" + "UVf-VE'\n"),
        ("blocked_personal_network_ref", "proxy: " + chr(0x901F) + chr(0x535A) + chr(0x58EB) + "\n"),
    ]
    for expected_rule, content in samples:
        hits = guard.scan_text("sample.txt", content)
        rules = {h["rule"] for h in hits}
        assert expected_rule in rules, f"Expected {expected_rule}, got {hits}"


def test_privacy_guard_allows_legitimate_public_urls_and_handles() -> None:
    clean_text = "\n".join(
        [
            "Public TikTok: https://www.tiktok.com/@ai_compass_ai",
            "Huawei course: https://classroom.devcloud.huaweicloud.com/home/course/all",
            "Public WeChat article: https://mp.weixin.qq.com/s/abcdef123456",
            "Public Sohu profile: https://mp.sohu.com/profile?xpt=NWYxOGU3NGQtMDkxNS00YzI3",
            "Bilibili: https://www.bilibili.com/video/BV1oPSxzuENV/",
            "YouTube: https://www.youtube.com/watch?v=A3NKZHA0vuo",
            "Allowed repo markers: ai-compass-weekly-highlight-sync, ai-compass-site, ai-compass-weekly-hero-v1",
            "Public 3D games: AI-Compass-Marble-Gear-3D, AI-Compass-Bridge-Hero-3D, AI-Compass-GameLab, ai-compass-sky-tower-3d",
            "AI-Compass is an open-source knowledge hub.",
        ]
    )
    assert guard.scan_text("clean.md", clean_text) == []


def test_privacy_guard_scans_directory_and_exits_nonzero_on_violation(tmp_path: Path) -> None:
    (tmp_path / "ok.md").write_text("# Clean Doc\n", encoding="utf-8")
    assert guard.main(["--scan-dir", str(tmp_path), "--check"]) == 0

    (tmp_path / "leak.yaml").write_text("  " + "paid_" + "users: 5\n", encoding="utf-8")
    assert guard.main(["--scan-dir", str(tmp_path), "--check"]) == 1


def test_static_demo_directory_and_nested_script(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    (tmp_path / "index.html").write_text('<script type="module" src="./assets/app.js"></script>', encoding="utf-8")
    (tmp_path / "poster.webp").write_bytes(b"RIFF\x00WEBP")
    (tmp_path / "demo-meta.json").write_text('{"schema":"ai-compass-cg3d-demo-v1"}', encoding="utf-8")
    script = assets / "app.js"
    script.write_text("window.__CG3D_SCENE__ = {};", encoding="utf-8")
    report = guard.scan_repository(scan_dir=tmp_path)
    assert report["passed"] and report["scanned_files"] == 3
    script.write_text("const source = '/" + "Users" + "/example/src/scene.ts';", encoding="utf-8")
    report = guard.scan_repository(scan_dir=tmp_path)
    assert not report["passed"] and report["violations"][0]["path"] == "assets/app.js"


def test_static_demo_metadata_privacy(tmp_path: Path) -> None:
    demo = tmp_path / "demos" / "attention"
    demo.mkdir(parents=True)
    (demo / "index.html").write_text('<main><canvas></canvas></main>', encoding="utf-8")
    meta = demo / "demo-meta.json"
    meta.write_text('{"title_en":"Self-attention","poster_url":"/demos/attention/poster.webp"}', encoding="utf-8")
    assert guard.main(["--scan-dir", str(tmp_path), "--check"]) == 0
    meta.write_text('{"nested":{"source":"AI-Compass-' + 'InternalTool"}}', encoding="utf-8")
    report = guard.scan_repository(scan_dir=tmp_path)
    assert not report["passed"]
    assert any(v["path"] == "demos/attention/demo-meta.json" and v["rule"] == "private_sibling_repo"
               for v in report["violations"])
    assert guard.main(["--scan-dir", str(tmp_path), "--check"]) == 1
