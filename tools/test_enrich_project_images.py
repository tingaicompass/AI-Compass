from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from tools import enrich_project_images as epi


def _make_png_bytes(width: int = 1200, height: int = 630, color: tuple[int, int, int] = (24, 90, 180)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _setup_fixture(tmp_path: Path) -> tuple[Path, Path]:
    md_path = tmp_path / "3.2 Agent" / "3.2.1 编程Agent.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(
        """# 3.2.1 编程Agent

<a id="alpha"></a>
## Alpha GH
<!-- ai-compass:meta status=active pushed=2026-12-20 stars=500 checked=2026-12-30 -->

Alpha GH description.

<a id="beta"></a>
## Beta Site
<!-- ai-compass:meta status=active pushed=2026-12-10 stars=na checked=2026-12-30 -->

Beta Site description.

<a id="gamma"></a>
## Gamma Missing
<!-- ai-compass:meta status=active pushed=2026-12-01 stars=na checked=2026-12-30 -->

Gamma Missing description.
""",
        encoding="utf-8",
    )
    index_data = {
        "schema_version": 1,
        "generated_at": "2026-12-30T00:00:00Z",
        "scope_files": 1,
        "summary": {"total": 3, "active": 3, "stale": 0, "archived": 0, "dead": 0, "with_image": 0, "open_source": 1},
        "topics": [],
        "projects": [
            {
                "id": "3.2.1::alpha",
                "title": "Alpha GH",
                "topic_id": "3.2.1",
                "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
                "anchor": "alpha",
                "primary_url": "https://github.com/acme/alpha",
                "github_repo": "acme/alpha",
                "hf_repo": None,
                "lifecycle": "active",
                "has_image": False,
                "image_url": "",
                "image_source": "none",
                "summary": "Alpha GH description.",
            },
            {
                "id": "3.2.1::beta",
                "title": "Beta Site",
                "topic_id": "3.2.1",
                "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
                "anchor": "beta",
                "primary_url": "https://beta.example.com/",
                "github_repo": None,
                "hf_repo": None,
                "lifecycle": "active",
                "has_image": False,
                "image_url": "",
                "image_source": "none",
                "summary": "Beta Site description.",
            },
            {
                "id": "3.2.1::gamma",
                "title": "Gamma Missing",
                "topic_id": "3.2.1",
                "repo_path": "3.2 Agent/3.2.1 编程Agent.md",
                "anchor": "gamma",
                "primary_url": "https://gamma.example.com/",
                "github_repo": None,
                "hf_repo": None,
                "lifecycle": "active",
                "has_image": False,
                "image_url": "",
                "image_source": "none",
                "summary": "Gamma Missing description.",
            },
        ],
    }
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path, idx_path


def test_extract_readme_and_og_filters_badges() -> None:
    readme = """
![build](https://img.shields.io/badge/build-passing-green.svg)
![stars](https://api.star-history.com/svg?repos=acme/alpha)
<img src="assets/screenshot.png" alt="Preview" />
"""
    cands = epi.extract_readme_image_candidates(
        readme,
        resolver=lambda u: epi.normalize_github_image_url(u, "acme/alpha", "main", ""),
    )
    assert cands == ["https://raw.githubusercontent.com/acme/alpha/main/assets/screenshot.png"]

    html_doc = (
        '<head>'
        '<meta content="/og/cover.png" property="og:image" />'
        '<meta name="twitter:image" content="https://cdn.example.com/tw.png" />'
        '</head>'
    )
    ogs = epi.extract_meta_og_images(html_doc, "https://beta.example.com/docs")
    assert ogs == ["https://beta.example.com/og/cover.png", "https://cdn.example.com/tw.png"]


def test_enrich_online_only_github_readme_and_site_og(tmp_path: Path) -> None:
    md_path, idx_path = _setup_fixture(tmp_path)
    readme_md = (
        "![badge](https://img.shields.io/badge/ci-ok-blue.svg)\n"
        "![hero](docs/hero.png)\n"
    )
    readme_b64 = base64.b64encode(readme_md.encode()).decode()

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        if url == "https://api.github.com/repos/acme/alpha/readme":
            return 200, {}, json.dumps(
                {
                    "encoding": "base64",
                    "content": readme_b64,
                    "download_url": "https://raw.githubusercontent.com/acme/alpha/main/README.md",
                }
            ).encode()
        if url == "https://raw.githubusercontent.com/acme/alpha/main/docs/hero.png":
            return 200, {"content-type": "image/png", "content-length": "50000"}, b""
        if url == "https://beta.example.com/":
            return 200, {"content-type": "text/html"}, b'<meta property="og:image" content="https://cdn.example.com/beta.jpg">'
        if url == "https://cdn.example.com/beta.jpg":
            return 200, {"content-type": "image/jpeg", "content-length": "42000"}, b""
        if url == "https://gamma.example.com/":
            return 200, {"content-type": "text/html"}, b"<html><head></head></html>"
        raise AssertionError(f"unexpected url: {url}")

    manifest_out = tmp_path / "missing.json"
    report = epi.enrich_images(
        tmp_path,
        index_path=idx_path,
        online_only=True,
        export_manifest=manifest_out,
        http_fn=fake_http,
    )
    assert report["enriched"] == 2
    assert report["failed"] == 1
    assert report["exported_missing"] == 1

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    assert idx["summary"]["with_image"] == 2
    by_id = {p["id"]: p for p in idx["projects"]}
    assert by_id["3.2.1::alpha"]["image_source"] == "github_readme"
    assert by_id["3.2.1::beta"]["image_source"] == "site_og"
    assert by_id["3.2.1::gamma"]["has_image"] is False

    md_text = md_path.read_text(encoding="utf-8")
    assert md_text.count("<!-- ai-compass:cover start -->") == 2
    assert "https://raw.githubusercontent.com/acme/alpha/main/docs/hero.png" in md_text
    assert "https://cdn.example.com/beta.jpg" in md_text

    # Re-running is idempotent (only gamma remains as candidate).
    report2 = epi.enrich_images(tmp_path, index_path=idx_path, online_only=True, http_fn=fake_http)
    assert report2["candidates"] == 1
    assert report2["enriched"] == 0
    assert md_path.read_text(encoding="utf-8") == md_text

    missing = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert missing["count"] == 1
    assert missing["items"][0]["id"] == "3.2.1::gamma"


def test_github_og_fallback_and_hotlink_local_webp(tmp_path: Path) -> None:
    md_path, idx_path = _setup_fixture(tmp_path)
    png_blob = _make_png_bytes(1200, 630, (30, 120, 210))

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        headers = kwargs.get("headers") or {}
        if "api.github.com/repos/acme/alpha/readme" in url:
            return 404, {}, b""
        if "raw.githubusercontent.com/acme/alpha/HEAD/README.md" in url:
            return 404, {}, b""
        if url == "https://opengraph.githubassets.com/1/acme/alpha":
            return 200, {"content-type": "image/png", "content-length": "80000"}, b""
        if url == "https://beta.example.com/":
            return 200, {"content-type": "text/html"}, b'<meta property="og:image" content="https://hotlink.example.com/pic.png">'
        if url == "https://hotlink.example.com/pic.png":
            if headers.get("Referer"):
                return 200, {"content-type": "image/png", "content-length": str(len(png_blob))}, png_blob
            return 403, {}, b""
        if url == "https://gamma.example.com/":
            return 200, {"content-type": "text/html"}, b"<html></html>"
        raise AssertionError(f"unexpected url: {url}")

    report = epi.enrich_images(tmp_path, index_path=idx_path, online_only=False, http_fn=fake_http)
    assert report["enriched"] == 2
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in idx["projects"]}
    assert by_id["3.2.1::alpha"]["image_source"] == "github_og"
    assert by_id["3.2.1::beta"]["image_source"] == "local_webp"
    local_file = tmp_path / by_id["3.2.1::beta"]["image_url"]
    assert local_file.is_file()
    assert local_file.stat().st_size <= epi.MAX_WEBP_BYTES
    with Image.open(local_file) as im:
        assert im.width <= epi.MAX_IMAGE_WIDTH
    assert "../picture/projects/3-2-1-beta.webp" in md_path.read_text(encoding="utf-8")


def test_apply_local_manifest_and_max_local_mb_cap(tmp_path: Path) -> None:
    md_path, idx_path = _setup_fixture(tmp_path)
    src_png = tmp_path / "render.png"
    src_png.write_bytes(_make_png_bytes(1400, 900, (12, 80, 140)))
    manifest = tmp_path / "apply.json"
    manifest.write_text(
        json.dumps({"items": [{"id": "3.2.1::gamma", "source_path": str(src_png)}]}),
        encoding="utf-8",
    )

    report = epi.enrich_images(tmp_path, index_path=idx_path, apply_manifest=manifest)
    assert report["apply_manifest"]["applied"] == 1
    assert report["apply_manifest"]["errors"] == []

    webp_path = tmp_path / "picture" / "projects" / "3-2-1-gamma.webp"
    assert webp_path.is_file()
    assert webp_path.stat().st_size <= epi.MAX_WEBP_BYTES
    assert "../picture/projects/3-2-1-gamma.webp" in md_path.read_text(encoding="utf-8")

    # Enforce hard cap when max_local_mb is tiny.
    manifest2 = tmp_path / "apply2.json"
    manifest2.write_text(
        json.dumps({"items": [{"id": "3.2.1::beta", "source_path": str(src_png)}]}),
        encoding="utf-8",
    )
    report_cap = epi.enrich_images(tmp_path, index_path=idx_path, apply_manifest=manifest2, max_local_mb=0.0001)
    assert report_cap["apply_manifest"]["applied"] == 0
    assert report_cap["apply_manifest"]["errors"][0]["error"] == "max_local_mb_exceeded"


def test_enrich_survives_unicode_and_unexpected_probe_errors(tmp_path: Path) -> None:
    md_path, idx_path = _setup_fixture(tmp_path)

    def flaky_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        if "alpha" in url and "readme" in url:
            raise UnicodeEncodeError("ascii", url, 10, 13, "ordinal not in range(128)")
        if "alpha" in url and "opengraph" in url:
            return 200, {"content-type": "image/png", "content-length": "80000"}, b""
        if "beta.example.com" in url:
            raise ValueError("bad status")
        if "gamma.example.com" in url:
            raise RuntimeError("boom")
        return 404, {}, b""

    report = epi.enrich_images(tmp_path, index_path=idx_path, online_only=True, workers=2, http_fn=flaky_http)
    assert report["enriched"] == 1
    assert report["failed"] == 2
    assert report["errors"][0]["id"] == "3.2.1::gamma"
    assert md_path.is_file()


def test_insert_cover_matches_anchor_before_duplicate_title() -> None:
    doc = (
        "# Topic\n\n"
        '<a id="weekly-item-1"></a>\n'
        "## Duplicate Tool\n"
        "<!-- ai-compass:meta status=active pushed=2026-12-01 stars=na checked=2026-12-30 -->\n\n"
        "First body.\n\n"
        '<a id="weekly-item-2"></a>\n'
        "## Duplicate Tool\n"
        "<!-- ai-compass:meta status=active pushed=2026-12-15 stars=na checked=2026-12-30 -->\n\n"
        "Second body.\n"
    )
    doc1, changed1 = epi.insert_cover_into_text(
        doc,
        {"anchor": "weekly-item-2", "title": "Duplicate Tool"},
        "../picture/projects/second.webp",
    )
    assert changed1 is True
    doc2, changed2 = epi.insert_cover_into_text(
        doc1,
        {"anchor": "weekly-item-1", "title": "Duplicate Tool"},
        "../picture/projects/first.webp",
    )
    assert changed2 is True
    # Re-applying is strictly idempotent.
    doc3, changed3 = epi.insert_cover_into_text(
        doc2,
        {"anchor": "weekly-item-2", "title": "Duplicate Tool"},
        "../picture/projects/second.webp",
    )
    assert changed3 is False
    assert doc3 == doc2
    assert doc2.count("<!-- ai-compass:cover start -->") == 2
    first_pos = doc2.index("first.webp")
    second_anchor_pos = doc2.index('id="weekly-item-2"')
    second_pos = doc2.index("second.webp")
    assert first_pos < second_anchor_pos < second_pos


def test_enrich_refreshes_existing_dead_links_report(tmp_path: Path) -> None:
    _, idx_path = _setup_fixture(tmp_path)
    report_path = tmp_path / "docs" / "dead-links-audit.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("# stale report\n", encoding="utf-8")

    src_png = tmp_path / "render.png"
    src_png.write_bytes(_make_png_bytes(1000, 600, (10, 100, 200)))
    manifest = tmp_path / "apply.json"
    manifest.write_text(
        json.dumps({"items": [{"id": "3.2.1::gamma", "source_path": str(src_png)}]}),
        encoding="utf-8",
    )

    report = epi.enrich_images(tmp_path, index_path=idx_path, apply_manifest=manifest)
    assert report["report_refreshed"] is True
    refreshed = report_path.read_text(encoding="utf-8")
    assert "| 含预览图 | 1 |" in refreshed
