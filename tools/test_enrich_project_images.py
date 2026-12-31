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


def test_parse_github_org_and_default_image_filter() -> None:
    assert epi.parse_github_org("https://github.com/Mininglamp-OSS") == "Mininglamp-OSS"
    assert epi.parse_github_org("https://github.com/voidzero-dev/?tab=repositories") == "voidzero-dev"
    assert epi.parse_github_org("https://github.com/owner/repo") is None
    assert epi.parse_github_org("https://github.com/topics") is None
    assert epi.parse_github_org("https://example.com/Mininglamp-OSS") is None

    assert epi._is_default_github_org_image("https://github.githubassets.com/images/modules/open_graph/github-logo.png") is True
    assert epi._is_default_github_org_image("https://avatars.githubusercontent.com/u/12345?v=4") is True
    assert epi._is_default_github_org_image("https://opengraph.githubassets.com/1/acme") is True
    assert epi._is_default_github_org_image("https://cdn.example.com/custom-org-banner.png") is False


def test_resolve_github_org_prefers_representative_repo_and_excludes_dot_github(tmp_path: Path) -> None:
    md_path = tmp_path / "5.AI产品" / "5.AI产品.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(
        "# 5.AI产品\n\n"
        '<a id="void-item"></a>\n'
        "## Void – 开源的全栈开发部署工具\n"
        "<!-- ai-compass:meta status=active pushed=2026-12-20 stars=na checked=2026-12-30 -->\n\n"
        "Desc.\n\n"
        '<a id="octo-item"></a>\n'
        "## Octo – AI-native 团队协作平台\n"
        "<!-- ai-compass:meta status=active pushed=2026-12-20 stars=na checked=2026-12-30 -->\n\n"
        "Desc.\n\n"
        '<a id="anysearch-item"></a>\n'
        "## AnySearch – 搜索引擎\n"
        "<!-- ai-compass:meta status=active pushed=2026-12-20 stars=na checked=2026-12-30 -->\n\n"
        "Desc.\n",
        encoding="utf-8",
    )
    index_data = {
        "schema_version": 1,
        "generated_at": "2026-12-30T00:00:00Z",
        "scope_files": 1,
        "summary": {"total": 3, "active": 3, "stale": 0, "archived": 0, "dead": 0, "with_image": 0, "open_source": 0},
        "topics": [],
        "projects": [
            {
                "id": "5::void-item",
                "title": "Void – 开源的全栈开发部署工具",
                "topic_id": "5",
                "repo_path": "5.AI产品/5.AI产品.md",
                "anchor": "void-item",
                "primary_url": "https://github.com/voidzero-dev",
                "github_repo": None,
                "hf_repo": None,
                "lifecycle": "active",
                "has_image": False,
                "image_url": "",
                "image_source": "none",
            },
            {
                "id": "5::octo-item",
                "title": "Octo – AI-native 团队协作平台",
                "topic_id": "5",
                "repo_path": "5.AI产品/5.AI产品.md",
                "anchor": "octo-item",
                "primary_url": "https://github.com/Mininglamp-OSS",
                "github_repo": None,
                "hf_repo": None,
                "lifecycle": "active",
                "has_image": False,
                "image_url": "",
                "image_source": "none",
            },
            {
                "id": "5::anysearch-item",
                "title": "AnySearch – 搜索引擎",
                "topic_id": "5",
                "repo_path": "5.AI产品/5.AI产品.md",
                "anchor": "anysearch-item",
                "primary_url": "https://github.com/anysearch-ai",
                "github_repo": None,
                "hf_repo": None,
                "lifecycle": "active",
                "has_image": False,
                "image_url": "",
                "image_source": "none",
            },
        ],
    }
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")

    seen_auth: list[str | None] = []

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        headers = kwargs.get("headers") or {}
        if "/orgs/voidzero-dev/repos" in url:
            seen_auth.append(headers.get("Authorization"))
            return 200, {}, json.dumps(
                [
                    {"full_name": "voidzero-dev/.github", "stargazers_count": 9999, "archived": False, "fork": False},
                    {"full_name": "voidzero-dev/vite-plus", "stargazers_count": 6843, "archived": False, "fork": False},
                    {"full_name": "voidzero-dev/void", "stargazers_count": 834, "archived": False, "fork": False},
                ]
            ).encode()
        if url == "https://api.github.com/repos/voidzero-dev/void/readme":
            content = base64.b64encode(b"![hero](docs/void-hero.png)\n").decode()
            return 200, {}, json.dumps(
                {
                    "encoding": "base64",
                    "content": content,
                    "download_url": "https://raw.githubusercontent.com/voidzero-dev/void/main/README.md",
                }
            ).encode()
        if url == "https://raw.githubusercontent.com/voidzero-dev/void/main/docs/void-hero.png":
            return 200, {"content-type": "image/png", "content-length": "48000"}, b""

        if "/orgs/Mininglamp-OSS/repos" in url:
            return 200, {}, json.dumps(
                [
                    {"full_name": "Mininglamp-OSS/.github", "stargazers_count": 5000, "archived": False, "fork": False},
                    {"full_name": "Mininglamp-OSS/octo-server", "stargazers_count": 1128, "archived": False, "fork": False},
                    {"full_name": "Mininglamp-OSS/octo-web", "stargazers_count": 1231, "archived": False, "fork": False},
                ]
            ).encode()
        if url == "https://api.github.com/repos/Mininglamp-OSS/octo-web/readme":
            return 404, {}, b""
        if url == "https://raw.githubusercontent.com/Mininglamp-OSS/octo-web/HEAD/README.md":
            return 404, {}, b""
        if url == "https://opengraph.githubassets.com/1/Mininglamp-OSS/octo-web":
            return 200, {"content-type": "image/png", "content-length": "65000"}, b""

        # Simulate user-account 404 on /orgs/ and fallback to /users/ -> org HTML custom OG fallback
        if "/orgs/anysearch-ai/repos" in url:
            return 404, {}, b""
        if "/users/anysearch-ai/repos" in url:
            return 200, {}, b"[]"
        if url == "https://github.com/anysearch-ai":
            return (
                200,
                {"content-type": "text/html"},
                (
                    b'<meta property="og:image" content="https://avatars.githubusercontent.com/u/271186954?v=4" />'
                    b'<meta property="og:image" content="https://github.githubassets.com/images/modules/open_graph/github-logo.png" />'
                    b'<meta property="og:image" content="https://cdn.anysearch.example/brand-card.png" />'
                ),
            )
        if url == "https://cdn.anysearch.example/brand-card.png":
            return 200, {"content-type": "image/png", "content-length": "30000"}, b""
        raise AssertionError(f"unexpected url: {url}")

    import os

    prev = os.environ.get("GITHUB_TOKEN")
    os.environ["GITHUB_TOKEN"] = "tok-test"
    try:
        report = epi.enrich_images(tmp_path, index_path=idx_path, online_only=True, http_fn=fake_http)
    finally:
        if prev is None:
            os.environ.pop("GITHUB_TOKEN", None)
        else:
            os.environ["GITHUB_TOKEN"] = prev

    assert report["enriched"] == 3
    assert seen_auth == ["Bearer tok-test"]
    by_id = {p["id"]: p for p in json.loads(idx_path.read_text(encoding="utf-8"))["projects"]}
    assert by_id["5::void-item"]["image_url"] == "https://raw.githubusercontent.com/voidzero-dev/void/main/docs/void-hero.png"
    assert by_id["5::void-item"]["image_source"] == "github_readme"
    assert by_id["5::octo-item"]["image_url"] == "https://opengraph.githubassets.com/1/Mininglamp-OSS/octo-web"
    assert by_id["5::octo-item"]["image_source"] == "github_og"
    assert by_id["5::anysearch-item"]["image_url"] == "https://cdn.anysearch.example/brand-card.png"
    assert by_id["5::anysearch-item"]["image_source"] == "site_og"


def test_check_existing_image_url_head_and_get_magic_fallback() -> None:
    png_magic = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 64)
    webp_magic = b"RIFF\x24\x00\x00\x00WEBP" + (b"\x00" * 32)
    calls: list[tuple[str, str, int]] = []

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        method = kwargs.get("method", "GET")
        max_read = int(kwargs.get("max_read_bytes", 0))
        calls.append((url, method, max_read))
        if url.endswith("/head-ok.png"):
            return 200, {"Content-Type": "image/png", "Content-Length": "12000"}, b""
        if url.endswith("/head-405-magic.webp"):
            if method == "HEAD":
                return 405, {}, b""
            return 200, {"Content-Type": "application/octet-stream"}, webp_magic
        if url.endswith("/soft-404.png"):
            if method == "HEAD":
                return 200, {"Content-Type": "text/html"}, b""
            return 200, {"Content-Type": "text/html"}, b"<!DOCTYPE html><html><body>Not found</body></html>"
        if url.endswith("/gone.png"):
            return 404, {"Content-Type": "text/plain"}, b""
        if url.endswith("/timeout.png"):
            raise TimeoutError("timed out")
        if url.endswith("/html-lie.png"):
            if method == "HEAD":
                return 405, {}, b""
            return 200, {"Content-Type": "image/png"}, b"<html>blocked</html>"
        if url.endswith("/png-get.png"):
            if method == "HEAD":
                return 403, {}, b""
            return 206, {"Content-Type": "image/png"}, png_magic
        raise AssertionError(f"unexpected url: {url}")

    assert epi.check_existing_image_url("https://a.example/head-ok.png", http_fn=fake_http)["status"] == "alive"
    assert epi.check_existing_image_url("https://a.example/head-405-magic.webp", http_fn=fake_http)["magic_type"] == "image/webp"
    assert epi.check_existing_image_url("https://a.example/png-get.png", http_fn=fake_http)["status"] == "alive"
    soft = epi.check_existing_image_url("https://a.example/soft-404.png", http_fn=fake_http)
    assert soft["status"] == "broken" and soft["reason"] == "html_instead_of_image"
    gone = epi.check_existing_image_url("https://a.example/gone.png", http_fn=fake_http)
    assert gone["status"] == "broken" and gone["reason"] == "http_404"
    lie = epi.check_existing_image_url("https://a.example/html-lie.png", http_fn=fake_http)
    assert lie["status"] == "broken" and lie["reason"] == "html_instead_of_image"
    tout = epi.check_existing_image_url("https://a.example/timeout.png", http_fn=fake_http)
    assert tout["status"] == "unreachable" and tout["reason"] == "timeout"
    assert any(m == "GET" and mr == epi.EXISTING_IMAGE_GET_BYTES for _, m, mr in calls)


def test_audit_and_prune_broken_existing_images(tmp_path: Path) -> None:
    md_path = tmp_path / "2.0 Embedding模型" / "2.Embedding模型.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(
        "# 1.Legacy\n\n"
        "![legacy-dead](https://youke1.picui.cn/s1/dead-legacy.png)\n\n"
        '<a id="all-dead"></a>\n'
        "## All Dead\n"
        "<!-- ai-compass:meta status=active pushed=2026-12-20 stars=na checked=2026-12-30 -->\n\n"
        "[![dead](https://free.picui.cn/dead-only.png)](https://free.picui.cn/dead-only.png)\n\n"
        "Body prose.\n\n"
        '<a id="partial-dead"></a>\n'
        "## Partial Dead\n"
        "<!-- ai-compass:meta status=active pushed=2026-12-20 stars=na checked=2026-12-30 -->\n\n"
        '<img src="https://free.picui.cn/dead-first.png" alt="first" />\n'
        "![alive](https://i.postimg.cc/alive-second.png)\n\n"
        '<a id="has-cover"></a>\n'
        "## Has Cover\n"
        "<!-- ai-compass:meta status=active pushed=2026-12-20 stars=na checked=2026-12-30 -->\n"
        "<!-- ai-compass:cover start -->\n"
        '<p align="center"><img src="https://raw.githubusercontent.com/acme/repo/main/cover.png" width="760" /></p>\n'
        "<!-- ai-compass:cover end -->\n\n"
        "Timeout body ![uncertain](https://s21.ax1x.com/slow.png)\n",
        encoding="utf-8",
    )
    index_data = {
        "schema_version": 1,
        "generated_at": "2026-12-30T00:00:00Z",
        "scope_files": 1,
        "summary": {"total": 3, "active": 3, "stale": 0, "archived": 0, "dead": 0, "with_image": 3, "open_source": 0},
        "topics": [],
        "projects": [
            {
                "id": "2.0::all-dead",
                "title": "All Dead",
                "topic_id": "2.0",
                "repo_path": "2.0 Embedding模型/2.Embedding模型.md",
                "anchor": "all-dead",
                "primary_url": "https://example.com/all-dead",
                "github_repo": None,
                "hf_repo": None,
                "lifecycle": "active",
                "has_image": True,
                "image_url": "https://free.picui.cn/dead-only.png",
                "image_source": "existing",
            },
            {
                "id": "2.0::partial-dead",
                "title": "Partial Dead",
                "topic_id": "2.0",
                "repo_path": "2.0 Embedding模型/2.Embedding模型.md",
                "anchor": "partial-dead",
                "primary_url": "https://example.com/partial-dead",
                "github_repo": None,
                "hf_repo": None,
                "lifecycle": "active",
                "has_image": True,
                "image_url": "https://free.picui.cn/dead-first.png",
                "image_source": "existing",
            },
            {
                "id": "2.0::has-cover",
                "title": "Has Cover",
                "topic_id": "2.0",
                "repo_path": "2.0 Embedding模型/2.Embedding模型.md",
                "anchor": "has-cover",
                "primary_url": "https://github.com/acme/repo",
                "github_repo": "acme/repo",
                "hf_repo": None,
                "lifecycle": "active",
                "has_image": True,
                "image_url": "https://raw.githubusercontent.com/acme/repo/main/cover.png",
                "image_source": "github_readme",
            },
        ],
    }
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")

    def fake_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        if "cover.png" in url:
            raise AssertionError("cover block image must not be scanned")
        if "dead" in url:
            return 404, {}, b""
        if "alive" in url:
            return 200, {"content-type": "image/png", "content-length": "25000"}, b""
        if "slow.png" in url:
            raise TimeoutError("timed out")
        raise AssertionError(f"unexpected url: {url}")

    # Dry-run must not mutate files.
    orig_md = md_path.read_text(encoding="utf-8")
    orig_idx = idx_path.read_text(encoding="utf-8")
    dry = epi.audit_existing_images(tmp_path, index_path=idx_path, dry_run=True, prune_broken=False, http_fn=fake_http)
    assert dry["total_references"] == 5
    assert dry["h2_references"] == 4
    assert dry["legacy_outside_h2_references"] == 1
    assert dry["broken_references"] == 3
    assert dry["alive_references"] == 1
    assert dry["unreachable_references"] == 1
    assert md_path.read_text(encoding="utf-8") == orig_md
    assert idx_path.read_text(encoding="utf-8") == orig_idx

    # Prune removes only confirmed-broken references and resets only projects with no alive existing image.
    pruned_rep = epi.audit_existing_images(tmp_path, index_path=idx_path, dry_run=False, prune_broken=True, http_fn=fake_http)
    assert pruned_rep["pruned"]["removed_references"] == 3
    assert pruned_rep["pruned"]["reset_project_ids"] == ["2.0::all-dead"]
    assert pruned_rep["pruned"]["promoted_project_ids"] == ["2.0::partial-dead"]
    assert pruned_rep["pruned"]["pruned_unindexed_references"] == 1

    new_md = md_path.read_text(encoding="utf-8")
    assert "dead-legacy.png" not in new_md
    assert "dead-only.png" not in new_md
    assert "dead-first.png" not in new_md
    assert "https://i.postimg.cc/alive-second.png" in new_md
    assert "https://s21.ax1x.com/slow.png" in new_md
    assert "https://raw.githubusercontent.com/acme/repo/main/cover.png" in new_md

    new_idx = json.loads(idx_path.read_text(encoding="utf-8"))
    assert new_idx["summary"]["with_image"] == 2
    by_id = {p["id"]: p for p in new_idx["projects"]}
    assert by_id["2.0::all-dead"]["has_image"] is False
    assert by_id["2.0::all-dead"]["image_source"] == "none"
    assert by_id["2.0::all-dead"]["image_url"] is None
    assert by_id["2.0::partial-dead"]["has_image"] is True
    assert by_id["2.0::partial-dead"]["image_url"] == "https://i.postimg.cc/alive-second.png"
    assert by_id["2.0::has-cover"]["has_image"] is True


def test_insert_cover_skips_badge_block_preventing_double_badge(tmp_path: Path) -> None:
    """Regression test for P0-3: apply -> enrich -> apply must never duplicate badge or status-note."""
    from tools import apply_project_annotations as apa

    md_path = tmp_path / "3.2 Agent" / "3.2.1 demo.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(
        "# Demo\n\n## 目录\n\n1. [Alpha](#alpha)\n\n"
        '<a id="alpha"></a>\n'
        "## Alpha\n\n"
        "Alpha body.\n",
        encoding="utf-8",
    )
    proj = {
        "id": "3.2.1::alpha",
        "title": "Alpha",
        "topic_id": "3.2.1",
        "module_id": "3",
        "repo_path": "3.2 Agent/3.2.1 demo.md",
        "anchor": "alpha",
        "primary_url": "https://github.com/acme/alpha",
        "github_repo": "acme/alpha",
        "open_source": True,
        "stars": 300,
        "pushed_at": "2026-12-20",
        "lifecycle": "active",
        "status_reason": "github_active_within_365d",
        "has_image": False,
        "image_url": "",
        "image_source": "none",
        "summary": "Alpha demo tool.",
        "checked_at": "2026-12-31",
    }
    idx_path = tmp_path / "content-meta" / "projects_index.json"
    idx_path.parent.mkdir(parents=True)
    idx_path.write_text(json.dumps({"projects": [proj]}, ensure_ascii=False), encoding="utf-8")

    # Step 1: apply_project_annotations inserts meta + badge
    apa.apply_annotations(tmp_path, index_path=idx_path)
    text_after_apply1 = md_path.read_text(encoding="utf-8")
    assert text_after_apply1.count("<!-- ai-compass:badge start -->") == 1

    # Step 2: enrich inserts cover AFTER meta + badge (never between them!)
    text_after_enrich, changed = epi.insert_cover_into_text(
        text_after_apply1, proj, "https://raw.githubusercontent.com/acme/alpha/main/hero.png"
    )
    assert changed is True
    assert text_after_enrich.index("<!-- ai-compass:meta ") < text_after_enrich.index("<!-- ai-compass:badge start -->")
    assert text_after_enrich.index("<!-- ai-compass:badge end -->") < text_after_enrich.index("<!-- ai-compass:cover start -->")
    md_path.write_text(text_after_enrich, encoding="utf-8")

    # Step 3: re-running apply_project_annotations must NOT duplicate badge
    apa.apply_annotations(tmp_path, index_path=idx_path)
    final_text = md_path.read_text(encoding="utf-8")
    assert final_text.count("<!-- ai-compass:badge start -->") == 1
    assert final_text.count("<!-- ai-compass:cover start -->") == 1


def test_apply_local_manifest_rejects_traversal_slug_and_oversized_webp(tmp_path: Path) -> None:
    import pytest

    _, idx_path = _setup_fixture(tmp_path)
    src_png = tmp_path / "render.png"
    src_png.write_bytes(_make_png_bytes(800, 420, (50, 100, 150)))

    # Path traversal and uppercase/invalid slugs must be rejected without writing files
    manifest = tmp_path / "bad_slug.json"
    manifest.write_text(
        json.dumps(
            {
                "items": [
                    {"id": "3.2.1::alpha", "source_path": str(src_png), "slug": "../escape"},
                    {"id": "3.2.1::beta", "source_path": str(src_png), "slug": "UPPER_BAD"},
                    {"id": "3.2.1::gamma", "source_path": str(src_png), "slug": "nested/dir"},
                ]
            }
        ),
        encoding="utf-8",
    )
    report = epi.enrich_images(tmp_path, index_path=idx_path, apply_manifest=manifest)
    assert report["apply_manifest"]["applied"] == 0
    assert len(report["apply_manifest"]["errors"]) == 3
    assert all(e["error"].startswith("invalid_slug:") for e in report["apply_manifest"]["errors"])
    assert not (tmp_path / "picture" / "escape.webp").exists()

    # convert_image_bytes_to_webp must raise ValueError instead of silently writing an oversized WebP
    dest = tmp_path / "picture" / "projects" / "too-big.webp"
    with pytest.raises(ValueError, match="max_bytes"):
        epi.convert_image_bytes_to_webp(_make_png_bytes(800, 420, (12, 34, 56)), dest, max_bytes=10)
    assert not dest.exists()


def test_headers_case_400_451_dns_reverse_offset_delete_hf_branch_and_gc_orphans(tmp_path: Path) -> None:
    import socket
    import urllib.error

    # 400, 451, and DNS failures degrade conservatively to unreachable (never broken)
    def err_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        if url.endswith("/400.png"):
            return 400, {}, b""
        if url.endswith("/451.png"):
            raise urllib.error.HTTPError(url, 451, "Unavailable For Legal Reasons", hdrs=None, fp=None)  # type: ignore[arg-type]
        if url.endswith("/dns.png"):
            raise urllib.error.URLError(socket.gaierror("temp dns failure"))
        if url.endswith("/no-cl-huge.png"):
            if kwargs.get("method") == "HEAD":
                return 200, {"Content-Type": "image/png"}, b""  # Mixed-case header, no Content-Length
            return 200, {"Content-Type": "image/png"}, b"\x89PNG\r\n\x1a\n" + (b"x" * (epi.MAX_REMOTE_IMAGE_BYTES + 10))
        raise AssertionError(url)

    assert epi.check_existing_image_url("https://e.example/400.png", http_fn=err_http)["status"] == "unreachable"
    assert epi.check_existing_image_url("https://e.example/451.png", http_fn=err_http)["status"] == "unreachable"
    assert epi.check_existing_image_url("https://e.example/dns.png", http_fn=err_http)["status"] == "unreachable"

    # Missing Content-Length + oversized stream must be rejected in online_only mode
    ok, _, _ = epi._try_accept_or_cache_image(
        "https://e.example/no-cl-huge.png",
        slug="huge",
        remote_source="site_og",
        referer=None,
        repo_root=tmp_path,
        online_only=True,
        max_local_bytes=1024 * 1024,
        timeout=5.0,
        http_fn=err_http,
    )
    assert ok is False

    # Reverse column-offset deletion deletes the exact second occurrence without touching the first
    line = "keep ![a](https://ex/a.png) and drop ![a](https://ex/a.png) tail\n"
    second_start = line.rindex("![a]")
    second_end = second_start + len("![a](https://ex/a.png)")
    cleaned, count = epi._remove_broken_matches_from_file(
        line,
        [{"line_no": 1, "col_start": second_start, "col_end": second_end, "raw_match": "![a](https://ex/a.png)"}],
    )
    assert count == 1
    assert cleaned == "keep ![a](https://ex/a.png) and drop tail\n"

    # HF README auto-detects non-main default branch (master)
    def hf_http(url: str, **kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        if url == "https://huggingface.co/api/models/acme/legacy-hf":
            return 200, {}, json.dumps({"defaultBranch": "master"}).encode()
        if url == "https://huggingface.co/acme/legacy-hf/raw/master/README.md":
            return 200, {}, b"![arch](docs/arch.png)\n"
        if url == "https://huggingface.co/acme/legacy-hf/resolve/master/docs/arch.png":
            return 200, {"Content-Type": "image/png", "Content-Length": "40000"}, b""
        return 404, {}, b""

    ok_hf, hf_url, hf_src = epi.resolve_image_for_project(
        {"topic_id": "1.3", "anchor": "legacy-hf", "hf_repo": "acme/legacy-hf", "primary_url": "https://huggingface.co/acme/legacy-hf"},
        repo_root=tmp_path,
        online_only=True,
        http_fn=hf_http,
    )
    assert ok_hf is True
    assert hf_url == "https://huggingface.co/acme/legacy-hf/resolve/master/docs/arch.png"
    assert hf_src == "site_og"

    # --gc-orphans dry-run / --check / --apply
    media_dir = tmp_path / "picture" / "projects"
    media_dir.mkdir(parents=True, exist_ok=True)
    (media_dir / "used.webp").write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
    (media_dir / "orphan1.webp").write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
    (tmp_path / "content-meta").mkdir(parents=True, exist_ok=True)
    idx = tmp_path / "content-meta" / "projects_index.json"
    idx.write_text(json.dumps({"projects": [{"id": "1::u", "image_url": "picture/projects/used.webp"}]}), encoding="utf-8")

    dry_gc = epi.gc_orphan_images(tmp_path, index_path=idx, apply=False)
    assert dry_gc["orphan_count"] == 1
    assert dry_gc["orphans"] == ["orphan1.webp"]
    assert (media_dir / "orphan1.webp").is_file()
    assert epi.main(["--repo-root", str(tmp_path), "--index", str(idx), "--gc-orphans", "--check"]) == 1

    apply_gc = epi.gc_orphan_images(tmp_path, index_path=idx, apply=True)
    assert apply_gc["deleted_count"] == 1
    assert not (media_dir / "orphan1.webp").exists()
    assert (media_dir / "used.webp").is_file()
    assert epi.main(["--repo-root", str(tmp_path), "--index", str(idx), "--gc-orphans", "--check"]) == 0
