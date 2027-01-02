#!/usr/bin/env python3
"""Read-only pre-release health check for Game Lab projects and public AI-Compass site output.

Design invariants:
1. Strictly read-only: NEVER modifies any source game repository or public repository files.
2. Zero hardcoded private workspace paths: pass the game directory via ``--gamelab-root``
   (or environment variable ``GAMELAB_PROJECTS_ROOT``).
3. Validates per game:
   - README.md exists, has a non-template H1 title, and passes privacy_guard.
   - WebP cover exists (``<= 300 KB``) with valid RIFF/WEBP header (and Pillow decode if installed).
   - ``ATTRIBUTION.md`` exists, passes privacy_guard, and contains no non-commercial license blockers.
   - Git ``origin`` remote configuration status (flags missing remote so 404 repo links are never published).
4. Optional ``--check-site`` chains ``tools/privacy_guard.py`` against both repo files and
   ``site/dist`` plus checks bilingual ``/demos/`` + ``/en/demos/`` static outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import privacy_guard as _privacy_guard
except ImportError:  # pragma: no cover
    from tools import privacy_guard as _privacy_guard  # type: ignore[no-redef]

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_GLOB = "ai-compass-*-3d"
MAX_COVER_BYTES = 300 * 1024  # 300 KB ceiling

TEMPLATE_TITLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<[^>]+>"),
    re.compile(r"\bgame-XX-", re.IGNORECASE),
    re.compile(r"^(?:游戏名称|标题待定|潮汐航线|TODO|TBD|Template|Starter)\b", re.IGNORECASE),
)

KNOWN_COMMERCIAL_FRIENDLY_LICENSES = (
    "CC0-1.0",
    "CC0",
    "CC-BY-4.0",
    "MIT",
    "Apache-2.0",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
)

# Non-commercial / restrictive license phrases (checked with negation context guard)
NON_COMMERCIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CC-BY-NC", re.compile(r"\bCC[\s-]?BY(?:[\s-]?SA|[\s-]?ND)?[\s-]?NC(?:[\s-]?SA|[\s-]?ND)?\b", re.IGNORECASE)),
    ("NonCommercial", re.compile(r"\bnon[\s-]?commercial\b", re.IGNORECASE)),
    ("Research-Only", re.compile(r"\bresearch[\s-]?only\b", re.IGNORECASE)),
    ("GPL", re.compile(r"\bGPL(?:v[23](?:\.\d+)?|[-\s]?[23](?:\.\d+)?)?\b", re.IGNORECASE)),
    ("AGPL", re.compile(r"\bAGPL(?:v[13](?:\.\d+)?|[-\s]?[13](?:\.\d+)?)?\b", re.IGNORECASE)),
    ("SMPL-X", re.compile(r"\bSMPL[\s-]?X\b", re.IGNORECASE)),
    ("RMBG-1.4", re.compile(r"\bRMBG[\s-]?1\.4\b", re.IGNORECASE)),
    ("禁止商用", re.compile(r"(?:禁止商用|不可商用|仅限非商用|仅供学习交流|不得用于商业用途)")),
    ("All Rights Reserved", re.compile(r"\ball\s+rights\s+reserved\b", re.IGNORECASE)),
    ("QAL", re.compile(r"\bQAL\b")),
)

NEGATION_PREFIX_RE = re.compile(
    r"(?:非后期|非|无|不含|不包含|不是|不适用|排除|排除掉|no|not|without|non-?)\s*$",
    re.IGNORECASE,
)

COVER_CANDIDATES: tuple[str, ...] = (
    "cover.webp",
    "public/cover.webp",
    "docs/cover.webp",
    "assets/cover.webp",
)


@dataclass
class CheckItem:
    name: str
    status: str  # PASS | WARN | BLOCK
    detail: str


@dataclass
class GameCheckResult:
    slug: str
    status: str  # READY | WARN | BLOCK
    title: str = ""
    git_remote: str = ""
    cover_rel: str = ""
    cover_bytes: int = 0
    attribution_rel: str = ""
    checks: list[CheckItem] = field(default_factory=list)


def _discover_game_dirs(gamelab_root: Path) -> list[Path]:
    resolved = gamelab_root.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"GameLab root directory does not exist: {resolved}")

    # Support pointing directly at a single game repo directory
    if (resolved / "package.json").is_file() or (resolved / "project.godot").is_file():
        return [resolved]

    found = sorted(p for p in resolved.glob(PROJECT_GLOB) if p.is_dir())
    if found:
        return found

    # Fallback: direct subdirectories containing package.json or project.godot
    fallback = sorted(
        p
        for p in resolved.iterdir()
        if p.is_dir()
        and not p.name.startswith(".")
        and ((p / "package.json").is_file() or (p / "project.godot").is_file())
    )
    return fallback


def _check_readme(game_dir: Path) -> tuple[CheckItem, str]:
    readme_path = game_dir / "README.md"
    if not readme_path.is_file():
        return CheckItem("README 非模板标题", "BLOCK", "缺少 README.md"), ""

    text = readme_path.read_text(encoding="utf-8", errors="ignore")
    h1 = ""
    in_fence = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.startswith("# "):
            h1 = line[2:].strip()
            break

    if not h1:
        return CheckItem("README 非模板标题", "BLOCK", "README.md 缺少 `# ` 主标题"), ""

    for pat in TEMPLATE_TITLE_PATTERNS:
        if pat.search(h1):
            return CheckItem("README 非模板标题", "BLOCK", f"检测到模板占位标题：{h1}"), h1

    leaks = _privacy_guard.scan_text(f"{game_dir.name}/README.md", text)
    if leaks:
        rules = ", ".join(sorted({v["rule"] for v in leaks}))
        return CheckItem("README 非模板标题", "BLOCK", f"README.md 触发隐私/私仓规则：{rules}"), h1

    return CheckItem("README 非模板标题", "PASS", f"标题正常：{h1}"), h1


def _validate_webp_bytes(cover_path: Path) -> tuple[bool, int, str]:
    raw = cover_path.read_bytes()
    size = len(raw)
    if size == 0:
        return False, 0, "封面文件为空"
    if size > MAX_COVER_BYTES:
        return False, size, f"封面体积超限（{size / 1024:.1f} KB > 300 KB）"
    if size < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        return False, size, "文件头不是合法 RIFF/WEBP 格式"
    try:
        from PIL import Image

        with Image.open(cover_path, formats=["WEBP"]) as img:
            img.load()
            dims = f"{img.width}x{img.height}"
    except ImportError:
        dims = "header-ok"
    except Exception as exc:
        return False, size, f"WebP 解码校验失败：{exc}"
    return True, size, f"{size / 1024:.1f} KB ({dims})"


def _check_cover(game_dir: Path, repo_root: Path) -> tuple[CheckItem, str, int]:
    for rel in COVER_CANDIDATES:
        cand = game_dir / rel
        if cand.is_file():
            ok, size, note = _validate_webp_bytes(cand)
            if ok:
                return CheckItem("WebP 封面 (<=300KB)", "PASS", f"{rel} · {note}"), rel, size
            return CheckItem("WebP 封面 (<=300KB)", "BLOCK", f"{rel} · {note}"), rel, size

    public_cover = repo_root / "12.AI游戏开发" / "games" / game_dir.name / "cover.webp"
    if public_cover.is_file():
        ok, size, note = _validate_webp_bytes(public_cover)
        rel_pub = f"12.AI游戏开发/games/{game_dir.name}/cover.webp"
        if ok:
            return CheckItem("WebP 封面 (<=300KB)", "PASS", f"公开仓已存在 {rel_pub} · {note}"), rel_pub, size
        return CheckItem("WebP 封面 (<=300KB)", "BLOCK", f"公开仓封面无效 {rel_pub} · {note}"), rel_pub, size

    return (
        CheckItem(
            "WebP 封面 (<=300KB)",
            "WARN",
            "未检测到 cover.webp（支持根目录/public/docs/assets），上线前须压制 <=300 KB 的 16:9 WebP 封面",
        ),
        "",
        0,
    )


def _find_non_commercial_hits(text: str) -> list[str]:
    hits: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for label, pat in NON_COMMERCIAL_PATTERNS:
            for match in pat.finditer(line):
                raw_prefix = line[max(0, match.start() - 24) : match.start()]
                clean_prefix = re.sub(r"[*_`~]+", "", raw_prefix)
                if NEGATION_PREFIX_RE.search(clean_prefix):
                    continue
                hits.append(f"L{line_no}:{label}")
                break
    return hits


def _check_attribution(game_dir: Path) -> tuple[CheckItem, str]:
    attr_rel = ""
    attr_path: Path | None = None
    for cand_rel in ("ATTRIBUTION.md", "public/models/ATTRIBUTION.md"):
        cand = game_dir / cand_rel
        if cand.is_file():
            attr_rel = cand_rel
            attr_path = cand
            break

    if attr_path is None:
        return CheckItem("ATTRIBUTION.md 与禁商词", "BLOCK", "缺失 ATTRIBUTION.md（禁止在缺证状态下公开上线）"), ""

    text = attr_path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return CheckItem("ATTRIBUTION.md 与禁商词", "BLOCK", f"{attr_rel} 内容为空"), attr_rel

    leaks = _privacy_guard.scan_text(f"{game_dir.name}/{attr_rel}", text)
    if leaks:
        rules = ", ".join(sorted({v["rule"] for v in leaks}))
        return CheckItem("ATTRIBUTION.md 与禁商词", "BLOCK", f"{attr_rel} 触发隐私/私仓规则：{rules}"), attr_rel

    nc_hits = _find_non_commercial_hits(text)
    if nc_hits:
        sample = ", ".join(nc_hits[:5])
        return (
            CheckItem(
                "ATTRIBUTION.md 与禁商词",
                "BLOCK",
                f"{attr_rel} 命中疑似禁商/限制条款（{len(nc_hits)} 处：{sample}）",
            ),
            attr_rel,
        )

    found_lics = [
        lic
        for lic in KNOWN_COMMERCIAL_FRIENDLY_LICENSES
        if re.search(rf"(?<![A-Za-z0-9-]){re.escape(lic)}(?![A-Za-z0-9-])", text, re.IGNORECASE)
    ]
    if not found_lics and "原创" not in text and "程序化自产" not in text:
        return (
            CheckItem(
                "ATTRIBUTION.md 与禁商词",
                "WARN",
                f"{attr_rel} 存在且无禁商词，但未识别明确商用开源许可证（建议显式标注 CC0-1.0 / MIT / Apache-2.0）",
            ),
            attr_rel,
        )

    lic_desc = ", ".join(found_lics[:4]) if found_lics else "项目原创"
    return CheckItem("ATTRIBUTION.md 与禁商词", "PASS", f"{attr_rel} 无禁商词（识别许可：{lic_desc}）"), attr_rel


def _check_git_remote(game_dir: Path) -> tuple[CheckItem, str]:
    if not (game_dir / ".git").exists():
        return CheckItem("Git remote 配置", "WARN", "目录未初始化 .git，尚未关联公开远端仓库"), ""

    proc = subprocess.run(
        ["git", "-C", str(game_dir), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return (
            CheckItem(
                "Git remote 配置",
                "WARN",
                "未配置 origin remote（切勿硬拼 404 GitHub 链接，请先建公开仓并 git remote add origin）",
            ),
            "",
        )

    remote_url = proc.stdout.strip()
    if "github.com" not in remote_url.lower():
        return CheckItem("Git remote 配置", "WARN", f"origin 非 GitHub 公开托管地址：{remote_url}"), remote_url

    return CheckItem("Git remote 配置", "PASS", f"origin 已配置：{remote_url}"), remote_url


def _scan_dir_dedup(repo_root: Path, scan_dir: Path, seen_paths: set[Path]) -> dict[str, Any]:
    """Scan a directory with privacy_guard while skipping files already scanned in this run."""
    files = _privacy_guard._iter_candidate_files(repo_root, scan_dir=scan_dir)
    all_violations: list[dict[str, Any]] = []
    scanned_count = 0
    for rel_path, abs_path in files:
        resolved = abs_path.resolve()
        if resolved in seen_paths:
            continue
        try:
            raw = resolved.read_bytes()
        except OSError:
            continue
        if _privacy_guard._is_binary_bytes(raw):
            continue
        seen_paths.add(resolved)
        scanned_count += 1
        all_violations.extend(_privacy_guard.scan_text(rel_path, raw.decode("utf-8", errors="ignore")))
    return {
        "passed": len(all_violations) == 0,
        "scanned_files": scanned_count,
        "violation_count": len(all_violations),
        "violations": all_violations,
    }


def check_single_game(game_dir: Path, *, repo_root: Path) -> GameCheckResult:
    readme_item, title = _check_readme(game_dir)
    cover_item, cover_rel, cover_bytes = _check_cover(game_dir, repo_root)
    attr_item, attr_rel = _check_attribution(game_dir)
    remote_item, remote_url = _check_git_remote(game_dir)

    checks = [readme_item, cover_item, attr_item, remote_item]
    statuses = {c.status for c in checks}
    if "BLOCK" in statuses:
        overall = "BLOCK"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "READY"

    return GameCheckResult(
        slug=game_dir.name,
        status=overall,
        title=title,
        git_remote=remote_url,
        cover_rel=cover_rel,
        cover_bytes=cover_bytes,
        attribution_rel=attr_rel,
        checks=checks,
    )


def check_public_site(repo_root: Path, *, skip_scan_paths: set[Path] | None = None) -> dict[str, Any]:
    """Read-only verification of privacy_guard on repo + site/dist and bilingual demos artifacts."""
    resolved_repo = repo_root.expanduser().resolve()
    items: list[CheckItem] = []
    seen_paths: set[Path] = {p.resolve() for p in (skip_scan_paths or ())}

    repo_guard = _scan_dir_dedup(resolved_repo, resolved_repo, seen_paths) if seen_paths else _privacy_guard.scan_repository(resolved_repo)
    if not seen_paths:
        for _, p in _privacy_guard._iter_candidate_files(resolved_repo):
            seen_paths.add(p.resolve())
    if repo_guard["passed"]:
        items.append(
            CheckItem(
                "公开仓源码 privacy_guard",
                "PASS",
                f"扫描 {repo_guard['scanned_files']} 个文件，0 违规",
            )
        )
    else:
        items.append(
            CheckItem(
                "公开仓源码 privacy_guard",
                "BLOCK",
                f"检出 {repo_guard['violation_count']} 处违规（首个：{repo_guard['violations'][0]['path']}）",
            )
        )

    dist_dir = resolved_repo / "site" / "dist"
    if not dist_dir.is_dir():
        items.append(
            CheckItem(
                "site/dist 构建产物校验",
                "WARN",
                "site/dist 尚未构建，请先运行 `python tools/prepare_site_content.py && cd site && npm run build`",
            )
        )
    else:
        dist_guard = _scan_dir_dedup(resolved_repo, dist_dir, seen_paths)
        if dist_guard["passed"]:
            items.append(
                CheckItem(
                    "site/dist 产物 privacy_guard",
                    "PASS",
                    f"扫描 {dist_guard['scanned_files']} 个构建文件，0 违规",
                )
            )
        else:
            items.append(
                CheckItem(
                    "site/dist 产物 privacy_guard",
                    "BLOCK",
                    f"构建产物检出 {dist_guard['violation_count']} 处违规",
                )
            )

        required_outputs = (
            "demos/index.html",
            "en/demos/index.html",
            "sitemap.xml",
            "llms.txt",
            "llms-full.txt",
            "ai/summary.json",
        )
        missing = [rel for rel in required_outputs if not (dist_dir / rel).is_file()]
        if missing:
            items.append(
                CheckItem(
                    "双语展厅与索引产物",
                    "BLOCK",
                    f"site/dist 缺少关键产物：{', '.join(missing)}",
                )
            )
        else:
            items.append(
                CheckItem(
                    "双语展厅与索引产物",
                    "PASS",
                    "已就绪 demos/index.html、en/demos/index.html、sitemap.xml、llms.txt、llms-full.txt、ai/summary.json",
                )
            )

    games_json_path = resolved_repo / "site" / "src" / "data" / "generated" / "games_pages.json"
    if games_json_path.is_file():
        try:
            data = json.loads(games_json_path.read_text(encoding="utf-8"))
            total_games = int(data.get("total_games", 0))
            items.append(
                CheckItem(
                    "games_pages.json 契约",
                    "PASS",
                    f"解析正常，当前已上线可玩游戏数 playable_games={total_games}",
                )
            )
        except Exception as exc:
            items.append(CheckItem("games_pages.json 契约", "BLOCK", f"JSON 解析失败：{exc}"))
    else:
        items.append(
            CheckItem(
                "games_pages.json 契约",
                "WARN",
                "尚未生成 site/src/data/generated/games_pages.json，请运行 tools/prepare_site_content.py",
            )
        )

    statuses = {c.status for c in items}
    overall = "BLOCK" if "BLOCK" in statuses else ("WARN" if "WARN" in statuses else "PASS")
    return {
        "status": overall,
        "checks": [asdict(c) for c in items],
    }


def run_release_check(
    *,
    gamelab_root: Path | None,
    repo_root: Path = DEFAULT_REPO_ROOT,
    check_site: bool = False,
) -> dict[str, Any]:
    game_results: list[GameCheckResult] = []
    already_scanned: set[Path] = set()
    if gamelab_root is not None:
        for game_dir in _discover_game_dirs(gamelab_root):
            res = check_single_game(game_dir, repo_root=repo_root)
            game_results.append(res)
            readme_p = game_dir / "README.md"
            if readme_p.is_file():
                already_scanned.add(readme_p.resolve())
            if res.attribution_rel:
                attr_p = game_dir / res.attribution_rel
                if attr_p.is_file():
                    already_scanned.add(attr_p.resolve())

    summary = {
        "total_games": len(game_results),
        "ready": sum(1 for g in game_results if g.status == "READY"),
        "warn": sum(1 for g in game_results if g.status == "WARN"),
        "block": sum(1 for g in game_results if g.status == "BLOCK"),
    }
    site_report = check_public_site(repo_root, skip_scan_paths=already_scanned or None) if check_site else None
    has_blocker = summary["block"] > 0 or (site_report is not None and site_report["status"] == "BLOCK")

    return {
        "passed": not has_blocker,
        "summary": summary,
        "games": [asdict(g) for g in game_results],
        "site_check": site_report,
        "release_steps": [
            "1. 为待发布游戏补齐非模板 README.md、无禁商词 ATTRIBUTION.md 与 <=300 KB 的 16:9 cover.webp 封面。",
            "2. 在独立游戏仓配置 GitHub 公开远端（git remote add origin https://github.com/tingaicompass/<slug>.git）并推送触发 GitHub Pages 部署。",
            "3. 真机实测确认 https://tingaicompass.github.io/<slug>/ 可稳定加载游玩后，登记至 live_manifest.json。",
            "4. 运行 `python tools/sync_gamelab_cards.py --projects-root <DIR> --live-manifest <MANIFEST>` 生成公开卡片与展厅总表。",
            "5. 运行 `python tools/prepare_site_content.py && (cd site && npm run build)` 并执行 `python tools/privacy_guard.py --check` 与 `--scan-dir site/dist --check`。",
            "6. 在根站仓库运行 `python scripts/sync_from_compass.py` 刷新 ai/summary.json、llms.txt 与首页展厅入口。",
        ],
    }


def format_chinese_report(report: dict[str, Any]) -> str:
    icon = {"READY": "✅", "PASS": "✅", "WARN": "⚠️", "BLOCK": "❌"}
    s = report["summary"]
    lines: list[str] = [
        "============================================================",
        "  AI-Compass GameLab 发布前一键只读体检报告",
        "============================================================",
        f"汇总：共扫描 {s['total_games']} 个游戏仓 | ✅ 可发布 {s['ready']} | ⚠️ 待补齐 {s['warn']} | ❌ 阻断 {s['block']}",
        "",
    ]

    for g in report["games"]:
        lines.append(f"{icon.get(g['status'], '•')} [{g['status']}] {g['slug']}" + (f"（{g['title']}）" if g["title"] else ""))
        for c in g["checks"]:
            lines.append(f"   - {icon.get(c['status'], '•')} {c['name']}：{c['detail']}")
        lines.append("")

    if report.get("site_check") is not None:
        sc = report["site_check"]
        lines.append(f"--- 公开站与隐私门禁校验 [{sc['status']}] ---")
        for c in sc["checks"]:
            lines.append(f"   - {icon.get(c['status'], '•')} {c['name']}：{c['detail']}")
        lines.append("")

    lines.append("--- 标准发布收口步骤指引 ---")
    for step in report["release_steps"]:
        lines.append(f"  {step}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    env_root = os.environ.get("GAMELAB_PROJECTS_ROOT", "").strip()
    parser = argparse.ArgumentParser(
        description="Read-only pre-release health check for GameLab repositories and AI-Compass public site."
    )
    parser.add_argument(
        "--gamelab-root",
        "--projects-root",
        dest="gamelab_root",
        type=Path,
        default=Path(env_root) if env_root else None,
        help="Directory containing ai-compass-*-3d game repos (read-only; or set GAMELAB_PROJECTS_ROOT).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Public AI-Compass repository root (defaults to inferred repo root).",
    )
    parser.add_argument(
        "--check-site",
        action="store_true",
        help="Also verify privacy_guard (repo + site/dist) and bilingual demos build outputs.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report instead of formatted Chinese text.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 when any BLOCK issue is detected.",
    )
    args = parser.parse_args(argv)
    if args.gamelab_root is None and not args.check_site:
        parser.error("Provide --gamelab-root (or set GAMELAB_PROJECTS_ROOT) and/or --check-site")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_release_check(
        gamelab_root=args.gamelab_root,
        repo_root=args.repo_root,
        check_site=args.check_site,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_chinese_report(report))
    if args.strict and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
