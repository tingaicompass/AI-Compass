#!/usr/bin/env python3
"""Deterministic privacy and internal-leakage guard for the public AI-Compass repository.

Scans tracked repository files (or a built static output directory via ``--scan-dir``)
and blocks accidental leaks of:
1. Local workstation absolute paths (macOS / Linux / Windows user home directories).
2. Private sibling repository / internal package identifiers.
3. Cloud private model-router endpoints and LAN IPv4 addresses.
4. Creator backend management URLs and internal commercial/account metadata keys.
5. API key / token prefixes and blocked placeholder / private token hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_REL_PATHS = frozenset(
    {
        "site/package-lock.json",
        "tools/privacy_guard.py",
        "tools/test_privacy_guard.py",
    }
)

SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        "node_modules",
        ".astro",
        "__pycache__",
        ".pytest_cache",
        "dist",
    }
)

BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".mp4",
        ".mp3",
        ".wav",
        ".zip",
        ".gz",
        ".tar",
        ".bundle",
        ".pyc",
        ".avif",
    }
)

# Line-level regex rules (generic patterns without embedding sensitive literals).
REGEX_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "local_home_path",
        "Local workstation absolute path detected",
        re.compile(
            r"(?:(?<![A-Za-z0-9./:-])/(?:Users|home)/[A-Za-z0-9._-]+/|[A-Za-z]:\\+Users\\+[A-Za-z0-9._-]+\\+)"
        ),
    ),
    (
        "private_sibling_repo",
        "Reference to private sibling repository or internal module detected",
        re.compile(
            r"(?:\bAI-Compass-[A-Za-z][A-Za-z0-9_-]*\b|"
            r"\bai-compass-[a-z0-9-]+-kit\b|"
            r"(?<![@A-Za-z0-9_])ai_compass_(?!ai\b)[a-z0-9_]+\b)"
        ),
    ),
    (
        "private_cloud_endpoint_or_lan",
        "Private cloud model endpoint or LAN IP address detected",
        re.compile(r"(?:\b[a-z0-9.-]*maas\.aliyuncs\.com\b|\b192\.168\.\d{1,3}\.\d{1,3}\b)"),
    ),
    (
        "creator_admin_url",
        "Creator management backend URL detected",
        re.compile(
            r"https?://(?:"
            r"creator\.douyin\.com|"
            r"creator\.xiaohongshu\.com|"
            r"creator\.zhihu\.com|"
            r"mp\.toutiao\.com|"
            r"mp\.sohu\.com/mpfe|"
            r"mp\.163\.com|"
            r"mp\.weixin\.qq\.com/cgi-bin|"
            r"mp\.csdn\.net/mp_blog|"
            r"channels\.weixin\.qq\.com/platform|"
            r"cp\.kuaishou\.com|"
            r"baijiahao\.baidu\.com/builder|"
            r"developer\.aliyun\.com/creatorcenter|"
            r"om\.qq\.com/main|"
            r"mp\.dayu\.com/dashboard|"
            r"studio\.youtube\.com|"
            r"studio\.tiktok\.com|"
            r"member\.bilibili\.com"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "internal_metadata_key",
        "Internal account or commercial metadata key detected",
        re.compile(
            r'(?:^|[\s{,])["\']?(?:creator_backend_\w+|paid_u\w+|wemedia_\w+|media_id)["\']?\s*:',
            re.IGNORECASE,
        ),
    ),
    (
        "secret_token_prefix",
        "Potential API key or access token literal detected",
        re.compile(r"(?:\bsk-[A-Za-z0-9_-]{20,}\b|\bghp_[A-Za-z0-9]{20,}\b|\bAKIA[0-9A-Z]{16}\b)"),
    ),
)

# SHA-256[:16] of lowercased blocked tokens (internal workspace names, private domains,
# private sibling repo/skill slugs, personal VPN names, and placeholder test video IDs)
# so no sensitive strings live in source.
BLOCKED_ASCII_TOKEN_HASHES: dict[str, str] = {
    "b5d229aa6293dd7d": "blocked_internal_workspace_ref",
    "0e33138b035c4d2d": "blocked_internal_domain_ref",
    "6b397be52ac0f735": "blocked_placeholder_video_id",
    "b360b39bb1b3a14d": "blocked_placeholder_video_id",
    "186db1f96846c186": "private_sibling_repo",
    "39f2197021d5334a": "private_sibling_repo",
    "8588db6f739a5b1a": "private_sibling_repo",
    "0917d5c7afdde038": "private_sibling_repo",
    "112ae81409516cb2": "private_sibling_repo",
}

BLOCKED_CJK3_HASHES: dict[str, str] = {
    "2c7bfa4a560c3460": "blocked_personal_network_ref",
}

ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{2,}")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{3,}")


def _sha16(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _iter_candidate_files(repo_root: Path, scan_dir: Path | None = None) -> list[tuple[str, Path]]:
    if scan_dir is not None:
        base = scan_dir.resolve()
        if not base.is_dir():
            raise FileNotFoundError(f"Scan directory does not exist: {base}")
        results: list[tuple[str, Path]] = []
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() in BINARY_EXTENSIONS:
                continue
            rel = path.relative_to(base).as_posix()
            results.append((rel, path))
        return results

    resolved_root = repo_root.resolve()
    if (resolved_root / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=str(resolved_root),
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            files: list[tuple[str, Path]] = []
            for raw in proc.stdout.split(b"\0"):
                if not raw:
                    continue
                rel = raw.decode("utf-8", errors="replace")
                if rel in SKIP_REL_PATHS:
                    continue
                abs_path = resolved_root / rel
                if not abs_path.is_file() or abs_path.suffix.lower() in BINARY_EXTENSIONS:
                    continue
                files.append((rel, abs_path))
            return sorted(files)

    # Fallback for non-git fixture directories (e.g. pytest tmp_path)
    results = []
    for path in sorted(resolved_root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(resolved_root).parts
        if any(part in SKIP_DIR_NAMES for part in rel_parts):
            continue
        rel = "/".join(rel_parts)
        if rel in SKIP_REL_PATHS or path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        results.append((rel, path))
    return results


def _is_binary_bytes(raw: bytes) -> bool:
    return b"\x00" in raw[:4096]


def scan_text(rel_path: str, text: str) -> list[dict[str, Any]]:
    """Scan a single text file and return structured violation records."""
    violations: list[dict[str, Any]] = []
    lines = text.splitlines()

    for line_no, line in enumerate(lines, start=1):
        # 1. Regex rules
        for rule_id, message, pattern in REGEX_RULES:
            m = pattern.search(line)
            if m:
                snippet = m.group(0)
                if rule_id == "secret_token_prefix":
                    snippet = snippet[:6] + "***"
                violations.append(
                    {
                        "rule": rule_id,
                        "path": rel_path,
                        "line": line_no,
                        "detail": f"{message}: {snippet[:80]}",
                    }
                )

        # 2. Hashed ASCII token checks (also split on '.', '_' and '-' sub-segments)
        seen_line_rules: set[str] = set()
        for raw_tok in ASCII_TOKEN_RE.findall(line):
            low = raw_tok.lower().strip("._-")
            candidates = {low}
            if "." in low:
                parts = low.split(".")
                if len(parts) >= 2:
                    candidates.add(".".join(parts[-2:]))
            if "_" in low or "-" in low:
                sub_parts = [p for p in re.split(r"[_-]+", low) if len(p) >= 3]
                candidates.update(sub_parts)
                dash_parts = [p for p in low.split("-") if p]
                if len(dash_parts) >= 4 and dash_parts[0] == "ai" and dash_parts[1] == "compass":
                    candidates.add("-".join(dash_parts[:3]))
                    candidates.add("-".join(dash_parts[:4]))
            for cand in candidates:
                rule_id = BLOCKED_ASCII_TOKEN_HASHES.get(_sha16(cand))
                if rule_id and rule_id not in seen_line_rules:
                    seen_line_rules.add(rule_id)
                    violations.append(
                        {
                            "rule": rule_id,
                            "path": rel_path,
                            "line": line_no,
                            "detail": f"Blocked token rule triggered ({rule_id})",
                        }
                    )

        # 3. Hashed 3-char CJK token checks
        if BLOCKED_CJK3_HASHES:
            for run in CJK_RUN_RE.findall(line):
                for idx in range(len(run) - 2):
                    tri = run[idx : idx + 3]
                    rule_id = BLOCKED_CJK3_HASHES.get(_sha16(tri))
                    if rule_id and rule_id not in seen_line_rules:
                        seen_line_rules.add(rule_id)
                        violations.append(
                            {
                                "rule": rule_id,
                                "path": rel_path,
                                "line": line_no,
                                "detail": f"Blocked CJK token rule triggered ({rule_id})",
                            }
                        )

    return violations


def scan_repository(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    scan_dir: Path | None = None,
) -> dict[str, Any]:
    """Scan all candidate text files and return a structured audit report."""
    files = _iter_candidate_files(repo_root, scan_dir=scan_dir)
    all_violations: list[dict[str, Any]] = []
    scanned_count = 0

    for rel_path, abs_path in files:
        try:
            raw = abs_path.read_bytes()
        except OSError:
            continue
        if _is_binary_bytes(raw):
            continue
        scanned_count += 1
        text = raw.decode("utf-8", errors="ignore")
        all_violations.extend(scan_text(rel_path, text))

    return {
        "passed": len(all_violations) == 0,
        "scanned_files": scanned_count,
        "violation_count": len(all_violations),
        "violations": all_violations,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check public repository files or built site output for privacy/internal-info leaks."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument(
        "--scan-dir",
        type=Path,
        default=None,
        help="Optional directory (e.g. site/dist) to scan instead of git tracked files.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit with code 1 when any privacy violation is detected.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = scan_repository(args.repo_root, scan_dir=args.scan_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
