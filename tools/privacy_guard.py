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
import bisect
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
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
            r"(?:\bAI-Compass-(?:Internal|Private)[A-Za-z0-9_-]*\b|"
            r"(?i:\bai-compass-[a-z0-9-]+-kit\b)|"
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
            r"juejin\.cn/creator|"
            r"community\.volcengine\.com/creator|"
            r"creator\.weibo\.com|"
            r"mp\.zhihu\.com|"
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
    "349e804c80e3006b": "private_sibling_repo",
    "890e8004180f0c23": "private_sibling_repo",
}

BLOCKED_CJK3_HASHES: dict[str, str] = {
    "2c7bfa4a560c3460": "blocked_personal_network_ref",
}

ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{2,}")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{3,}")
_SPLIT_SUB_RE = re.compile(r"[_-]+")
_SHA256 = hashlib.sha256

# Raw 8-byte prefixes of SHA-256 digests avoid .hexdigest() overhead while keeping identical semantics.
_BLOCKED_ASCII_DIGESTS: dict[bytes, str] = {
    bytes.fromhex(h): rid for h, rid in BLOCKED_ASCII_TOKEN_HASHES.items()
}
_BLOCKED_CJK3_DIGESTS: dict[bytes, str] = {
    bytes.fromhex(h): rid for h, rid in BLOCKED_CJK3_HASHES.items()
}
_CLEAN_ASCII_TOKS: set[str] = set()
_HIT_ASCII_TOKS: dict[str, tuple[str, ...]] = {}
_ASCII_CAND_CACHE: dict[str, str | None] = {}
_CLEAN_CJK3: set[str] = set()
_HIT_CJK3: dict[str, str] = {}

_CREATOR_HOST_NEEDLES: tuple[str, ...] = (
    "douyin.com",
    "xiaohongshu.com",
    "zhihu.com",
    "toutiao.com",
    "sohu.com",
    "163.com",
    "weixin.qq.com",
    "csdn.net",
    "kuaishou.com",
    "baidu.com",
    "aliyun.com",
    "juejin.cn",
    "volcengine.com",
    "weibo.com",
    "om.qq.com",
    "dayu.com",
    "youtube.com",
    "tiktok.com",
    "bilibili.com",
)
_METADATA_KEY_NEEDLES: tuple[str, ...] = (
    "creator_backend_",
    "paid_u",
    "wemedia_",
    "media_id",
)


def _sha16(token: str) -> str:
    return _SHA256(token.encode("utf-8")).hexdigest()[:16]


def _may_match_regex(rule_id: str, text: str, low_text: str) -> bool:
    """Lossless C-speed substring pre-filter guaranteeing zero false negatives."""
    if rule_id == "local_home_path":
        return "/Users/" in text or "/home/" in text or "Users\\" in text
    if rule_id == "private_sibling_repo":
        return "ai-compass-" in low_text or "ai_compass_" in low_text
    if rule_id == "private_cloud_endpoint_or_lan":
        return "192.168." in text or "maas.aliyuncs.com" in low_text
    if rule_id == "creator_admin_url":
        return "://" in text and any(h in low_text for h in _CREATOR_HOST_NEEDLES)
    if rule_id == "internal_metadata_key":
        return ":" in text and any(k in low_text for k in _METADATA_KEY_NEEDLES)
    if rule_id == "secret_token_prefix":
        return "sk-" in text or "ghp_" in text or "AKIA" in text
    return True


def _lookup_ascii_rule(cand: str) -> str | None:
    if cand in _ASCII_CAND_CACHE:
        return _ASCII_CAND_CACHE[cand]
    rule_id = _BLOCKED_ASCII_DIGESTS.get(_SHA256(cand.encode("utf-8")).digest()[:8])
    _ASCII_CAND_CACHE[cand] = rule_id
    return rule_id


def _classify_ascii_token(raw_tok: str) -> tuple[str, ...]:
    """Return blocked rule IDs triggered by an ASCII token or its split sub-segments."""
    low = raw_tok.lower().strip("._-")
    if not low:
        _CLEAN_ASCII_TOKS.add(raw_tok)
        return ()

    hits: list[str] = []
    rid = _lookup_ascii_rule(low)
    if rid:
        hits.append(rid)
    if "." in low:
        parts = low.split(".")
        if len(parts) >= 2:
            rid = _lookup_ascii_rule(".".join(parts[-2:]))
            if rid and rid not in hits:
                hits.append(rid)
    if "_" in low or "-" in low:
        for p in _SPLIT_SUB_RE.split(low):
            if len(p) >= 3:
                rid = _lookup_ascii_rule(p)
                if rid and rid not in hits:
                    hits.append(rid)
        if low.startswith("ai-compass-"):
            dash_parts = [p for p in low.split("-") if p]
            if len(dash_parts) >= 4:
                for prefix in ("-".join(dash_parts[:3]), "-".join(dash_parts[:4])):
                    rid = _lookup_ascii_rule(prefix)
                    if rid and rid not in hits:
                        hits.append(rid)
    if hits:
        res = tuple(hits)
        _HIT_ASCII_TOKS[raw_tok] = res
        return res
    _CLEAN_ASCII_TOKS.add(raw_tok)
    return ()


def _rules_fingerprint() -> str:
    """Compute a deterministic fingerprint covering all active guard rules."""
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    except OSError:
        payload = json.dumps(
            {
                "regex": [(rid, pat.pattern, pat.flags) for rid, _, pat in REGEX_RULES],
                "ascii": sorted(BLOCKED_ASCII_TOKEN_HASHES.items()),
                "cjk3": sorted(BLOCKED_CJK3_HASHES.items()),
                "skip": sorted(SKIP_REL_PATHS),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


def _cache_file_path(scan_base: Path) -> Path:
    repo_hash = hashlib.sha256(str(scan_base.resolve()).encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"aic-privacy-guard-cache-{repo_hash}.json"


def _load_clean_cache(cache_path: Path, fingerprint: str) -> dict[str, list[int]]:
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("rules_fingerprint") == fingerprint:
            clean = data.get("clean")
            if isinstance(clean, dict):
                return {
                    str(k): v
                    for k, v in clean.items()
                    if isinstance(v, list) and len(v) == 3 and all(isinstance(x, int) for x in v)
                }
    except (OSError, ValueError, TypeError):
        pass
    return {}


def _save_clean_cache(cache_path: Path, fingerprint: str, clean: dict[str, list[int]]) -> None:
    payload = json.dumps({"rules_fingerprint": fingerprint, "clean": clean}, separators=(",", ":"))
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_name = tf.name
            tf.write(payload)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_name, cache_path)
    except OSError:
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)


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
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=str(resolved_root),
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            files: list[tuple[str, Path]] = []
            seen_rels: set[str] = set()
            for raw in proc.stdout.split(b"\0"):
                if not raw:
                    continue
                rel = raw.decode("utf-8", errors="replace")
                if rel in seen_rels or rel in SKIP_REL_PATHS:
                    continue
                seen_rels.add(rel)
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


def _build_line_offsets(text: str) -> list[int]:
    offsets = [0]
    for m in re.finditer(r"\r\n|\n|\r", text):
        offsets.append(m.end())
    return offsets


def scan_text(rel_path: str, text: str) -> list[dict[str, Any]]:
    """Scan a single text file and return structured violation records.

    Uses file-wide unique-token fast paths with exact SHA-256 semantics; line offsets
    are computed lazily only when at least one rule matches.
    """
    if not text:
        return []

    # Fast-path detection across full file text (zero per-line / bisect work on clean files)
    low_text = text.lower()
    matched_regex_rules = [
        rule for rule in REGEX_RULES if _may_match_regex(rule[0], text, low_text) and rule[2].search(text)
    ]

    hit_ascii_tokens: dict[str, tuple[str, ...]] = {}
    if _BLOCKED_ASCII_DIGESTS:
        clean_ascii = _CLEAN_ASCII_TOKS
        hit_ascii_cache = _HIT_ASCII_TOKS
        for tok in set(ASCII_TOKEN_RE.findall(text)):
            if tok in clean_ascii:
                continue
            rids = hit_ascii_cache.get(tok)
            if rids is None:
                rids = _classify_ascii_token(tok)
            if rids:
                hit_ascii_tokens[tok] = rids

    hit_cjk_tris: list[tuple[str, str]] = []
    if _BLOCKED_CJK3_DIGESTS:
        clean_cjk = _CLEAN_CJK3
        hit_cjk_cache = _HIT_CJK3
        blocked_cjk = _BLOCKED_CJK3_DIGESTS
        sha = _SHA256
        seen_cjk_hits: set[str] = set()
        for run in set(CJK_RUN_RE.findall(text)):
            for idx in range(len(run) - 2):
                tri = run[idx : idx + 3]
                if tri in clean_cjk:
                    continue
                rid = hit_cjk_cache.get(tri)
                if rid is None:
                    rid = blocked_cjk.get(sha(tri.encode("utf-8")).digest()[:8])
                    if rid is None:
                        clean_cjk.add(tri)
                        continue
                    hit_cjk_cache[tri] = rid
                if tri not in seen_cjk_hits:
                    seen_cjk_hits.add(tri)
                    hit_cjk_tris.append((tri, rid))

    if not matched_regex_rules and not hit_ascii_tokens and not hit_cjk_tris:
        return []

    violations: list[dict[str, Any]] = []
    line_offsets = _build_line_offsets(text)
    seen_line_rules: dict[int, set[str]] = {}

    def _line_no(pos: int) -> int:
        return bisect.bisect_right(line_offsets, pos)

    # 1. Exact per-line regex violations
    for rule_id, message, pattern in matched_regex_rules:
        for m in pattern.finditer(text):
            line_no = _line_no(m.start())
            seen_rules = seen_line_rules.setdefault(line_no, set())
            if rule_id in seen_rules:
                continue
            seen_rules.add(rule_id)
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

    # 2. Exact per-line hashed ASCII token violations
    if hit_ascii_tokens:
        for m in ASCII_TOKEN_RE.finditer(text):
            rids = hit_ascii_tokens.get(m.group(0))
            if not rids:
                continue
            line_no = _line_no(m.start())
            seen_rules = seen_line_rules.setdefault(line_no, set())
            for rule_id in rids:
                if rule_id not in seen_rules:
                    seen_rules.add(rule_id)
                    violations.append(
                        {
                            "rule": rule_id,
                            "path": rel_path,
                            "line": line_no,
                            "detail": f"Blocked token rule triggered ({rule_id})",
                        }
                    )

    # 3. Exact per-line hashed 3-char CJK token violations
    if hit_cjk_tris:
        for tri, rule_id in hit_cjk_tris:
            pos = text.find(tri)
            while pos != -1:
                line_no = _line_no(pos)
                seen_rules = seen_line_rules.setdefault(line_no, set())
                if rule_id not in seen_rules:
                    seen_rules.add(rule_id)
                    violations.append(
                        {
                            "rule": rule_id,
                            "path": rel_path,
                            "line": line_no,
                            "detail": f"Blocked CJK token rule triggered ({rule_id})",
                        }
                    )
                pos = text.find(tri, pos + 1)

    violations.sort(key=lambda item: (item["line"], item["rule"]))
    return violations


def scan_repository(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    scan_dir: Path | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Scan all candidate text files and return a structured audit report."""
    scan_base = (scan_dir if scan_dir is not None else repo_root).resolve()
    files = _iter_candidate_files(repo_root, scan_dir=scan_dir)
    all_violations: list[dict[str, Any]] = []
    scanned_count = 0
    cache_hits = 0

    fingerprint = _rules_fingerprint() if use_cache else ""
    cache_path = _cache_file_path(scan_base) if use_cache else None
    clean_cache = _load_clean_cache(cache_path, fingerprint) if cache_path is not None else {}
    new_clean_cache: dict[str, list[int]] = {}
    cache_dirty = False

    for rel_path, abs_path in files:
        stat_sig: list[int] | None = None
        if use_cache:
            try:
                st = abs_path.stat()
                stat_sig = [st.st_size, st.st_mtime_ns, st.st_ino]
            except OSError:
                continue
            if clean_cache.get(rel_path) == stat_sig:
                scanned_count += 1
                cache_hits += 1
                new_clean_cache[rel_path] = stat_sig
                continue

        try:
            raw = abs_path.read_bytes()
        except OSError:
            continue
        if _is_binary_bytes(raw):
            continue
        scanned_count += 1
        text = raw.decode("utf-8", errors="ignore")
        file_violations = scan_text(rel_path, text)
        if file_violations:
            all_violations.extend(file_violations)
            if rel_path in clean_cache:
                cache_dirty = True
        elif stat_sig is not None:
            new_clean_cache[rel_path] = stat_sig
            if clean_cache.get(rel_path) != stat_sig:
                cache_dirty = True

    if cache_path is not None and (cache_dirty or set(clean_cache) != set(new_clean_cache)):
        _save_clean_cache(cache_path, fingerprint, new_clean_cache)

    return {
        "passed": len(all_violations) == 0,
        "scanned_files": scanned_count,
        "cache_hits": cache_hits,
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
        "--no-cache",
        action="store_true",
        help="Disable local temp clean-file scan cache and force a full rescan.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit with code 1 when any privacy violation is detected.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = scan_repository(args.repo_root, scan_dir=args.scan_dir, use_cache=not args.no_cache)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
