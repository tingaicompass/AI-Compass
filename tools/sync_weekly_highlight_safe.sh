#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
REPO_ROOT="${SCRIPT_DIR:h}"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD="$PYTHON_BIN"
elif [[ -x "/opt/miniconda3/envs/py311/bin/python" ]]; then
  PYTHON_CMD="/opt/miniconda3/envs/py311/bin/python"
else
  PYTHON_CMD="python3"
fi
ROUTER_HOST="${AI_COMPASS_ROUTER_HOST:-}"
ROUTER_TIMEOUT="${AI_COMPASS_ROUTER_TIMEOUT:-10}"
SYNC_SCRIPT="${AI_COMPASS_SYNC_SCRIPT:-${HOME}/.agents/skills/ai-compass-weekly-highlight-sync/scripts/sync_weekly_highlight.py}"
HERO_SCRIPT="${SCRIPT_DIR}/render_weekly_hero.py"
META_SCRIPT="${SCRIPT_DIR}/sync_readme_metadata.py"
PREPARE_SITE_SCRIPT="${SCRIPT_DIR}/prepare_site_content.py"
ROOT_SITE_DIR="${AI_COMPASS_ROOT_SITE_DIR:-${REPO_ROOT:h}/tingaicompass.github.io}"

if [[ ! -f "$SYNC_SCRIPT" ]]; then
  print -u2 "sync script not found: $SYNC_SCRIPT"
  exit 1
fi

# Parse wrapper-only local site flags (never auto-commits or auto-pushes) and forward the rest.
needs_external_router=1
is_readonly=0
is_cleanup_only=0
is_topic_sync_only=0
repo_root_overridden=0
rebuild_site=0
check_root_site=0
sync_root_site=0
typeset -a forward_args
forward_args=()

while (( $# > 0 )); do
  arg="$1"
  shift
  case "$arg" in
    --repo-root)
      if (( $# == 0 )); then
        print -u2 "missing value for --repo-root"
        exit 2
      fi
      REPO_ROOT="$1"
      repo_root_overridden=1
      forward_args+=("$arg" "$1")
      shift
      ;;
    --repo-root=*)
      REPO_ROOT="${arg#--repo-root=}"
      if [[ -z "$REPO_ROOT" ]]; then
        print -u2 "missing value for --repo-root"
        exit 2
      fi
      repo_root_overridden=1
      forward_args+=("$arg")
      ;;
    --cleanup-only)
      needs_external_router=0
      is_readonly=1
      is_cleanup_only=1
      forward_args+=("$arg")
      ;;
    --topic-sync-only)
      is_topic_sync_only=1
      forward_args+=("$arg")
      ;;
    --rebuild-site|--with-site-build)
      rebuild_site=1
      ;;
    --check-root-site)
      check_root_site=1
      ;;
    --sync-root-site)
      sync_root_site=1
      check_root_site=1
      ;;
    --with-site-sync)
      rebuild_site=1
      check_root_site=1
      ;;
    --root-site-dir)
      if (( $# == 0 )); then
        print -u2 "missing value for --root-site-dir"
        exit 2
      fi
      ROOT_SITE_DIR="$1"
      shift
      ;;
    --root-site-dir=*)
      ROOT_SITE_DIR="${arg#--root-site-dir=}"
      ;;
    --routing-plan-file|--routing-plan-file=*)
      needs_external_router=0
      forward_args+=("$arg")
      ;;
    --export-routing-context|--export-routing-context=*|--dry-run|--check)
      needs_external_router=0
      is_readonly=1
      forward_args+=("$arg")
      ;;
    *)
      forward_args+=("$arg")
      ;;
  esac
done

if (( repo_root_overridden == 1 )); then
  HERO_SCRIPT="${REPO_ROOT}/tools/render_weekly_hero.py"
  META_SCRIPT="${REPO_ROOT}/tools/sync_readme_metadata.py"
  PREPARE_SITE_SCRIPT="${REPO_ROOT}/tools/prepare_site_content.py"
fi

refresh_weekly_hero() {
  if (( is_readonly == 0 && is_cleanup_only == 0 && is_topic_sync_only == 0 )) \
    && [[ -f "$HERO_SCRIPT" ]] \
    && [[ -f "${REPO_ROOT}/weeklyHighlights/latest.md" ]]; then
    print -u2 "[ai-compass] refreshing dual-mode Plan W-A weekly hero cards"
    "$PYTHON_CMD" "$HERO_SCRIPT" --repo-root "$REPO_ROOT" >&2
  fi
}

run_local_site_post_hooks() {
  if (( is_readonly == 1 || is_cleanup_only == 1 )); then
    return 0
  fi

  if (( rebuild_site == 1 )); then
    if [[ ! -f "$PREPARE_SITE_SCRIPT" ]]; then
      print -u2 "[ai-compass] prepare_site_content.py not found: $PREPARE_SITE_SCRIPT"
      exit 1
    fi
    print -u2 "[ai-compass] regenerating site content bundles & building local Astro site (no push)"
    "$PYTHON_CMD" "$PREPARE_SITE_SCRIPT" --repo-root "$REPO_ROOT" >&2
    (
      cd "${REPO_ROOT}/site"
      npm run build >&2
    )
  fi

  if (( sync_root_site == 1 || check_root_site == 1 )); then
    local root_sync_script="${ROOT_SITE_DIR}/scripts/sync_from_compass.py"
    if [[ ! -f "$root_sync_script" ]]; then
      print -u2 "[ai-compass] root site sync script not found: $root_sync_script"
      exit 1
    fi
    if (( sync_root_site == 1 )); then
      print -u2 "[ai-compass] syncing local host-root site metadata (no commit/push)"
      "$PYTHON_CMD" "$root_sync_script" --root "$ROOT_SITE_DIR" --compass-dir "$REPO_ROOT" >&2
    fi
    if (( check_root_site == 1 )); then
      print -u2 "[ai-compass] verifying host-root site sync via --check"
      "$PYTHON_CMD" "$root_sync_script" --root "$ROOT_SITE_DIR" --compass-dir "$REPO_ROOT" --check >&2
    fi
  fi
}

if (( needs_external_router == 0 )); then
  print -u2 "[ai-compass] routing plan/context mode; skipping external router DNS preflight"
  "$PYTHON_CMD" "$SYNC_SCRIPT" --router-timeout "$ROUTER_TIMEOUT" "${forward_args[@]}"
  refresh_weekly_hero
  run_local_site_post_hooks
  exit 0
fi

if [[ -z "$ROUTER_HOST" ]]; then
  router_mode="rules"
elif "$PYTHON_CMD" - "$ROUTER_HOST" 2>/dev/null <<'PY'
import socket
import sys

socket.getaddrinfo(sys.argv[1], 443, type=socket.SOCK_STREAM)
PY
then
  router_mode="${AI_COMPASS_ROUTER_MODE:-hybrid}"
else
  router_mode="rules"
  print -u2 "[ai-compass] DNS preflight failed for ${ROUTER_HOST}; using deterministic rules routing"
fi

"$PYTHON_CMD" "$SYNC_SCRIPT" \
  --router-mode "$router_mode" \
  --router-timeout "$ROUTER_TIMEOUT" \
  "${forward_args[@]}"
refresh_weekly_hero
run_local_site_post_hooks
