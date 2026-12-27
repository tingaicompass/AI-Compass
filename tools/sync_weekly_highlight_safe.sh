#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
REPO_ROOT="${SCRIPT_DIR:h}"
ROUTER_HOST="${AI_COMPASS_ROUTER_HOST:-}"
ROUTER_TIMEOUT="${AI_COMPASS_ROUTER_TIMEOUT:-10}"
SYNC_SCRIPT="${AI_COMPASS_SYNC_SCRIPT:-${HOME}/.agents/skills/ai-compass-weekly-highlight-sync/scripts/sync_weekly_highlight.py}"
HERO_SCRIPT="${SCRIPT_DIR}/render_weekly_hero.py"
META_SCRIPT="${SCRIPT_DIR}/sync_readme_metadata.py"

if [[ ! -f "$SYNC_SCRIPT" ]]; then
  print -u2 "sync script not found: $SYNC_SCRIPT"
  exit 1
fi

# Agent-native routing needs no external DNS/API: stage 1 (--export-routing-context) is a
# read-only export and stage 3 (--routing-plan-file) applies an already reviewed plan.
needs_external_router=1
is_readonly=0
for arg in "$@"; do
  case "$arg" in
    --routing-plan-file|--routing-plan-file=*)
      needs_external_router=0
      ;;
    --export-routing-context|--export-routing-context=*|--dry-run|--check)
      needs_external_router=0
      is_readonly=1
      ;;
  esac
done

refresh_weekly_hero() {
  if (( is_readonly == 0 )) && [[ -f "$HERO_SCRIPT" ]]; then
    print -u2 "[ai-compass] refreshing dual-mode Plan W-A weekly hero cards & README metadata"
    python3 "$HERO_SCRIPT" --repo-root "$REPO_ROOT"
    if [[ -f "$META_SCRIPT" ]]; then
      python3 "$META_SCRIPT" --repo-root "$REPO_ROOT" >/dev/null
    fi
  fi
}

if (( needs_external_router == 0 )); then
  print -u2 "[ai-compass] routing plan/context mode; skipping external router DNS preflight"
  python3 "$SYNC_SCRIPT" --router-timeout "$ROUTER_TIMEOUT" "$@"
  refresh_weekly_hero
  exit 0
fi

if [[ -z "$ROUTER_HOST" ]]; then
  router_mode="rules"
elif python3 - "$ROUTER_HOST" 2>/dev/null <<'PY'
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

python3 "$SYNC_SCRIPT" \
  --router-mode "$router_mode" \
  --router-timeout "$ROUTER_TIMEOUT" \
  "$@"
refresh_weekly_hero
