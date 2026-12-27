#!/bin/zsh
set -euo pipefail

ROUTER_HOST="${AI_COMPASS_ROUTER_HOST:-}"
ROUTER_TIMEOUT="${AI_COMPASS_ROUTER_TIMEOUT:-10}"
SYNC_SCRIPT="${AI_COMPASS_SYNC_SCRIPT:-${HOME}/.agents/skills/ai-compass-weekly-highlight-sync/scripts/sync_weekly_highlight.py}"

if [[ ! -f "$SYNC_SCRIPT" ]]; then
  print -u2 "sync script not found: $SYNC_SCRIPT"
  exit 1
fi

# Agent-native routing needs no external DNS/API: stage 1 (--export-routing-context) is a
# read-only export and stage 3 (--routing-plan-file) applies an already reviewed plan.
needs_external_router=1
for arg in "$@"; do
  case "$arg" in
    --routing-plan-file|--routing-plan-file=*|--export-routing-context|--export-routing-context=*)
      needs_external_router=0
      ;;
  esac
done

if (( needs_external_router == 0 )); then
  print -u2 "[ai-compass] routing plan/context mode; skipping external router DNS preflight"
  exec python3 "$SYNC_SCRIPT" --router-timeout "$ROUTER_TIMEOUT" "$@"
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

exec python3 "$SYNC_SCRIPT" \
  --router-mode "$router_mode" \
  --router-timeout "$ROUTER_TIMEOUT" \
  "$@"
