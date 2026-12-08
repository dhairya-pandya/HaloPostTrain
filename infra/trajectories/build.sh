#!/usr/bin/env bash
# Rebuild the redacted trajectories archive from this project's agent session logs.
#   REDACT_TERMS="handle1,handle2" bash infra/trajectories/build.sh <output tar.gz>
set -euo pipefail
SESSIONS="${SESSIONS:-$HOME/.claude/projects/-Users-dhairya-Downloads-Developer-GitHub-HaloPostTrain}"
OUT="${1:?output path}"
STAGE="$(mktemp -d)"
python3 "$(dirname "$0")/redact.py" "$SESSIONS" "$STAGE/trajectories"
tar -czf "$OUT" -C "$STAGE" trajectories
ls -la "$OUT"
