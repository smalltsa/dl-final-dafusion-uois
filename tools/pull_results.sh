#!/usr/bin/env bash
# Copy new DEV-set evaluation summaries from the training card into uois/results/daf_eval.
# Usage: bash tools/pull_results.sh <ssh-host-alias>     (needs the card owner's SSH access)
# Allowlist only: <run>__SELECTED.txt, <run>__<ckpt>__{todval,ocid_dev}.json and
# <run>__<ckpt>__merge_{todval,ocid_dev}/summary.json. Sealed / OSD / TOD-test outputs can never match.
# Files land in a staging dir first; nothing is copied into the repo if a check fails.
set -euo pipefail
HOST="${1:?usage: pull_results.sh <ssh-host-alias>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/uois/results/daf_eval"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
ssh "$HOST" 'cd /root/uois/results/daf_eval && find . -maxdepth 2 -type f -size -2M \( \
    -regex "\./[A-Za-z0-9]+_s[0-9]+__SELECTED\.txt" -o \
    -regex "\./[A-Za-z0-9]+_s[0-9]+__model_[0-9a-z_]+__\(todval\|ocid_dev\)\.json" -o \
    -regex "\./[A-Za-z0-9]+_s[0-9]+__model_[0-9a-z_]+__merge_\(todval\|ocid_dev\)/summary\.json" \) | tar czf - -T -' \
  | tar xzf - -C "$STAGE"
# second check on this side: refuse anything outside the allowlist
bad=$(cd "$STAGE" && find . -type f | grep -vE '^\./[A-Za-z0-9]+_s[0-9]+__(SELECTED\.txt|model_[0-9a-z_]+__(todval|ocid_dev)\.json|model_[0-9a-z_]+__merge_(todval|ocid_dev)/summary\.json)$' || true)
if [ -n "$bad" ]; then echo "REFUSED, unexpected files:"; echo "$bad"; exit 1; fi
n=$(cd "$STAGE" && find . -type f | wc -l)
mkdir -p "$DEST" && cp -r "$STAGE"/. "$DEST"/
echo "pulled $n files into $DEST; now run: python tools/compile_results.py"
