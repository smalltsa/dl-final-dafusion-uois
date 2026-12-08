#!/bin/bash
# DL final, Codex r8 (12/03): the laptop decider may be asleep near the deadline, so each card guards it itself.
# Usage: deadline_guard.sh RUN_LIST WORKER_LOG "YYYY-mm-dd HH:MM"   (latest start time, card-local clock = Taipei)
# From that time on, every 5 min: drop list lines whose run has no START/DONE/QUARANTINE in the worker log.
# Comments, '# FALLBACK' and started/finished runs are kept. The list is replaced atomically (tmp + mv).
LIST=$1; L=$2; LATEST=$3; GL=$(dirname "$LIST")/deadline_guard.log
lim=$(date -d "$LATEST" +%s) || exit 1
echo "GUARD_START $(date '+%m/%d %H:%M') latest_start=$LATEST list=$LIST pid $$" >> "$GL"
while true; do
  if [ "$(date +%s)" -ge "$lim" ]; then
    tmp="$LIST.guard.tmp"; : > "$tmp"; removed=""
    while IFS= read -r l || [ -n "$l" ]; do
      n=$(echo "$l" | awk '{print $1}')
      if [ -z "$n" ] || [ "${n:0:1}" = "#" ] || grep -qE "^(START|DONE|QUARANTINE) $n " "$L"; then
        printf '%s\n' "$l" >> "$tmp"
      else
        removed="$removed $n"
      fi
    done < "$LIST"
    if [ -n "$removed" ]; then
      mv "$tmp" "$LIST"; echo "REMOVED$removed $(date '+%m/%d %H:%M') (not started by $LATEST)" >> "$GL"
    else
      rm -f "$tmp"
    fi
  fi
  sleep 300
done
