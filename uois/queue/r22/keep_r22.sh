#!/bin/bash
# r22 (12/12): the r22 runs train on /opt (not persistent; /root has ~15 GB free). Copy config/log/metrics and MODEL-ONLY
# model_0014999 + model_final (the two candidates of the checkpoint rule) to /root. Read-only on the run folders.
source /root/uois/venv/bin/activate; export OMP_NUM_THREADS=2
K=/root/uois/runs/daf_r22_keep; Q=/root/uois/queue; GL=$Q/keep_r22.log; mkdir -p $K
exec 7>$Q/keep_r22.lock; flock -n 7 || exit 1
RUNS="HoleMix_s11 HoleMix_s22 PairSep_s11 PairSep_s22 ValidGate_s11 ValidGate_s22 HoleMix_s33 HoleMix_s44 PairSep_s33 PairSep_s44 ValidGate_s33 ValidGate_s44"
echo "KEEP_START $(date +%m/%d_%H:%M) pid $$" >> $GL
while true; do
  left=0
  for r in $RUNS; do
    grep -qE "^REMOVED.* $r( |$)" $Q/deadline_guard.log 2>/dev/null && continue   # dropped by the cutoff guard
    s=/opt/uoisl/runs_r22/$r; d=$K/$r; mkdir -p $d
    for c in model_0014999.pth model_final.pth; do
      [ -f $d/$c ] && continue; left=1
      [ -f $s/$c ] && [ -n "$(find $s/$c -mmin +3)" ] || continue
      nice -n 10 python - $s/$c $d/$c >> $GL 2>&1 <<'P'
import sys, os, torch
a, b = sys.argv[1:]
m = torch.load(a, map_location="cpu", weights_only=False)["model"]
assert getattr(m, "_metadata", None) is not None, "no _metadata"
torch.save({"model": m}, b + ".tmp"); n = torch.load(b + ".tmp", map_location="cpu", weights_only=False)["model"]
assert list(n) == list(m) and all(torch.equal(n[k], m[k]) for k in m) and n._metadata == m._metadata
os.replace(b + ".tmp", b); print("KEPT", b, len(m), "tensors", os.path.getsize(b) // 10**6, "MB")
P
      cp -f $s/config.yaml $s/log.txt $s/metrics.json $d/ 2>/dev/null
    done
  done
  [ $left = 0 ] && { echo "KEEP_DONE $(date +%m/%d_%H:%M)" >> $GL; exit 0; }
  sleep 300
done
