#!/bin/bash
# 12/07 user-approved deviation: LDCP_s11 (seed replication of LDCP_s22), appended to w1 queue AFTER dispatcher stage B.
Q=/root/uois/queue; L=$Q/add_ldcp_s11.log
echo "WAIT_START $(date +%m/%d_%H:%M)" >> $L
for i in $(seq 1 60); do grep -qE "STAGE_B|DISPATCH_EXIT" $Q/dispatch_r13.log && break; sleep 60; done
grep -E "STAGE_B" $Q/dispatch_r13.log | tail -1 >> $L
if grep -q "^LDCP_s11 " $Q/runs_v100b.txt $Q/runs_v100b_w2.txt; then echo "ALREADY_QUEUED $(date +%m/%d_%H:%M)" >> $L; exit 0; fi
{
 echo "# 12/07 19:45 DEVIATION (user approved, outside r13/r14 plan): LDCP_s11 = seed replication of LDCP_s22 (88.86/84.48/merge 13.22 vs LD_s22 +2.35/+3.56/-7.84); parent LD_s11 (old card). Exploratory, not a pre-registered seat."
 echo "LDCP_s11 B 11 20000 MODEL.DAFUSION.DC_MODE local MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2 INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3"
} >> $Q/runs_v100b.txt
echo "APPENDED LDCP_s11 $(date +%m/%d_%H:%M)" >> $L
echo "- 12/07 $(date +%H:%M) DEVIATION (user approved): LDCP_s11 appended to w1 queue after stage B; exploratory replication of LDCP_s22, parent LD_s11." >> /root/uois/results/DAF_LOG.md
