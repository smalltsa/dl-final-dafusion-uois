#!/bin/bash
# r13 release (12/06): once the v100b sealed batch has finished (SEALED_DONE/SEALED_PARTIAL) -- or Mon 12/07 12:30 at the
# latest -- append r13_lines_w1.txt to worker 1's list and start the r13 dispatcher. Never while a sealed cell is running.
Q=/root/uois/queue; S=/root/uois/sealed; RL=$Q/release_r13.log
lim=$(date -d "2026-12-07 12:30" +%s)
echo "RELEASE_WAIT pid $$ $(date +%m/%d_%H:%M)" >> $RL
while [ ! -f $S/SEALED_DONE_v100b ] && [ ! -f $S/SEALED_PARTIAL_v100b ] && [ "$(date +%s)" -lt $lim ]; do sleep 120; done
while pgrep -f "eval_daf_sealed.py" > /dev/null; do sleep 120; done
echo "TRIGGER done=$([ -f $S/SEALED_DONE_v100b ] && echo y || echo n) partial=$([ -f $S/SEALED_PARTIAL_v100b ] && echo y || echo n) $(date +%m/%d_%H:%M)" >> $RL
cp $Q/runs_v100b.txt $Q/runs_v100b.txt.before_r13release
{ cat $Q/runs_v100b.txt; cat $Q/r13_lines_w1.txt; } > $Q/runs_v100b.txt.r13tmp && mv $Q/runs_v100b.txt.r13tmp $Q/runs_v100b.txt
echo "APPENDED r13_lines_w1.txt -> runs_v100b.txt $(date +%m/%d_%H:%M)" >> $RL
cd $Q && setsid nohup python3 $Q/dispatch_r13.py > /dev/null 2>&1 < /dev/null &
echo "DISPATCHER_STARTED $(date +%m/%d_%H:%M)" >> $RL
