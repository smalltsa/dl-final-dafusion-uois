#!/bin/bash
# DL-final SECOND training stream on v100b (r13, 12/06). Same protocol as daf_worker.sh, run in parallel with it:
# measured 12/06 13:40 -- two trainings at once ran ~1.1-1.25 s/it each vs ~0.85 s/it alone (~1.4-1.5x total throughput,
# higher GPU utilisation; the container's 6-core CPU quota, not the GPU, limits one training).
# Differences from daf_worker.sh: own list/log/lock ($Q/runs_v100b_w2.txt, worker_v100b_w2.log); training is launched
# from /root/uois/heads/w2_train.py (an exact copy of dafusion/train_net.py incl. the cutoff check and thread cap) so the
# first worker's busy() (pgrep dafusion.train_net) does not see it; busy() here allows ONE other training; every DONE line
# is mirrored to /root/uois/logs/queue_daf_v100b.log so the existing eval worker evaluates these runs too.
source /root/uois/venv/bin/activate
export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
cd /root/uois/repos/DA-Fusion/dafusion
CFG=/root/uois/daf_cfg; RUNS=/root/uois/runs/daf; LOGD=/root/uois/logs; Q=/root/uois/queue
L=$Q/worker_v100b_w2.log; LIST=$Q/runs_v100b_w2.txt; EVAL_DONE=$LOGD/queue_daf_v100b.log
exec 9>$Q/worker_v100b_w2.lock; flock -n 9 || { echo "another w2 worker is running"; exit 1; }
echo "WORKER_START $(date +%m/%d_%H:%M) pid $$" >> $L
gpu_free() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print $1-$2}'; }
ntrain() { pgrep -af "dafusion.train_net|w2_train.py" | grep -v pgrep | grep -o "OUTPUT_DIR [^ ]*" | sort -u | wc -l; }
busy() { [ "$(ntrain)" -ge 2 ] || [ "$(gpu_free)" -lt 11000 ]; }
while true; do
  next=""
  while read -r name group seed iters extra; do
    [ -z "$name" ] && continue; [ "${name:0:1}" = "#" ] && continue
    grep -qE "^(DONE|QUARANTINE) $name " $L $Q/worker_v100b.log 2>/dev/null && continue
    grep -qE "^START $name " $Q/worker_v100b.log 2>/dev/null && continue      # never run a name the first worker took
    next="$name|$group|$seed|$iters|$extra"; break
  done < $LIST
  if [ -z "$next" ]; then
    grep -q "^IDLE_NO_RUNS" <(tail -1 $L) || echo "IDLE_NO_RUNS $(date +%m/%d_%H:%M)" >> $L
    sleep 300; continue
  fi
  IFS='|' read -r name group seed iters extra <<< "$next"
  while busy; do sleep 120; done
  out=$RUNS/$name; nfail=$(grep -c "^FAIL $name " $L 2>/dev/null)
  resume=""; [ "$nfail" -ge 1 ] && [ -f $out/last_checkpoint ] && resume="--resume"
  echo "START $name group=$group seed=$seed iters=$iters extra=[$extra] attempt=$((nfail + 1)) $resume $(date +%m/%d_%H:%M)" >> $L
  python /root/uois/heads/w2_train.py --num-gpus 1 $resume --config-file $CFG/tod_swinT_$group.yaml SEED $seed \
    SOLVER.IMS_PER_BATCH 2 SOLVER.MAX_ITER $iters SOLVER.WARMUP_ITERS 1000 SOLVER.CHECKPOINT_PERIOD 2500 \
    OUTPUT_DIR $out $extra >> $LOGD/train_$name.log 2>&1 9>&-
  rc=$?
  if [ $rc -eq 0 ] && [ -f $out/model_final.pth ]; then
    echo "DONE $name $(date +%m/%d_%H:%M)" >> $L
    echo "DONE $name $(date +%m/%d_%H:%M) (w2)" >> $EVAL_DONE
    keep=$(printf "model_%07d.pth" $((iters * 3 / 4 - 1)))
    for f in $out/model_0*.pth; do [ "$(basename $f)" = "$keep" ] || rm -f "$f"; done
    echo "PRUNED $name kept $keep + model_final.pth $(date +%m/%d_%H:%M)" >> $L
  else
    echo "FAIL $name rc=$rc $(date +%m/%d_%H:%M)" >> $L
    [ "$nfail" -ge 1 ] && echo "QUARANTINE $name after 2 failures $(date +%m/%d_%H:%M)" >> $L
    sleep 60
  fi
done
