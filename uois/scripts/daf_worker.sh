#!/bin/bash
# DL-final training worker (12/02, plan = Codex round 3, out_r3/codex.md). One training at a time on this GPU.
# usage: daf_worker.sh v100b|old      run list: $Q/runs_$M.txt, one run per line:  NAME GROUP SEED MAX_ITER [extra cfg opts]
# The list is re-read before every run, so lines can be added / reordered while the worker runs. '#' lines are skipped.
# Log $Q/worker_$M.log: START / DONE / PRUNED / FAIL / QUARANTINE.  A failed run is resumed once from its last checkpoint.
M=$1
if [ "$M" = v100b ]; then
  source /root/uois/venv/bin/activate
  export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
  cd /root/uois/repos/DA-Fusion/dafusion
  CFG=/root/uois/daf_cfg; RUNS=/root/uois/runs/daf; LOGD=/root/uois/logs; Q=/root/uois/queue
elif [ "$M" = old ]; then
  source ~/uois-contact/env.sh >/dev/null 2>&1; deactivate 2>/dev/null; source /workspace/uois/venv_daf/bin/activate
  export DAFUSION_DATASETS=/workspace/uois/data/tod_train_v1 DAFUSION_CHECKPOINTS=/workspace/uois/daf/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1
  cd ~/uois-contact/repos/DA-Fusion/dafusion
  CFG=/workspace/uois/daf/daf_cfg; RUNS=/workspace/uois/daf/runs; LOGD=~/uois-contact/logs; Q=~/uois-contact/queue
else
  echo "usage: $0 v100b|old"; exit 1
fi
mkdir -p $Q; L=$Q/worker_$M.log; LIST=$Q/runs_$M.txt
exec 9>$Q/worker_$M.lock; flock -n 9 || { echo "another worker is running"; exit 1; }
echo "WORKER_START $(date +%m/%d_%H:%M) pid $$" >> $L
gpu_free() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print $1-$2}'; }
busy() {   # another training, or the HW4 notebook build, is using this GPU
  pgrep -f "dafusion.train_net" >/dev/null || pgrep -f "build_B.py" >/dev/null || [ "$(gpu_free)" -lt 14000 ]
}
while true; do
  next=""
  while read -r name group seed iters extra; do
    [ -z "$name" ] && continue; [ "${name:0:1}" = "#" ] && continue
    grep -qE "^(DONE|QUARANTINE) $name " $L 2>/dev/null && continue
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
  python -m dafusion.train_net --num-gpus 1 $resume --config-file $CFG/tod_swinT_$group.yaml SEED $seed \
    SOLVER.IMS_PER_BATCH 2 SOLVER.MAX_ITER $iters SOLVER.WARMUP_ITERS 1000 SOLVER.CHECKPOINT_PERIOD 2500 \
    OUTPUT_DIR $out $extra >> $LOGD/train_$name.log 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -f $out/model_final.pth ]; then
    echo "DONE $name $(date +%m/%d_%H:%M)" >> $L
    keep=$(printf "model_%07d.pth" $((iters * 3 / 4 - 1)))          # 14999 for 20k, 29999 for 40k (checkpoint candidates)
    for f in $out/model_0*.pth; do [ "$(basename $f)" = "$keep" ] || rm -f "$f"; done
    echo "PRUNED $name kept $keep + model_final.pth $(date +%m/%d_%H:%M)" >> $L
  else
    echo "FAIL $name rc=$rc $(date +%m/%d_%H:%M)" >> $L
    [ "$nfail" -ge 1 ] && echo "QUARANTINE $name after 2 failures $(date +%m/%d_%H:%M)" >> $L
    sleep 60
  fi
done
