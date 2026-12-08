#!/bin/bash
# r9 combo smoke: 30 it each, separate output dirs, never touches the queue
M=$1; shift
if [ "$M" = v100b ]; then
  source /root/uois/venv/bin/activate
  export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
  cd /root/uois/repos/DA-Fusion/dafusion; CFG=/root/uois/daf_cfg; OUT=/root/uois/runs/daf_smoke_r9; LOG=/root/uois/results/smoke_r9.txt
else
  source ~/uois-contact/env.sh >/dev/null 2>&1; deactivate 2>/dev/null; source /workspace/uois/venv_daf/bin/activate
  export DAFUSION_DATASETS=/workspace/uois/data/tod_train_v1 DAFUSION_CHECKPOINTS=/workspace/uois/daf/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1
  cd ~/uois-contact/repos/DA-Fusion/dafusion; CFG=/workspace/uois/daf/daf_cfg; OUT=/workspace/uois/daf/runs_smoke_r9; LOG=~/uois-contact/results_smoke_r9.txt
fi
mkdir -p $OUT
for spec in "$@"; do
  name=${spec%%:*}; extra=${spec#*:}
  python -m dafusion.train_net --num-gpus 1 --config-file $CFG/tod_swinT_B.yaml SEED 1 \
    SOLVER.IMS_PER_BATCH 2 SOLVER.MAX_ITER 30 SOLVER.WARMUP_ITERS 10 SOLVER.CHECKPOINT_PERIOD 100000 \
    OUTPUT_DIR $OUT/$name $extra > $OUT/$name.log 2>&1
  rc=$?
  cfg=$(grep -E "DC_MODE|BOUNDARY_SOURCE|BOUNDARY_HEAD|^    NAME:" $OUT/$name/config.yaml 2>/dev/null | tr -s ' ' | tr '\n' ' ')
  last=$(grep -oE "iter: [0-9]+ +total_loss: [0-9.a-z]+.*loss_boundary: [0-9.a-z]+" $OUT/$name.log | tail -n 1)
  echo "$(date +%m/%d_%H:%M) $M $name rc=$rc | $last | cfg: $cfg" >> $LOG
done
echo "SMOKE_R9_DONE $M $(date +%m/%d_%H:%M)" >> $LOG
