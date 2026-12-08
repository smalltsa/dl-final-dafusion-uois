#!/bin/bash
# DL final training queue on V100b. TOD train = frozen list results/tod_train_scenes_v1.txt (10285 scenes, 71995 views).
source /root/uois/venv/bin/activate
export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
cd /root/uois/repos/DA-Fusion/dafusion
L=/root/uois/logs/queue_daf_v100b.log
run() { g=$1; s=$2; name=${g}_s$s
  grep -q "^DONE $name " $L 2>/dev/null && return
  echo "START $name $(date +%m/%d_%H:%M)" >> $L
  python -m dafusion.train_net --num-gpus 1 --config-file /root/uois/daf_cfg/tod_swinT_$g.yaml SEED $s \
    SOLVER.IMS_PER_BATCH 2 SOLVER.MAX_ITER 20000 SOLVER.WARMUP_ITERS 1000 SOLVER.CHECKPOINT_PERIOD 2500 \
    OUTPUT_DIR /root/uois/runs/daf/$name > /root/uois/logs/train_$name.log 2>&1
  rc=$?; [ $rc -eq 0 ] && echo "DONE $name $(date +%m/%d_%H:%M)" >> $L || echo "FAIL $name rc=$rc $(date +%m/%d_%H:%M)" >> $L
}
run A 11
run C 11
echo "QUEUE_V100B_IDLE $(date +%m/%d_%H:%M)" >> $L
