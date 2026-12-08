#!/bin/bash
# After TOD extraction: timing runs on the FULL TOD train split (no other CPU load): batch 1 and batch 2, 260 iters each.
until grep -q TOD_EXTRACT_DONE /root/uois/logs/extract_tod.log; do sleep 60; done
source /root/uois/venv/bin/activate
export DAFUSION_DATASETS=/opt/uoisl DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
cd /root/uois/repos/DA-Fusion/dafusion
ls /opt/uoisl/tabletop_dataset_v5_public/training_set | wc -l > /root/uois/logs/tod_counts.txt
ls /opt/uoisl/tabletop_dataset_v5_public/test_set | wc -l >> /root/uois/logs/tod_counts.txt
for bs in 1 2; do
  python -m dafusion.train_net --num-gpus 1 --config-file /root/uois/daf_cfg/dafusion_rgbd_tod_swinT.yaml \
    MODEL.WEIGHTS /root/uois/ckpt/daf/mask2former/dafusion_swinT_dualinit_v2meta.pth SOLVER.IMS_PER_BATCH $bs \
    SOLVER.MAX_ITER 260 SOLVER.WARMUP_ITERS 50 SOLVER.CHECKPOINT_PERIOD 100000 OUTPUT_DIR /root/uois/runs/daf/timing_bs$bs \
    > /root/uois/logs/daf_timing_bs$bs.log 2>&1
  echo "TIMING bs$bs rc=$?" >> /root/uois/logs/daf_timing.log
done
echo TIMING_DONE >> /root/uois/logs/daf_timing.log
