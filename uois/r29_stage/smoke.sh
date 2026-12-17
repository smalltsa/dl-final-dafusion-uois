#!/bin/bash
# r29 smoke: Swin-S groups SA / SB with the 12k recipes. 40 iters + ckpt save + reload/infer on 3 OCID-dev imgs.
source /root/uois/venv/bin/activate
export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
cd /root/uois/repos/DA-Fusion/dafusion
O=/root/uois/results/smoke_r29.txt; : > $O
X="MODEL.DAFUSION.DC_MODE local_depth"; H="MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2"; P="INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3"
run() { n=$1; g=$2; shift 2; out=/root/uois/runs/daf/smoke_r29_$n
  rm -rf $out
  echo "$n gpu_used_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" >> $O
  python /root/uois/heads/w2_train.py --num-gpus 1 --config-file /root/uois/daf_cfg/tod_swinT_$g.yaml SEED 11 SOLVER.IMS_PER_BATCH 2 \
    SOLVER.MAX_ITER 40 SOLVER.WARMUP_ITERS 5 SOLVER.CHECKPOINT_PERIOD 20 OUTPUT_DIR $out "$@" > /root/uois/logs/smoke_r29_$n.log 2>&1
  rc=$?
  cfg=$(grep -E "DC_MODE|BOUNDARY_SOURCE|BOUNDARY_WEIGHT|COPY_PASTE:|  WEIGHTS:" $out/config.yaml 2>/dev/null | tr -s " " | tr "\n" " "; grep -A5 "^  SWIN:" $out/config.yaml | grep -A4 "DEPTHS" | tr -s " " | tr "\n" " ")
  last=$(grep -o "iter: 39 .*" $out/log.txt 2>/dev/null | grep -o "total_loss: [0-9.a-z]*\| time: [0-9.]*\|max_mem: [0-9]*M" | tr "\n" " ")
  first=$(grep -o "iter: 19 .*" $out/log.txt 2>/dev/null | grep -o "total_loss: [0-9.a-z]*" | tr "\n" " ")
  nan=$(grep -c -i "nan" $out/log.txt 2>/dev/null)
  echo "$n train rc=$rc ckpts=[$(ls $out | grep -c '^model_')] cfg=[$cfg] it19=[$first] it39=[$last] nan_lines=$nan" >> $O
  python /root/uois/heads/eval_daf.py --run $out --ckpt model_final.pth --data ocid_dev --limit 3 --tag TESTSMOKE_r29_$n > /root/uois/logs/testsmoke_r29_$n.log 2>&1
  echo "$n infer rc=$? $(grep RESULT /root/uois/logs/testsmoke_r29_$n.log | cut -c1-200)" >> $O
}
run SA12k SA
run SLDResCP12k SB $X $H $P
rm -f /root/uois/results/daf_eval/TESTSMOKE_r29_*; rm -rf /root/uois/preds/daf/TESTSMOKE_r29_*
echo "SMOKE_R29_DONE $(date +%m/%d_%H:%M)" >> $O
