#!/bin/bash
source /root/uois/venv/bin/activate
export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
cd /root/uois/repos/DA-Fusion/dafusion
O=/root/uois/results/smoke2.txt; : > $O
python -m dafusion.train_net --num-gpus 1 --config-file /root/uois/daf_cfg/tod_swinT_C.yaml SEED 11 SOLVER.IMS_PER_BATCH 2 SOLVER.MAX_ITER 60 SOLVER.WARMUP_ITERS 5 SOLVER.CHECKPOINT_PERIOD 100000 OUTPUT_DIR /root/uois/runs/daf/smoke_r4_CGEO MODEL.DAFUSION.BOUNDARY_SEAM_GEOMETRY True > /root/uois/logs/smoke_r4_CGEO.log 2>&1
echo "CGEO train rc=$? $(grep -o "iter: 59.*" /root/uois/runs/daf/smoke_r4_CGEO/log.txt | grep -o "total_loss: [0-9.]*\|loss_boundary: [0-9.]*\|time: [0-9.]*\|max_mem: [0-9]*M" | tr "\n" " ")" >> $O
echo "C_s11 ref $(grep -o "iter: 59 .*" /root/uois/runs/daf/C_s11/log.txt | grep -o "total_loss: [0-9.]*\|loss_boundary: [0-9.]*" | tr "\n" " ")" >> $O
for n in CGEO DEPTH200 DHEAD RGB GPRIOR; do
  python /root/uois/heads/eval_daf.py --run /root/uois/runs/daf/smoke_r4_$n --ckpt model_final.pth --data ocid_dev --limit 3 --tag TESTSMOKE_$n > /root/uois/logs/testsmoke_$n.log 2>&1
  echo "$n infer rc=$? $(grep RESULT /root/uois/logs/testsmoke_$n.log | cut -c1-160)" >> $O
done
python /root/uois/heads/depth_swap_test.py /root/uois/runs/daf/smoke_r4_DEPTH200 2>&1 | grep -E "swap|Error" >> $O
rm -f /root/uois/results/daf_eval/TESTSMOKE_*; rm -rf /root/uois/preds/daf/TESTSMOKE_*
echo SMOKE2_DONE >> $O
