#!/bin/bash
# r18 smoke: ACP (= A + copy-paste) 40 iters + ckpt save + reload/infer on 3 OCID-dev imgs (pattern of smoke_r15.sh).
source /root/uois/venv/bin/activate
export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
cd /root/uois/repos/DA-Fusion/dafusion
O=/root/uois/results/smoke_r18.txt; : > $O; n=ACP; out=/root/uois/runs/daf/smoke_r18_$n
[ -e $out ] && exit 1
python /root/uois/heads/w2_train.py --num-gpus 1 --config-file /root/uois/daf_cfg/tod_swinT_A.yaml SEED 11 SOLVER.IMS_PER_BATCH 2 \
  SOLVER.MAX_ITER 40 SOLVER.WARMUP_ITERS 5 SOLVER.CHECKPOINT_PERIOD 20 OUTPUT_DIR $out INPUT.COPY_PASTE True > /root/uois/logs/smoke_r18_$n.log 2>&1
echo "$n train rc=$? ckpts=$(ls $out | grep -c '^model_') $(grep -o 'iter: 39 .*' $out/log.txt | grep -o 'total_loss: [0-9.a-z]*\|max_mem: [0-9]*M' | tr '\n' ' ')" >> $O
python /root/uois/heads/eval_daf.py --run $out --ckpt model_final.pth --data ocid_dev --limit 3 --tag TESTSMOKE_r18_$n > /root/uois/logs/testsmoke_r18_$n.log 2>&1
echo "$n infer rc=$? $(grep RESULT /root/uois/logs/testsmoke_r18_$n.log | cut -c1-200)" >> $O
# resolved config vs the same-seed parent A and vs LCP (which must differ from ACP only in DC_MODE)
for ref in A_s11 LCP_s11; do c=$(ls -d /root/uois/runs/daf/$ref/config.yaml /root/uois/runs/daf*/$ref/config.yaml 2>/dev/null | head -1)
  echo "diff vs $ref ($c): $(diff $c $out/config.yaml | grep '^[<>]' | tr -s ' ' | tr '\n' ';')" >> $O; done
rm -f /root/uois/results/daf_eval/TESTSMOKE_r18_*; rm -rf /root/uois/preds/daf/TESTSMOKE_r18_* 
echo "SMOKE_R18_DONE $(date +%m/%d_%H:%M)" >> $O
