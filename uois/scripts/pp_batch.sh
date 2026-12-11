#!/bin/bash
# r19-pp: authors' OCID recipe on 8 existing 20k checkpoints, dev only, one at a time, retried once. Log: results/daf_eval_pp/batch.log
source /root/uois/venv/bin/activate; export WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf
R=/root/uois/results/daf_eval_pp; mkdir -p $R; cd /root/uois/repos/DA-Fusion/dafusion
exec 6>$R/batch.lock; flock -n 6 || exit 1
echo "BATCH_START $(date +%m/%d_%H:%M) pid $$" >> $R/batch.log
for r in A_s11 LDResCP_s11 A_s22 LDResCP_s22 A_s33 LDResCP_s33 A_s44 LDResCP_s44; do
  d=/root/uois/runs/daf/$r; [ -f $d/model_final.pth ] || d=/root/uois/backup_old/$r; t=${r}__model_final
  for try in 1 2; do
    [ -f $R/${t}__authors.json ] && break
    while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 7000 ]; do sleep 60; done
    python /root/uois/heads/eval_daf_pp.py --run $d > $R/$t.log 2>&1 6>&-; echo "$(grep RESULT $R/$t.log || echo "FAIL $t try $try: $(tail -1 $R/$t.log | cut -c1-160)") $(date +%m/%d_%H:%M)" >> $R/batch.log
  done
  [ -f $R/${t}__authors.json ] && [ ! -f $R/${t}__merge/summary.json ] && python /root/uois/heads/merge_metric.py --preds /opt/uoisl/preds_pp/authors/$t --out $R/${t}__merge --d 1 2 4 > /dev/null 2>> $R/batch.log
done
echo "BATCH_END $(date +%m/%d_%H:%M)" >> $R/batch.log
