#!/bin/bash
# One-time sealed evaluation of the BASELINE A_s44 (added 12/11 after the R15 panel, owner's go; rule: results/DAF_LOG.md "sealed baseline").
# Same evaluator, merge metric, data and pins as scripts/sealed_r15.sh. Two cells: OCID sealed (1642), OSD (111). A valid cell is never run again.
U=/root/uois; S=$U/sealed_base; export TZ=Asia/Taipei; mkdir -p $S/results $S/merge $S/logs $S/preds; L=$S/sealed_base.log
log() { echo "$* $(date +%m/%d_%H:%M)" >> $L; }
exec 7>$S/lock; flock -n 7 || exit 1
[ -f $S/SEALED_BASE_DONE ] && { log "ALREADY_FINAL"; exit 0; }
for v in $(compgen -e | grep -E '^(DAFUSION_|DETECTRON2_|PYTORCH_|PYTHONPATH$|PYTHONHOME$|PYTHONSTARTUP$|CUDA_VISIBLE_DEVICES$)'); do unset $v; done
bash $U/scripts/sealed_r15.sh check > $S/check.txt 2>&1 || { log "FAIL pins, nothing evaluated"; exit 1; }
source $U/venv/bin/activate
export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=$U/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=$U/tmp OCID_ROOT=/opt/uoisl/OCID-dataset
export DAFUSION_EVAL_FLIP_TTA=0 DAFUSION_ABLATE_MODALITY=none DAFUSION_EVAL_MINSIZE=0 DAFUSION_EVAL_MAXSIZE=1333
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cd $U/repos/DA-Fusion/dafusion || exit 1
d=$U/backup_old/A_s44; t=A_s44__model_final
[ "$(md5sum $d/model_final.pth | cut -c1-32)" = eaa06b96ecb7283e4c2eedccda24564d ] && [ "$(md5sum $d/config.yaml | cut -c1-32)" = c658979bed15d675f3026e6f7f51847f ] || { log "FAIL A_s44 digest, nothing evaluated"; exit 1; }
log "SEALED_BASE_GO pins ok"
ok() { python - $S $t $1 $2 <<'P'
import json, glob, sys
S, t, data, n = sys.argv[1:]; n = int(n); r = json.load(open(f"{S}/results/{t}__{data}.json")); m = json.load(open(f"{S}/merge/{t}__{data}/summary.json"))[f"{data}|stage0|d2"]
assert r["n_images"] == n == m["images"] == len(glob.glob(f"{S}/preds/{t}/{data}/*.npz")) and r["n_gt_objects"] == m["gt_objects"] and r["thr"] == 0.5 and r["run"].endswith("A_s44") and r["ckpt"] == "model_final.pth"
P
}
for c in ocid_sealed:1642 osd:111; do data=${c%:*}; n=${c#*:}
  for try in 1 2; do
    ok $data $n 2>/dev/null && break
    log "EVAL $data try=$try start"
    timeout 7200 nice -n 5 python $U/heads/eval_daf_sealed.py --run $d --ckpt model_final.pth --data $data --ocid_sealed_labels $U/results/ocid_sealed_labels.npz --todtest_root $U/data/tod_test300 \
      --pred_root $S/preds --res_root $S/results > $S/logs/$data.$try.log 2>&1 7>&-; rc=$?
    nice -n 5 python $U/heads/merge_metric.py --preds $S/preds/$t/$data --out $S/merge/${t}__$data --d $([ $data = osd ] && echo 2 || echo 1 2 4) > $S/logs/$data.merge.$try.log 2>&1 7>&-
    log "EVAL $data try=$try rc=$rc merge_rc=$? valid=$(ok $data $n 2>/dev/null && echo y || echo n)"
  done
done
ok ocid_sealed 1642 && ok osd 111 && { date > $S/SEALED_BASE_DONE; log "SEALED_BASE_DONE"; } || log "SEALED_BASE_FAIL"
