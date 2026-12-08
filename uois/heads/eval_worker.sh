#!/bin/bash
# DL-final evaluation worker (Codex r3/r4 locked protocol). usage: eval_worker.sh v100b|old
# For every finished run: TOD-val on the two checkpoint candidates (3/4 of the schedule and final) -> pick the one with the
# higher mean Overlap F over images with objects (tie -> earlier) -> OCID-dev on the selected one -> merge metric (d=1,2,4)
# on both TOD-val and OCID-dev predictions of the selected checkpoint. One eval process at a time; TOD-val first for all runs.
M=$1
if [ "$M" = v100b ]; then
  source /root/uois/venv/bin/activate
  export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
  export OCID_ROOT=/opt/uoisl/OCID-dataset
  cd /root/uois/repos/DA-Fusion/dafusion
  RUNS=/root/uois/runs/daf; OUT=/root/uois; Q=/root/uois/queue; H=/root/uois/heads
  EXTRA=""
  DONE_LOGS="$Q/worker_v100b.log /root/uois/logs/queue_daf_v100b.log"
else
  source ~/uois-contact/env.sh >/dev/null 2>&1; deactivate 2>/dev/null; source /workspace/uois/venv_daf/bin/activate
  export DAFUSION_DATASETS=/workspace/uois/data/tod_train_v1 DAFUSION_CHECKPOINTS=/workspace/uois/daf/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1
  export OCID_ROOT=/workspace/uois/data/OCID-dataset
  cd ~/uois-contact/repos/DA-Fusion/dafusion
  RUNS=/workspace/uois/daf/runs; OUT=/workspace/uois/daf/eval; Q=~/uois-contact/queue; H=~/uois-contact/scripts
  EXTRA="--ucn_lib /root/uois-contact/repos/UnseenObjectClustering/lib --todval_root /workspace/uois/data/tod_val_v1/tabletop_dataset_v5_public/training_set --ocid_labels $Q/ocid_dev_labels.npz --ocid_root /workspace/uois/data/OCID-dataset --osd_root /workspace/uois/data/OSD-0.20-depth"
  DONE_LOGS="$Q/worker_old.log $HOME/uois-contact/logs/queue_daf_old.log"
fi
mkdir -p $OUT/results/daf_eval $OUT/preds/daf; L=$Q/eval_$M.log; R=$OUT/results/daf_eval
exec 8>$Q/eval_$M.lock; flock -n 8 || { echo "another eval worker is running"; exit 1; }
echo "EVAL_WORKER_START $(date +%m/%d_%H:%M)" >> $L
ev() {  # run ckpt data
  local run=$1 ck=$2 data=$3 tag="$1__${2%.pth}"
  [ -f "$R/${tag}__$data.json" ] && return 0
  echo "EVAL $tag $data start $(date +%m/%d_%H:%M)" >> $L
  python $H/eval_daf.py --run $RUNS/$run --ckpt $ck --data $data --out_root $OUT $EXTRA > $Q/eval_logs_${tag}__$data.log 2>&1 8>&-
  local rc=$?
  echo "EVAL $tag $data rc=$rc $(grep RESULT $Q/eval_logs_${tag}__$data.log | cut -c1-220) $(date +%m/%d_%H:%M)" >> $L
  return $rc
}
fval() { python -c "import json,sys; print(json.load(open(sys.argv[1]))['Objects F-measure'])" "$1" 2>/dev/null; }
mkdir -p $Q
while true; do
  runs=$(grep -h "^DONE " $DONE_LOGS 2>/dev/null | awk '{print $2}' | awk '!seen[$0]++')
  did=0
  # pass 1: TOD-val of both candidates for every finished run
  for run in $runs; do
    [ -f $RUNS/$run/model_final.pth ] || continue
    it=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['SOLVER']['MAX_ITER'])" $RUNS/$run/config.yaml 2>/dev/null)
    c1=$(printf "model_%07d.pth" $((it * 3 / 4 - 1)))
    for ck in $c1 model_final.pth; do
      [ -f $RUNS/$run/$ck ] || continue
      [ -f "$R/${run}__${ck%.pth}__todval.json" ] && continue
      ev $run $ck todval; did=1; break 2
    done
  done
  [ $did = 1 ] && continue
  # pass 2: select the checkpoint, then OCID-dev + merge metric for the selected one
  for run in $runs; do
    [ -f $RUNS/$run/model_final.pth ] || continue
    it=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['SOLVER']['MAX_ITER'])" $RUNS/$run/config.yaml 2>/dev/null)
    c1=$(printf "model_%07d.pth" $((it * 3 / 4 - 1)))
    f1=$(fval "$R/${run}__${c1%.pth}__todval.json"); f2=$(fval "$R/${run}__model_final__todval.json")
    [ -n "$f2" ] || continue
    sel=model_final.pth
    if [ -n "$f1" ] && python -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)" $f1 $f2; then sel=$c1; fi
    [ -f $R/${run}__SELECTED.txt ] || { echo "$sel todval_F(${c1%.pth})=$f1 todval_F(final)=$f2" > $R/${run}__SELECTED.txt; echo "SELECT $run $sel ($f1 vs final $f2)" >> $L; }
    sel=$(awk '{print $1}' $R/${run}__SELECTED.txt)
    if [ ! -f "$R/${run}__${sel%.pth}__ocid_dev.json" ]; then ev $run $sel ocid_dev; did=1; break; fi
    tag="${run}__${sel%.pth}"
    if [ ! -f $R/${tag}__merge_ocid_dev/summary.json ]; then
      python $H/merge_metric.py --preds $OUT/preds/daf/$tag/ocid_dev --out $R/${tag}__merge_ocid_dev --d 1 2 4 > /dev/null 2>> $L 8>&-
      python $H/merge_metric.py --preds $OUT/preds/daf/$tag/todval --out $R/${tag}__merge_todval --d 2 > /dev/null 2>> $L 8>&-
      echo "MERGE $tag $(python -c "import json,sys; s=json.load(open(sys.argv[1])); k=[x for x in s if x.endswith('stage0|d2')][0]; v=s[k]; print('ocid_dev d2: adj', v['adj_pairs'], 'merged', v['merged_pairs'], 'rate %.4f missed %.4f overseg %.4f' % (v['merged_pair_rate'], v['missed_rate'], v['overseg_rate']))" $R/${tag}__merge_ocid_dev/summary.json) $(date +%m/%d_%H:%M)" >> $L
      did=1; break
    fi
  done
  [ $did = 1 ] && continue
  sleep 300 8>&-
done
