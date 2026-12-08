#!/bin/bash
# DL-final SEALED panel (Codex r9 item 2 + r10, frozen 12/05): seed-44 runs of A, B, C, LOCAL, DHEAD, LD; checkpoint =
# the fixed TOD-val selector (eval_worker's SELECTED.txt). v100b: B_s44 LOCAL_s44 C_s44 | old: A_s44 DHEAD_s44 LD_s44.
# Data, evaluated once, data-major (OCID sealed complete for all three first): OCID sealed (1642) -> OSD (111) ->
# TOD-test-300 (2100 = 300 scenes x 7 views, r10 hash rule, staged copy verified by md5 list).
# Start: training idle (no train_net, worker log ends IDLE_NO_RUNS) AND every DONE run's dev eval drained -- or at FORCE
#        (Mon 04:00): dev evals may overlap, but a still-running training is waited for (logged as overrun).
# MANIFEST binds ckpt + config md5 per seat and the data/code digests BEFORE any sealed inference (fail closed);
# live ckpt + config are re-checked before every cell. Result json is published atomically by eval_daf_sealed.py; a
# cell counts only if json parses, n_images and npz count match, and its merge summary exists.
# Numbers stay closed: this log holds rc, counts and timings only; jsons live in $S, which the laptop decider never pulls.
# Ends with SEALED_DONE_$M (all cells valid) or SEALED_PARTIAL_$M (lists the missing cells).
# usage: setsid nohup bash sealed_batch.sh v100b|old >/dev/null 2>&1 < /dev/null &
#        test: SEALED_TEST=1 TEST_PANEL=.. TEST_RUNS=.. TEST_R=.. TEST_S=.. TEST_LIMIT=3 bash sealed_batch.sh v100b
M=$1
export TZ=Asia/Taipei
FORCE="2026-12-07 04:00"; HARD_END="2026-12-07 12:00"
if [ "$M" = v100b ]; then
  source /root/uois/venv/bin/activate
  export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
  export OCID_ROOT=/opt/uoisl/OCID-dataset
  cd /root/uois/repos/DA-Fusion/dafusion
  RUNS=/root/uois/runs/daf; OUT=/root/uois; Q=/root/uois/queue; H=/root/uois/heads
  S=/root/uois/sealed; PRED=/root/uois/sealed/preds
  OCID_SEALED=/root/uois/results/ocid_sealed_labels.npz; TOD300=/root/uois/data/tod_test300
  EXTRA=""
  PANEL="B_s44 LOCAL_s44 C_s44"
  DONE_LOGS="$Q/worker_v100b.log /root/uois/logs/queue_daf_v100b.log"
else
  source ~/uois-contact/env.sh >/dev/null 2>&1; deactivate 2>/dev/null; source /workspace/uois/venv_daf/bin/activate
  export DAFUSION_DATASETS=/workspace/uois/data/tod_train_v1 DAFUSION_CHECKPOINTS=/workspace/uois/daf/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1
  export OCID_ROOT=/workspace/uois/data/OCID-dataset
  cd ~/uois-contact/repos/DA-Fusion/dafusion
  RUNS=/workspace/uois/daf/runs; OUT=/workspace/uois/daf/eval; Q=/root/uois-contact/queue; H=/root/uois-contact/scripts
  S=/root/uois-contact/sealed; PRED=/workspace/uois/daf/sealed_preds
  OCID_SEALED=/root/uois-contact/queue/ocid_sealed_labels.npz; TOD300=/workspace/uois/data/tod_test300
  EXTRA="--ucn_lib /root/uois-contact/repos/UnseenObjectClustering/lib --todval_root /workspace/uois/data/tod_val_v1/tabletop_dataset_v5_public/training_set --ocid_labels $Q/ocid_dev_labels.npz --ocid_root /workspace/uois/data/OCID-dataset --osd_root /workspace/uois/data/OSD-0.20-depth"
  PANEL="A_s44 DHEAD_s44 LD_s44"
  DONE_LOGS="$Q/worker_old.log /root/uois-contact/logs/queue_daf_old.log"
fi
R=$OUT/results/daf_eval
REC=$S/record                         # frozen TOD-300 lists (written by make_tod300.py)
LIMIT=""; declare -A EXP=([ocid_sealed]=1642 [osd]=111 [todtest]=2100)
if [ -n "$SEALED_TEST" ]; then        # dry run on throwaway checkpoints; never touches the real sealed folder
  REC=$S/record; PANEL=$TEST_PANEL; RUNS=$TEST_RUNS; R=$TEST_R; S=$TEST_S; PRED=$TEST_S/preds
  FORCE=$(date '+%Y-%m-%d %H:%M'); LIMIT="--limit $TEST_LIMIT"; EXP=([ocid_sealed]=$TEST_LIMIT [osd]=$TEST_LIMIT [todtest]=$TEST_LIMIT)
fi
mkdir -p $S/results $S/merge $S/logs $S/configs $PRED; L=$S/sealed_$M.log
exec 7>$S/sealed_$M.lock; flock -n 7 || { echo "another sealed batch is running"; exit 1; }
log() { echo "$* $(date +%m/%d_%H:%M)" >> $L; }
now() { date +%s; }
dig() { local h; h=$(md5sum "$1" 2>/dev/null | cut -c1-32); [[ "$h" =~ ^[0-9a-f]{32}$ ]] && echo "$h"; }   # empty on any error
force=$(date -d "$FORCE" +%s); hard=$(date -d "$HARD_END" +%s)
log "SEALED_WAIT_START pid $$ panel=[$PANEL] force=$FORCE hard_end=$HARD_END test=${SEALED_TEST:-0}"

train_idle() { ! pgrep -f "dafusion.train_net" >/dev/null && tail -n 1 $Q/worker_$M.log | grep -q "^IDLE_NO_RUNS"; }
dev_drained() {
  local run sel
  for run in $(grep -h "^DONE " $DONE_LOGS 2>/dev/null | awk '{print $2}' | awk '!seen[$0]++'); do
    [ -f $RUNS/$run/model_final.pth ] || continue
    [ -f $R/${run}__SELECTED.txt ] || return 1
    sel=$(awk '{print $1}' $R/${run}__SELECTED.txt)
    [ -f $R/${run}__${sel%.pth}__ocid_dev.json ] || return 1
    [ -f $R/${run}__${sel%.pth}__merge_ocid_dev/summary.json ] || return 1
  done
  return 0
}
if [ -z "$SEALED_TEST" ]; then
  until { train_idle && dev_drained; } || [ "$(now)" -ge "$force" ]; do sleep 300 7>&-; done
  if train_idle && dev_drained; then log "SEALED_GO training idle + dev evals drained"
  else
    log "FORCE_REACHED train_idle=$(train_idle && echo y || echo n) dev_drained=$(dev_drained && echo y || echo n) (dev evals may overlap)"
    if pgrep -f "dafusion.train_net" >/dev/null; then
      log "TRAINING_OVERRUN a training is still running at FORCE -- waiting for it to exit"
      while pgrep -f "dafusion.train_net" >/dev/null; do sleep 120 7>&-; done
    fi
    log "SEALED_GO after FORCE"
  fi
  # each seat's own TOD-val selection must exist; wait at most until 4.5 h before HARD_END (the inference budget)
  lim=$(( $(now) + 7200 )); b=$(( hard - 16200 )); [ $b -lt $lim ] && lim=$b
  while [ "$(now)" -lt "$lim" ]; do
    miss=""
    for run in $PANEL; do [ -f $RUNS/$run/model_final.pth ] && [ ! -f $R/${run}__SELECTED.txt ] && miss="$miss $run"; done
    [ -z "$miss" ] && break; sleep 120 7>&-
  done
fi

# ---- MANIFEST (fail closed), written once, before any sealed inference
MF=$S/MANIFEST_$M.txt
if [ ! -f $MF ]; then
  d_list=$(dig $REC/tod_test300_scenes.txt); d_files=$(dig $REC/tod_test300_files.md5); d_lab=$(dig $OCID_SEALED)
  d_ev=$(dig $H/eval_daf_sealed.py); d_mm=$(dig $H/merge_metric.py)
  if [ -z "$d_list" ] || [ -z "$d_files" ] || [ -z "$d_lab" ] || [ -z "$d_ev" ] || [ -z "$d_mm" ]; then
    log "MANIFEST_FAIL data/code digest missing (list=$d_list files=$d_files labels=$d_lab eval=$d_ev merge=$d_mm) -- nothing evaluated"; exit 1
  fi
  { echo "# sealed panel $M, written $(date '+%m/%d %H:%M') before any sealed inference (Codex r9 item 2, r10)"
    echo "# data: tod_test300_scenes.txt $d_list | tod_test300_files.md5 $d_files | ocid_sealed_labels.npz $d_lab"
    echo "# code: eval_daf_sealed.py $d_ev | merge_metric.py $d_mm"
    echo "# run | selected ckpt | md5 ckpt | md5 config.yaml | TOD-val selector line"
    for run in $PANEL; do
      if [ ! -f $RUNS/$run/model_final.pth ]; then echo "$run | MISSING (no model_final.pth)"; continue; fi
      if [ ! -f $R/${run}__SELECTED.txt ]; then echo "$run | MISSING (no TOD-val selection)"; continue; fi
      sel=$(awk '{print $1}' $R/${run}__SELECTED.txt)
      hc=$(dig $RUNS/$run/$sel); hy=$(dig $RUNS/$run/config.yaml)
      if [ -z "$hc" ] || [ -z "$hy" ] || ! cp $RUNS/$run/config.yaml $S/configs/${run}.yaml; then echo "$run | MISSING (hash/copy error)"; continue; fi
      echo "$run | $sel | $hc | $hy | $(cat $R/${run}__SELECTED.txt)"
    done; } > $MF.tmp && mv $MF.tmp $MF || { log "MANIFEST_FAIL write error"; exit 1; }
  log "MANIFEST written $MF ($(grep -c ' | model_' $MF) seats with a checkpoint)"
fi

# ---- staged TOD-300 must match its frozen md5 list
tod_ok=1
if ! ( cd $TOD300 && md5sum -c --quiet $REC/tod_test300_files.md5 >/dev/null 2>&1 ); then tod_ok=0; log "TOD300_VERIFY_FAIL $TOD300 -- TOD-test cells skipped"; fi

cell_valid() {   # tag data -> 0 if json + counts + npz count match
  local j=$S/results/$1__$2.json
  [ -f $j ] || return 1
  python -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d['n_images']==int(sys.argv[2]) else 1)" $j ${EXP[$2]} 2>/dev/null || return 1
  [ "$(ls $PRED/$1/$2/*.npz 2>/dev/null | wc -l)" -eq "${EXP[$2]}" ]
}
for data in ocid_sealed osd todtest; do
  [ $data = todtest ] && [ $tod_ok = 0 ] && continue
  for run in $PANEL; do
    line=$(grep "^$run | " $MF); sel=$(echo "$line" | awk -F' [|] ' '{print $2}')
    case "$sel" in model_*) ;; *) log "SKIP $run $data ($sel)"; continue;; esac
    wc=$(echo "$line" | awk -F' [|] ' '{print $3}'); wy=$(echo "$line" | awk -F' [|] ' '{print $4}')
    if [ "$(dig $RUNS/$run/$sel)" != "$wc" ] || [ "$(dig $RUNS/$run/config.yaml)" != "$wy" ]; then log "HASH_MISMATCH $run (ckpt or config changed) -- $data not evaluated"; continue; fi
    tag="${run}__${sel%.pth}"
    if ! cell_valid $tag $data; then
      [ -f $S/results/${tag}__$data.json ] && { mv $S/results/${tag}__$data.json $S/results/${tag}__$data.json.bad_$(date +%H%M); log "INVALID_JSON_SET_ASIDE $tag $data"; }
      [ "$(now)" -ge "$hard" ] && { log "HARD_END reached, not started: $tag $data"; continue; }
      rm -rf $PRED/$tag/$data
      log "SEALED_EVAL $tag $data start"
      t0=$(now)
      python $H/eval_daf_sealed.py --run $RUNS/$run --ckpt $sel --data $data --out_root $OUT $EXTRA $LIMIT \
        --ocid_sealed_labels $OCID_SEALED --todtest_root $TOD300 --pred_root $PRED --res_root $S/results \
        > $S/logs/${tag}__$data.log 2>&1 7>&-
      rc=$?; log "SEALED_EVAL $tag $data rc=$rc sec=$(( $(now) - t0 )) valid=$(cell_valid $tag $data && echo y || echo n)"
    fi
    if cell_valid $tag $data && [ ! -f $S/merge/${tag}__$data/summary.json ]; then
      [ "$(now)" -ge "$hard" ] && { log "HARD_END reached, merge not started: $tag $data"; continue; }
      d="2"; [ $data = ocid_sealed ] && d="1 2 4"
      python $H/merge_metric.py --preds $PRED/$tag/$data --out $S/merge/${tag}__$data --d $d > /dev/null 2>> $S/logs/merge_errors.log 7>&-
      log "SEALED_MERGE $tag $data rc=$?"
    fi
  done
done

# ---- status (no scores)
missing=""
for run in $PANEL; do
  sel=$(grep "^$run | " $MF | awk -F' [|] ' '{print $2}')
  for data in ocid_sealed osd todtest; do
    case "$sel" in model_*) tag="${run}__${sel%.pth}";; *) missing="$missing $run:$data(no-ckpt)"; continue;; esac
    if ! cell_valid $tag $data; then missing="$missing $run:$data(eval)"
    elif ! python -c "import json,sys; json.load(open(sys.argv[1]))" $S/merge/${tag}__$data/summary.json 2>/dev/null; then missing="$missing $run:$data(merge)"; fi
  done
done
if [ -z "$missing" ]; then echo "all cells valid $(date '+%m/%d %H:%M')" > $S/SEALED_DONE_$M; log "SEALED_DONE"
else echo "missing:$missing $(date '+%m/%d %H:%M')" > $S/SEALED_PARTIAL_$M; log "SEALED_PARTIAL missing:$missing"; fi
