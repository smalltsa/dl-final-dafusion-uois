#!/bin/bash
# R15 SEALED panel (one shot), winner LDResCP. Rule + seats: results/R15_RULE.md (frozen 12/08), applied 12/09 16:50 (DAF_LOG.md).
# Seats s44: LDResCP LDCP LDRes LDepthResCP (pre-registered) + LD (late reference, outside the pre-registered panel).
# Data-major, each cell once: OCID sealed (1642) -> OSD (111) -> TOD-test-300 (2100).
# Every digest below was pinned on 12/10 BEFORE any R15 sealed inference; label / TOD-300 / evaluator / merge_metric pins are the frozen
# 12/05-12/07 v100b panel's. Any mismatch -> nothing runs (fail closed). v2 = v1 + fixes from the Codex review (12/10 09:13).
# Starts only when both training workers are idle (not-started lines are held as '#SEALHOLD '), all dev evals are drained and the
# GPU is empty. sealed_r15.log has state, rc, counts and timings only, never a score. On ANY exit the held queue lines are released;
# a separate guard process releases them if this process is killed outright. SEALED_DONE and SEALED_PARTIAL are both final: no second run.
# A technical failure (crash, wrong identity or counts) is retried once (2 attempts per cell in total, counted across restarts).
# usage: setsid nohup bash sealed_r15.sh run >/dev/null 2>&1 < /dev/null &
#        bash sealed_r15.sh check          pins + environment + data only, no model is run
#        bash sealed_r15.sh test           dry run: 30-iter smoke checkpoints on DEV images (3 per set), throwaway folder
MODE=$1; U=/root/uois
case "$MODE" in run|check|test|guard) ;; *) echo "usage: $0 run|check|test"; exit 2;; esac
export TZ=Asia/Taipei
Q=$U/queue; H=$U/heads; R=$U/results/daf_eval; REC=$U/sealed/record; CODE=$U/repos/DA-Fusion/dafusion
S=$U/sealed_r15; LISTS="$Q/runs_v100b.txt $Q/runs_v100b_w2.txt"
[ "$MODE" = test ] || [ "$2" = test ] && { S=$U/tmp/sealed_r15_test; LISTS="$S/list1.txt $S/list2.txt"; }
PRED=$S/preds; MF=$S/MANIFEST_r15.txt; L=$S/sealed_r15.log
now() { date +%s; }
log() { echo "$* $(date +%m/%d_%H:%M)" >> $L; }
held() { cat $LISTS | grep -c '^#SEALHOLD '; }
kill_children() { pkill -TERM -f "$S/preds" 2>/dev/null; sleep 3; pkill -KILL -f "$S/preds" 2>/dev/null; }   # evaluator + merge_metric carry this path
release() {
  local f n; n=$(held); for f in $LISTS; do sed -i 's/^#SEALHOLD //' $f; done
  if [ "$(held)" = 0 ]; then log "QUEUE_RELEASED lines=$n"; else log "QUEUE_STILL_HELD lines=$(held)"; fi
}

if [ "$MODE" = guard ]; then     # started by 'run' / 'test': $2 = mode, $3 = runner pid, $4 = absolute limit (epoch), $5 = poll seconds
  while kill -0 $3 2>/dev/null; do
    [ "$(now)" -ge "$4" ] && { log "SEALED_FAIL guard: absolute time limit"; kill -TERM $3; sleep 60; kill -KILL $3 2>/dev/null; }
    sleep $5
  done
  sleep 2; [ "$(held)" = 0 ] && exit 0
  log "SEALED_FAIL guard: runner $3 is gone and lines are still held"; kill_children; release; exit 0
fi

[ "$MODE" = check ] || mkdir -p $S
if [ "$MODE" = test ]; then
  rm -rf "$U/tmp/sealed_r15_test"; mkdir -p $S
  printf '#SEALHOLD held_run A 1 1\n# a comment\nrunning B 2 2\n' > $S/list1.txt; cp $S/list1.txt $S/list2.txt
fi
if [ "$MODE" != check ]; then
  exec 7>$S/sealed_r15.lock; flock -n 7 || { echo "another sealed r15 runner is active"; exit 1; }
  CHILD=""
  finish() { trap - EXIT TERM INT HUP; [ -n "$CHILD" ] && kill -0 $CHILD 2>/dev/null && kill_children; release; }
  trap finish EXIT
  trap 'log "SEALED_FAIL killed by a signal"; exit 143' TERM INT HUP
fi
nap() { sleep $1 7>&- & wait $!; }                                      # interruptible
die() {   # failure before any inference: 20 min to fix and relaunch, then the queue goes on by itself
  log "SEALED_FAIL $*, nothing evaluated"; [ "$MODE" = run ] && nap 1200; exit 1
}

# ---- environment: exactly the dev evaluation's, whatever the launching shell had
for v in $(compgen -e | grep -E '^(DAFUSION_|DETECTRON2_|PYTORCH_|PYTHONPATH$|PYTHONHOME$|PYTHONSTARTUP$|CUDA_VISIBLE_DEVICES$)'); do unset $v; done
source $U/venv/bin/activate || { [ "$MODE" = check ] && exit 1; die "venv"; }
export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=$U/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=$U/tmp
export OCID_ROOT=/opt/uoisl/OCID-dataset
export DAFUSION_EVAL_FLIP_TTA=0 DAFUSION_ABLATE_MODALITY=none DAFUSION_EVAL_MINSIZE=0 DAFUSION_EVAL_MAXSIZE=1333              # the code's defaults, explicit
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2                                      # dev evals' cap (12/06)
cd $CODE || { [ "$MODE" = check ] && exit 1; die "no code folder"; }
LABELS=$U/results/ocid_sealed_labels.npz; TOD300=$U/data/tod_test300; OSD=/opt/uoisl/OSD-0.20-depth
GIVE_UP=$(date -d "2026-12-10 16:30" +%s)      # not started by then -> release the queue, nothing evaluated
BUDGET=$((6 * 3600))                           # wall clock after SEALED_GO; each child is killed at the end of it

# ---- pins
P_LIST=1a145d41ad72f698b208949c8ce41567; P_FILES=64639360634e9f1ab73df6d1f091d1b1; P_LAB=b085017f5217f665e7ede67588b4c7ef   # frozen panel
P_EVAL=ed5fd00f8d5caa8abc6ffe3495f1b17a; P_MERGE=f33baa5cc12d4b496ba1601ce7a97845                                          # frozen panel
P_UCN=740af345af16a6eb0b375458c8acbb55; P_CODE=a245e30a2a07fc6e7319f5eb8751eb84; P_OSD=973b4dd6d5a4329c2c5d83e6a773a43c    # 12/10
P_OCID=eaab0c5c7c7014896ed032f2ca649d89     # 12/10: path + bytes of the 1,642 rgb and depth files (no file in the tree changed since extraction 12/02)
P_MSDA=0c48d93010d6ae5e8a1bc605b1d82ea6     # compiled deformable-attention operator
P_RULE=bff240b6e8bf12d7b041b83c6cf8d7027af9c954d9e0376014648b4a72287f7e
P_VERS="torch 2.5.1+cu121 detectron2 0.6 numpy 2.1.3 pillow 13.0.0 imageio 2.38.2"
# run | run dir | TOD-val-selected ckpt | md5 ckpt | md5 config.yaml | role
SEATS=(
"LDResCP_s44|$U/runs/daf/LDResCP_s44|model_final.pth|ce42dce118d429c7e2729c7e3aef2e76|32c9d650f5e2f4f6b20ee74d6d43c2fc|winner"
"LDCP_s44|$U/runs/daf/LDCP_s44|model_final.pth|31e0d82571aced0c18bbd2d19105f6c5|a2a2f6a4df63ad3f7009f7239e0eb704|panel"
"LDRes_s44|$U/runs/daf/LDRes_s44|model_0014999.pth|86e2fb991ea412b1d007fc3bffb1a622|a434fb61fa517a54008f1c182b44a225|panel"
"LDepthResCP_s44|$U/runs/daf/LDepthResCP_s44|model_final.pth|76582eac3b9d21b5e0fdbfc6f84e85f6|5e69998373c342f08bb0a26cb260eea2|panel"
"LD_s44|$U/backup_old/LD_s44|model_final.pth|fa146e736b1f98da6ca38dc5f8142aa8|08e219daa9ffab73a1a97ec6a25f8d81|late reference, outside the pre-registered panel"
)
SETS="ocid_sealed osd todtest"; LIMIT=""
declare -A EXP=([ocid_sealed]=1642 [osd]=111 [todtest]=2100)
dig() { local h; h=$(md5sum "$1" 2>/dev/null | cut -c1-32); [[ "$h" =~ ^[0-9a-f]{32}$ ]] && echo "$h"; }
if [ "$MODE" = test ]; then
  SETS="ocid_dev todval"; LIMIT="--limit 3"; EXP=([ocid_dev]=3 [todval]=3); SEATS=()
  for r in LDsmoke BLOCALsmoke; do d=$U/runs/daf_smoke_r9/$r; SEATS+=("$r|$d|model_final.pth|$(dig $d/model_final.pth)|$(dig $d/config.yaml)|smoke"); done
fi

pins() {   # one line per problem; silent = everything matches
  local s run dir ck hc hy role sel x
  chk() { [ -n "$2" ] && [ "$2" = "$3" ] || echo "PIN $1 found=${2:-none} want=$3"; }
  chk tod300_list "$(dig $REC/tod_test300_scenes.txt)" $P_LIST; chk tod300_files "$(dig $REC/tod_test300_files.md5)" $P_FILES
  chk ocid_labels "$(dig $LABELS)" $P_LAB; chk evaluator "$(dig $H/eval_daf_sealed.py)" $P_EVAL; chk merge_metric "$(dig $H/merge_metric.py)" $P_MERGE
  chk ucn_metric "$(dig $U/repos/UnseenObjectClustering/lib/utils/evaluation.py)" $P_UCN
  chk model_code "$(cd $CODE && find dafusion -name '*.py' | LC_ALL=C sort | xargs md5sum | md5sum | cut -c1-32)" $P_CODE
  chk osd_files "$(cd $OSD && find image_color annotation disparity -type f -name '*.png' | LC_ALL=C sort | xargs md5sum | md5sum | cut -c1-32)" $P_OSD
  chk r15_rule "$(sha256sum $U/results/R15_RULE.md | cut -c1-64)" $P_RULE
  ( cd $TOD300 && md5sum -c --quiet $REC/tod_test300_files.md5 >/dev/null 2>&1 ) || echo "PIN tod300 image files differ from the frozen list"
  [ "$(ls -d $TOD300/scene_* 2>/dev/null | wc -l)" = 300 ] || echo "DATA tod300 has not exactly 300 scenes"
  x=$(python - $LABELS $OCID_ROOT 2>/dev/null <<'PY'
import hashlib, sys, numpy as np
n = sorted(str(x) for x in np.load(sys.argv[1])["names"]); r = sys.argv[2]; h = hashlib.md5(); assert len(n) == 1642
for x in n:
    for p in (x, x.replace("/rgb/", "/depth/")):
        h.update(p.encode()); h.update(hashlib.md5(open(f"{r}/{p}", "rb").read()).digest())
print(h.hexdigest())
PY
)
  chk ocid_images "$x" $P_OCID
  x=$(python - 2>/dev/null <<'PY'
import hashlib, dafusion, detectron2, torch, numpy, PIL, imageio, MultiScaleDeformableAttention as M
print("|".join([dafusion.__file__, hashlib.md5(open(M.__file__, "rb").read()).hexdigest(), f"torch {torch.__version__} detectron2 {detectron2.__version__} "
      f"numpy {numpy.__version__} pillow {PIL.__version__} imageio {imageio.__version__}", str(torch.cuda.is_available())]))
PY
)
  chk imports "$x" "$CODE/dafusion/__init__.py|$P_MSDA|$P_VERS|True"
  for s in "${SEATS[@]}"; do
    IFS='|' read -r run dir ck hc hy role <<< "$s"
    chk "$run/$ck" "$(dig $dir/$ck)" "$hc"; chk "$run/config.yaml" "$(dig $dir/config.yaml)" "$hy"
    if [ "$MODE" != test ] && [ "$run" != LD_s44 ]; then
      sel=$(awk '{print $1}' $R/${run}__SELECTED.txt 2>/dev/null); [ "$sel" = "$ck" ] || echo "SELECT $run TOD-val selected '$sel', seat has $ck"
    fi
  done
}
if [ "$MODE" = check ]; then
  p=$(pins); if [ -z "$p" ]; then echo "CHECK_OK all pins match, environment and data ok"; exit 0; else echo "$p"; exit 1; fi
fi

mkdir -p $S/results $S/merge $S/logs $S/configs $PRED
for f in SEALED_DONE SEALED_PARTIAL; do [ -f $S/$f ] && { log "ALREADY_FINAL $f exists, nothing to do"; exit 0; }; done
[ "$MODE" = test ] && g="$(( $(now) + 1800 )) 5" || g="$(date -d '2026-12-10 23:00' +%s) 60"
setsid bash $U/scripts/sealed_r15.sh guard $MODE $$ $g > /dev/null 2>&1 < /dev/null 7>&- &

# ---- wait for an empty card (same conditions as eval_worker.sh's own to-do list)
training() { pgrep -f "dafusion.train_net|w2_train.py" >/dev/null; }
evaluating() { pgrep -f "heads/eval_daf.py|heads/merge_metric.py" >/dev/null; }
workers_idle() { tail -n 1 $Q/worker_v100b.log | grep -q "^IDLE_NO_RUNS" && tail -n 1 $Q/worker_v100b_w2.log | grep -q "^IDLE_NO_RUNS"; }
dev_drained() {
  local run sel ck it D
  for run in $(grep -h "^DONE " $Q/worker_v100b.log $Q/worker_v100b_w2.log $U/logs/queue_daf_v100b.log 2>/dev/null | awk '!s[$2]++{print $2}'); do
    D=$U/runs/daf/$run; [ -f $D/model_final.pth ] || continue
    it=$(awk '$1=="MAX_ITER:"{print $2; exit}' $D/config.yaml)
    for ck in $(printf "model_%07d" $((it * 3 / 4 - 1))) model_final; do
      [ -f $D/$ck.pth ] && [ ! -f $R/${run}__${ck}__todval.json ] && return 1
    done
    [ -f $R/${run}__SELECTED.txt ] || return 1
    sel=$(awk '{print $1}' $R/${run}__SELECTED.txt)
    [ -f $R/${run}__${sel%.pth}__ocid_dev.json ] && [ -f $R/${run}__${sel%.pth}__merge_ocid_dev/summary.json ] || return 1
  done
}
gpu_empty() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; }
empty_card() { ! training && ! evaluating && workers_idle && dev_drained && gpu_empty; }
log "SEALED_WAIT pid $$ mode=$MODE seats=${#SEATS[@]} held=$(held) drained_now=$(dev_drained && echo y || echo n)"
if [ "$MODE" = run ]; then
  while true; do
    [ "$(now)" -ge "$GIVE_UP" ] && { log "SEALED_FAIL card not empty by 16:30, nothing evaluated"; exit 1; }
    if empty_card; then nap 45; empty_card && break; fi
    nap 60
  done
fi

# ---- pins, then the manifest, before any inference
p=$(pins); [ -n "$p" ] && { echo "$p" > $S/PIN_PROBLEMS.txt; die "$(echo "$p" | wc -l) pin problem(s), see PIN_PROBLEMS.txt"; }
body() {
  echo "# R15 sealed panel, mode=$MODE, sets=[$SETS], rule sha256 $P_RULE"
  echo "# data: tod_test300_scenes.txt $P_LIST | tod_test300_files.md5 $P_FILES | ocid_sealed_labels.npz $P_LAB | OCID rgb+depth $P_OCID | OSD tree $P_OSD"
  echo "# code: eval_daf_sealed.py $P_EVAL | merge_metric.py $P_MERGE | UCN evaluation.py $P_UCN | dafusion/*.py tree $P_CODE | MSDeformAttn $P_MSDA | $P_VERS"
  echo "# tools: sealed_r15.sh $(dig $U/scripts/sealed_r15.sh) | sealed_r15_report.py $(dig $U/scripts/sealed_r15_report.py)"
  echo "# run | run dir | ckpt | md5 ckpt | md5 config.yaml | role"
  printf '%s\n' "${SEATS[@]}"
}
if [ -f $MF ]; then [ "$(body | md5sum)" = "$(grep -v '^# written ' $MF | md5sum)" ] || die "manifest of an interrupted run does not match"; log "MANIFEST_REUSED"
else { body; echo "# written $(date '+%Y-%m-%d %H:%M') before any R15 sealed inference"; } > $MF.tmp && mv $MF.tmp $MF || die "manifest write error"; fi
for s in "${SEATS[@]}"; do IFS='|' read -r run dir _ <<< "$s"; cp $dir/config.yaml $S/configs/$run.yaml; done
[ "$MODE" = run ] && [ "$(now)" -ge "$GIVE_UP" ] && { log "SEALED_FAIL past 16:30 before GO, nothing evaluated"; exit 1; }
log "SEALED_GO pins ok, manifest written"; t_end=$(( $(now) + BUDGET ))

# a cell counts only if the json is this run + ckpt + set at thr 0.50 with the expected image count, one npz per image, and (merge) the summary has
# the exact '<set>|stage0|d2' key with the same image and GT-object counts
cell_ok() {   # run dir ck data eval|merge
  python - "$S" "$1" "$2" "$3" "$4" "${EXP[$4]}" "$5" 2>/dev/null <<'PY'
import glob, json, os, sys
S, run, d, ck, data, n, what = sys.argv[1:]; n = int(n); tag = f"{run}__{ck[:-4]}"
r = json.load(open(f"{S}/results/{tag}__{data}.json"))
ok = (r["tag"], r["run"], r["ckpt"], r["data"], r["thr"], r["n_images"]) == (tag, d, ck, data, 0.5, n) and r["n_gt_objects"] > 0
ok = ok and len(glob.glob(f"{S}/preds/{tag}/{data}/*.npz")) == n
if ok and what == "merge":
    m = json.load(open(f"{S}/merge/{tag}__{data}/summary.json"))[f"{data}|stage0|d2"]
    ok = m["images"] == n and m["gt_objects"] == r["n_gt_objects"]
sys.exit(0 if ok else 1)
PY
}
child() {   # seconds logfile cmd...: run in the background so that signals are handled at once; killed at the end of the budget
  local lim=$1 out=$2 left=$(( t_end - $(now) )); shift 2; [ $left -lt $lim ] && lim=$left
  timeout -k 30 $lim "$@" > $out 2>&1 7>&- & CHILD=$!; wait $CHILD; local rc=$?; CHILD=""; return $rc
}
for data in $SETS; do
  for s in "${SEATS[@]}"; do
    IFS='|' read -r run dir ck hc hy role <<< "$s"; tag="${run}__${ck%.pth}"
    while ! cell_ok $run $dir $ck $data eval; do
      try=$(( $(grep -c "^SEALED_EVAL $tag $data try=[0-9]* start" $L) + 1 ))
      [ $try -gt 2 ] && { log "NO_MORE_TRIES $tag $data"; break; }
      [ $(( t_end - $(now) )) -lt 300 ] && { log "TIME_LIMIT not started: $tag $data"; break; }
      if [ "$(dig $dir/$ck)" != "$hc" ] || [ "$(dig $dir/config.yaml)" != "$hy" ]; then log "HASH_MISMATCH $tag $data not evaluated"; break; fi
      rm -rf "$S/preds/$tag/$data" "$S/merge/${tag}__$data" "$S/results/${tag}__$data.json"
      log "SEALED_EVAL $tag $data try=$try start"; t0=$(now)
      child 7200 $S/logs/${tag}__$data.try$try.log python $H/eval_daf_sealed.py --run $dir --ckpt $ck --data $data --out_root $U $LIMIT \
        --ocid_sealed_labels $LABELS --todtest_root $TOD300 --pred_root $PRED --res_root $S/results
      rc=$?; log "SEALED_EVAL $tag $data try=$try rc=$rc sec=$(( $(now) - t0 )) valid=$(cell_ok $run $dir $ck $data eval && echo y || echo n)"
    done
    for m in 1 2; do
      cell_ok $run $dir $ck $data eval && ! cell_ok $run $dir $ck $data merge && [ $(( t_end - $(now) )) -ge 60 ] || break
      d="2"; case $data in ocid_*) d="1 2 4";; esac
      rm -rf "$S/merge/${tag}__$data"
      child 1500 $S/logs/${tag}__$data.merge$m.log python $H/merge_metric.py --preds $PRED/$tag/$data --out $S/merge/${tag}__$data --d $d
      rc=$?; log "SEALED_MERGE $tag $data rc=$rc valid=$(cell_ok $run $dir $ck $data merge && echo y || echo n)"
    done
  done
done

# ---- final state, no scores; the report prints only the cells listed in CELLS_VALID.txt
missing=""; : > $S/CELLS_VALID.tmp; n=0
for data in $SETS; do
  for s in "${SEATS[@]}"; do
    IFS='|' read -r run dir ck _ <<< "$s"; n=$((n + 1))
    if cell_ok $run $dir $ck $data merge; then echo "${run}__${ck%.pth}__$data" >> $S/CELLS_VALID.tmp; else missing="$missing ${run}__${ck%.pth}:$data"; fi
  done
done
mv $S/CELLS_VALID.tmp $S/CELLS_VALID.txt
if [ -z "$missing" ]; then echo "all $n cells valid $(date '+%m/%d %H:%M')" > $S/state.tmp; mv $S/state.tmp $S/SEALED_DONE; log "SEALED_DONE cells=$n"; exit 0
else echo "missing:$missing $(date '+%m/%d %H:%M')" > $S/state.tmp; mv $S/state.tmp $S/SEALED_PARTIAL; log "SEALED_PARTIAL missing:$missing"; exit 3; fi
