#!/bin/bash
# r10: write the card's cutoff file, patch train_net.py (atomic), then prove: past cutoff refuses start AND resume
# without creating an output dir; the real cutoff (future) lets a launch through to config loading.
M=$1; LATEST=$2
if [ "$M" = v100b ]; then
  source /root/uois/venv/bin/activate
  export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp
  cd /root/uois/repos/DA-Fusion/dafusion; CFG=/root/uois/daf_cfg; Q=/root/uois/queue; T=/root/uois/tmp/cutoff_test; AP=/root/uois/scripts/apply_cutoff.py
else
  source ~/uois-contact/env.sh >/dev/null 2>&1; deactivate 2>/dev/null; source /workspace/uois/venv_daf/bin/activate
  export DAFUSION_DATASETS=/workspace/uois/data/tod_train_v1 DAFUSION_CHECKPOINTS=/workspace/uois/daf/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1
  cd ~/uois-contact/repos/DA-Fusion/dafusion; CFG=/workspace/uois/daf/daf_cfg; Q=/root/uois-contact/queue; T=/workspace/uois/tmp_cutoff_test; AP=/root/uois-contact/scripts/apply_cutoff.py
fi
export TZ=Asia/Taipei
F=$Q/train_cutoff.txt
echo "$LATEST  # r10 12/05: latest training start (Taipei); dafusion.train_net refuses start/resume from this time" > $F.tmp && mv $F.tmp $F
echo "cutoff file: $(cat $F)"
python $AP dafusion/train_net.py $F || exit 1
md5sum dafusion/train_net.py dafusion/train_net.py.before_cutoff
rm -rf $T; mkdir -p $T; echo "2026-12-01 00:00" > $T/past.txt
DAF_CUTOFF_FILE=$T/past.txt python -m dafusion.train_net --num-gpus 1 --config-file $CFG/tod_swinT_B.yaml SEED 1 \
  SOLVER.IMS_PER_BATCH 2 SOLVER.MAX_ITER 30 OUTPUT_DIR $T/start_run > $T/t1.log 2>&1
echo "T1 start  past-cutoff rc=$? $(grep -o 'REFUSED_AFTER_CUTOFF.*' $T/t1.log) outdir_exists=$([ -e $T/start_run ] && echo YES || echo no)"
DAF_CUTOFF_FILE=$T/past.txt python -m dafusion.train_net --num-gpus 1 --resume --config-file $CFG/tod_swinT_B.yaml SEED 1 \
  SOLVER.IMS_PER_BATCH 2 SOLVER.MAX_ITER 30 OUTPUT_DIR $T/resume_run > $T/t2.log 2>&1
echo "T2 resume past-cutoff rc=$? $(grep -o 'REFUSED_AFTER_CUTOFF.*' $T/t2.log) outdir_exists=$([ -e $T/resume_run ] && echo YES || echo no)"
python -m dafusion.train_net --num-gpus 1 --config-file $T/does_not_exist.yaml OUTPUT_DIR $T/pass_run > $T/t3.log 2>&1
echo "T3 real cutoff ($(date '+%m/%d %H:%M') < $LATEST) rc=$? refused=$(grep -c REFUSED_AFTER_CUTOFF $T/t3.log) last: $(grep -v '^\s*$' $T/t3.log | tail -n 1 | cut -c1-160)"
