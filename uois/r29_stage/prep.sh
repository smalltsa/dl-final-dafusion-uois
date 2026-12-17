#!/bin/bash
# r29 (12/16): Swin-S init for the backbone supplement. Idempotent.
set -e
source /root/uois/venv/bin/activate
export DAFUSION_DATASETS=/opt/uoisl/tod_train_v1 DAFUSION_CHECKPOINTS=/root/uois/ckpt/daf WANDB_MODE=disabled PYTHONUNBUFFERED=1 TMPDIR=/root/uois/tmp OMP_NUM_THREADS=2
M=/root/uois/ckpt/m2f/maskformer2_swin_small_bs16_50ep_model_final_1e7f22.pkl
W=/root/uois/ckpt/daf/mask2former; C=/root/uois/daf_cfg
[ -f $M ] || { curl -sS --fail --max-time 900 -o $M.tmp https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/instance/maskformer2_swin_small_bs16_50ep/model_final_1e7f22.pkl; mv $M.tmp $M; }
echo "SRC $(stat -c %s $M) bytes sha256 $(sha256sum $M | cut -c1-16)"
for g in A B; do
  [ -f $C/tod_swinT_S$g.yaml ] || cat > $C/tod_swinT_S$g.yaml <<Y
# r29 (12/16): Swin-S backbone supplement. Group $g with only the backbone depth and its init changed.
# The file keeps the tod_swinT_ prefix because the workers build the path as tod_swinT_\$group.yaml (group = S$g).
_BASE_: tod_swinT_$g.yaml
MODEL:
  WEIGHTS: "$W/dafusion_swinS_dualinit_v2meta.pth"
  SWIN:
    DEPTHS: [2, 2, 18, 2]
Y
done
cd /root/uois/repos/DA-Fusion/dafusion
[ -f $W/dafusion_swinS_dualinit.pkl ] || nice -n 10 python tools/remap_coco_init.py --src $M --dst $W/dafusion_swinS_dualinit.pkl
[ -f $W/dafusion_swinS_dualinit_v2meta.pth ] || nice -n 10 python /root/uois/r29_stage/make_init.py make $C/tod_swinT_SA.yaml $W/dafusion_swinS_dualinit.pkl $W/dafusion_swinS_dualinit_v2meta.pth
echo "--- control: the known-good Swin-T init"
nice -n 10 python /root/uois/r29_stage/make_init.py verify $C/tod_swinT_A.yaml $W/dafusion_swinT_dualinit_v2meta.pth 2>&1 | grep -E "VERIFY|model-only|Error|Traceback"
echo "--- new: Swin-S init, group SA then SB"
nice -n 10 python /root/uois/r29_stage/make_init.py verify $C/tod_swinT_SA.yaml $W/dafusion_swinS_dualinit_v2meta.pth 2>&1 | grep -E "VERIFY|model-only|Error|Traceback"
nice -n 10 python /root/uois/r29_stage/make_init.py verify $C/tod_swinT_SB.yaml $W/dafusion_swinS_dualinit_v2meta.pth 2>&1 | grep -E "VERIFY|model-only|Error|Traceback"
ls -la $W | tail -n 6
echo PREP_DONE
