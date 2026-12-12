#!/bin/bash
# r22 (12/12): put the tested r22 code (default-off switches HoleMix / PairSep / ValidGate) into the live repo only after
# BOTH remaining r19 60k runs have started, so that they import the code they were planned with. Then re-run the CPU tests
# against the live repo. Backup of every replaced file: /root/uois/r22_stage/backup_live/.
Q=/root/uois/queue; GL=$Q/deploy_r22.log; LIVE=/root/uois/repos/DA-Fusion/dafusion/dafusion; ST=/root/uois/r22_stage
FILES="config.py data/depth_noise.py data/dataset_mappers/dafusion_mapper.py modeling/criterion.py modeling/meta_arch/dafusion_model.py modeling/fusion/fusion_stage.py modeling/backbone/dual_fusion_backbone.py"
echo "DEPLOY_WAIT $(date '+%m/%d %H:%M') pid $$" >> $GL
until grep -q "^START A60k_s22 " $Q/worker_v100b_w2.log 2>/dev/null && grep -q "^START LDResCP60k_s22 " $Q/worker_v100b.log 2>/dev/null; do sleep 120; done
sleep 900   # both trainings are past their imports
mkdir -p $ST/backup_live
for f in $FILES; do
  mkdir -p $ST/backup_live/$(dirname $f); cp -p $LIVE/$f $ST/backup_live/$f
  cp $ST/dafusion/dafusion/$f $LIVE/$f.r22tmp && mv $LIVE/$f.r22tmp $LIVE/$f
done
echo "DEPLOYED $(date '+%m/%d %H:%M') $(cd $LIVE && md5sum $FILES | cut -c1-10 | tr '\n' ' ')" >> $GL
source /root/uois/venv/bin/activate; cd $ST
{ CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 10 python test_pairsep.py /root/uois/repos/DA-Fusion/dafusion 2>&1 | tail -1
  CUDA_VISIBLE_DEVICES= nice -n 10 python test_holemix.py $LIVE/data/depth_noise.py $ST/backup_live/data/depth_noise.py 2>&1 | tail -1
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 10 python test_validgate.py /root/uois/repos/DA-Fusion/dafusion /root/uois/daf_cfg/tod_swinT_B.yaml 2>&1 | tail -1
} | sed "s/^/TEST_LIVE /" >> $GL
echo "DEPLOY_DONE $(date '+%m/%d %H:%M')" >> $GL
