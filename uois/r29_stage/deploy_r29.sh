#!/bin/bash
# r29 (12/16 owner asked for it as a supplement): Swin-S backbone, A12k vs LDResCP12k recipes, seeds 11 / 22. Run once.
set -e
U=/root/uois; Q=$U/queue
NAMES="SA12k_s11 SLDResCP12k_s22 SLDResCP12k_s11 SA12k_s22"
for n in $NAMES; do
  if [ -e $U/runs/daf/$n ] || grep -qE "^$n |^(START|DONE) $n " $Q/*.txt $Q/*.log 2>/dev/null; then echo "CONFLICT $n"; exit 1; fi
done
grep -q "^LDepthRes_s77 " $Q/runs_v100b.txt && grep -q "^LDepthRes_s88 " $Q/runs_v100b_w2.txt || { echo "NO_ANCHOR"; exit 1; }
[ -f $U/daf_cfg/tod_swinT_SA.yaml ] && [ -f $U/daf_cfg/tod_swinT_SB.yaml ] && [ -f $U/ckpt/daf/mask2former/dafusion_swinS_dualinit_v2meta.pth ] || { echo "NO_CFG_OR_INIT"; exit 1; }
grep -q "SMOKE_R29_DONE" $U/results/smoke_r29.txt || { echo "NO_SMOKE"; exit 1; }
cp $Q/runs_v100b.txt $Q/runs_v100b.txt.before_r29; cp $Q/runs_v100b_w2.txt $Q/runs_v100b_w2.txt.before_r29
cp $U/results/DAF_LOG.md $U/results/DAF_LOG.md.before_r29
cat >> $U/results/DAF_LOG.md <<'R'

## r29 (12/16 ~23:25 Taipei, owner asked for it as a supplementary experiment) - Swin-S backbone. EXPLORATORY, dev only, written before any r29 run exists (only a 40-iteration smoke)
- Why: owner asked what the best recipe does with a bigger backbone. All earlier runs use dual Swin-T; the paper uses Swin-L.
- What changes: backbone depth only, MODEL.SWIN.DEPTHS [2,2,18,2] (Swin-S; embed 96, window 7, ImageNet-1k 224 pretraining family as Swin-T), and its init:
  Mask2Former COCO instance Swin-S model_final_1e7f22.pkl (sha256 49c1232884c33702...), backbone duplicated into swin_rgb / swin_d by tools/remap_coco_init.py,
  saved with module version metadata by r29_stage/make_init.py -> dafusion_swinS_dualinit_v2meta.pth. Load check: swin_rgb 357, swin_d 357, pixel_decoder 117, predictor 171 tensors
  arrive unchanged (control on the Swin-T init: 189 / 189 / 117 / 171). Model 130.2M params (Swin-T 87.5M). Configs daf_cfg/tod_swinT_SA.yaml, tod_swinT_SB.yaml (= groups A / B + the two lines above).
- Runs: SA12k = A12k recipe, SLDResCP12k = LDResCP12k recipe, same flags as the Swin-T lines, seeds 11 and 22 (4 runs, 12000 iterations, batch 2).
- Smoke 12/16 23:18 (two Swin-T trainings on the card at the same time): both rc 0, checkpoints saved, reload + 3-image inference rc 0, max_mem 10.9 GB (SA) / 9.5 GB (SLDResCP).
- Checkpoint rule as for the 12k runs: TOD-val OF picks model_0008999 vs model_final, tie -> earlier. OCID-dev, same merge cell (d2) as r26, unrounded, every cell reported.
- Reading:
  (a) The change on Swin-S: SLDResCP12k - SA12k per seed, shown next to the Swin-T pair (LDResCP12k - A12k) of the same seed. Say "the change also helps with the bigger backbone"
      only if merge is lower on both seeds and mean dOF >= 0 and mean dBF >= 0. Two seeds: direction only, no claim about the size.
  (b) Backbone effect: Swin-S - Swin-T per recipe and seed, reported as measured (better or worse).
- r29 does not change the final model (LDResCP12k, Swin-T), the r24 / r26 readings or any sealed result. No sealed / OSD / TOD-test evaluation of r29 runs.
- Queue: inserted after the running LDepthRes_s77 (w1) / LDepthRes_s88 (w2), before the rest of r23. One SA and one SLDResCP run share the card at a time. Missing run -> no claim for (a).
- Storage: /opt/uoisl/runs_r29 symlinked from runs/daf; keep_r29.sh copies model-only 8999/final + config/log/metrics to runs/daf_r29_keep.
R
mkdir -p /opt/uoisl/runs_r29
for n in $NAMES; do mkdir -p /opt/uoisl/runs_r29/$n; ln -s /opt/uoisl/runs_r29/$n $U/runs/daf/$n; done
sed -e "s#^RUNS=.*#RUNS=\"$NAMES\"#" -e 's#daf_r26_keep#daf_r29_keep#' -e 's#keep_r26\.#keep_r29.#g' -e 's#runs_r26/#runs_r29/#' \
    -e 's#^\# r26 (12/14).*#\# r29 (12/16): copy of keep_r26.sh for the Swin-S runs (keeps 8999 + final).#' $Q/keep_r26.sh > $Q/keep_r29.sh
chmod +x $Q/keep_r29.sh
CP="MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2 INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3 SOLVER.CHECKPOINT_PERIOD 3000"
printf '# r29 (12/16, owner asked): Swin-S backbone supplement, dev only\nSA12k_s11 SA 11 12000 SOLVER.CHECKPOINT_PERIOD 3000\nSLDResCP12k_s22 SB 22 12000 %s\n' "$CP" > /tmp/r29_w1.txt
printf '# r29 (12/16, owner asked): Swin-S backbone supplement, dev only\nSLDResCP12k_s11 SB 11 12000 %s\nSA12k_s22 SA 22 12000 SOLVER.CHECKPOINT_PERIOD 3000\n' "$CP" > /tmp/r29_w2.txt
sed -i '/^LDepthRes_s77 /r /tmp/r29_w1.txt' $Q/runs_v100b.txt
sed -i '/^LDepthRes_s88 /r /tmp/r29_w2.txt' $Q/runs_v100b_w2.txt
cd $Q && setsid nohup ./keep_r29.sh > /dev/null 2>&1 < /dev/null &
sleep 2
echo DEPLOYED_R29
