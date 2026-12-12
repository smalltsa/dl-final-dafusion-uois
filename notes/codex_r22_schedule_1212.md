**Nothing is queued on v100b after r19. I recommend 12 exploratory trainings and two inference-only comparisons, with first priority on teaching matched queries to separate touching objects.**

### Ranked changes

All five use the 20k LDResCP recipe as their primary parent. The existing recipe already includes depth noise, patterned holes and a validity channel. Earlier B/C runs tested boundary weighting, and r19 tested the authors’ complete post-processing recipe. [Training config](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/daf_cfg/dafusion_rgbd_tod_swinT.yaml:2) · [Variant inventory](C:/Users/user/Desktop/dl-final-dafusion-uois/RESULTS.md:35) · [r19 inference protocol](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/results/DAF_LOG.md:246)

| Rank | Change and expected effect | Implementation, effort and CPU acceptance test |
|---|---|---|
| 1 | **PairSep** directly penalizes a query claiming its neighbor. Best match to stacked-object merges. Excess pressure could split objects. Cross-instance separation has precedent in UOIS. [Xiang et al.](https://arxiv.org/abs/2007.15157) | Medium. In `criterion.py::SetCriterion.forward`, reuse the final Hungarian matches. For each GT pair adjacent under the evaluator’s radius-2 disk rule, penalize `relu(1 − own_logit + neighbor_logit)` averaged over each object’s visible pixels, both directions, then average pairs. Register final-layer weight 1 in `dafusion_model.py`. CPU test: correct masks score below merged masks, query permutation preserves loss, no neighbors gives differentiable zero. |
| 2 | **HoleMix** tests whether varying sensor-hole severity improves transfer. Severe corruption could erase the seam itself. | Small. In `depth_noise.py::_dropout_ellipses`, choose Poisson mean 4 or 24 equiprobably per corrupted training frame. The parent uses 14. This preserves expected ellipse count while changing its variability. CPU test: force both branches, verify existing invalid pixels stay invalid and switch-off reproduces the parent with the same RNG seed. |
| 3 | **ValidGate** lets RGB carry the residual where depth is missing. It could recover boundaries or strengthen distracting RGB texture. | Medium. In `dual_fusion_backbone.py::forward`, pool validity channel 3 to each stage. In `fusion_stage.py::LocalFusionDepth`, replace residual `d` with `v*d+(1−v)*rgb`, keeping the projection. CPU test: all-valid reproduces the parent exactly, all-invalid gives the RGB residual, a half-valid map switches spatially. |
| 4 | **Flip** tests whether a second view recovers missed instances at roughly twice the inference compute. Duplicate masks can inflate splits. | Small. The predictor already unflips and concatenates detections. In a dev-only scorer, retain view IDs and suppress lower-scoring **cross-view** duplicates at mask IoU ≥0.70 before normal score painting. Original view wins ties. CPU test: mirrored duplicates collapse, adjacent objects survive, XYZ-X changes sign and validity mirrors correctly. [Predictor](C:/Users/user/Desktop/dl-final-dafusion-uois/DA-Fusion/dafusion/dafusion/engine/predictor.py:175) |
| 5 | **BehindPlane** targets room-background masks. A wrong plane could remove genuine objects. The OSD observation motivates this exploratory diagnostic. | Small. On cached visible instance maps, reuse `postproc_v2.py::fit_support_plane` with depth in metres. Reject a mask if ≥50% of its pixels have usable depth and plane estimates and ≥90% of those lie >3 cm behind the plane. Failed fit retains all masks. CPU test: keep a raised block, remove a far patch, keep both on failed fit. |

### Exact execution order · Taipei

1. **Register before scoring or launch.** Claude should save `notes/codex_r22_schedule_1212.md` and enter the rows, switches, thresholds and reading rule in `DAF_LOG.md`. Obtain the owner’s cutoff extension, update `train_cutoff.txt` and both guards, and audit stale eligible rows. The current exclusive cutoff is **Sun 06:00**. Without extension, proceed with inference only. [Current cutoff](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/queue/train_cutoff.txt:1)

2. **Run these fixed pairs after r19 drains.** Each row starts fresh from group B with LDResCP’s `local_depth`, `depth_res2`, copy-paste `True/0.5/3`, batch 2 and 20,000 iterations. Enable only the named change. Finish all four seeds regardless of screening scores.

| Target start | Worker 1 | Worker 2 |
|---|---|---|
| Sun 12/13 15:00 | `HoleMix_s11` | `HoleMix_s22` |
| Mon 07:00 | `PairSep_s11` | `PairSep_s22` |
| Mon 15:00 | `ValidGate_s11` | `ValidGate_s22` |
| Tue 07:00 | `HoleMix_s33` | `HoleMix_s44` |
| Tue 15:00 | `PairSep_s33` | `PairSep_s44` |
| Wed 07:00 | `ValidGate_s33` | `ValidGate_s44` |

3. **Wed–Thu:** run Flip and BehindPlane separately on TOD-selected `A` and `LDResCP` checkpoints at s11/22/33/44, OCID-dev only, against each checkpoint’s ordinary output. Use distinct output tags. Reserve time for mandatory r21 teammate rescoring. Set latest training start/resume Thu 18:00 and freeze tables Fri 18:00. [Teammate obligations](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/results/DAF_LOG.md:303)

### Reading rule and slide decision

Use unrounded same-seed differences. TOD-val OF selects 15k versus final, ties to 15k. Report OCID-dev OF/BF/P75, d2 merge, missed and overseg for every seed, including reversals and missing cells. Two seeds earn a screen. A merge finding earns **30 seconds on the existing failures slide** if all four LDResCP pairs lower merge, mean reduction reaches 1 percentage point, mean OF/BF each hold or improve, and mean missed rises ≤0.25 points. For BehindPlane require fewer masks with ≥90% GT-background pixels on all four seeds under the same quality safeguards. Put every attempt in the attempts table. Use the 60 labels descriptively after verifying dev provenance.

### Claude must verify

- Historical peak was **7.6 GB per active run**. Two exceed the reported 15 GB free before evaluation. Check `df`/`du`, stage on verified `/opt` capacity, and checksum persistent checkpoint copies. Deletion needs owner approval. [Measured storage](C:/Users/user/Desktop/dl-final-dafusion-uois/notes/codex_r18_schedule_1211.md:4)
- Verify train-only staging, default-off parity, 40 finite AMP steps, save/reload, both 2,100-image TOD summaries, 748 dev images and 5,251 adjacent pairs. Ask the owner about teammate availability after Monday. If capacity slips, drop ValidGate first.
- **Out of scope:** sealed reruns, threshold sweeps, Swin scaling and the quota-blocked dataset switch. Confidence is high on comparison design, moderate on timing, and low on performance gains before replication.