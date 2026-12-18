# DA-Fusion (DL final) — attempt log

## 12/02 env + init (V100b)
- Env: /root/uois/venv (py3.12, torch 2.5.1+cu121) + detectron2 0.6 @247691a and DA-Fusion MSDA op, both built as wheels on the
  old V100 (nvcc 12.1 + gcc 12, sm_70) in a separate venv (/workspace/uois/venv_daf) so MSMFormer s op is untouched.
  DA-Fusion repo teamROBI/DA-Fusion @ c5bf9e0, installed -e with --ignore-requires-python (repo pins py3.10).
- Init: Mask2Former COCO instance Swin-T (model_final_86143f.pkl, sha256 3c6186d9...) duplicated into swin_rgb/swin_d with
  tools/remap_coco_init.py (189 backbone tensors each; class head + queries dropped by the tool).
- FINDING / FIX: loading that remapped .pkl (or a plain .pth) leaves ALL 117 pixel-decoder tensors at random init:
  MaskFormerHead._load_from_state_dict (meta_arch/mask_former_head.py:23-44) treats a state dict without module
  version metadata as v1 and renames sem_seg_head.* -> sem_seg_head.pixel_decoder.*, which matches nothing. The repo README
  only checks the two Swin branches. Fix: save the init as .pth whose OrderedDict carries the model s _metadata
  (dafusion_swinT_dualinit_v2meta.pth). Verified: swin_rgb 189, swin_d 189, pixel_decoder 117, predictor 171 tensors
  identical to the checkpoint after load; new modules (DS/DC fusions, depth adapter, class head, queries) start fresh.

## 12/02 14:33 functional smoke (300 fully extracted TOD scenes, extraction still running on the same 6 CPUs)
- python -m dafusion.train_net, Swin-T dual init (v2meta), batch 1, AMP, 60 iters, warmup 10: rc 0.
- total_loss 20.03 (iter 19) -> 14.20 (39) -> 12.11 (59); no NaN. ~0.72 s/iter, data_time 0.004 s, max_mem 5.6 GB.
- Model 87.5M params (vs 461M Swin-L). wandb had to be installed (imported unconditionally); runs use WANDB_MODE=disabled.
- UCN original on OCID dev re-evaluated on V100b with the new eval_dev.py: F0 0.8825 / F1 0.9108 (old V100 0.8829 / 0.9104;
  difference = mean-shift randomness, per-image seeds now fixed).
- TODO D2: timing >= 200 iters after extraction finishes; overfit test on a few fixed images; B/C contact loss.

## 12/02 B/C loss implemented (patch: results/daf_patch_contact.diff, applied by heads/daf_patch_contact.py)
- Same repo BoundaryHead on fused res2, same loss coefficient for B and C (BOUNDARY_WEIGHT 5.0, chosen a priori = MASK_WEIGHT).
- C: per-image positive weights: seam edge pixels lambda*k, other edge pixels k, k = N_pos/(lambda*N_seam + N_other) -> same total
  positive weight as B; images without a seam identical to B. lambda = 4 (a priori), radius 3 px (= merge_metric d=2 adjacency,
  gap <= 3). Seam = edge pixel of instance i within radius of a different instance (bg / table / padding never count).
- Target downsampling to stride 4: repo uses nearest, which keeps only ~41% of edge cells (and of seam cells) on real TOD;
  B and C both use max-pool ("max") so the fix is shared and not part of C-B.
- Unit tests heads/test_contact_loss.py: 14/14 pass (lambda=1+nearest == repo loss to 1e-6; total positive weight preserved;
  seam/other ratio == lambda; gap cases; empty image).
- Real TOD (210 augmented train images via the DA-Fusion mapper): 3.74 inst/img, 46.2% of images have a seam, seam = 7.0% of
  edge positives (lambda 4 -> ~23% of positive weight), edge positives = 2.43% of stride-4 cells.
- Smoke 60 it each (seed 11): B total 23.6 -> 11.0, loss_boundary 3.31 -> 2.21; C 24.3 -> 11.6, 3.34 -> 2.23; 0.79 s/it, 5.7 GB.

## 12/02 first real runs (user: "跑訓練啊"; launched before Codex review r2, Codex quota hit until 18:21)
- Frozen TOD list v1: all 10,585 training_set scenes fully extracted at 14:50 -> random(seed 0) 300 val (results/tod_val_scenes_v1.txt),
  10,285 train (71,995 views; results/tod_train_scenes_v1.txt). Same list on both GPUs (old V100 copy verified 10285/10285 complete).
- Settings: SEED 11, IMS_PER_BATCH 2, MAX_ITER 20000, BASE_LR 1e-4 cosine, warmup 1000, AMP, ckpt every 2500.
- V100b: A_s11 started 14:51 (0.87 s/it, ~4h50m), then C_s11 queued. Old V100: B_s11 started 15:14 (0.86 s/it, 9.1 GB).

## 12/05 01:15-02:30 r10 (Codex r10: scratchpad sealed/out_r10, brief_r10.md) -- sealed panel ready, training cutoff enforced
- 01:15 laptop rebooted (Kernel-Power 109) -> decider restarted 01:17 (report/backup only since r9). Cards unaffected.
- LD / BLOCAL 30-iter smoke (scripts/smoke_r9.sh): v100b LD + BLOCAL rc=0, old LD rc=0, finite losses, resolved config
  DC_MODE local + BOUNDARY_SOURCE depth_res2 (LD) / fused (BLOCAL).
- OCID sealed labels (made 12/05 00:53 with pack_ocid_labels.py): --check rebuilds the dev npz IDENTICAL and the sealed npz
  IDENTICAL (122 seqs, 1,642 images, 12,300 GT objects); md5 b085017f5217f665e7ede67588b4c7ef on both cards
  (v100b results/ocid_sealed_labels.npz, old queue/ocid_sealed_labels.npz); all 1,642 rgb+depth paths exist on both.
- merge_metric.py differs between cards only in OCID_ROOT (v100b env, old hard-coded to its own path; used only for the
  raw-id dedup, not for merged_pair_rate) + CRLF. eval_daf.py identical (md5 71a8a4eb...).
- TOD-test = 4,000 scenes x 7 = 28,000 images -> full set ~26 h/card for 3 models (does not fit the 8 h reserve).
  **Codex r10: TOD-test-300** = scenes sorted by sha256("DAFusion-r10-TOD300/"+scene), first 300, all 7 views (2,100 imgs).
  scripts/make_tod300.py; list sealed/record/tod_test300_scenes.txt (md5 1a145d41...), file md5 list tod_test300_files.md5
  (64639360...); laptop re-derived the same 300 from the 4,000 names. Staged: v100b /root/uois/data/tod_test300,
  old /workspace/uois/data/tod_test300 (all 6,300 files md5 OK; tar backup /root/uois-contact/tod_test300.tar).
  r9 latest starts unchanged (v100b Sun 12/06 20:45, old 20:15).
- **Training cutoff at launch** (Codex r10 item 3): dafusion/train_net.py refuses START and RESUME (rc 3,
  REFUSED_AFTER_CUTOFF) from the time in queue/train_cutoff.txt (v100b 2026-12-06 20:45, old 2026-12-06 20:15); backup
  train_net.py.before_cutoff; tests on both cards: past cutoff refuses start + resume without an output dir, real cutoff
  passes through to config loading. Worker scripts (running since 12/02) untouched; guards kept for queue hygiene.
- **Sealed runner** scripts/sealed_batch.sh + heads|scripts/eval_daf_sealed.py (made from the live eval_daf.py by
  make_sealed_eval.py: +ocid_sealed/todtest, separate pred/result roots, atomic json). Starts when training idle + dev
  evals drained, or FORCE Mon 12/07 04:00 (waits for a still-running training); MANIFEST with ckpt/config/data/code md5
  before inference (fail closed); order OCID sealed -> OSD -> TOD-test-300; HARD_END Mon 12:00; SEALED_DONE/PARTIAL.
  Results: v100b /root/uois/sealed, old /root/uois-contact/sealed (not pulled by the decider; open only after both done).
  Dry run (SEALED_TEST, smoke checkpoints, 3 imgs per set): v100b 6/6 cells valid -> SEALED_DONE.
  old dry run 3/3 valid -> SEALED_DONE (eval_daf_sealed.py identical on both cards, md5 ed5fd00f...).
- 02:10 / 02:12 real sealed batches launched (setsid): v100b pid 114047 [B_s44 LOCAL_s44 C_s44], old pid 428474
  [A_s44 DHEAD_s44 LD_s44]; both log SEALED_WAIT_START (force Mon 04:00, hard end Mon 12:00). old B_s33 started 01:55
  through the patched train_net (production pass-through check).

## 12/05 11:15 status after VPN outage (laptop VPN flaky 03:00, down ~04:00-11:05; cards unaffected)
- v100b: DHEAD_s33 DONE 06:35 -> B_s44 START 06:35 (iter ~17.4k at 11:09). old: B_s33 DONE 06:53 -> DHEAD_s44 START 06:53
  (iter ~16.5k). Dev evals of DHEAD_s33 / B_s33 done 08:19 / 08:32 (both select model_final). Sealed batches still
  SEALED_WAIT_START (pids 114047 / 428474). No FAIL lines.
- Paired s33 dev readings (OCID-dev d2 merge, pp, cand - parent): LOCAL-A OF +3.99 BF +6.41 merge -2.14 (s11 +3.77/+6.90/+0.04,
  s22 +4.04/+7.72/-3.24); DHEAD-B OF +3.06 BF +2.61 merge -4.44 (s11 +2.11/+3.76/-1.69, s22 +2.39/+3.29/-1.24).
  A alone OCID merge 21.61 / 24.97 / 29.54 (s11/s22/s33): seed spread larger than any effect. C-B at s33 merge -3.31
  (s11 +1.81, s22 +3.87): sign flips with seed. Sealed s44 panel decides.

## 12/05 16:00 old V100 lent to Lab6 (user: "可以做A DL期末的可以先往後排")
- old: runs after A_s44 commented '#LAB6HOLD ' in queue/runs_old.txt (backup runs_old.txt.before_lab6hold); waiting sealed
  batch pid 428474 stopped before it did anything. ~/lab6_runs/code_C/run_v100_r.sh (Lab6 K200 retrain, ~24 h after A_s44)
  un-comments the queue and relaunches scripts/sealed_batch.sh old when it ends -> LD_s44 should still start before the
  20:15 cutoff (sealed seat); later old runs (DROPD_s22, B_s55, LOCAL_s55, BLOCAL_s33, LD_s55) probably will not. v100b unchanged.
12/05_23:47 r11 queue edit (Codex r11): after C_s44 -> LD_s33, BLOCAL_s33, BLOCAL_s22, LD_s22; dropped DHEAD_s55, A_s55, BLOCAL_s55 (no s55 parents: old-V100 B_s55/LOCAL_s55 lost to Lab6 hold); backup runs_v100b.txt.before_r11

## r14 12/07 09:50 (Codex r14 planner, Claude executed; user delegated DL-final decisions)
- Old V100 idle since 05:16 (static list done), expires 12/08 00:00, latest start 17:00. Queued on old: LRGB30_s11 -> LDepthRes_s11 -> LDepthResRGB30_s22.
- DEVIATION, logged before start: the s11 replications of the CURRENT stage-A top-2 (vs LOCAL_s22, OCID-dev d=2: LRGB30 dMerge -4.55, LDepthRes -4.42, both merge+quality route; LCP not eligible; LSupport_s22 pending) start before dispatch_r13 stage A decides. Thresholds/ranking unchanged; stage A still ranks all four screens. If LSupport displaces one, that s11 run is extra exploratory evidence, excluded from stage B.
- Cross-card: s11 runs on old vs LOCAL_s11 parent (trained on v100b). Code/config identical apart from paths (md5 of all DA-Fusion .py + daf_cfg diffed 12/07; train_net.py differs only in cutoff-file path; init weights v2meta md5 47743511...).
- dispatch_r13.py patched (backup .before_r14): never re-queues a run listed in queue/r14_old_assigned.txt before its give-up time (12/08 00:15) or one already evaluated; after give-up an undelivered replication is queued on v100b. Scratch test 5/5 pass. Old results are copied into results/daf_eval by Claude (SELECTED.txt last).
- LDepthResRGB30_s22 = exploratory combo (local_depth + RGB dropout 0.3), outside stages A/B/C.
- LD_s44 late sealed eval: NOT on old (would cost a training slot on the expiring card); planned on v100b when a slot is free, same pinned digests as MANIFEST_old, separate LATE manifest/output, labelled "late, outside pre-registered panel", main table keeps LD_s44 UNAVAILABLE.
- 12/07 19:49 DEVIATION (user approved): LDCP_s11 appended to w1 queue after stage B; exploratory replication of LDCP_s22, parent LD_s11.

## r15 12/08 00:24 (Codex r15 planner, Claude executed; user: fill the GPU until Wed)
- Pre-registered final-model rule + r15 sealed panel frozen in results/R15_RULE.md (sha256 bff240b6e8bf12d7..., locked copy R15_RULE.locked.md) BEFORE LDepthRes_s33 or any new-config result exists.
- r15 queue appended 00:40 (backups runs_v100b*.txt.before_r15): w1 LDRes_s11, LDResCP_s11, LRGB50_s33, LDepthRes_s44, LDRes_s44, LRGB50_s44, LCP_s44 | w2 LRGB50_s11, LDCP_s33, LDRes_s33, LDResCP_s33, LDCP_s44, LDResCP_s44, LDepthResCP_s44, LDRes_s22 (drop first if late). Latest start Wed 12/09 16:45 (deadline_guard + train_net cutoff file).
- r15 smoke 00:29 (queue/smoke_r15.sh, results/smoke_r15.txt): LDRes / LDResCP / LDepthResCP 40 it rc 0, flags resolved in config.yaml, finite loss, ckpt save + reload + 3-img OCID-dev inference rc 0, ~7.5 GB; smoke dirs deleted.
- OCID dev/sealed split re-verified 00:30 (old/results/splits): 28 vs 61 groups, 0 shared groups/images.

## r16 12/08 21:50 (owner: "schedule both GPUs through Thu 12/10 12:00"; Codex r16 planner xhigh, Claude executed) -- EXPLORATORY, dev only
- Extension of training: latest start moved from Wed 12/09 16:45 to **Thu 12/10 06:25** (train_cutoff.txt, both deadline_guard.sh replaced).
  Applied NOW instead of Codex's suggested Wed 17:00 on-card handoff (deviation, Claude): owner-authorized extension; R15 ranking inputs
  (s11/s33 of the six candidates) are all already running or done, so the rule and its inputs are unchanged; the s44 sealed seats can only
  become more complete; LDRes_s22 (s22 = discovery evidence) is therefore no longer at risk of the 16:45 drop.
- At deploy time LRGB50_s33 and LDResCP_s33 were still training (their OCID-dev results did not exist). The list below does not depend on the R15 winner.
- Appended (backups *.before_r16). w1 after LCP_s44: LDResCP_s22, LDepthResCP_s22, LDepthResCP_s11.
  w2 after LDRes_s22: LDepthResCP_s33, LDRes12k_s33 (12k iters, CHECKPOINT_PERIOD 3000 -> selection ckpt model_0008999), LCP_s33.
- Purpose / same-seed parents: copy-paste on the depth-anchored models with and without the depth boundary head
  (LDResCP vs LDRes; LDepthResCP vs LDepthRes; LDResCP vs LDepthResCP isolates the head with CP on), LCP_s33 vs LOCAL_s33,
  LDRes12k_s33 vs LDRes_s33 = one-seed compute comparison (40 % fewer updates, cosine compressed to 12k).
- Expected: w1 starts ~19:33 / ~00:53 / ~06:13 Thu (ends ~11:33); w2 ~21:43 / ~03:03 / ~06:15 Thu (ends ~11:35). Drop policy if late:
  w2 omit LDRes12k_s33 before it starts if it would push LCP_s33 past 06:25 (else LCP_s33 is the drop); w1 drop LDepthResCP_s11 first.
- All results reported in the dev section whatever the direction; none of these runs is an R15 candidate input or a sealed seat; no sealed data used.
  The sealed panel waits for both streams + dev evals to drain (now ~Thu 13:30), with the new runner (see STATUS.md).

## R15 APPLIED 12/09 16:50 Taipei (first check at/after Wed 12/09 08:00; Claude executed the frozen rule, no new decisions)
- Rule file unchanged: R15_RULE.md sha256 bff240b6e8bf12d7... (checked). No check ran between 08:00 and 16:37 (owner's laptop session off);
  the rule's inputs are fixed results: the last two (LRGB50_s33 merge 12/08 23:15, LDResCP_s33 merge 12/09 01:25) existed before 08:00.
- Inputs = OCID-dev of each run's SELECTED checkpoint (all model_final for these 12 runs), s11 + s33, d=2 merge out of 5,251 adjacent pairs.
  LD_s11 comes from results/old_card (trained/evaluated on the old card); all others from v100b daf_eval.

| candidate | s11 OF / BF / merge (pairs) | s33 OF / BF / merge (pairs) | mean merge | mean dOF vs LD | mean dBF vs LD | merge < LD on each seed | status |
|---|---|---|---|---|---|---|---|
| LD | 86.99 / 82.00 / 19.41 (1019) | 85.63 / 79.84 / 22.95 (1205) | 21.18 | - | - | - | reference |
| LDepthRes | 87.86 / 83.74 / 17.63 (926) | 87.54 / 82.97 / 19.41 (1019) | 18.52 | +1.39 | +2.43 | yes | qualifies |
| LDCP | 87.70 / 82.07 / 16.93 (889) | 86.70 / 81.90 / 18.74 (984) | 17.83 | +0.89 | +1.06 | yes | qualifies |
| LRGB50 | 88.01 / 82.71 / 16.80 (882) | 87.55 / 82.45 / 17.63 (926) | 17.22 | +1.47 | +1.66 | yes | qualifies |
| LDRes | 88.17 / 84.18 / 16.45 (864) | 87.53 / 83.34 / 18.28 (960) | 17.37 | +1.54 | +2.84 | yes | qualifies |
| LDResCP | 88.96 / 84.84 / 15.43 (810) | 89.75 / 85.94 / 13.16 (691) | 14.29 | +3.05 | +4.47 | yes | qualifies |

- **WINNER = LDResCP** (lowest mean merge, no tie). Selected checkpoints: LDResCP_s11 model_final, LDResCP_s33 model_final.
  Cross-check: tools/compile_results.py and an independent recomputation from the raw ocid_dev.json / merge summary.json agree
  (stage0 == stage1 merge counts for every input).
- r15 sealed seats for LDResCP (R15_RULE.md table), s44, from score-free records (worker logs + SELECTED.txt) at 16:45:
  - LDResCP_s44: trained (DONE 12/09 10:58), SELECTED model_final.pth -> available
  - LDCP_s44: trained (DONE 12/09 05:39), SELECTED model_final.pth -> available
  - LDRes_s44: trained (DONE 12/09 08:45), SELECTED model_0014999.pth -> available
  - LDepthResCP_s44: trained (DONE 12/09 16:16), TOD-val selection PENDING (eval running since 16:17)
  - LD_s44 (late common reference, outside the pre-registered panel): ckpts in /root/uois/backup_old/LD_s44, SELECTED model_final.pth (old-card record)
- Both sealed panels stay CLOSED (nothing opened). Next: new R15 sealed runner (winner seat list, fresh manifest/lock/output root, both
  worker logs checked, digests vs frozen pins before inference) once both training streams + dev evals drain (~Thu 12/10 13:30).

## r17 (12/10 00:56 Taipei) - owner: keep v100b busy after Thu noon; EXPLORATORY, dev only, written before any r17 result exists
- Planner: Codex r17 (xhigh), executed by Claude. Full plan + deviations: repo notes/codex_r17_schedule_1210.md.
- Nine runs appended after the r16 tails. Every run differs from its same-seed parent in the listed switch(es) only (resolved configs of
  LCP_s11, FusedResCP_s11/s33, LDRes12k_s11, LDResCP12k_s11 diffed against the parents' config.yaml on 12/10; FusedResCP model builds on CPU).
  - w1 (runs_v100b.txt): LCP_s11 (parent LOCAL_s11) -> FusedResCP_s11 -> FusedResCP_s22 -> LDResCP12k_s11
  - w2 (runs_v100b_w2.txt): LDRes12k_s11 (parent LDRes_s11) -> LDRes12k_s44 (LDRes_s44) -> FusedResCP_s33 -> FusedResCP_s44 -> LDResCP12k_s33
  - NEW variant FusedResCP = LDResCP with BOUNDARY_SOURCE fused instead of depth_res2 (parent LDResCP; also read against LDepthResCP = no head).
    Question: does it matter that the boundary head supervises the depth branch, on the winning recipe? 4 seeds.
  - NEW variant LDResCP12k = LDResCP with 12k iterations, checkpoint period 3000, selection ckpt model_0008999 (parent LDResCP). Compute cost, 2 seeds.
  - LCP_s11 completes copy-paste vs LOCAL on 4 seeds; LDRes12k_s11/s44 complete 3 compute pairs with r16's s33.
- Report every pair's OCID-dev OF / BF / d2 merge whatever the direction. No r17 result changes R15, its winner, its seats or any checkpoint.
- Latest training start moved from Thu 12/10 06:25 to **Fri 12/11 12:00** (train_cutoff.txt + both deadline guards). Side effect: r16 lines may now
  also start or retry after 06:25. Expected end without a pause ~Fri 06:30 (w1) / ~07:30 (w2), dev evals drain ~08:30.
- Deviation from Codex: no drain between training batches (trainings and dev evals overlap as in r11-r16); only the sealed panel needs an empty card.
- R15 sealed panel: still CLOSED, not started. It runs in an exclusive window (both trainers idle + all dev evals done) after the owner's explicit go;
  the new runner is not written yet. If the go comes mid-queue, not-started lines are held, the card drains, the panel runs, the queue resumes.
- Drop order if late or disk < 10 GB free: LDResCP12k_s33, LDResCP12k_s11, LDRes12k_s44, then FusedResCP_s44 + FusedResCP_s22.

## r15 sealed panel GO (12/10 ~09:20 Taipei; written BEFORE any R15 sealed inference)
- Owner approved today: run the sealed panel at noon, once both running trainings and their dev evals are done.
- Completed / missing cells before the start: 0 of 15 exist. No R15 seat is in the earlier frozen panel (its v100b part = B, LOCAL, C), so nothing is
  reused. All 5 seats have their checkpoint, none is missing:
  LDResCP_s44 model_final (winner), LDCP_s44 model_final, LDRes_s44 model_0014999, LDepthResCP_s44 model_final (TOD-val selection finished 12/09
  evening: 0.97314 vs 0.96858 at 15k), LD_s44 model_final (late reference, outside the pre-registered panel; TOD-val 0.97482 vs 0.97320).
- Runner: scripts/sealed_r15.sh (own root /root/uois/sealed_r15). Order OCID sealed -> OSD -> TOD-test-300, each cell once; a crash or a bad image
  count is retried once, a valid cell never. Checkpoint / config / data / evaluator / metric / model-code digests are pinned in the script and
  checked before any inference (check mode passed 09:00; dry run on 2 smoke models x 3 sets x 3 images: 6/6 valid, hold released).
- Evaluator and merge_metric are the frozen panel's (md5 ed5fd00f..., f33baa5c...). The live dev evaluator differs from the one the sealed copy was
  made from only by the 12/06 thread cap (+ line endings); the runner sets the same cap through environment variables.
- Report fixed now: scripts/sealed_r15_report.py = OF / BF / P75 / d2 merge / missed / overseg per seat and set, plus the paired differences
  LDResCP - {LDRes, LDCP, LDepthResCP, LD}, LDCP - LD, LDRes - LD, LDepthResCP - LD. OCID sealed is the headline. Everything is reported whatever
  the direction. One training seed. No sealed number changes a model, checkpoint, threshold or the queue.
- r17 lines not yet started are held with the prefix '#SEALHOLD ' and released by the runner when it ends or fails (give up: 16:30). Expected delay
  ~6 h, so r17 ends ~Fri 13:30; latest training start stays Fri 12:00.
- Note: while looking for the old runner today, a file search printed some FILE NAMES inside /root/uois/sealed (run + set names of the earlier frozen
  panel). No file with scores was opened. From its manifest and log only the digest lines and rc / seconds lines were read. That panel stays closed.
- 12/10 09:25 runner v2 before the start (Codex review 09:13: "go after fixes"; all code findings applied): inherited DAFUSION_* variables are cleared
  and the protocol defaults set explicitly (flip TTA off, no modality ablation, default sizes); added pins for the 1,642 sealed OCID rgb + depth files,
  the compiled deformable-attention operator, library versions and the R15 rule; a cell is valid only with matching run / ckpt / set / threshold,
  image and GT-object counts and the exact merge key; the report prints validated cells only; DONE and PARTIAL are both final; 2 attempts per cell
  in total; every child is time-limited; a guard process releases the held queue lines if the runner is killed.
  Not applied: parking the dev eval worker (its to-do list is empty by the start condition, and no training can finish during the panel).
- Tests of v2: check mode passes even when started with DAFUSION_EVAL_FLIP_TTA=1; dry run 4/4 cells valid, now on DEV images; kill -TERM and kill -9 both
  release the held lines and leave no evaluator behind. (The v1 dry run at 09:00 used 3 images of each sealed set with two 30-iter smoke models;
  no real model has seen a sealed image.)
- 12/10 09:30 second Codex review of v2: "stop it", 5 points. Decision (Claude): v2 keeps waiting, because none of them can occur in one uninterrupted
  run: (1) the old guard may release a successor's holds, (4) a restart resets the 6 h budget and the merge tries -> only when the runner is replaced or
  restarted; (2) another seat's merge summary copied in by hand passes; (3) an unwritable log (full disk) defeats the try limit -> 44 GB free;
  (5) two dry runs at once -> test mode only.
  If the panel is interrupted: no score is opened; stop the runner, wait until its guard has exited, hold the lines again, fix (1)-(4), log it here, then
  resume. After the panel and before the report: check that every merge folder is newer than its own predictions and that no two seats share a summary.

## r15 sealed panel DONE (12/10 15:29 Taipei; this entry contains no score)
- SEALED_DONE: 15/15 cells valid, every cell on its first try (GO 12:41, after the last dev merge of LCP_s33 at 12:39). Queue released 15:29: 9 lines, r17 running again.
- Integrity check before the report was opened (15:58): every merge summary is newer than its own predictions, no two cells share a result or a
  summary, runner and report script unchanged since the GO (md5 8da93265..., 8f51f5ba...).
- Report = fixed script sealed_r15_report.py -> /root/uois/sealed_r15/REPORT.md (md5 0c646eef...), opened once, shown to the owner.
  It changes no model, checkpoint, threshold or queue line. The scores are not in this repo; the owner decides when they are added.
- The earlier frozen panel (12/05) is still closed. Its condition for opening (R15 winner, checkpoints and cells recorded) is now met; owner's decision.

## r18 (12/10 23:42 Taipei) - fill two holes in the comparison tables; EXPLORATORY, dev only, written before any r18 result exists
- Planner: Codex r18 (xhigh), executed and checked by Claude (the owner delegated queue changes overnight). Plan + changes: repo notes/codex_r18_schedule_1211.md.
  The sealed R15 scores were not given to the planner and play no role here.
- Seven runs appended after the r17 tails:
  - w1 (runs_v100b.txt): LDRes12k_s22 (parent LDRes_s22) -> ACP_s33 -> ACP_s44 -> LDResCP12k_s22 (parent LDResCP_s22)
  - w2 (runs_v100b_w2.txt): ACP_s11 -> ACP_s22 -> LDResCP12k_s44 (parent LDResCP_s44)
  - NEW variant ACP = A + copy-paste (p 0.5, n 3), deformable fusion unchanged, no boundary loss. Parent A, 4 seeds. Question: does copy-paste also help the original
    architecture, or only our same-position fusion variants? LCP - ACP against LOCAL - A shows how much the fusion change adds with the augmentation on / off.
  - LDRes12k_s22 completes the 12k vs 20k comparison without copy-paste (4 seeds). LDResCP12k_s22 / _s44 do the same for the winner's recipe.
- Wording fixed before the results: "copy-paste helps the baseline too" only if OF and BF rise and merge falls on all 4 ACP - A pairs; otherwise the count is reported
  and the 16/16 statement stays limited to the same-position fusion variants. All pairs are reported whatever the direction.
- Smoke (12/10 23:41): ACP 40 iters, save, reload and inference on 3 OCID-dev images rc 0, loss finite, max 9.0 GB. Its resolved config differs from LCP only in DC_MODE
  and from A_s11 only in COPY_PASTE (plus the smoke's short schedule; A_s11's config file predates four later switches, whose defaults are A's behaviour).
- Latest training start moved from Fri 12/11 12:00 to **Sat 12/12 16:30** (train_cutoff.txt + both deadline guards). Expected training end ~Sat 03:30, dev evals ~06:00.
  After that no more training for the report. Drop order if late or disk < 10 GB: LDResCP12k_s44, LDResCP12k_s22, then ACP_s44, ACP_s22.
- No r18 result changes the final model, its checkpoint or anything in the sealed panel.

## r19 (12/11 Taipei) - long-training control: is baseline A only under-trained? EXPLORATORY, dev only, written before any 60k result exists
- Owner approved 4 runs on 12/11 (this supersedes r18's "no more training after Sat 12/12"). Planner: Codex r19 (xhigh), checked and executed by Claude.
  Plan + changes: repo notes/codex_r19_long_training_1211.md. No sealed score was given to the planner.
- Question: the standard schedule is 40k image-iterations (0.56 epoch of TOD). Does LDResCP's lead over A survive 3x training (60k iterations, 120k images, 1.67 epochs)?
  - w1: A60k_s11 -> LDResCP60k_s22 | w2: LDResCP60k_s11 -> A60k_s22. Same recipes as the 20k parents; only MAX_ITER 60000 (cosine stretched, warmup 1,000
    unchanged) and CHECKPOINT_PERIOD 15000 (storage only). Checkpoint choice as always: model_0044999 vs model_final, higher TOD-val OF, tie -> earlier.
- Reading rule, fixed now. Per seed, unrounded OCID-dev numbers: G = LDResCP - A at equal budget (G20 from the existing runs: OF +6.80 s11, +6.94 s22), G60 - G20,
  60k - 20k for each recipe, and A60 - LDResCP20. OF, BF and merge are always shown for both seeds. The sentence follows OF:
  - G60 >= G20 on both seeds: "LDResCP's OCID-dev OF lead held or widened on both seeds at 60k."
  - 0 < G60 < G20 on both: "The OF gap narrowed on both seeds, and LDResCP remained ahead at 60k."
  - G60 <= 0 on both: "At 60k, A matched or exceeded LDResCP's OCID-dev OF on both seeds."
  - A60 < A20 on both (independent of the gap): "A's OCID-dev OF fell on both seeds under the longer schedule."
  - Seeds disagree or a pair is incomplete: state each seed separately.
  Not allowed: "converged", "equivalent", or a general claim about longer training. Two seeds, on the set that chose the method.
- Possible extra pairs from a classmate's V100 (s33, then s44, then ACP60k_s33), both members of a pair on ONE card, trained there and evaluated here with the same
  evaluator. They are listed by seed and machine, next to this pair of seeds, whatever the direction. If they never arrive: "s33 / s44 replication missing."
- Storage: runs/daf/<run> of these four are symlinks to /opt/uoisl/runs60k/<run> (/root has 21 GB free); queue/keep60k.sh copies config, log and model-only
  checkpoints to /root/uois/runs/daf60k_keep/<run>/.
- Latest training start moved from Sat 12/12 16:30 to **Sun 12/13 06:00** (cutoff file + both guards). Expected: starts ~Sat 02:15 / 04:25, second runs ~Sat 18:15 / 20:25,
  last training ends ~Sun 13:00, dev evals ~Sun 15:00.
- No r19 result changes the final model (R15: LDResCP, 20k), its checkpoint or the sealed panel.

## r19-pp (12/11 ~17:00 Taipei) - how much does the authors' OCID inference recipe change our dev numbers? EXPLORATORY, written before any result exists
- Planned by Codex r19 (section 4), run by Claude. No training. Existing TOD-val-selected 20k checkpoints: A and LDResCP, s11 / s22 / s33 / s44, all model_final.
- Recipe = upstream README command for OCID, unchanged: DAFUSION_KEEP_SOFT_MASKS=1, DAFUSION_CROP_TO_VALID=1 (crop to the valid-depth box before inference),
  configs/postproc/postproc_ocid.json (score 0.8, mask 0.55, min 300 px, 2-1000 cm2 gate, NMS, plane reject, depth filter 0.84, trim to valid depth).
- Everything else stays ours: the 748 OCID-dev images from the dev label pack, our GT, UCN multilabel_metrics averaged over the 720 images with objects, the same merge metric.
- Report: per checkpoint OF / BF / merge under our protocol and under this recipe, the paired change, and the gap LDResCP - A under each. One recipe, no threshold sweep.
- Limits fixed now: these thresholds were searched by the authors for OCID, so the result is not a fair headline number; UCN / MSMFormer do not get this recipe, so it is not
  compared with them; the main tables keep our protocol whatever comes out; nothing here changes the final model or the sealed panel.

### r19-pp result (BATCH_END 12/11 19:13, 8 of 8 checkpoints; OF / BF / merge, OCID-dev)
| run | our protocol | authors recipe | change |
|---|---|---|---|
| A_s11 | 82.16 / 72.89 / 21.61 | 83.28 / 75.55 / 20.26 | 1.12 / 2.66 / -1.35 |
| A_s22 | 81.21 / 71.80 / 24.97 | 82.20 / 74.40 / 23.27 | 0.99 / 2.60 / -1.70 |
| A_s33 | 79.34 / 70.28 / 29.54 | 80.29 / 72.52 / 27.33 | 0.95 / 2.24 / -2.21 |
| A_s44 | 80.35 / 71.33 / 26.83 | 81.17 / 73.58 / 25.65 | 0.82 / 2.25 / -1.18 |
| LDResCP_s11 | 88.96 / 84.84 / 15.43 | 89.20 / 86.51 / 15.67 | 0.24 / 1.67 / 0.24 |
| LDResCP_s22 | 88.15 / 83.41 / 16.61 | 88.38 / 84.89 / 16.85 | 0.23 / 1.48 / 0.24 |
| LDResCP_s33 | 89.75 / 85.94 / 13.16 | 90.15 / 87.60 / 12.78 | 0.40 / 1.66 / -0.38 |
| LDResCP_s44 | 89.90 / 85.93 / 13.22 | 90.17 / 87.56 / 12.95 | 0.27 / 1.63 / -0.27 |
- our protocol: 4-seed mean A 80.77 / 71.58 / 25.74, LDResCP 89.19 / 85.03 / 14.61; mean gap 8.42 / 13.45 / -11.13; gap per seed: 6.80 / 11.95 / -6.18; 6.94 / 11.61 / -8.36; 10.41 / 15.66 / -16.38; 9.55 / 14.60 / -13.61.
- authors recipe: 4-seed mean A 81.73 / 74.01 / 24.13, LDResCP 89.47 / 86.64 / 14.56; mean gap 7.74 / 12.63 / -9.56; gap per seed: 5.92 / 10.96 / -4.59; 6.18 / 10.49 / -6.42; 9.86 / 15.08 / -14.55; 9.00 / 13.98 / -12.70.
- Our-protocol numbers are the RESULTS.md rows (two decimals). Exploratory, as fixed before the run: not a fair headline number, not compared with UCN / MSMFormer, main tables keep our protocol.

## r20 (12/11 ~17:40 Taipei) - four teammates' V100 32 GB cards: 60k seeds 33 / 44 and a 2 x 2 at 60k. EXPLORATORY, dev only, written before any 60k result exists
- Trained by teammates with the fixed package (code commit 056dec5ce, config hashes checked against this card), evaluated HERE with the same evaluator. Same schedule as r19
  (60k it, batch 2); package checkpoint period 7,500, but the checkpoint choice stays model_0044999 vs model_final, higher TOD-val OF, tie -> earlier.
  - unit 1 A60k_s33 + LDResCP60k_s33, then unit 3 ACP60k_s33 (same card) | unit 2 A60k_s44 + LDResCP60k_s44, then unit 6 ACP60k_s44 (same card)
  - unit 4 ACP60k_s11 + LDRes60k_s11 | unit 5 ACP60k_s22 + LDRes60k_s22
- Q1 (under-training): the r19 rule, applied per seed to s11, s22 (our card) and s33, s44 (teammates). All seeds that arrive are listed.
- Q2 (where does the gain come from at 60k): 2 x 2 for s11 and s22 = A, ACP (copy-paste only), LDRes (architecture only: local_depth fusion + boundary head on depth res2), LDResCP.
  Per seed, OF / BF / merge: copy-paste effect = mean(ACP - A, LDResCP - LDRes); architecture effect = mean(LDRes - A, LDResCP - ACP); all four single differences are shown.
  Wording: "both parts help at 60k" only if OF rises in all four single differences on both seeds; otherwise state which ones did not.
  Limit fixed now: A / LDResCP come from our card and ACP / LDRes from a teammate's card (same GPU model and software), and there are two seeds.
- Missing or late runs (first units due Tue 12/15 18:00, second units Thu 12/17 12:00) are reported as missing. No r20 result changes the final model or the sealed panel.
- The paper's own training set (UOAIS-Sim, 39 GB, authors' Google Drive) is being fetched to /opt/uoisl/uoais_sim; Drive quota exceeded at 17:30, retry every 30 min. No run planned yet.

## Sealed baseline A_s44 - GO (12/11 ~20:10 Taipei; written BEFORE the inference)
- Owner approved tonight: evaluate the baseline once on OCID sealed (1,642 images) and OSD (111). TOD-test-300 is not run for it.
- Why: the R15 panel (12/10) had no baseline, so it cannot say whether the final model beats the baseline on held-out photos.
- Added AFTER the owner and the assistant had read the scores of the R15 panel, so it is a late reference, not part of the pre-registered panel. A is not a candidate: no model,
  checkpoint, threshold or queue line depends on the result, and it is reported whatever the direction.
- Seat: A_s44 model_final (TOD-val 0.96800 vs 0.96448 at 15k), md5 eaa06b96... / config c658979b.... One training seed, the same seed as the panel.
- Runner scripts/sealed_base.sh: same evaluator, merge metric, data and environment as the panel; `sealed_r15.sh check` must pass first (it did at 20:05). It shares the card with two
  trainings (the panel had the card alone); this can change speed only.
- Report, fixed now: OF / BF / P75 / merge / missed / overseg of A_s44 next to LDResCP_s44 and the paired difference, OCID sealed first, then OSD. OSD is also shown with the depth filter
  used for UCN / MSMFormer (post-hoc since 12/11, for both models).
- An A seat may have been part of the frozen panel of 12/05 on the old card (SEALED_PARTIAL); those scores were never opened and that card has expired.
- DONE 12/11 20:32: both cells valid on the first try (1,642 and 111 images, digests checked). The scores are with the owner and are not in this log.

## r21 (12/11 ~22:10 Taipei) - more runs on the teammates' cards for the weekend. EXPLORATORY, dev only, written before any of these runs started
- Owner's request: keep the four teammate cards busy Sat / Sun, scores ready for a discussion on Mon 12/14 08:00. Plan by Codex (planner) + Claude. Config switches only, no new code (commit 056dec5ce).
- Units 1, 2, 4, 5 stay as in r20. Changed / new:
  - unit 3 = ACP60k_s33 + LDRes60k_s33, unit 6 = ACP60k_s44 + LDRes60k_s44 (LDRes added): the 2 x 2 (architecture x copy-paste) at 60k now has four seeds
  - 20k runs, standard schedule: unit 7 RGB_s33 + DEPTH_s33, unit 8 RGB_s22 + NODS_s22, unit 10 RGB_s44 + DEPTH_s44, unit 11 NODS_s33 + NODS_s44
  - last, only if time is left: unit 9 A_s55 + LDResCP_s55, unit 12 A_s66 + LDResCP_s66
  - cards: 1 -> 3 | 2 -> 6 | 4 -> 7 -> 8 -> 9 | 5 -> 10 -> 11 -> 12
- Change to r20: scoring moves to the teammate cards (our card cannot score this many runs by Monday). Same eval_daf.py, merge_metric.py, TOD-val scenes and OCID-dev labels, same checkpoint rule
  (3/4 vs final, higher TOD-val OF, tie -> earlier). The package holds the 748 OCID-dev images only; OCID-sealed, OSD and TOD-test stay closed to the teammates.
  Our card re-scores at least one returned checkpoint per teammate card; if it differs, that card's scores are recomputed here.
- Reading rules (OCID-dev, same-seed differences; "consistent" = the same strict sign on all four seeds, otherwise write 3/4 etc.; zero, reversed and missing cells are listed):
  - 2 x 2 at 60k (replaces the two-seed version in r20): copy-paste = ACP - A and LDResCP - LDRes, architecture = LDRes - A and LDResCP - ACP; OF, BF, merge per seed. "Both help OF in both settings" only
    if all four differences are 4/4. "Copy-paste lowers merge more with the new architecture" only if (LDResCP - LDRes) - (ACP - A) < 0 for merge on 4/4.
  - 60k vs 20k: A60k - A, and whether (LDResCP - A) in OF is smaller at 60k than at 20k, per seed. The remaining gap at 60k is always reported.
  - single modality (the paper's motivation): overseg RGB - DEPTH > 0 and merge DEPTH - RGB > 0. Known before this plan: s11 gives +1.11 and -2.06, so the second cannot be 4/4.
    Each one is also compared with A. Single-modality runs bypass the fusion stages, so the difference to A is input + path together.
  - NODS - A, OF first: what the self-attention (DS) adds when DC is kept. s11 is -1.39.
  - s55 / s66: LDResCP - A for OF and merge, listed separately from the four original pairs.
- Cards: the 20k parents A_s22 / s33 / s44 and DEPTH_s22 come from other cards; at 60k, s11 / s22 mix our card (A, LDResCP) with a teammate card (ACP, LDRes). Stated with every number.
- None of this changes the final model (LDResCP, 20k) or any sealed result.

## r22 (12/12 ~18:30 Taipei) - five new changes for the last week. EXPLORATORY, dev only, written before any code or run of r22 exists
- Owner's request (12/12 17:00): "we could still try more kinds of changes". Plan by Codex (planner, xhigh): notes/codex_r22_schedule_1212.md, brief notes/codex_r22_brief_1212.md.
  Owner approved the plan and moved the latest training start on v100b from Sun 12/13 06:00 to **Thu 12/17 18:00** (train_cutoff.txt, both deadline guards restarted 12/12 17:56).
  Tables freeze Fri 12/18 18:00. None of this changes the final model (LDResCP, 20k) or any sealed result; no sealed or OSD evaluation of r22 variants.
- Parent of every trained variant: the 20k LDResCP recipe (group B, local_depth DC, depth_res2 boundary source, copy-paste 0.5 / 3, batch 2, 20,000 iterations), fresh start, one switch on.
  Each switch is default-off; default-off must reproduce the parent exactly (CPU parity test) before the first run.
  - **HoleMix**: per corrupted training frame the Poisson mean of the depth-hole ellipses is 4 or 24 with equal chance (parent: 14). Pixels already invalid stay invalid.
  - **PairSep**: extra loss on the final decoder layer, weight 1. With the final Hungarian matches, for every pair of GT instances that are adjacent under the evaluator's
    radius-2 disk rule, hinge relu(1 - own_logit + neighbour_logit) averaged over each object's visible pixels, both directions, then averaged over pairs. No adjacent pair -> zero.
  - **ValidGate**: in the local depth fusion the depth residual d becomes v * d + (1 - v) * rgb, v = depth-validity channel pooled to the stage resolution; projection kept.
- Runs (two workers, 4 seeds each, all four seeds are finished whatever the first two show): HoleMix s11/s22 -> PairSep s11/s22 -> ValidGate s11/s22 -> HoleMix s33/s44 -> PairSep s33/s44 ->
  ValidGate s33/s44. If capacity slips, ValidGate is dropped first (s33/s44 before s11/s22). Teammate cards may take rows if the owner arranges it; the card is stated with every number.
- Inference only, no training (OCID-dev only, TOD-selected A and LDResCP checkpoints s11/s22/s33/s44, each against its own ordinary output, distinct output tags):
  - **Flip**: horizontal-flip second view (existing predictor TTA); before the normal score painting, a lower-scoring mask from the OTHER view with mask IoU >= 0.70 to a kept one is dropped;
    the original view wins ties.
  - **BehindPlane**: on the cached visible instance maps, fit the support plane (postproc_v2.fit_support_plane, depth in metres); drop a mask if >= 50 % of its pixels have usable depth and plane
    estimate and >= 90 % of those lie > 3 cm behind the plane. A failed plane fit keeps every mask.
- Checkpoint rule: TOD-val OF picks 15k vs final, tie -> 15k. Report OCID-dev OF / BF / P75, d2 merge, missed and overseg for every seed, unrounded same-seed differences to LDResCP
  (and for Flip / BehindPlane to the same checkpoint without them), with reversed, zero and missing cells listed.
- Reading rule: two seeds = screen only. A merge finding earns 30 s on the existing failures slide only if all four same-seed pairs lower d2 merge, the mean reduction is >= 1.0 point, mean OF and
  mean BF each hold or improve, and mean missed rises by <= 0.25 points. BehindPlane: fewer masks with >= 90 % GT-background pixels on all four seeds under the same safeguards.
  Every r22 attempt goes into the attempts table whatever the result. The 60 failure labels (12/16) are used descriptively only.

## r23 (12/14, owner approved): independent-seed replication s77 (w1) / s88 (w2), exploratory, dev-only
- Runs per seed: LDepthResCP, LDResCP, LDCP, LDRes, LDepthRes, LD, LOCAL, LCP, FusedResCP; overflow LRGB50, LCP80. Flags copied from existing queue lines; only name and seed change.
  Training starts no later than 2026-12-17 18:00 (deadline_guard drops unstarted lines). If time runs short, drop from the tail (LCP80 -> LRGB50 -> FusedResCP -> LCP); never by results.
- Same seed, same budget. Checkpoint rule unchanged (TOD-val OF picks 15k vs final, tie -> 15k). OCID-dev unrounded.
- Report s11-s44 and s77/s88 separately: OF, BF, P75, d2 merge, missed, overseg, direction and count of improving pairs.
- Boundary head (LDResCP - LDepthResCP): only if both new pairs lower merge with mean OF and BF not lower may we say "two new seeds support the boundary head"; the original 2-good-2-bad stays on the slide.
- Depth base and copy-paste claims: keep the original 8/8 and 16/16 with their denominators; list the new pairs next to them; any counter-example narrows the claim.
- Merge down with missed/overseg up is reported as a trade-off. r23 changes no r22 verdict, threshold or the 30 s slide rule; failures, missing and reversed results are all recorded.
- Storage: runs train in /opt/uoisl/runs_r23 (symlinked from runs/daf); keep_r23.sh copies config/log/metrics + model-only 15k/final to runs/daf_r23_keep.

## r24 (12/14 ~11:55 Taipei) - final-model re-selection rule. EXPLORATORY deviation from r22, written BEFORE PairSep_s33/s44 and ValidGate_s22/s33/s44 dev results exist
- Owner approved 12/14. Full text: notes/r24_final_model_rule_1214.md (copied below).
  "present the best model". EXPLORATORY rule, logged before the remaining results exist.
  
  ## Candidates (all LDResCP recipe + one change, 4 seeds s11/s22/s33/s44, TOD-val-selected checkpoint as usual)
  LDResCP (incumbent, R15), LDResCP12k, PairSep, ValidGate. Nothing else; no new runs are added for this rule.
  
  ## Inputs
  OCID-dev only: OF / BF = ocid_dev.json, merge = merge_ocid_dev summary `ocid_dev|stage0|d2` merged_pair_rate. Same-seed differences to LDResCP, unrounded.
  
  ## Qualification and winner
  - A challenger qualifies iff all 4 seeds are evaluated by the decision time, d2 merge is lower than same-seed LDResCP on EACH seed,
    mean paired dOF >= 0 AND mean paired dBF >= 0.
  - Winner = qualifier with the lowest 4-seed mean merge; ties -> higher mean BF -> higher mean OF. No qualifier -> LDResCP stays.
  - Decision time: once, at the first check after the last candidate seed is evaluated, at the latest Wed 12/16 18:00 (missing seeds -> not eligible).
  
  ## Sealed (only if the winner is not LDResCP)
  - Winner_s44 (same seed as the R15 panel), its TOD-val-selected checkpoint, evaluated ONCE on OCID-sealed, OSD, TOD-test-300 with the R15 evaluator and digests.
  - Reported next to LDResCP_s44 whatever the direction. No retry, no other seed, no switching back based on sealed scores.
  - The talk says: the final model was chosen on OCID-dev after R15; LDResCP's sealed scores were already known; one training seed on sealed.

## r25 (12/14 ~16:30 Taipei) - UOAIS-Sim training (paper's data). EXPLORATORY, dev only, written before any r25 run exists
- Full text: notes/r25_uoais_sim_1214.md (copied below).
  Owner approved 12/14 (chat: "好", after the weakness review). Proposed by Claude; Codex review requested in parallel (notes/codex_r25_review_1214.md).
  
  ## Why
  Weakness 1 of the current write-up: our baseline A (TOD-trained) scores OCID-dev OF 80.76 while the paper reports OCID OF 92.1.
  Two questions only these runs can answer:
  - Q1 (data gap): how much of the gap comes from the training set? -> UA vs A, same seed.
  - Q2 (transfer): does our change still help when trained on the paper's data? -> ULDResCP vs UA, same seed.
  
  ## Runs (4, 20k standard schedule: batch 2, lr 1e-4 cosine, warmup 1000, AMP; same as every TOD run)
  - UA_s11, ULDResCP_s11 on w1; UA_s22, ULDResCP_s22 on w2. Inserted right after ValidGate_s33 (w1) / ValidGate_s44 (w2), i.e. after the r24 inputs, before r23.
  - Flags: identical to the A_s11 / LDResCP_s11 queue lines, plus one override `DATASETS.TRAIN ("uoais_sim_train",)`.
    The TOD config already inherits the upstream UOAIS-Sim stage-1 recipe (dafusion_rgbd_tod_swinT.yaml -> dafusion_rgbd_uoais_stage1.yaml), so this is the only change.
  - Data: authors' UOAIS-Sim zip (39,083,785,456 bytes, 116,918 entries), extracted to /opt/uoisl/uoais_sim/UOAIS-Sim, linked as $DAFUSION_DATASETS/UOAIS-Sim. Train split only; uoais_sim_val unused.
  - Checkpoint rule unchanged: TOD-val OF picks model_0014999 vs model_final, tie -> earlier. (TOD-val is out-of-domain for these runs; stated with every number.)
  - r23 makes room from its tail per its own rule (LCP80 -> LRGB50 -> FusedResCP -> LCP); deadline_guard drops unstarted lines at 12/17 18:00.
  
  ## Reading rules (OCID-dev only, same-seed differences, unrounded; every cell reported, missing = missing)
  - Q1: report UA - A for OF / BF / P75 / merge per seed. Say "the training data explains most of the gap to the paper" only if UA - A OF > 0 on both seeds
    AND mean(UA) OF closes at least half of the 11.3-point gap (A mean 80.76 -> 92.1). Otherwise state what was measured.
    Always add: not the paper's setting (Swin-T vs Swin-L, 40k vs 600k samples, our dev split and evaluator, no paper post-processing), so UA is not a reproduction of 92.1.
  - Q2: say "our change also helps on the paper's data" only if ULDResCP - UA has OF > 0, BF > 0 and merge < 0 on both seeds; otherwise list which differences hold.
  - Two seeds only: screen-level evidence, written as such.
  - No sealed, OSD or TOD-test evaluation of any r25 run. No r25 result changes the final model (R15 / r24) or any sealed result.
  - If the smoke test or the first run fails (loader, depth units, NaN), stop, record it here, and return the slots to r23. No retries beyond one resume.

## r25 amendment 1 (12/14 ~17:00 Taipei) - before any r25 run or smoke result
  - Depth units measured on the card: UOAIS-Sim raw depth p50 ~4,300-8,800 (bin scenes) = 0.1 mm units; TOD is mm. Copy-paste's fixed 50 mm front offset and the
    mm-calibrated depth noise would be 10x off. New switch INPUT.TRAIN_DEPTH_SCALE (default 1.0 = old behaviour, train-only, mapper `_read_raw`, donors included);
    all r25 runs use 0.1. Evaluation never scales. This departs from the upstream UOAIS recipe (which reads 0.1 mm as mm); stated with every r25 number.
  - Q1 fixed to the paired baseline: A mean over s11 / s22 = 81.685 (82.157, 81.213), gap to 92.1 = 10.415, half = +5.2075 pp.
    Claim only "UA closes at least half of the nominal gap" if mean(UA - A) OF >= +5.2075 and UA - A OF > 0 on both seeds. Never "the gap is mainly the data":
    the protocols differ (backbone, samples, split, evaluator, post-processing).
  - Sensitivity check, fixed now: every Q1 / Q2 difference is also reported with model_final for all runs (no TOD-val choice); the TOD-val-selected number stays primary.
    No choosing between the two after seeing them.
  - Failure rules: a missing pair -> no success claim for that question. NaN or a loader / unit error -> stop that run, no resume; only an infrastructure interruption may resume once.
  - r25 is an owner-approved exception to "train on TOD train only" (AGENTS.md rule 3): UOAIS-Sim is synthetic, shares no images with OCID / OSD / TOD-test, and no r25 result is used for any choice.
  - Smoke test runs both loader paths: UA (RLE annotations, no copy-paste) and ULDResCP (bitmask path with copy-paste).

## r26 (12/14 ~23:20 Taipei, owner approved) - A12k: baseline at the 12k schedule. EXPLORATORY control, dev only, written before any A12k run exists
- Why: LDResCP12k qualified under r24 on 12/14 (merge lower 4/4 vs LDResCP, mean dmerge -3.09, dOF +0.37, dBF +0.05). Longer training raised merge for A (60k ~27 % vs 20k ~21-22 %),
  so "our change helps" must be separated from "shorter training helps". A12k = A recipe, same flags as A60k except SOLVER.MAX_ITER 12000 (cosine over 12k, warmup 1000), seeds s11/s33 (w1), s22/s44 (w2).
- Checkpoint rule as for LDResCP12k: TOD-val OF picks model_0008999 vs model_final, tie -> earlier. OCID-dev, merge = ocid_dev|stage0|d2, unrounded, every cell reported.
- Reading:
  (a) Change at 12k: LDResCP12k - A12k per seed. Say "the change still helps at the 12k schedule" only if merge is lower on all 4 seeds and mean dOF >= 0 and mean dBF >= 0.
  (b) Schedule effect on the baseline: A12k - A (20k) per seed, reported as measured.
  (c) The headline gain vs baseline is quoted at the SAME schedule (LDResCP12k vs A12k) next to the 20k pair (LDResCP vs A); never LDResCP12k vs A(20k) alone.
- r26 does not change the r24 decision, any r22 verdict or any sealed result. No sealed / OSD / TOD-test eval of A12k.
- Queue: inserted after r25 (ULDResCP_s11 / ULDResCP_s22), before r23; r23 loses its tail to the 12/17 18:00 guard per its own rule. Missing seeds -> no claim for (a).
- Storage: /opt/uoisl/runs_r26 symlinked from runs/daf; keep_r26.sh copies model-only 8999/final + config/log/metrics to runs/daf_r26_keep.

## r24 amendment 1 (12/14 ~23:20 Taipei, owner decision)
- Final model = **LDResCP12k**, chosen by the owner as the best OCID-dev result: d2 merge lower than LDResCP on 4/4 seeds
  (14.30/13.03/9.86/8.86 vs 15.43/16.61/13.16/13.22, mean -3.09 pp), mean dOF +0.37, mean dBF +0.05 (per seed -1.08/+1.57/-1.26/+0.97).
- Disclosure: LDResCP12k dev results for all four seeds existed since 12/12 07:07, before r24 was written (12/14). r24 was not blind to them.
- The wait for ValidGate_s33/s44 is dropped; ValidGate and PairSep stay in the attempts table with every cell reported.
- Sealed: LDResCP12k_s44, its TOD-val-selected checkpoint (model_final), evaluated ONCE on OCID-sealed, OSD and TOD-test-300 with the R15 evaluator, merge metric and data digests.
  Reported next to LDResCP_s44 (R15) and the post-hoc A_s44 whatever the direction. No retry, no other seed, no switching back based on sealed scores.
  A separate runner is needed (sealed_r15.sh pins the 12/10 model-code digest); it is smoke-tested on OCID-dev first and its code diff vs 12/10 is recorded here before the sealed run.
- Same-schedule comparison: the headline gain over the baseline is quoted LDResCP12k vs A12k (r26) next to LDResCP vs A at 20k.
- r24 sealed prep (12/14 23:40): scripts/sealed_r24.sh = sealed_r15.sh with one seat (LDResCP12k_s44 model_final md5 5a83fcd6, config d09f08ec), folder sealed_r24, dates (give up 12/18 14:00), model-code pin 3cde9fe8.
  Code since 12/10: the 12/10 tree was rebuilt exactly (a245e30a) and diffed -> results/code_diff_1210_to_r24.diff = 4 default-off switches (HoleMix, PairSep, ValidGate, TRAIN_DEPTH_SCALE).
  Dev parity: LDResCP12k_s44 re-evaluated on OCID-dev with the current code = identical eval JSON (only the runtime field differs) and identical merge summary (tmp/parity_r24).
  check: CHECK_OK. Dry run (test mode, the seat itself on 3 DEV images per set): 2/2 cells valid. The sealed run is launched only after the owner OK.

## r27 (12/15 ~00:10 Taipei, owner asked to try the HW4 weight-space idea) - EXPLORATORY probe, dev only, no training, written before any result
- Weight check (CPU, done before this entry): fusion dc.out_proj (1x1, 2C->C) of LOCAL_s44 vs LDResCP12k_s44 has cosine 0.995-0.998 per stage, 0.8-2 % of entries beyond the init bound,
  i.e. the mixing projection stays near its (seed-shared) random init. Near-init does NOT mean unused (random mixing still carries information), so test behaviour:
- LDResCP12k_s44 model_final on OCID-dev: (a) RGB blanked, (b) depth blanked (DAFUSION_ABLATE_MODALITY), (c) every dc.out_proj zeroed (fusion = norm(depth stream)).
  Report OF / BF / d2 merge vs the intact model (90.83 / 86.90 / 8.86 for s44 12k; 89.90 was a typo = LDResCP_s44 20k). One seed, one checkpoint, descriptive only; no model, rule or sealed result depends on it.
- Script scripts/r27_probe.sh, outputs tmp/r27.
### r27 result (12/15 01:05; LDResCP12k_s44 model_final, OCID-dev 748, OF / BF / d2 merge / missed / overseg, %)
| probe | OF | BF | merge | missed | overseg |
|---|---|---|---|---|---|
| intact (stored) | 90.83 | 86.90 | 8.86 | | |
| RGB blanked (per-image mean) | 2.58 | 2.53 | 0.69 | 98.24 | 0.00 |
| depth blanked (per-image mean) | 75.66 | 64.17 | 29.23 | 3.33 | 3.92 |
| all dc.out_proj zeroed | 82.64 | 75.28 | 27.54 | 2.30 | 2.14 |
- Near-init fusion weights are NOT unused: removing the RGB->fused mixing triples merge. Blanking RGB removes almost all detections although the out_proj-zeroed model still detects
  (missed 2.3 %) -> RGB must also enter outside dc.out_proj (not yet located; e.g. a non-fused feature level or the depth branch). One seed, descriptive only.

## r28 (12/15 ~01:30 Taipei, owner approved; planned by Codex as lead, Claude runs) - HW4-style rank-one weight edit against MERGE. EXPLORATORY, written before any r28 result
- Plan: _raw/r28_card_code/codex_plan_1215.md (local repo, gitignored). Model frozen: LDResCP12k_s44 model_final. OCID-dev split by scene_group into half A (estimate) / half B (measure), 14/14 groups, fixed sha256 order.
- Hidden state: input of sem_seg_head.predictor.transformer_ffn_layers.{8,5}.norm (residual after the last / an earlier FFN). Edit: transformer_ffn_layers.L.linear2.weight,
  top-64 columns by |u.W|, W[:,J] -= alpha u (u.W[:,J]), bias untouched. u = mean(merge queries) - mean(clean queries) on half A (labels from merge_metric rules, d2).
- Reading rule (verbatim from the plan): Exploratory OCID-dev only, frozen LDResCP12k_s44 final. Estimate directions on scene half A only. On B compare intact, L8 k64 alpha={0.5,1,2,4},
  one same-column random edit (seed 2801), and L5 with its own direction. Match both controls to L8 alpha=1 in relative Frobenius norm. Only L8 alpha=1 is primary.
  Require dmerge <= -0.50 pp, dOF and dBF >= -0.20 pp each, dmissed and doverseg <= +0.10 pp each, and M->S greater than both S->M and M->U in count.
  M/S/U denote merged, separately covered, or lacking majority coverage for either object. Require lower merge than random for directional evidence and lower than L5 for a
  late-layer advantage. Report all outcomes and missing runs. No tuning on B or changes to the final model or sealed evaluation.
- Stop on non-finite values, index errors, split leakage, or if the intact A+B run does not reproduce the stored dev counts (720 non-empty, 5,557 GT, 465 merged / 5,251 adjacent pairs).
### r28 result (12/15 02:05; script heads/r28_edit.py by Codex, run unchanged; outputs tmp/r28, report.md)
- Half B (374 imgs, 2,730 adjacent pairs), intact OF 90.74 / BF 86.34 / merge 10.73. main1 (L8, alpha 1, rho 5.46 %): merge +0.15 pp, OF -0.03, BF -0.03, missed +0.04, overseg +0.07;
  transitions M->S 1 / S->M 5 / M->U 0 of 293 merged pairs. random +0.04, early5 +0.11, a05 +0.07, a2 +0.26, a4 +0.59 (merge pp). Frozen rule: PRIMARY FAIL (merge, M->S > S->M, direction, late-layer all fail).
- Half A diagnostic: 134 merge / 1,998 clean queries; removing the merging prediction (GT-assisted) splits 49 / 172 pairs, 48 stay merged, 75 lose an object.
- Codex reading (codex_r28c): valid negative result; the direction mixes confidence and object size (matched-pair cosine 0.585); recommends stopping weight edits.

## r28-diag (12/15, owner chose to run the mechanism diagnosis; planned by Codex) - written before any diagnostic result
- Half A only (estimation half; B is not touched). Two passes: intact and main1 (L8, alpha 1, same J/u as r28). Hooks at L8 linear2 output, L8 norm in/out, decoder_norm out;
  keep class logits, final score, masks, true query ids. Pair queries by (rel, query_id); intact labels fixed (134 merge / 1,998 clean / the 49 GT-assisted splittable pairs).
- Report per group: u.dh, relative residual change before/after LayerNorm, d foreground prob, d score, mask IoU old/new, coverage of the two GT, rank vs competing queries.
- Question: is the edit selective (merging queries change more than clean ones) and where does the change vanish? Descriptive only, no new edit is chosen from it.
- Check first: intact reproduces 134 merge events / 172 merged pairs and the theoretical dh matches the hook. Any mismatch -> stop.
### r28-diag result + closure (12/15 ~03:00; heads/r28_diag.py by Codex, PASS; tmp/r28/diag/diag_report.md)
- Edit reached the queries as predicted (theory vs hook max err 5e-7). Internal change small and anti-selective: median relative residual change merge 0.90 % vs clean 1.44 %;
  outputs barely move (merge |d score| median 0.00076, mask IoU 0.99965); 0/172 merged pairs recovered, 0/49 GT-recoverable pairs. LayerNorm does not remove it (0.90 -> 0.84 %).
- Sign: u.dh > 0 for 114/134 merge and 1,959/1,998 clean queries (verified by Claude) -> the selected columns wrote toward -u on average; alpha=1 removes that, alpha>1 reverses it,
  consistent with merge rising with alpha on B. Not proven causal (random and early5 edits also worsen slightly).
- 49 recoverable pairs: both objects have a distinct rival > 0.5, but the larger of the two rival gaps has median 0.264; both gaps <= 0.06 in only 4/49 (verified by Claude).
- Closure (post-result decision, NOT pre-registered): stop weight editing and replacement experiments. No further tuning, training, sealed evaluation or final-model change from r28.

- 12/16 00:40 Taipei: owner go for the r24 sealed run. sealed_r24.sh check = CHECK_OK; runner started 00:34 (pid 1520871, SEALED_WAIT). The 20 not-started r23 lines (s77/s88) are held with the prefix #SEALHOLD as in R15 (backups runs_v100b*.txt.before_sealed_r24); the runner releases them when it ends or fails.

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

## Readings 12/17 ~12:40 (r26, r29, r25 Q2) - OCID-dev, merge = stage0|d2, same-seed differences, rules above unchanged
- r26 (a) holds: LDResCP12k - A12k merge -8.91 / -7.08 / -12.68 / -16.24 (s11/s22/s33/s44; mean 22.74 -> 11.51), mean dOF +7.94, mean dBF +13.11.
  r26 (b): A12k - A merge +1.60 / -4.86 / -6.99 / -1.73, mean -3.00. LDResCP12k - LDResCP mean -3.09.
- r29 (a) holds, two seeds, direction only: SLDResCP12k - SA12k merge -11.01 / -6.26, dOF +5.95 / +5.94, dBF +10.25 / +10.52 (same seeds on Swin-T: merge -8.91 / -7.08).
  r29 (b): SA12k - A12k OF +0.73 / +1.16, BF +1.77 / +1.58, merge +1.64 / -0.97. SLDResCP12k - LDResCP12k OF +0.09 / +0.49, BF +0.55 / +0.21, merge -0.46 / -0.15.
- r25 Q2 holds, two seeds: ULDResCP - UA (TOD-val-selected, primary) OF +6.97 / +6.39, BF +8.39 / +7.02, merge -1.67 / -1.83.
  Sensitivity (model_final for all; scripts/r25_finals.sh, /opt/uoisl/r25_finals): OF +5.50 / +3.17, BF +7.44 / +6.33, merge -1.11 / -1.01. Same direction in every cell.
  Not paper settings; TRAIN_DEPTH_SCALE 0.1 in all r25 runs.

## r30 (12/17 ~13:25 Taipei, owner approved) - fresh seeds for the final model. Dev only, written before any r30 run exists
- Why: LDResCP12k was picked on OCID-dev with seeds s11-s44, so its 4-seed mean (merge 11.51) can be optimistic. For LDResCP (20k) four later seeds gave mean 16.2 against 14.6 for the first four.
- Runs: LDResCP12k and A12k x seeds s55 / s66 / s77 / s88 (8 runs), flags identical to the s11-s44 lines. They replace the not-started r23 lines (LOCAL, LCP, FusedResCP, LRGB50, LCP80 at s77 / s88), which are dropped before any of them ran.
- Checkpoint rule unchanged: TOD-val OF picks model_0008999 vs model_final, tie -> earlier. OCID-dev, merge = ocid_dev|stage0|d2, unrounded, every cell reported.
- Reading:
  (a) Fresh-seed estimate = mean over s55-s88 only, LDResCP12k next to A12k. This pair is quoted on the slide next to the s11-s44 pair, whatever the direction. The 8-seed pooled mean is also listed, marked as partly selected.
  (b) Say "holds on new seeds" only if merge is lower on all 4 new same-seed pairs and mean dOF >= 0 and mean dBF >= 0; otherwise give the count.
  (c) Check of the r24 choice: LDResCP12k - LDResCP (20k) on s55-s88, reported as measured. If 12k is not lower on average, the talk says so.
- The final model, its sealed result and all earlier readings stay. No sealed / OSD / TOD-test evaluation of r30 runs. A missing run -> no claim for (b).
- Latest training start moved by the owner from 12/17 18:00 to 12/18 12:00. No further experiment after r30 for the 12/21 talk.
- Storage: /opt/uoisl/runs_r30 symlinked from runs/daf; keep_r30.sh copies model-only 8999 / final + config / log / metrics to runs/daf_r30_keep.

## Failure cases, 60 merged pairs labelled (2026-12-17)
- Pairs: LDResCP_s11 model_final (20k, the previous final model) on OCID-dev, d2 merged pairs; random draw, one frame per unique object pair, round robin over the 28 scene groups (picked 12/11).
- Raters: Claude (Opus 5.5) and GPT (gpt-6.3-astra, read-only, saw only the images and the rule). Not human labels: the two planned human raters did not return theirs. Rule and "count only what both say" written before any image was opened; Claude's file was saved before GPT's answers were read.
- Main reason: same on 48/60, Cohen's kappa 0.72.
- Flags, both raters true (Claude / GPT / kappa): stacked 24 (27 / 24 / 0.90), depth shows no edge at the contact 17 (17 / 25 / 0.71), one object small or mostly hidden 9 (9 / 12 / 0.83), colour so similar that the edge is lost 0 (4 / 0 / 0.00), ground truth doubtful 0.
- Neither rater set any flag: 19 pairs, i.e. the edge is visible in colour and in depth and the model still merges. (This count was added after the rule, it was not in the written plan.)
- Check with measured areas: all 7 pairs with area ratio < 0.2 were flagged small by both raters. On all 5,251 pairs of this run, ratio < 0.2 is 6.3 % of merged pairs and 19.4 % of separated pairs, so small size is not what makes pairs merge.
- Only failures were labelled, so these counts describe the failures. They do not show what causes a merge.

## r30 result (12/18 11:20 Taipei) - fresh seeds s55 / s66 / s77 / s88, read by the rule written 12/17 before any run
All 8 runs finished; every cell model_final by the TOD-val rule. OCID-dev, merge = ocid_dev|stage0|d2.
- Per seed, A12k -> LDResCP12k merge: s55 20.78 -> 15.85, s66 24.39 -> 19.21, s77 23.16 -> 14.05, s88 26.13 -> 14.11.
  dOF +6.43 / +5.83 / +7.30 / +8.47, dBF +10.96 / +10.22 / +11.78 / +13.06.
- (a) Fresh-seed estimate: merge 23.61 -> 15.81 (-7.81), OF 81.1 -> 88.1, BF 71.8 -> 83.3. Selection seeds s11-s44: 22.74 -> 11.51 (-11.23).
  8-seed pooled (partly selected): 23.18 -> 13.66 (-9.52), OF +7.48, BF +12.31.
- (b) Holds on new seeds: merge lower on 4 / 4 pairs, mean dOF +7.01 >= 0, mean dBF +11.51 >= 0.
- (c) LDResCP12k - LDResCP (20k) on s55-s88: -0.63 / +3.22 / -2.59 / -1.64, mean -0.41, 12k lower on 3 / 4 (s11-s44: mean -3.09, 4 / 4).
  So the 12k choice is only weakly supported on fresh seeds; the talk says so (slides 7, 12, 17, B1, B5; Q&A 12, 14).
- Reading: the improvement over the same-schedule baseline holds on unseen seeds but is about 2/3 of the selection-seed size, so 11.51 is optimistic.
  Final model, sealed result and earlier readings unchanged. No further experiments for the 12/21 talk.
