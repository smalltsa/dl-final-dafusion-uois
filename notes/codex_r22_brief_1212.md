# Brief: DL final (DA-Fusion RGB-D unseen object instance segmentation), what else to try in the last week (round r22)

You are the planner (claude-collab working agreement). Workdir = the project repo. Read STATUS.md, RESULTS.md, uois/results/DAF_LOG.md (all rounds and
pre-registered rules), notes/codex_r18_schedule_1211.md, notes/codex_r19_long_training_1211.md, uois/heads/daf_patch_variants.py,
DA-Fusion/dafusion/dafusion/config.py, DA-Fusion/dafusion/dafusion/modeling/backbone/dual_fusion_backbone.py. Claude executes over SSH and writes code.
The owner asked (12/12 17:00): "we could still try more kinds of changes for the DL final - is anything else scheduled?"

## Facts
- Talk Mon 12/21, 15 min + 5 min Q&A, 7 groups. Grading = task difficulty, how reasonable the model/method changes are, final performance + depth of analysis;
  all attempts can be reported. Deck has 17 slides; "all attempts" (36 settings / 88+ runs) and "remaining failures" slides exist.
- Final model is frozen: LDResCP (R15 rule, sealed test done). New changes are exploratory, dev only (TOD-val, OCID-dev), and go to the attempts/analysis part
  unless a rule written now says otherwise. Do not propose re-running the sealed test for many variants.
- Scheduled now: v100b finishes the r19 60k runs Sun 12/13 ~12:00-14:30 (+ evals ~1 h). After that NOTHING is queued. Card lease to ~12/21.
  Two workers share the card: one 20k run ~5 h 19 min (12k ~3 h 10), + ~1 h automatic dev eval. Results must be in by Fri 12/18 evening for the slides
  -> about 4.5 days x 2 workers ~ 35-40 runs of 20k.
- Four teammates' V100 32 GB cards run units 1-12 (r20/r21) this weekend; whether they can run more after Mon 12/14 is not known (ask the owner).
- v100b /root is 95 % full (15 GB free); per-run size must be checked; deleting needs owner OK.
- Known weaknesses: OSD much lower than the paper (46 % of masks on room background; depth filter post-hoc helps), stacked objects still merge,
  OCID-dev ~89 vs paper ~92 (paper trains on UOAIS-Sim, 39 GB, Google Drive download failed on quota; we train on TOD).
  Teammates' failure labels of 60 merged pairs arrive 12/16.

## Questions
1. Propose 4-6 NEW changes not yet tried (check DAF_LOG for what exists: LOCAL / LD / DHEAD / BLOCAL / LRGB / LDepthRes / copy-paste / Fused / schedules /
   RGB / DEPTH / NODS ablations). Each: motivation tied to a known failure, what file/function changes, code effort, risk, expected effect. Rank them.
   Consider at least: depth augmentation (noise, holes) for sim-to-real; a loss aimed at merges (boundary / separation); test-time augmentation (flip) without
   retraining; background filtering learned or rule-based; a different backbone size only if cheap.
2. A run plan for Sun 12/13 15:00 -> Fri 12/18 18:00 on v100b: exact runs (name, base, seed, iterations), order, seeds needed per claim
   (2 seeds to screen, 4 to claim?), and which no-training evaluations (TTA, post-processing) to run on existing checkpoints.
3. A reading rule to pre-register in DAF_LOG before any result.
4. Which results would earn a slide, and how to fit them into the 15-minute talk without pushing out the main story.

Answer: one-line conclusion, ranked table, exact run list, code specs with a CPU test each, reading rule, "Claude must verify", risks. Under 1,000 words.
