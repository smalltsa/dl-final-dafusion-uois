# STATUS — snapshot 2026-12-17 16:00 (Taipei)

Update this file whenever the state changes. Numbers: `RESULTS.md` (155 runs, 48 variants). Queue files in `uois/queue/` are snapshots of the live ones.

## Now

- **Final model for the talk: LDResCP12k** (LDResCP recipe, 12k instead of 20k iterations). Owner decision of 12/14, `notes/r24_final_model_rule_1214.md`
  (amendment 1). It is an exploratory re-selection on OCID-dev: the 12k dev results were already known when the r24 rule was written (disclosed there).
  **LDResCP (20k) stays the original pre-registered R15 winner** and keeps its sealed panel.
- **Presentation: Mon 12/21**, 15 min + 5 min Q&A. First rehearsal Fri 12/18.
- Running: **r30 = fresh seeds s55 / s66 / s77 / s88 of LDResCP12k and A12k** (dev only, started 12/17 15:10, expected Fri 12/18 morning). Reading rule written
  before the runs: the fresh-seed mean is quoted next to the s11-s44 pair whatever the direction (`DAF_LOG.md` r30). No new experiments for the talk after r30.
- r23 is cut short: the lines that had not started are marked `#DROPPED_R30`. LD_s77 / LD_s88 are trained, OCID-dev scores pending.
- **Latest training start on the card: Fri 12/18 12:00** (`queue/train_cutoff.txt`).
- Sealed: the one-shot evaluation of LDResCP12k_s44 (r24) is done. Sealed scores are not in this repo.

## Read on 12/17 (OCID-dev, details in `DAF_LOG.md`)

| question | seeds | result (OF / BF / merge) |
|---|---|---|
| r26: LDResCP12k vs A12k, same schedule | 4 | 89.56 / 85.08 / 11.51 vs 81.61 / 71.97 / 22.74; merge lower 4/4. Rule (a) holds |
| r26: A12k vs A | 4 | merge -3.00 (lower 3/4), about the same gain as LDResCP12k vs LDResCP (-3.09): the shorter schedule is not specific to our changes |
| r23: LDResCP on fresh seeds s55-s88 | 4 | merge mean 16.2 vs 14.6 on s11-s44; all 8 seeds (13.2-16.6) below all 6 seeds of A (21.6-29.5) |
| r29: Swin-S backbone, SLDResCP12k vs SA12k | 2 | 89.09 / 84.75 / 13.36 vs 83.14 / 74.36 / 22.00; merge lower 2/2. Swin-S alone adds little to the baseline |
| r25 Q2: UOAIS-Sim training, ULDResCP vs UA | 2 | 88.04 / 83.62 / 6.09 vs 81.36 / 75.91 / 7.85; merge lower 2/2 |
| failure cases: 60 random merged pairs of LDResCP_s11 | 1 | labelled by Claude and GPT, both agree: stacked 24, no depth edge 17, small or hidden 9, no visible cue 19 |

## Results since 12/12 (OCID-dev, same-seed differences, percentage points)

| comparison | seeds | ΔOF | ΔBF | Δmerge | means (OF / BF / merge) |
|---|---|---|---|---|---|
| LDResCP12k − LDResCP (12k vs 20k) | 4 | +0.36 (up 3/4) | +0.05 (up 2/4) | -3.09 (lower 4/4) | 89.56 / 85.08 / 11.51 vs 89.19 / 85.03 / 14.60 |
| LDResCP12k − A (final model vs baseline, different schedules) | 4 | +8.79 (up 4/4) | +13.50 (up 4/4) | -14.23 (lower 4/4) | 89.56 / 85.08 / 11.51 vs 80.76 / 71.57 / 25.74 |
| LDResCP − A (both 20k) | 4 | +8.43 (up 4/4) | +13.45 (up 4/4) | -11.14 (lower 4/4) | 89.19 / 85.03 / 14.60 vs 80.76 / 71.57 / 25.74 |
| A60k − A (r19 / r20) | 4 | -0.77 (up 0/4) | -0.18 (up 3/4) | +4.44 (lower 0/4) | 79.99 / 71.40 / 30.18 vs 80.76 / 71.57 / 25.74 |
| LDResCP60k − LDResCP (r19 / r20) | 4 | -2.01 (up 1/4) | -2.26 (up 1/4) | +5.11 (lower 1/4) | 87.18 / 82.77 / 19.71 vs 89.19 / 85.03 / 14.60 |
| LDRes60k − LDRes (r20) | 4 | -0.50 (up 0/4) | -0.56 (up 0/4) | +2.29 (lower 0/4) | 86.94 / 82.64 / 20.92 vs 87.44 / 83.20 / 18.63 |
| ACP60k − ACP (r20) | 4 | +0.82 (up 3/4) | +1.97 (up 4/4) | +1.26 (lower 1/4) | 81.22 / 73.08 / 24.31 vs 80.41 / 71.12 / 23.05 |
| HoleMix − LDResCP (r22) | 4 | -0.25 (up 1/4) | -0.43 (up 0/4) | +0.72 (lower 0/4) | 88.95 / 84.60 / 15.33 vs 89.19 / 85.03 / 14.60 |
| PairSep − LDResCP (r22) | 4 | +0.22 (up 2/4) | +0.30 (up 2/4) | -0.84 (lower 2/4) | 89.41 / 85.33 / 13.76 vs 89.19 / 85.03 / 14.60 |
| ValidGate − LDResCP (r22) | 4 | +0.26 (up 3/4) | +0.18 (up 3/4) | -0.46 (lower 3/4) | 89.45 / 85.21 / 14.14 vs 89.19 / 85.03 / 14.60 |
| UA − A (r25: A trained on UOAIS-Sim) | 2 (s11, s22) | -0.32 (up 1/2) | +3.57 (up 2/2) | -15.44 (lower 2/2) | 81.36 / 75.91 / 7.85 vs 81.69 / 72.35 / 23.29 |

- **Training longer does not close the gap to the paper.** At 60k the baseline does not gain Overlap F on any seed and merges more on every seed; the
  LDResCP recipe also gets worse on 3/4 seeds. Together with the 12k result (merge lower on 4/4), shorter schedules merge less on real images in this
  setup. The baseline gains about as much from the shorter schedule (r26), so the headline gain is quoted at the same schedule (LDResCP12k vs A12k)
  next to the 20k pair, never LDResCP12k vs A (20k) alone (`DAF_LOG.md` r26).
- **r22 (three more changes on LDResCP)**: none lowers merge on all four seeds. HoleMix raises it on 4/4. PairSep and ValidGate are inside the seed
  noise. All three stay in the attempts table with every cell reported.
- **r25 (the paper's training set)**: the baseline trained on UOAIS-Sim reaches the same Overlap F as the TOD baseline (81.36 vs 81.69, higher on one
  seed of two), so the r25 Q1 statement "the training data explains most of the gap to the paper" is **not** supported
  (`notes/r25_uoais_sim_1214.md`). Its low merge rate comes with heavy over-segmentation (12.4 predicted objects per image for 7.7 real ones,
  overseg 3.4-4.1 %, missed 1.0-1.9 %), so it is not a better model. Q2 is in the table above.
- r27 (modality ablation of the final model) and r28 (rank-one weight edit against merging, negative result): exploratory, written up in `DAF_LOG.md`.

## r20 / r21: teammates' cards

Four teammates ran a fixed package on their own V100 32 GB and scored the runs with the same evaluator. All 12 units are merged
(`uois/results/r20_teammates/unitN/`). The returned checkpoints are re-scored on our card; those are the numbers in `RESULTS.md`.
Rules fixed before any result: `DAF_LOG.md` r20, r21.

## r19-pp: the authors' OCID post-processing on our checkpoints (done 12/11 19:13)

OCID-dev, 4-seed means, OF / BF / merge. Our protocol: A 80.77 / 71.58 / 25.74, LDResCP 89.19 / 85.03 / 14.61. Authors' recipe: A 81.73 / 74.01 / 24.13,
LDResCP 89.47 / 86.64 / 14.56. LDResCP leads on every seed under both. Exploratory: the authors tuned that recipe for OCID, so the main tables keep our protocol.

## GPU card (PAIRLab V100 32 GB, "v100b"; available to ~12/21)

Two training workers share the card, ~5 h 19 min per 20k run (~4 h for 12k while sharing), then automatic dev evaluation. The evaluator scores
TOD-val for every finished run first and OCID-dev afterwards, so OCID-dev numbers lag by several hours when many runs finish together.

| worker | running at 16:00 | waiting |
|---|---|---|
| w1 (`queue/runs_v100b.txt`) | LDResCP12k_s55 | A12k_s66, LDResCP12k_s77, A12k_s88 |
| w2 (`queue/runs_v100b_w2.txt`) | A12k_s55 | LDResCP12k_s66, A12k_s77, LDResCP12k_s88 |

Lines that have not started by Fri 12/18 12:00 are dropped by the deadline guard.

## R15 sealed panel (one shot, finished 12/10 15:29)

- Runner `uois/scripts/sealed_r15.sh`, fixed report `uois/scripts/sealed_r15_report.py`. The go, the tests, the review decisions and the
  integrity check are in `DAF_LOG.md` (the go was written before any R15 sealed inference).
- Seats, all s44: LDResCP (winner), LDCP, LDRes (`model_0014999`), LDepthResCP, and LD as a late reference outside the pre-registered panel.
  The others use `model_final`. Sets in order: OCID-sealed (1,642 images) -> OSD (111) -> TOD-test-300 (2,100). 15 cells.
- Report everything whatever the direction: OCID-sealed first, with paired differences. The panel is **one training seed** and has no baseline A.
- No sealed number changes a model, a checkpoint, a threshold or a queue line.
- Sealed results are not committed to this repo before the owner decides.
- The earlier frozen panel (12/05, B / LOCAL / C ...) stays closed.

## r24 sealed evaluation of the final model (one shot, done 12/16)

- One seat: LDResCP12k_s44, `model_final`, once on OCID-sealed, OSD and TOD-test-300 with the R15 evaluator, merge metric and data digests.
- Reported next to LDResCP_s44 (R15) and the post-hoc A_s44, whatever the direction. No retry, no other seed, no switching back.
- The code differs from the 12/10 tree only by four default-off switches; dev parity was checked (`DAF_LOG.md`, r24 sealed prep).

## Open TODOs

- r30 and LD_s77 / LD_s88 OCID-dev scores -> apply the r30 rule, update the slides (seed counts and the same-schedule comparison).
- Rehearsals Fri 12/18 and Sun 12/20, talk Mon 12/21.
