# STATUS — snapshot 2026-12-15 21:00 (Taipei)

Update this file whenever the state changes. Numbers: `RESULTS.md` (128 runs). Queue files in `uois/queue/` are snapshots of the live ones.

## Now

- **Final model for the talk: LDResCP12k** (LDResCP recipe, 12k instead of 20k iterations). Owner decision of 12/14, `notes/r24_final_model_rule_1214.md`
  (amendment 1). It is an exploratory re-selection on OCID-dev: the 12k dev results were already known when the r24 rule was written (disclosed there).
  **LDResCP (20k) stays the original pre-registered R15 winner** and keeps its sealed panel.
- **Presentation: Mon 12/21**, 15 min + 5 min Q&A.
- **Latest training start on the card: Thu 12/17 18:00** (`queue/train_cutoff.txt`). After that only evaluation and the report.
- Running now (both exploratory, dev only): **r26 = A12k** (baseline at the 12k schedule; s11 / s22 / s44 trained, s33 training, OCID-dev scores pending)
  and **r23** (independent seeds s77 / s88 of existing configs, descriptive only, loses its tail to the cutoff).
- Sealed: the one-shot evaluation of LDResCP12k_s44 (r24) has **not** run yet. Runner `uois/scripts/sealed_r24.sh` is prepared and dry-run on dev images;
  it starts only after the owner's go. Sealed scores are not in this repo.

## Results since 12/12 (OCID-dev, same-seed differences, percentage points)

| comparison | seeds | ΔOF | ΔBF | Δmerge | means (OF / BF / merge) |
|---|---|---|---|---|---|
| LDResCP12k − LDResCP (12k vs 20k) | 4 | +0.36 (up 3/4) | +0.05 (up 2/4) | -3.09 (lower 4/4) | 89.56 / 85.08 / 11.51 vs 89.19 / 85.03 / 14.60 |
| LDResCP12k − A (final model vs baseline, different schedules) | 4 | +8.79 (up 4/4) | +13.50 (up 4/4) | -14.23 (lower 4/4) | 89.56 / 85.08 / 11.51 vs 80.76 / 71.57 / 25.74 |
| LDResCP − A (both 20k) | 4 | +8.43 (up 4/4) | +13.45 (up 4/4) | -11.14 (lower 4/4) | 89.19 / 85.03 / 14.60 vs 80.76 / 71.57 / 25.74 |
| A60k − A (r19 / r20) | 4 | -0.77 (up 0/4) | -0.18 (up 3/4) | +4.44 (lower 0/4) | 79.99 / 71.40 / 30.18 vs 80.76 / 71.57 / 25.74 |
| LDResCP60k − LDResCP (r19 / r20) | 4 | -2.01 (up 1/4) | -2.26 (up 1/4) | +5.11 (lower 1/4) | 87.18 / 82.77 / 19.71 vs 89.19 / 85.03 / 14.60 |
| LDRes60k − LDRes (r20) | 3 (s11 pending) | -0.32 (up 0/3) | -0.53 (up 0/3) | +1.59 (lower 0/3) | 86.88 / 82.34 / 20.95 vs 87.20 / 82.87 / 19.36 |
| ACP60k − ACP (r20) | 3 (s11 pending) | +1.53 (up 3/3) | +2.31 (up 3/3) | +1.40 (lower 1/3) | 81.70 / 73.25 / 24.38 vs 80.16 / 70.93 / 22.98 |
| HoleMix − LDResCP (r22) | 4 | -0.25 (up 1/4) | -0.43 (up 0/4) | +0.72 (lower 0/4) | 88.95 / 84.60 / 15.33 vs 89.19 / 85.03 / 14.60 |
| PairSep − LDResCP (r22) | 4 | +0.22 (up 2/4) | +0.30 (up 2/4) | -0.84 (lower 2/4) | 89.41 / 85.33 / 13.76 vs 89.19 / 85.03 / 14.60 |
| ValidGate − LDResCP (r22) | 4 | +0.26 (up 3/4) | +0.18 (up 3/4) | -0.46 (lower 3/4) | 89.45 / 85.21 / 14.14 vs 89.19 / 85.03 / 14.60 |
| UA − A (r25: A trained on UOAIS-Sim) | 2 (s11, s22) | -0.32 (up 1/2) | +3.57 (up 2/2) | -15.44 (lower 2/2) | 81.36 / 75.91 / 7.85 vs 81.69 / 72.35 / 23.29 |

- **Training longer does not close the gap to the paper.** At 60k the baseline does not gain Overlap F on any seed and merges more on every seed; the
  LDResCP recipe also gets worse on 3/4 seeds. Together with the 12k result (merge lower on 4/4), shorter schedules merge less on real images in this
  setup. Whether that is specific to our changes is what r26 (A12k) measures: the headline gain is quoted at the same schedule (LDResCP12k vs A12k)
  next to the 20k pair, never LDResCP12k vs A (20k) alone (`DAF_LOG.md` r26).
- **r22 (three more changes on LDResCP)**: none lowers merge on all four seeds. HoleMix raises it on 4/4. PairSep and ValidGate are inside the seed
  noise. All three stay in the attempts table with every cell reported.
- **r25 (the paper's training set)**: the baseline trained on UOAIS-Sim reaches the same Overlap F as the TOD baseline (81.36 vs 81.69, higher on one
  seed of two), so the r25 Q1 statement "the training data explains most of the gap to the paper" is **not** supported
  (`notes/r25_uoais_sim_1214.md`). Its low merge rate comes with heavy over-segmentation (12.4 predicted objects per image for 7.7 real ones,
  overseg 3.4-4.1 %, missed 1.0-1.9 %), so it is not a better model. ULDResCP (Q2) is trained, OCID-dev scores pending.
- r27 (modality ablation of the final model) and r28 (rank-one weight edit against merging, negative result): exploratory, written up in `DAF_LOG.md`.

## r20 / r21: teammates' cards

Four teammates ran a fixed package on their own V100 32 GB and scored the runs with the same evaluator. Units 1-8 and 10-12 are merged
(`uois/results/r20_teammates/unitN/`); unit 9 is not in yet. The returned checkpoints are re-scored on our card; those are the numbers in `RESULTS.md`.
Rules fixed before any result: `DAF_LOG.md` r20, r21.

## r19-pp: the authors' OCID post-processing on our checkpoints (done 12/11 19:13)

OCID-dev, 4-seed means, OF / BF / merge. Our protocol: A 80.77 / 71.58 / 25.74, LDResCP 89.19 / 85.03 / 14.61. Authors' recipe: A 81.73 / 74.01 / 24.13,
LDResCP 89.47 / 86.64 / 14.56. LDResCP leads on every seed under both. Exploratory: the authors tuned that recipe for OCID, so the main tables keep our protocol.

## GPU card (PAIRLab V100 32 GB, "v100b"; available to ~12/21)

Two training workers share the card, ~5 h 19 min per 20k run (~4 h for 12k while sharing), then automatic dev evaluation. The evaluator scores
TOD-val for every finished run first and OCID-dev afterwards, so OCID-dev numbers lag by several hours when many runs finish together.

| worker | running at 21:00 | waiting |
|---|---|---|
| w1 (`queue/runs_v100b.txt`) | A12k_s33 (started 12/15 18:21) | r23 seed 77: LDepthResCP, LDResCP, LDCP, LDRes, LDepthRes, LD, LOCAL, LCP, FusedResCP, ... |
| w2 (`queue/runs_v100b_w2.txt`) | LDepthResCP_s88 (started 12/15 19:19) | r23 seed 88, same order from LDResCP |

Lines that have not started by Thu 12/17 18:00 are dropped by the deadline guard.

## R15 sealed panel (one shot, finished 12/10 15:29)

- Runner `uois/scripts/sealed_r15.sh`, fixed report `uois/scripts/sealed_r15_report.py`. The go, the tests, the review decisions and the
  integrity check are in `DAF_LOG.md` (the go was written before any R15 sealed inference).
- Seats, all s44: LDResCP (winner), LDCP, LDRes (`model_0014999`), LDepthResCP, and LD as a late reference outside the pre-registered panel.
  The others use `model_final`. Sets in order: OCID-sealed (1,642 images) -> OSD (111) -> TOD-test-300 (2,100). 15 cells.
- Report everything whatever the direction: OCID-sealed first, with paired differences. The panel is **one training seed** and has no baseline A.
- No sealed number changes a model, a checkpoint, a threshold or a queue line.
- Sealed results are not committed to this repo before the owner decides.
- The earlier frozen panel (12/05, B / LOCAL / C ...) stays closed.

## r24 sealed evaluation of the final model (prepared, not run)

- One seat: LDResCP12k_s44, `model_final`, once on OCID-sealed, OSD and TOD-test-300 with the R15 evaluator, merge metric and data digests.
- Reported next to LDResCP_s44 (R15) and the post-hoc A_s44, whatever the direction. No retry, no other seed, no switching back.
- The code differs from the 12/10 tree only by four default-off switches; dev parity was checked (`DAF_LOG.md`, r24 sealed prep).

## Open TODOs

- A12k OCID-dev results -> apply the r26 reading rule, add the same-schedule comparison to the slides.
- Owner's go for the r24 sealed evaluation (the runner gives up on Fri 12/18 14:00).
- Slides: failure-reason statistics (two raters, 60 pairs), sealed slide for the 12k model, attempts table with the r22 / r25 / r26 rows.
- Unit 9 from the teammates; `LDRes60k_s11` and `ACP60k_s11` OCID-dev scores (waiting in the evaluator).
