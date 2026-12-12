# STATUS — snapshot 2026-12-12 08:00 (Taipei)

Update this file whenever the state changes. Numbers: `RESULTS.md` (93 runs). Queue files in `uois/queue/` are snapshots of the live ones.

## Now

- **Final model chosen: LDResCP** (R15 rule, applied 12/09 16:50). It does not change any more.
- **R15 sealed panel: DONE** 12/10 15:29, 15/15 cells valid on the first try, integrity check passed. The scores are with the owner and are
  **not in this repo** until the owner decides.
- **Presentation: Mon 12/21**, 15 min + 5 min Q&A.
- r17 and r18 are finished (last dev result 12/12 07:07, results below). Both workers now run the 60k runs (r19). All exploratory, dev only.

## r18 results (finished 12/12 07:07; OCID-dev, 4 seeds, same-seed differences)

| comparison | ΔOF | ΔBF | Δmerge | 4-seed means (OF / BF / merge) |
|---|---|---|---|---|
| ACP − A (copy-paste on the baseline) | -0.36 (up 1/4) | -0.46 (up 1/4) | -2.69 (lower 3/4) | 80.41 / 71.12 / 23.05 vs 80.76 / 71.57 / 25.74 |
| LCP − LOCAL (copy-paste with local fusion, for comparison) | +1.44 (up 4/4) | +2.53 (up 4/4) | -4.59 (lower 4/4) | 86.21 / 81.11 / 19.32 vs 84.77 / 78.58 / 23.91 |
| LDResCP12k − LDResCP (12k instead of 20k iterations) | +0.36 (up 3/4) | +0.05 (up 2/4) | -3.09 (lower 4/4) | 89.56 / 85.08 / 11.51 vs 89.19 / 85.03 / 14.60 |

- r18 rule (`notes/codex_r18_schedule_1211.md`, point 4): ACP did **not** raise OF/BF and lower merge on all four seeds, so the copy-paste
  finding is **not** extended to baseline A. On A, copy-paste lowers merging on 3/4 seeds but OF/BF go down on 3/4.
  The 16/16 claim stays for the four local-fusion variants. Wording for the talk: copy-paste helps together with the new fusion.
- The 12k schedule merges less on every seed, OF/BF are mixed and TOD-val OF is lower on all four (mean -0.73). Exploratory: the final model stays the 20k LDResCP chosen by R15.

## r20 / r21: teammates' cards (Sat 12/12 to Mon 12/14)

Four teammates run a fixed package on their own V100 32 GB and score their runs with the same evaluator on TOD-val / OCID-dev. Rules fixed before any result: `DAF_LOG.md` r20, r21.
Goal: scores by Mon 12/14 08:00. Each unit is reported on its own branch `r20-unitN` (`uois/results/r20_teammates/unitN/`), then a PR.

| card | units in order |
|---|---|
| 1 | 1: A60k_s33, LDResCP60k_s33 -> 3: ACP60k_s33, LDRes60k_s33 |
| 2 | 2: A60k_s44, LDResCP60k_s44 -> 6: ACP60k_s44, LDRes60k_s44 |
| 3 | 4: ACP60k_s11, LDRes60k_s11 -> 7: RGB_s33, DEPTH_s33 -> 8: RGB_s22, NODS_s22 -> (9: A_s55, LDResCP_s55) |
| 4 | 5: ACP60k_s22, LDRes60k_s22 -> 10: RGB_s44, DEPTH_s44 -> 11: NODS_s33, NODS_s44 -> (12: A_s66, LDResCP_s66) |

## r19-pp: the authors' OCID post-processing on our checkpoints (done 12/11 19:13)

OCID-dev, 4-seed means, OF / BF / merge. Our protocol: A 80.77 / 71.58 / 25.74, LDResCP 89.19 / 85.03 / 14.61. Authors' recipe: A 81.73 / 74.01 / 24.13,
LDResCP 89.47 / 86.64 / 14.56. LDResCP leads on every seed under both. Exploratory: the authors tuned that recipe for OCID, so the main tables keep our protocol.

## r19: 60k-iteration control (queued 12/11, starts after r18)

Does LDResCP's lead over A survive 3x training? w1: A60k_s11 -> LDResCP60k_s22, w2: LDResCP60k_s11 -> A60k_s22, ~16 h each, expected end ~Sun 12/13 afternoon + evals (~1 h).
Latest training start is now **Sun 12/13 06:00** (this replaces the Sat 16:30 below). The reading rule was fixed before any result: `DAF_LOG.md` r19.
Seeds 33 / 44 come from teammates (r20 above).
Plan and the comparison with UCN / MSMFormer on the same dev images: `notes/codex_r19_long_training_1211.md`.

## GPU card (PAIRLab V100 32 GB, "v100b"; available to ~12/21)

Two training workers share the card, ~5 h 19 min per 20k run (~3 h 10 for 12k), then automatic dev evaluation (~1 h).

| worker | running now | waiting |
|---|---|---|
| w1 (`queue/runs_v100b.txt`) | A60k_s11 (started 12/12 06:03, ~Sat 22:40) | LDResCP60k_s22 |
| w2 (`queue/runs_v100b_w2.txt`) | LDResCP60k_s11 (started 12/12 03:49, ~Sat 20:00) | A60k_s22 |

Two 60k runs share the card, so each takes ~16-19 h. Latest training start on this card: **Sun 12/13 06:00** (`queue/train_cutoff.txt`).
Plans: `notes/codex_r17_schedule_1210.md`, `notes/codex_r18_schedule_1211.md`, both pre-registered in `DAF_LOG.md`.

## New dev results since 12/09 (OCID-dev OF / BF / merge, same-seed difference to the parent in brackets)

| run | OF | BF | merge | parent |
|---|---|---|---|---|
| LDResCP_s22 | 88.15 | 83.41 | 16.61 | LDRes (+1.13 / +1.06 / -3.33) |
| LDRes_s22 | 87.02 | 82.35 | 19.94 | LD (+0.51 / +1.43 / -1.12) |
| LDepthResCP_s22 | 88.10 | 83.96 | 16.95 | LDepthRes (+0.06 / +0.26 / -0.36) |
| LDepthResCP_s33 | 88.87 | 84.52 | 16.13 | LDepthRes (+1.32 / +1.55 / -3.28) |
| LDepthResCP_s44 | 89.81 | 86.11 | 12.76 | LDepthRes (+1.77 / +2.45 / -4.99) |
| LCP_s44 | 86.61 | 81.22 | 18.74 | LOCAL (+2.01 / +2.89 / -6.13) |
| LDRes12k_s33 | 87.70 | 83.15 | 15.16 | LDRes (+0.17 / -0.18 / -3.12) |
| LDRes12k_s11 | 89.63 | 85.22 | 13.05 | LDRes (+1.46 / +1.03 / -3.41) |
| LDRes12k_s44 | 86.52 | 81.50 | 19.50 | LDRes (-0.53 / -1.43 / -0.34) |
| LDepthResCP_s11 (`model_0014999`) | 89.03 | 84.39 | 14.51 | LDepthRes (+1.17 / +0.65 / -3.12) |
| LCP_s11 | 86.35 | 81.34 | 19.12 | LOCAL (+0.43 / +1.55 / -2.53) |
| LCP_s33 | 85.66 | 80.77 | 20.55 | LOCAL (+2.33 / +4.08 / -6.86) |
| LDRes12k_s22 | 87.82 | 82.73 | 16.57 | LDRes (+0.79 / +0.39 / -3.37) |
| FusedResCP_s11 | 88.07 | 83.22 | 16.80 | LDResCP (-0.89 / -1.62 / +1.37) |
| FusedResCP_s22 | 87.86 | 83.08 | 17.06 | LDResCP (-0.30 / -0.33 / +0.46) |
| FusedResCP_s33 | 89.32 | 85.34 | 13.39 | LDResCP (-0.44 / -0.60 / +0.23) |
| FusedResCP_s44 | 90.34 | 86.33 | 12.93 | LDResCP (+0.43 / +0.41 / -0.29) |
| LDResCP12k_s11 | 88.47 | 83.76 | 14.30 | LDResCP (-0.49 / -1.08 / -1.12) |
| LDResCP12k_s33 | 89.79 | 84.68 | 9.86 | LDResCP (+0.04 / -1.26 / -3.29) |
| ACP_s11 (`model_0014999`) | 81.14 | 71.66 | 23.27 | A (-1.02 / -1.23 / +1.66) |
| ACP_s22 | 80.35 | 71.65 | 20.95 | A (-0.87 / -0.15 / -4.02) |
| ACP_s33 | 80.06 | 70.36 | 25.29 | A (+0.72 / +0.08 / -4.25) |
| ACP_s44 | 80.08 | 70.78 | 22.70 | A (-0.27 / -0.55 / -4.13) |
| LDResCP12k_s22 | 89.13 | 84.98 | 13.03 | LDResCP (+0.98 / +1.57 / -3.58) |
| LDResCP12k_s44 | 90.83 | 86.90 | 8.86 | LDResCP (+0.93 / +0.97 / -4.36) |

These came after the R15 rule was applied, so they do not change the winner or its seats.

## R15 sealed panel (one shot, finished 12/10 15:29)

- Runner `uois/scripts/sealed_r15.sh`, fixed report `uois/scripts/sealed_r15_report.py`. The go, the tests, the review decisions and the
  integrity check are in `DAF_LOG.md` (the go was written before any R15 sealed inference).
- Seats, all s44: LDResCP (winner), LDCP, LDRes (`model_0014999`), LDepthResCP, and LD as a late reference outside the pre-registered panel.
  The others use `model_final`. Sets in order: OCID-sealed (1,642 images) -> OSD (111) -> TOD-test-300 (2,100). 15 cells.
- Report everything whatever the direction: OCID-sealed first, with paired differences. The panel is **one training seed** and has no baseline A.
- No sealed number changes a model, a checkpoint, a threshold or a queue line.
- Sealed results are not committed to this repo before the owner decides.
- The earlier frozen panel (12/05, B / LOCAL / C ...) stays closed.

## Open TODOs

- Report + slides (presentation Mon 12/21): attempt history from `DAF_LOG.md`, dev tables from `RESULTS.md`, the one-seed sealed panel.
  Owner and file locations to be agreed by the team.
