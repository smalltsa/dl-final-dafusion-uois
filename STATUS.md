# STATUS — snapshot 2026-12-11 16:30 (Taipei)

Update this file whenever the state changes. Numbers: `RESULTS.md` (80 runs). Queue files in `uois/queue/` are snapshots of the live ones.

## Now

- **Final model chosen: LDResCP** (R15 rule, applied 12/09 16:50). It does not change any more.
- **R15 sealed panel: DONE** 12/10 15:29, 15/15 cells valid on the first try, integrity check passed. The scores are with the owner and are
  **not in this repo** until the owner decides.
- The r17 exploratory runs (dev only) are running; seven r18 runs follow (below). Copy-paste now has all 16 same-seed pairs, the 12k comparison has 3 seeds.

## r19: 60k-iteration control (queued 12/11, starts after r18)

Does LDResCP's lead over A survive 3x training? w1: A60k_s11 -> LDResCP60k_s22, w2: LDResCP60k_s11 -> A60k_s22, ~16 h each, expected end ~Sun 12/13 13:00 + evals.
Latest training start is now **Sun 12/13 06:00** (this replaces the Sat 16:30 below). The reading rule was fixed before any result: `DAF_LOG.md` r19.
A classmate may train the same pair at s33 / s44 on their own V100 (package handed out by the owner); evaluation stays on this card.
Plan and the comparison with UCN / MSMFormer on the same dev images: `notes/codex_r19_long_training_1211.md`.

## GPU card (PAIRLab V100 32 GB, "v100b"; available to ~12/21)

Two training workers share the card, ~5 h 19 min per 20k run (~3 h 10 for 12k), then automatic dev evaluation (~1 h).

| worker | running now | waiting, r17 | waiting, r18 |
|---|---|---|---|
| w1 (`queue/runs_v100b.txt`) | FusedResCP_s11 (~02:00) | FusedResCP_s22 (~07:20), LDResCP12k_s11 (~10:30) | LDRes12k_s22 (~13:40), ACP_s33 (~19:00), ACP_s44 (~Sat 00:20), LDResCP12k_s22 (~03:30) |
| w2 (`queue/runs_v100b_w2.txt`) | FusedResCP_s33 (~03:05) | FusedResCP_s44 (~08:25), LDResCP12k_s33 (~11:40) | ACP_s11 (~17:00), ACP_s22 (~22:20), LDResCP12k_s44 (~Sat 01:30) |

Times = expected end of training, Fri 12/11 unless marked; the last dev evaluation ends ~Sat 06:00. All of these are exploratory, dev only.
**ACP = baseline A + copy-paste** (new in r18): does copy-paste also help the original architecture? 4 seeds.
Latest training start: **Sat 12/12 16:30** (`queue/train_cutoff.txt`); after that no more training for the report.
Drop order if late or disk < 10 GB: LDResCP12k_s44, LDResCP12k_s22, then ACP_s44, ACP_s22.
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

- Report + slides (presentation ~12/21-22): attempt history from `DAF_LOG.md`, dev tables from `RESULTS.md`, the one-seed sealed panel.
  Owner and file locations to be agreed by the team.
