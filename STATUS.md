# STATUS — snapshot 2026-12-10 11:30 (Taipei)

Update this file whenever the state changes. Numbers: `RESULTS.md` (75 runs). Queue files in `uois/queue/` are snapshots of the live ones.

## Now

- **Final model chosen: LDResCP** (R15 rule, applied 12/09 16:50). It does not change any more.
- **R15 sealed panel: approved by the owner, waiting to start** (not started at this snapshot). It starts by itself once the last dev
  evaluations are done (~13:00) and needs ~3.5-4 h. Nobody opens sealed scores before the runner writes SEALED_DONE or SEALED_PARTIAL.
- All r15 / r16 trainings are finished. Dev evaluation of the last two (LDepthResCP_s11, LCP_s33) is running.
- Nine exploratory r17 runs are on hold and continue after the panel.

## GPU card (PAIRLab V100 32 GB, "v100b"; available to ~12/21)

Two training workers share the card, ~5 h 19 min per 20k run (~3 h 10 for 12k), then automatic dev evaluation (~1 h).
In the live queue files the waiting lines carry the prefix `#SEALHOLD ` until the panel ends; the snapshots here show them without it.

| worker | waiting (in order, r17, exploratory, dev only) |
|---|---|
| w1 (`queue/runs_v100b.txt`) | LCP_s11, FusedResCP_s11, FusedResCP_s22, LDResCP12k_s11 |
| w2 (`queue/runs_v100b_w2.txt`) | LDRes12k_s11, LDRes12k_s44, FusedResCP_s33, FusedResCP_s44, LDResCP12k_s33 |

Expected end ~Fri 12/11 13:30 + dev evaluation. Latest training start: **Fri 12/11 12:00** (`queue/train_cutoff.txt`).
Drop order if late or disk < 10 GB: LDResCP12k_s33, LDResCP12k_s11, LDRes12k_s44, FusedResCP_s44 + _s22.
Plan: `notes/codex_r17_schedule_1210.md`, pre-registered in `DAF_LOG.md`.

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

These came after the R15 rule was applied, so they do not change the winner or its seats.

## R15 sealed panel (one shot)

- Runner `uois/scripts/sealed_r15.sh`, fixed report `uois/scripts/sealed_r15_report.py`. The go, the tests and the review decisions are in
  `DAF_LOG.md`, written before any R15 sealed inference.
- Seats, all s44: LDResCP (winner), LDCP, LDRes (`model_0014999`), LDepthResCP, and LD as a late reference outside the pre-registered panel.
  The others use `model_final`. Sets in order: OCID-sealed (1,642 images) -> OSD (111) -> TOD-test-300 (2,100). 15 cells.
- All data, checkpoint, evaluator and metric digests are pinned; any mismatch stops the run before inference.
- Afterwards: check that each merge folder is newer than its own predictions and that no two seats share a summary, then run the report.
  Report everything whatever the direction: OCID-sealed first, with paired differences. The panel is **one training seed**.
- Sealed results are not committed to this repo before the owner decides.
- The earlier frozen panel (12/05, B / LOCAL / C ...) stays closed.

## Open TODOs

- Report + slides (presentation ~12/21-22): attempt history from `DAF_LOG.md`, dev tables from `RESULTS.md`, the one-seed sealed panel.
  Owner and file locations to be agreed by the team.
