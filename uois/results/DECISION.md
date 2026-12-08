# DL final — automatic decisions (rules R5), updated 12/07 19:40

Δ = candidate − direct parent, same seed, percentage points, selected checkpoint (chosen on TOD-val). TOD-val = 2,100 views / 300 scenes; OCID-dev = 748 images / 28 scene groups / 5,251 adjacent pairs (d = 2). CI = scene-group paired bootstrap (4,000 draws), sampling error only, not seed variation; reported, not a threshold. List M = merge seat candidates, F = boundary seat candidates.

## seed 11 screen

| candidate | parent | TOD Δmerge | TOD ΔBF | TOD ΔOF | TOD guard | OCID Δmerge [95% CI] | OCID ΔBF | OCID ΔOF | OCID ΔRecall | OCID Δmissed | OCID Δoverseg | OCID guard | OCID parent-merged → split / lost; new merges | list | OCID OF / merge (cand vs parent) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CGEO | C | -0.33 | -0.09 | -0.07 | pass | -0.51 [-2.52, +1.67] | +1.00 | +0.75 | +0.28 | +0.25 | -0.18 | pass | 182 / 16; 171 | — | 81.13 / 24.91 vs 80.38 / 25.42 |
| LOCAL | A | -0.62 | +1.53 | +0.72 | pass | +0.04 [-2.55, +2.70] | +6.89 | +3.77 | +2.02 | -0.81 | -1.62 | pass | 237 / 7; 246 | — | 85.93 / 21.65 vs 82.16 / 21.61 |
| GPRIOR | A | +0.39 | +0.25 | +0.22 | pass | +3.18 [+1.19, +5.51] | -1.72 | -1.15 | -1.43 | +0.14 | -0.25 | FAIL | 94 / 12; 273 | fails guard | 81.00 / 24.80 vs 82.16 / 21.61 |
| RGB | A | +0.24 | +0.07 | -0.17 | pass | +3.87 [+2.04, +5.83] | -1.27 | -1.44 | -1.37 | +0.58 | -0.36 | FAIL | 73 / 16; 292 | fails guard | 80.72 / 25.48 vs 82.16 / 21.61 |
| BNEAR | B | -0.11 | -0.26 | -0.07 | pass | +2.99 [+0.24, +4.96] | +0.57 | -0.25 | -0.78 | +0.11 | -0.45 | pass | 92 / 30; 279 | — | 80.70 / 26.60 vs 80.95 / 23.61 |
| DHEAD | B | -0.75 | -0.32 | -0.04 | pass | -1.69 [-3.93, +0.02] | +3.76 | +2.11 | +1.96 | -0.11 | -0.74 | pass | 205 / 25; 141 | MF | 83.06 / 21.92 vs 80.95 / 23.61 |
| HOLE | A | +0.42 | +0.09 | +0.06 | pass | +3.71 [+1.90, +5.48] | -1.77 | -1.61 | -1.71 | +0.29 | +0.16 | FAIL | 81 / 14; 290 | fails guard | 80.54 / 25.33 vs 82.16 / 21.61 |
| NODS | A | +0.07 | +0.16 | +0.06 | pass | +1.96 [-0.02, +3.98] | -1.14 | -1.39 | -1.42 | +0.25 | -0.76 | FAIL | 132 / 9; 244 | fails guard | 80.77 / 23.58 vs 82.16 / 21.61 |
| DEPTH | A | +3.10 | -3.37 | -1.39 | FAIL | +1.81 [-3.40, +8.29] | +8.01 | +4.46 | +3.08 | -0.85 | -1.48 | pass | 440 / 2; 537 | fails guard | 86.62 / 23.42 vs 82.16 / 21.61 |
| L2 | C | -0.47 | -0.28 | -0.20 | pass | -1.81 [-4.38, +0.56] | +1.01 | +1.20 | +0.87 | +0.47 | +0.14 | pass | 195 / 45; 145 | MF | 81.58 / 23.61 vs 80.38 / 25.42 |
| IMP90 | A | +0.26 | +0.39 | +0.19 | pass | +4.55 [+2.70, +6.83] | -2.54 | -2.34 | -2.19 | +0.38 | -0.59 | FAIL | 58 / 14; 311 | fails guard | 79.82 / 26.17 vs 82.16 / 21.61 |
| DROPD | A | -0.42 | +0.02 | -0.04 | pass | -1.07 [-3.90, +1.08] | +0.47 | +0.74 | -0.16 | +0.29 | +0.27 | pass | 193 / 31; 168 | M | 82.89 / 20.55 vs 82.16 / 21.61 |
| B | A | +0.07 | +0.37 | +0.13 | pass | +2.00 [+0.32, +3.89] | -1.71 | -1.20 | -1.60 | +0.40 | -0.41 | FAIL | 90 / 21; 216 | fails guard | 80.95 / 23.61 vs 82.16 / 21.61 |
| C | B | +0.16 | -0.21 | -0.03 | pass | +1.81 [+0.35, +3.24] | -0.32 | -0.57 | -0.15 | -0.14 | -0.11 | pass | 105 / 17; 217 | — | 80.38 / 25.42 vs 80.95 / 23.61 |

Current R5 seats if decided now: seat 1 = L2 (MERGE), seat 2 = DHEAD (BF). R4 (TOD-val only) would pick: LOCAL / —.

### all evaluated s11 runs vs A_s11 (information only; seats use the direct-parent table above)

A run whose parent is B or C can beat its parent and still be worse than A; then the report says it improves its parent, not that it beats the original DA-Fusion (Codex r5).

| run | ckpt | TOD OF | TOD BF | TOD merge | OCID OF | OCID BF | OCID merge | OCID missed | vs A: TOD ΔOF | TOD Δmerge | OCID ΔOF | OCID ΔBF | OCID Δmerge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_s11 | final | 96.61 | 92.79 | 3.52 | 82.16 | 72.89 | 21.61 | 1.22 | — | — | — | — | — |
| CGEO_s11 | final | 96.65 | 92.85 | 3.42 | 81.13 | 71.87 | 24.91 | 1.73 | +0.04 | -0.10 | -1.03 | -1.02 | +3.29 |
| LOCAL_s11 | final | 97.33 | 94.32 | 2.90 | 85.93 | 79.79 | 21.65 | 0.41 | +0.72 | -0.62 | +3.77 | +6.89 | +0.04 |
| GPRIOR_s11 | final | 96.83 | 93.04 | 3.91 | 81.00 | 71.17 | 24.80 | 1.37 | +0.22 | +0.39 | -1.15 | -1.72 | +3.18 |
| RGB_s11 | final | 96.44 | 92.86 | 3.77 | 80.72 | 71.62 | 25.48 | 1.80 | -0.17 | +0.24 | -1.44 | -1.27 | +3.87 |
| BNEAR_s11 | final | 96.68 | 92.89 | 3.47 | 80.70 | 71.76 | 26.60 | 1.73 | +0.07 | -0.05 | -1.46 | -1.14 | +4.99 |
| DHEAD_s11 | final | 96.70 | 92.83 | 2.84 | 83.06 | 74.94 | 21.92 | 1.51 | +0.09 | -0.68 | +0.90 | +2.05 | +0.30 |
| HOLE_s11 | final | 96.67 | 92.88 | 3.95 | 80.54 | 71.12 | 25.33 | 1.51 | +0.06 | +0.42 | -1.61 | -1.77 | +3.71 |
| NODS_s11 | final | 96.67 | 92.95 | 3.59 | 80.77 | 71.75 | 23.58 | 1.48 | +0.06 | +0.07 | -1.39 | -1.14 | +1.96 |
| DEPTH_s11 | final | 95.22 | 89.42 | 6.62 | 86.62 | 80.91 | 23.42 | 0.38 | -1.39 | +3.10 | +4.46 | +8.01 | +1.81 |
| L2_s11 | final | 96.51 | 92.66 | 3.28 | 81.58 | 71.88 | 23.61 | 1.94 | -0.10 | -0.24 | -0.58 | -1.01 | +2.00 |
| IMP90_s11 | final | 96.80 | 93.18 | 3.78 | 79.82 | 70.36 | 26.17 | 1.60 | +0.19 | +0.26 | -2.34 | -2.54 | +4.55 |
| DROPD_s11 | final | 96.57 | 92.80 | 3.10 | 82.89 | 73.36 | 20.55 | 1.51 | -0.04 | -0.42 | +0.74 | +0.47 | -1.07 |
| B_s11 | final | 96.74 | 93.16 | 3.59 | 80.95 | 71.19 | 23.61 | 1.62 | +0.13 | +0.07 | -1.20 | -1.71 | +2.00 |
| C_s11 | final | 96.72 | 92.94 | 3.75 | 80.38 | 70.87 | 25.42 | 1.48 | +0.11 | +0.23 | -1.78 | -2.02 | +3.81 |

## stage1

```
{
 "time": "12/04 13:46",
 "rules": "R5",
 "complete": true,
 "seat1": {
  "cand": "L2",
  "parent": "C",
  "metric": "MERGE",
  "dataset": "ocid_dev",
  "ocid_dmerge": -1.81,
  "ocid_dBF": 1.01,
  "split_lost_new": [
   195,
   45,
   145
  ]
 },
 "seat2": {
  "cand": "DHEAD",
  "parent": "B",
  "metric": "BF",
  "dataset": "ocid_dev",
  "ocid_dmerge": -1.69,
  "ocid_dBF": 3.76,
  "split_lost_new": [
   205,
   25,
   141
  ]
 },
 "r4_would_pick": [
  "LOCAL",
  null
 ],
 "missing": [],
 "queued": [
  "DHEAD_s22"
 ],
 "already_listed": [
  "L2_s22",
  "C_s22",
  "B_s22"
 ]
}
```

## stage2

```
{
 "time": "12/05 00:01",
 "metric": "MERGE",
 "dataset": "ocid_dev",
 "s22": {
  "ocid_dmerge": 1.24,
  "ocid_dBF": -0.47,
  "split_lost_new": [
   147,
   27,
   239
  ]
 },
 "same_direction": false,
 "guardrails_s22": true,
 "train_and_backup_eta": "12/05 07:22",
 "placement": [
  "v100b",
  "old"
 ],
 "queued": [],
 "note": "no s33: direction flipped; report as is"
}
```

## exploratory runs (fillers: NOT finalists, not counted as seats)

status: disabled (r9 12/05): static queues to Mon 12/07 12:00 were written by hand from Codex r9; the decider writes no queue lines

- LOCAL_s22 on old — exploratory LOCAL vs A, queued before stage 1 after LOCAL_s11 was seen (Codex r7 one-off exception to r5b) (released 12/03 22:43)

## pre-queued exploratory runs (R8, Codex r8: the laptop running this decider sleeps)

Written 12/03 23:06 below '# FALLBACK' so idle cards keep training while the laptop sleeps; NOT finalists. Seat runs go above '# FALLBACK' and start first on that card once its current run ends. Runs not started by the per-card latest start time are removed by deadline_guard.sh. Pending s11 when written: DHEAD-B, NODS-A, DEPTH-A, IMP90-A, DROPD-A.

- **v100b**: L2_s22 (DONE) → B_s22 (DONE) → LOCAL_s33 (DONE) → C_s33 (DONE) → C_s44 (DONE) → C_s55 (removed) → C_s66 (removed)
- **old**: C_s22 (DONE) → A_s33 (DONE) → B_s33 (DONE) → B_s44 (waiting) → B_s55 (removed) → B_s66 (removed)

## cards

- **v100b**: running — (≈0.0 h left), waiting —, failures none
- **old**: running — (≈0.0 h left), waiting —, failures none

## r9 static schedule to Mon 12/07 12:00 (Codex r9, written 12/05 by hand)

User extended the GPU deadline to Mon 12/07 12:00 (12/05 00:15). Codex r9 (session scratchpad codex_r9/out/codex.md) planned a STATIC queue per card, run by the cards alone (the laptop decider sleeps and SSH is bursty): seat-2 s33 (DHEAD_s33 / B_s33) first, then fresh s44/s55 pairs for LOCAL−A and DHEAD−B, C_s44 (course loss vs B on the sealed panel), DROPD_s22, and the exploratory combinations BLOCAL (B + local fusion) and LD (B + local fusion + depth_res2 boundary source) on s33/s44/s55 — designed AFTER seeing OCID-dev results, label as exploratory. Retired: C_s55, C_s66, B_s66 (and B_s44 moved to v100b). Sealed panel frozen now = s44 of A, B, C, LOCAL, DHEAD, LD (TOD-val checkpoint selector), evaluated once on OCID sealed + TOD-test + OSD. Guards: latest start v100b Sun 12/06 20:45, old 20:15 (8 h reserved for the sealed batch). The decider no longer writes queues (QUEUE_WRITES=False).

- **v100b** (latest start 12/06 20:45): DHEAD_s33 (DONE) → B_s44 (DONE) → LOCAL_s44 (DONE) → BLOCAL_s44 (DONE) → C_s44 (DONE) → DHEAD_s55 (removed) → A_s55 (removed) → LD_s33 (DONE) → BLOCAL_s55 (removed)
- **old** (latest start 12/06 20:15): B_s33 (DONE) → DHEAD_s44 (DONE) → A_s44 (DONE) → LD_s44 (DONE) → DROPD_s22 (removed) → B_s55 (removed) → LOCAL_s55 (removed) → BLOCAL_s33 (waiting) → LD_s55 (removed)

## Pre-registered reading of A_s22 (Codex r6, locked 12/03 07:56 Taipei, before any A_s22 result existed)

A_s22 was moved up on the old V100 (right after HOLE_s11) at 12/03 07:56 so the baseline's second seed is known around
12/03 16:40 instead of 12/04 07:30. How its result is used was fixed before it ran:

- For OCID-dev merge, OF and BF compute d_m = |A_s22,m − A_s11,m| in unrounded pp (signed differences listed too).
  Both A runs use the checkpoint picked by the fixed TOD-val rule. This reading uses A_s11 and A_s22 only.
- All three < 1 pp: the report says "the two A runs differ by less than R5's 1 pp scale on these three metrics".
- Any one ≥ 1 pp: mark that metric. For every reported s11 candidate − A_s11, where |difference| ≤ d_m on that metric,
  add the note "not larger than the gap between the two A runs". If merge d_m ≥ 2 pp, also note that it reaches the
  smallest merge loss vs A seen among the first five changes (+2.00 pp, B), and give the direction of A_s22's change.
- **Whatever the values, the R5 seat rules and guards stay as they are.** Parents stay the same-seed direct parent.
  One A difference (the two A runs were on different cards) cannot estimate general seed variation and cannot
  replace the paired C−B difference. Scene CIs are reported as before. If A_s22's evaluation is incomplete it is
  marked pending and stage 1 is still decided by R5.
- No finalist (both seats empty): fillers stay B_s22 + C_s22 → A_s33 (with A_s22 this gives a second B−A, C−B, C−A).
  If only one run still fits (training + relay) and neither B_s22 nor C_s22 has run, A_s33 is queued instead.

**Reading (computed):** A_s22 ckpt model_final; OCID-dev A_s22 − A_s11: merge +3.352, OF -0.944, BF -1.093 pp.
At or above 1 pp: MERGE, BF.
- CGEO_s11 − A_s11: MERGE +3.29, BF -1.02 — not larger than the gap between the two A runs.
- LOCAL_s11 − A_s11: MERGE +0.04 — not larger than the gap between the two A runs.
- GPRIOR_s11 − A_s11: MERGE +3.18 — not larger than the gap between the two A runs.
- DHEAD_s11 − A_s11: MERGE +0.30 — not larger than the gap between the two A runs.
- NODS_s11 − A_s11: MERGE +1.96 — not larger than the gap between the two A runs.
- DEPTH_s11 − A_s11: MERGE +1.81 — not larger than the gap between the two A runs.
- L2_s11 − A_s11: MERGE +2.00, BF -1.01 — not larger than the gap between the two A runs.
- DROPD_s11 − A_s11: MERGE -1.07, BF +0.47 — not larger than the gap between the two A runs.
- B_s11 − A_s11: MERGE +2.00 — not larger than the gap between the two A runs.
Merge gap ≥ 2 pp: it reaches the smallest merge loss vs A among the first five changes (+2.00 pp, B); A_s22 merges more than A_s11.
R5 seat rules and guards unchanged (pre-registered).

## Rule change R4 → R5 (12/02 23:51 Taipei, before any candidate other than A/B had results)

- Seen when the rules changed: A_s11 and B_s11 only. TOD-val merge rate of A is 3.52 % (216 / 6,132 pairs), so R4's
  "Δmerge ≤ −1 pp on TOD-val" asked for −29 % of A's merges, and B−A pointed opposite ways in the two domains
  (TOD-val +0.07 pp, OCID-dev +2.00 pp, scene-cluster bootstrap CI [+0.32, +3.89]).
- R5 (Codex round 5): OCID-dev (dev split) picks the finalists, TOD-val picks the checkpoint and guards the synthetic domain.
  Same 1 pp effect sizes. Sealed OCID (1,642 images), TOD-test and OSD stay untouched until methods are frozen.
- Consequence for the report: a finalist's own s11 OCID-dev numbers carry selection bias; the s22 pair tests whether the
  direction survives a new training seed (same dev scenes); the sealed sets are evaluated once at the end.
- Rules: eligibility = both domains complete and, in EACH domain, Δmissed ≤ +1, Δoverseg ≤ +1, ΔRecall ≥ −1, ΔOF ≥ −1;
  plus TOD-val Δmerge ≤ +1. Merge list M = OCID-dev Δmerge ≤ −1 and (parent-merged pairs now truly split) > (now losing an
  object), sorted by OCID Δmerge, −ΔBF, Δmissed, priority. Boundary list F = OCID-dev ΔBF ≥ +1 and Δmerge ≤ 0, sorted by
  −ΔBF, −Δ%75, priority. Seat 1 = M[0] else F[0]; seat 2 = next of F, else next of M. RGB / DEPTH / NODS are eligible.
  Bootstrap CIs are reported, not used as thresholds.
