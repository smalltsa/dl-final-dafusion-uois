# r24 final-model rule (LOCKED 12/14, owner OK; 12/14 ~11:50 Taipei, written before PairSep_s33/s44, ValidGate_s22/s33/s44 dev results exist)

Deviation from r22 ("r22 does not change the final model; no sealed evaluation of r22 variants"). Owner's request 12/14:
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

## r24 amendment 1 (12/15 ~00:10 Taipei, owner decision)
- Final model = **LDResCP12k**, chosen by the owner as the best OCID-dev result: d2 merge lower than LDResCP on 4/4 seeds
  (14.30/13.03/9.86/8.86 vs 15.43/16.61/13.16/13.22, mean -3.09 pp), mean dOF +0.37, mean dBF +0.05 (per seed -1.08/+1.57/-1.26/+0.97).
- Disclosure: LDResCP12k dev results for all four seeds existed since 12/12 07:07, before r24 was written (12/14). r24 was not blind to them.
- The wait for ValidGate_s33/s44 is dropped; ValidGate and PairSep stay in the attempts table with every cell reported.
- Sealed: LDResCP12k_s44, its TOD-val-selected checkpoint (model_final), evaluated ONCE on OCID-sealed, OSD and TOD-test-300 with the R15 evaluator, merge metric and data digests.
  Reported next to LDResCP_s44 (R15) and the post-hoc A_s44 whatever the direction. No retry, no other seed, no switching back based on sealed scores.
  A separate runner is needed (sealed_r15.sh pins the 12/10 model-code digest); it is smoke-tested on OCID-dev first and its code diff vs 12/10 is recorded here before the sealed run.
- Same-schedule comparison: the headline gain over the baseline is quoted LDResCP12k vs A12k (r26) next to LDResCP vs A at 20k.
