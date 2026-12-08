# r15 pre-registered final-model rule + r15 sealed panel (written 12/08 ~00:35 Taipei, BEFORE LDepthRes_s33 / any s33 or new-config result exists)
Planner: Codex r15 (xhigh); executed by Claude; user delegated DL-final decisions ("排滿", 12/07 ~23:50).

## Names (all group yaml tod_swinT_<G>.yaml, 20k iters, batch 2)
- LD = B + DC_MODE local + BOUNDARY_SOURCE depth_res2 (existing).  LDepthRes = A + DC_MODE local_depth (existing).
- LDCP = LD + COPY_PASTE p0.5 n3 (existing).  LRGB50 = A + DC_MODE local + MODALITY_DROPOUT_RGB 0.5 / DEPTH 0.0 (existing).
- NEW: LDRes = B + DC_MODE local_depth + BOUNDARY_SOURCE depth_res2.  LDResCP = LDRes + COPY_PASTE p0.5 n3.
- NEW controls: LDepthResCP = A + local_depth + COPY_PASTE p0.5 n3.  LCP = A + local + COPY_PASTE p0.5 n3 (existing config).

## Selection rule (applied ONCE, at the first check at/after Wed 12/09 08:00 Taipei; inputs are fixed results so the outcome does not depend on when it is applied)
- Candidates: LD, LDepthRes, LDCP, LRGB50, LDRes, LDResCP.
- Inputs: OCID-dev results of each run's existing TOD-val-selected checkpoint (SELECTED.txt) on seeds **s11 and s33 only**, equally weighted.
  OF/BF = ocid_dev.json "Objects F-measure"/"Boundary F-measure"; merge = merge_ocid_dev/summary.json d=2 merged_pair_rate.
  s22 = discovery evidence only; s44 never used for ranking.
- A challenger qualifies iff: both seeds complete; d=2 merge lower than same-seed LD on EACH seed; mean paired dOF >= 0 AND mean paired dBF >= 0 vs LD.
- Winner = lowest mean merge; ties -> highest mean BF -> highest mean OF -> list order above. If none qualifies -> LD.
- Every candidate's inputs + eligibility are logged. Missing winner checkpoint at sealed time -> seat unavailable (no substitute).
- This rule still uses screened dev images; the held-out (sealed) result is the headline.

## r15 sealed panel (s44 only; one training seed; evaluated after training + dev evals drain; same data/evaluator digests as the frozen panel, merge_metric pinned to the v100b digest)
| winner | seats (s44) |
|---|---|
| LDepthRes or LRGB50 | winner, LOCAL |
| LDCP | LDCP, LD, LCP |
| LDRes | LDRes, LD, LDepthRes |
| LDResCP | LDResCP, LDCP, LDRes, LDepthResCP |
| LD (fallback) | LD, LOCAL, DHEAD, BLOCAL |
- LD_s44 is evaluated once as "late" (common reference); it stays UNAVAILABLE in the original frozen-panel table. Cells already
  evaluated in the frozen panel (same ckpt + digests) are reused, not re-run.
- Report OCID-sealed OF, BF, d=2 merge with paired diffs, plus OSD and TOD-test-300, whatever the direction.
- No sealed-score-driven retries, no s55, no new code.

## Sealed access record at freeze time
- Frozen s44 panel: v100b part SEALED_DONE, old part SEALED_PARTIAL (A_s44, DHEAD_s44; LD_s44 missing). Result files exist on
  v100b /root/uois/sealed and old /root/uois-contact/sealed; NOT opened by Claude, Codex or the user. They stay closed until the r15
  winner, its checkpoints and completed/missing cells are recorded.
- OCID dev/sealed split verified 12/08 00:30: 28 vs 61 scene groups (top+bottom bound), 0 shared groups, 0 shared images.
- merge_metric.py digests differ between MANIFEST_old and MANIFEST_v100b: known since 12/05 (R10) = only the OCID_ROOT source line
  (dedup), merge rates comparable; r15 pins the v100b digest.
