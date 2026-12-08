# STATUS — snapshot 2026-12-08 22:00 (Taipei)

Update this file whenever the state changes. Numbers: `RESULTS.md`. Queue files in `uois/queue/` are snapshots of the live ones.

## GPU card (PAIRLab V100 32 GB, "v100b"; available to ~12/21)

Two training workers share the card, ~5 h 17 min per 20k run, then automatic dev evaluation (~1 h: TOD-val for both checkpoints,
then OCID-dev + merge for the selected one). **r16 (12/08 21:50): schedule extended to Thu 12/10 ~12:00** (owner request,
plan `notes/codex_r16_schedule_1208.md`, pre-registered in `DAF_LOG.md`).

| worker | running now | queued after it (in order; r16 additions in bold) |
|---|---|---|
| w1 (`queue/runs_v100b.txt`, `dafusion.train_net`) | LRGB50_s33 (start 12/08 16:53, ETA ~22:15) | LDepthRes_s44, LDRes_s44, LRGB50_s44, LCP_s44, **LDResCP_s22, LDepthResCP_s22, LDepthResCP_s11** |
| w2 (`queue/runs_v100b_w2.txt`, `heads/w2_train.py`) | LDResCP_s33 (start 12/08 19:03, ETA ~00:25) | LDCP_s44, LDResCP_s44, LDepthResCP_s44, LDRes_s22, **LDepthResCP_s33, LDRes12k_s33, LCP_s33** |

Latest training start: **Thu 12/10 06:25** (`queue/train_cutoff.txt`, both `deadline_guard.sh` restarted 21:50). Expected last
starts ~06:13 (w1) / ~06:15 (w2), training ends ~11:35, dev evals drain ~13:30. Drop policy if late: w2 omits LDRes12k_s33 first,
w1 drops LDepthResCP_s11 first. The old V100 expired 12/08 00:00; its dev summaries are archived in `uois/results/old_card` and `r14_incoming`.

## Final-model selection (R15)

- Still missing: OCID-dev of **LRGB50_s33** and **LDResCP_s33** (expected ~23:30 and ~01:30).
- Now (mean OCID-dev merge over s11 + s33): LDRes 17.368 < LDCP 17.835 < LDepthRes 18.520 (all qualify); LD 21.18 = reference.
- In merged pairs out of 5,251 (exact; LDRes has 864 + 960): **LDResCP_s33 <= 1,013** or **LRGB50_s33 <= 941** beats LDRes on mean
  merge (LDResCP_s11 = 810, LRGB50_s11 = 882). Exactly 1,014 / 942 ties LDRes and the frozen tie-breaks apply (BF, OF, list order).
  A challenger must also qualify (merge below LD on each seed, mean ΔOF >= 0, mean ΔBF >= 0) and beat the other challenger.

## Wednesday 12/09 runbook (owner's agent)

1. **At the first check at/after 08:00 Taipei**: `bash tools/pull_results.sh <host>` + `python tools/compile_results.py`. Write into
   `uois/results/DAF_LOG.md`: timestamp, every candidate's inputs and eligibility (copy the R15 table), winner, its selected
   checkpoints, the s44 seats for that winner (`R15_RULE.md` table), and which s44 cells are done / pending / missing, from
   score-free records only (worker logs, `SELECTED.txt`). A missing winner checkpoint at sealed time = seat unavailable, no substitute.
2. **Sealed panel only after BOTH training streams and all dev evals have drained (now ~Thu 12/10 13:30).** Do not reuse `scripts/sealed_batch.sh` as is:
   it hard-codes the 12/07 FORCE / HARD_END and the old seats, detects training only via `pgrep dafusion.train_net` (so it does
   **not** see w2, which runs `heads/w2_train.py`), lets FORCE bypass the dev drain, and records whatever hashes it finds.
   Needed: winner-specific seat list, a new R15 manifest / lock / output root, checks of both worker logs, and data / evaluator /
   merge_metric hashes compared against the frozen pins (v100b digest) **before** inference. Keep the original frozen TOD-300 record.
3. Reuse sealed cells already evaluated with the same checkpoint and digests. Evaluate **LD_s44 once as a late reference**, labelled
   "late, outside the pre-registered panel"; its row in the original frozen-panel table stays UNAVAILABLE.
4. Report OCID-sealed OF / BF / d2 merge with paired differences, then OSD and TOD-test-300, whatever the direction.
   The s44 panel is one training seed.

## Other open TODOs

- Report + slides (presentation ~12/21-22): attempt history from `DAF_LOG.md`, dev tables from `RESULTS.md`, the one-seed sealed panel.
  Owner and file locations to be agreed by the team.
