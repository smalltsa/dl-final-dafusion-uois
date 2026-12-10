# Codex r17 plan (12/10 00:54) + what Claude changed

**Deployed 12/10 00:56.** Deviations from the plan below, decided by Claude:
1. No full drain between training batches (the plan left the card on dev evals only for 1-2 h per batch). Trainings and dev evals overlap as in r11-r16; only the sealed panel gets an empty card, after the owner's go. No on-card controller.
2. The optional pair LDResCP12k_s11 / _s33 is included now. Latest start = Fri 12/11 12:00 (plan: 09:30) to leave room for a sealed pause.
3. r16 tail lines are not retired: they may start or retry under the new cutoff.

---

Run seven exploratory dev jobs through Friday afternoon, with an exclusive R15 sealed window at the first fully drained batch boundary after the owner gives the go.

### Run table

Times are Taipei estimates assuming the R16 dev backlog clears Thu 13:30. If the panel runs first, shift every row by approximately 3 h 45 min. A later panel shifts only subsequent batches.

| Batch | Worker | Expected training | Run | What it buys for the report |
|---|---|---|---|---|
| 1 | w1 | Thu 13:30–18:50 | `LCP_s11` | Completes the fourth copy-paste versus `LOCAL` pair if R16 delivers s33. Also completes the four-seed comparison of RGB versus depth anchoring with copy-paste on and the boundary head off. |
| 1 | w2 | Thu 13:30–16:40 | `LDRes12k_s11` | Tests the cost of 40% fewer updates against `LDRes_s11`, alongside R16’s s33 pair. |
| 1 | w2 | Thu 16:40–19:50 | `LDRes12k_s44` | Adds a third compute pair, including a seed where TOD-val selected the earlier 20k-run checkpoint. |
| 2 | w1 / w2 | Thu 20:50–Fri 02:10 | `FusedResCP_s11` / `_s33` | Changes only the boundary-head input on `LDResCP`. Tests whether supervising depth features helps more than supervising fused features on the winning recipe. |
| 3 | w1 / w2 | Fri 04:10–09:30 | `FusedResCP_s22` / `_s44` | Completes all four same-seed head-location pairs. Against `LDepthResCP`, each also measures adding a fused head. At s44 the depth head increased dev merge by 0.46 pp, making this distinction worth testing. |

Expected final dev drain is **Fri 11:30**, or **15:15** with the panel. That is the proposed report handoff. If more time is wanted, pre-register `LDResCP12k_s11/s33` now as the next optional pair to test the winner’s compute cost. Base release on capacity and report time. [Dev results](../RESULTS.md:118)

### Exact lines

`runs_v100b.txt`, in order:

```text
LCP_s11 A 11 20000 MODEL.DAFUSION.DC_MODE local INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3
FusedResCP_s11 B 11 20000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE fused INPUT.COPY_PASTE True
FusedResCP_s22 B 22 20000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE fused INPUT.COPY_PASTE True
```

`runs_v100b_w2.txt`, in order:

```text
LDRes12k_s11 B 11 12000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2 SOLVER.CHECKPOINT_PERIOD 3000
LDRes12k_s44 B 44 12000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2 SOLVER.CHECKPOINT_PERIOD 3000
FusedResCP_s33 B 33 20000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE fused INPUT.COPY_PASTE True
FusedResCP_s44 B 44 20000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE fused INPUT.COPY_PASTE True
```

### Deployment steps

1. Before any R17 result, save this plan under `notes/` and log the lines, parents, drop order and deadlines in `DAF_LOG.md`. Back up both lists and the cutoff. Stage three fixed batches outside the live lists. Workers can cache a row before GPU admission. [Worker loop](../uois/scripts/daf_worker.sh:29)
2. **Before Thu 06:25**, arm the on-card controller and set the R17 exclusive latest start to **`2026-12-11 09:30`**, Taipei. Start two replacement guards with that date, one per original list/log pair. Verify both `GUARD_START` records, then recheck `/proc` and terminate only old guard PIDs `393454/393455`. Once both R16 tails show actual training progress, retire their rows against retries and atomically replace `train_cutoff.txt`. If either launch remains unresolved, keep the original workers on Thu 06:25 and arm replacement workers with a separate R17 `DAF_CUTOFF_FILE` before the deadline. Switch workers only after the originals settle. [Guard](../uois/queue/deadline_guard.sh:6)
3. Around Thu 11:20, let dev evaluation occupy the card. At every boundary require both trainers idle and every admitted `DONE` fully dev-evaluated. Under one controller lock, run the panel if explicit go and runner readiness are recorded. Otherwise atomically release the next fixed batch. A mid-batch go waits for the next drain. Resume training after sealed processes exit and completion or partial status is recorded. The runbook requires an empty card even though two trainers plus one evaluator nominally fit. [Runbook](../STATUS.md:36)

### Claude must verify

- Refresh the score-free seat record. Use s44 `model_final` for LDResCP, LDCP, LDepthResCP and late LD, and `model_0014999` for LDRes. Dry-test the new runner on fixtures. Use a fresh manifest, lock and output root, compare frozen data/evaluator/v100b merge digests, and reuse matching cells. Exclude FORCE, substitutes and score-driven retries. [Frozen rule](../uois/results/R15_RULE.md:20)
- Check unique names, train-only staging, w2 `DONE` mirrors, both TOD-val JSONs, `SELECTED`, OCID-dev and both merge summaries. Verify the 12k checkpoint `model_0008999.pth`. Smoke-test fused-head save/reload on dev before batch 2 and confirm copy-paste resolves to 0.5/3. Report every paired OF/BF/d2-merge direction.

### Risks and confidence

From 53 GB free, budget 13.3 GB retained for R17, up to 9.5 GB for unsettled R16 runs and 4.2 GB additional two-run peak. Measure prediction growth using dev files and reserve sealed output plus 10 GB free. If space or admission time fails, omit unstarted `LDRes12k_s44` first, then batch 3. Protect panel checkpoints.

**High confidence** in the comparisons and drain requirement. **Moderate confidence** in Friday timing because polling, disk growth, runner readiness and approval are live dependencies. This is a read-only handoff.