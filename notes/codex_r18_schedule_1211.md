# Codex r18 plan (written 12/10 23:39) + what Claude changed

**Deployed in the night of 12/10-12/11.** Changes to the plan below, decided by Claude:
1. No serial running and no manual release: all 7 rows are in the live queues now, two trainings at a time as before. Measured sizes: a checkpoint is 0.95 GB,
   a finished run keeps 1.9 GB, a 20k run needs at most 7.6 GB while training, a 12k run 3.8 GB. Free space now 36 GB -> about 30 GB after r17 -> about 17 GB after r18,
   with a short low of about 9-13 GB. The watcher alarms below 6 GB; then the optional pair is dropped first.
2. ACP rows spell out the copy-paste settings (p 0.5, n 3), like every other copy-paste run.
3. Expected training end with two workers: Sat 12/12 ~03:30 instead of 18:46; dev evaluation ~06:00. The latest start stays Sat 12/12 16:30.

Agreed and kept: r17 order unchanged, ACP on 4 seeds, LDRes12k_s22, optional LDResCP12k_s22 / _s44, no new architecture, no further sealed evaluation,
training stops for good on Sat 12/12.

---

**Keep r17 in order. Extend through Saturday for the missing four-seed copy-paste control on baseline A and the fourth LDRes12k seed. Finish the winner’s 12k comparison only if disk permits.**

1. **Keep all four waiting r17 runs.** `FusedResCP_s22/s44` complete the four-seed comparison of fused versus depth boundary supervision. Compare each with `LDResCP` for head location and `LDepthResCP` for adding a fused head. `LDResCP12k_s11/s33` measure the shorter schedule on the frozen winner. Report mixed directions by seed. [R17 registration](../uois/results/DAF_LOG.md:147)

2. **Pre-register r18 before releasing any row.** Claude should save `notes/codex_r18_schedule_1210.md` and record the rows, parents, capacity rules and cutoff in `DAF_LOG.md` as exploratory, dev only. The four-seed ladder `A → LOCAL → LDepthRes → LDepthResCP → LDResCP` already exists. The missing control is **A plus copy-paste with deformable fusion**, labeled `ACP` below. None of the 80 evaluated runs supplies it. [Variant inventory](../RESULTS.md:35)

3. **Use these exact rows.** Global priority is `LDRes12k_s22`, then ACP seeds **11, 33, 22, 44**, then the optional `LDResCP12k` seeds **22, 44**. Stage rows outside the live queues and release as capacity permits. Each worker can cache its next row before launch.

   **w1 · `runs_v100b.txt`**
   ```text
   LDRes12k_s22 B 22 12000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2 SOLVER.CHECKPOINT_PERIOD 3000
   ACP_s33 A 33 20000 INPUT.COPY_PASTE True
   ACP_s44 A 44 20000 INPUT.COPY_PASTE True
   LDResCP12k_s22 B 22 12000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2 INPUT.COPY_PASTE True SOLVER.CHECKPOINT_PERIOD 3000
   ```

   **w2 · `runs_v100b_w2.txt`**
   ```text
   ACP_s11 A 11 20000 INPUT.COPY_PASTE True
   ACP_s22 A 22 20000 INPUT.COPY_PASTE True
   LDResCP12k_s44 B 44 12000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2 INPUT.COPY_PASTE True SOLVER.CHECKPOINT_PERIOD 3000
   ```

4. **Decide report wording from same-seed differences.** `ACP−A` tests augmentation alone. If merge falls and OF/BF rise on all four seeds, extend the 16/16 finding to baseline A. Otherwise give A’s count and retain the 16/16 claim for the four local-fusion variants. Compare `LCP−ACP` with `LOCAL−A` to quantify how much fusion adds with augmentation on versus off. `LDRes12k−LDRes` completes the four-seed compute comparison without copy-paste. The optional pair completes `LDResCP12k−LDResCP` with it. Report paired OF/BF/merge and TOD-val OF for each recipe.

5. **Stop permanently Saturday 12/12.** Set the exclusive latest start/resume to **16:30 Taipei** and admit only work projected to finish by **20:00**. Freeze dev tables by **22:00**, marking missing cells. All seven rows take approximately 30 h 46 min even serialized at the quoted rates, ending around Saturday 18:46 from Friday noon. Start the report Friday using the existing tables.

**Claude must verify**

- Group A resolves to RGB-D, deformable fusion and boundary weight 0. Group B uses weight 5. Copy-paste defaults to probability 0.5 and at most three instances. Diff live resolved configs against same-seed parents. Smoke-test ACP on train-only TOD, observing an actual paste, finite loss, save/reload and dev inference. Verify both TOD-val checkpoint scores before selection, including `model_0008999` for 12k. Register `ACP` with parent `A` in the results compiler. [Config](../DA-Fusion/dafusion/dafusion/config.py:145) · [TOD mapper](../DA-Fusion/dafusion/dafusion/data/dataset_mappers/dafusion_mapper.py:269)
- Before Friday noon, replace both guards and the cutoff file. Verify both `GUARD_START` entries, Taipei time, worker logs and unique names.

**Disk risk and drop rule.** Estimated post-r17 free space is 26 GB. Conservatively reserve 7 GB temporary **plus** 1.65 GB retained per new active run, measured dev-output growth, and the 10 GB floor. Two fresh starts require **27.3 GB plus dev growth**. Serialize by default. Five serial runs require **25.25 GB plus dev growth** at peak. Admit the optional pair only if both fit, requiring **20.3 GB plus dev growth** after the core five if serialized. Recheck `df` after pruning and before every release. Drop the optional pair first, then unstarted ACP rows in reverse priority. Exclude new architectures, score-driven extensions and further sealed evaluation.

**Corrections for the report**

- “訓練縮短 40%（12k iterations），OCID-dev 幾乎沒變差” overgeneralizes three **LDRes** seeds. Merge fell on all three, but s44 lost 0.53 OF and 1.43 BF. The AGENTS line “BF +1.03 / −0.19 / −1.42” should read **+1.03 / −0.18 / −1.43**. [README](../README.md:31) · [Paired deltas](../RESULTS.md:228)
- “depth alone cannot separate touching objects” exceeds the evidence. DEPTH increased merge versus A by **1.81 and 2.19 pp**. “the sealed panel is the unbiased check” also needs scope. It tests the listed seats at s44 only and omits A. [AGENTS](../AGENTS.md:86) · [Panel scope](../STATUS.md:50)

**Confidence:** High on the comparisons and config switches. Moderate on capacity and timing until Claude measures live disk growth and ACP throughput.
