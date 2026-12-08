**R16 plan — append five 20k runs and one 12k compute comparison, independent of the R15 winner. Use Thursday 06:25 Taipei as the exclusive latest start. Expected training finishes are 11:33 on w1 and 11:35 on w2.**

## Exact run lines

**w1** — append after `LCP_s44` in `runs_v100b.txt`.

```text
LDResCP_s22 B 22 20000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2 INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3
LDepthResCP_s22 A 22 20000 MODEL.DAFUSION.DC_MODE local_depth INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3
LDepthResCP_s11 A 11 20000 MODEL.DAFUSION.DC_MODE local_depth INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3
```

**w2** — append after `LDRes_s22` in `runs_v100b_w2.txt`.

```text
LDepthResCP_s33 A 33 20000 MODEL.DAFUSION.DC_MODE local_depth INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3
LDRes12k_s33 B 33 12000 MODEL.DAFUSION.DC_MODE local_depth MODEL.DAFUSION.BOUNDARY_SOURCE depth_res2 SOLVER.CHECKPOINT_PERIOD 3000
LCP_s33 A 33 20000 MODEL.DAFUSION.DC_MODE local INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3
```

| Worker | Expected start → finish, Taipei | What the run buys |
|---|---|---|
| w1 | Wed 19:33 → Thu 00:53 | `LDResCP_s22` fills the last planned seed for this R15 candidate. Against the already queued `LDRes_s22`, it measures copy-paste on the depth-anchored model with a boundary head. This is especially informative because copy-paste on `LD_s22` reduced merge by 7.85 pp. |
| w1 | Thu 00:53 → 06:13 | `LDepthResCP_s22` supplies the head-off control for the preceding run. Against `LDepthRes_s22`, it also measures copy-paste with the head off. |
| w1 | Thu 06:13 → 11:33 | `LDepthResCP_s11` supplies the same control for the completed `LDResCP_s11`. Together with s22, s33 and the existing s44 queue, this completes the four-seed depth-anchored comparison of boundary supervision × copy-paste, if all cells finish. |
| w2 | Wed 21:43 → Thu 03:03 | `LDepthResCP_s33` supplies that control at the other R15 ranking seed. Its two direct comparisons are `LDepthRes_s33` and `LDResCP_s33`. |
| w2 | Thu 03:03 → 06:15 | `LDRes12k_s33` asks what 40% fewer updates cost relative to `LDRes_s33`, from the same initialization and with the cosine schedule compressed to 12k. Period 3,000 produces the required 9k selection checkpoint, `model_0008999.pth`. Treat this as a one-seed compute result. |
| w2 | Thu 06:15 → 11:35 | `LCP_s33` measures copy-paste against `LOCAL_s33`. Together with `LDepthResCP_s33`, it also isolates the fusion anchor while copy-paste is on and boundary supervision is off. |

The five full runs answer the same report question regardless of which candidate wins. The short run goes **in the middle** so the last launch on each stream is a 20k run and one shared cutoff works unattended. All six use existing training switches. The shorter schedule needs only a reporting-table entry for `LDRes12k` with parent `LDRes` and an update to the compiler’s “only non-20k run” wording. [Paired dev results](C:/Users/user/Desktop/dl-final-dafusion-uois/RESULTS.md:175) · [Resolved LDRes_s33 config](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/results/run_configs.json:18792) · [Evaluator checkpoint calculation](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/heads/eval_worker.sh:41) · [Report variant handling](C:/Users/user/Desktop/dl-final-dafusion-uois/tools/compile_results.py:205)

## Deployment steps, in order

1. **Pre-register before changing the card.** Save this handoff as `notes/codex_r16_2026-12-08.md`. Append a timestamped `R16 — owner-authorized schedule extension, exploratory dev-only` entry to `DAF_LOG.md`. Include the two old queue tails, all six new lines and their order, same-seed parents, original and new deadlines, expected finishes, and the drop policy below. Record that the list was chosen from the 21:40 state, which two R15 s33 results were pending **at that snapshot**, and what was actually available when Claude signed the entry. Report every completed pair’s OCID-dev d2 merge, OF and BF, including adverse directions. Reserve s22 for discovery evidence. This makes the timing and scope auditable even if a pending result lands before deployment.

2. **Stage the extension now, outside the live lists.** Back up both lists and `train_cutoff.txt`. Check all six names across both queues, worker logs, run directories and dev summaries. Stage the literal blocks above on the card. The fixed list is also the unattended default. It needs no winner watcher, score parser or laptop connection. Stage an owner-controlled on-card handoff for **Wed 17:00 Taipei**, while the nominal original tail jobs are still training. This preserves the original Wed 16:45 admission decision, including the documented first drop of `LDRes_s22` if late. [Original queue and drop order](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/queue/runs_v100b_w2.txt:10)

3. **Apply R15 once at the first check at or after Wed 08:00.** Use the dev-only pull and compiler with the archived parents available. Record the actual timestamp, every candidate’s s11/s33 selected checkpoints and unrounded inputs, eligibility, tie-break if used, winner, exact s44 seats, and completed/pending/missing cells from score-free records. Freeze that decision record. If the owner is away, the static queues can proceed independently. A later refresh of `RESULTS.md` cannot replace the signed decision. [Frozen selection and seat table](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/results/R15_RULE.md:10) · [Owner runbook](C:/Users/user/Desktop/dl-final-dafusion-uois/STATUS.md:27)

4. **At the handoff, reconcile the old queues before extending the shared cutoff.** Match each active trainer’s actual `OUTPUT_DIR` and training progress to its worker log. A worker writes `START` before Python checks the cutoff, and it can cache its next row while waiting for GPU memory. If an old row is still cached or a launch was refused, leave the old cutoff active until that attempt settles. Record any original row that missed admission. Keep a still-training original job running. Once its original retry window has closed, its queue row can be commented in place with the reason so a later failure cannot acquire a new R15 retry under the extended limit. [w1 launch sequence](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/scripts/daf_worker.sh:29) · [w2 launch sequence](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/queue/daf_worker_w2.sh:21)

5. **Replace exactly two guards.** Recover each old PID from its `GUARD_START` line in `/root/uois/queue/deadline_guard.log`. Immediately verify `/proc/<pid>/cmdline` contains `deadline_guard.sh`, the matching list and worker log, and `2026-12-09 16:45`. Start the replacements as follows, using the verified live guard path. The old cutoff file remains in force during this step.

   ```bash
   Q=/root/uois/queue
   G="$Q/deadline_guard.sh"
   latest='2026-12-10 06:25'

   for m in v100b v100b_w2
   do
       TZ=Asia/Taipei nohup bash "$G" "$Q/runs_$m.txt" \
           "$Q/worker_$m.log" "$latest" \
           </dev/null >>"$Q/r16_guard_$m.out" 2>&1 &
   done
   ```

   Verify two fresh `GUARD_START` records, their PIDs, list/log pairs and deadline. Send `TERM` only to the two reverified **old guard PIDs**. Confirm they exited and the trainers, workers and evaluator retain their PIDs. This order matters because an old guard continues pruning every five minutes using the date in its process arguments. [Guard implementation](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/queue/deadline_guard.sh:6)

6. **Publish the cutoff and queues atomically.** Write the single line `2026-12-10 06:25` to a temporary file alongside `/root/uois/queue/train_cutoff.txt`, then rename it over the live file. Publish each reconciled list plus its staged block by same-directory temporary file and rename. Diff against the backups and verify each new name occurs exactly once. Both Python entry points read the cutoff at launch and refuse start or resume at `now >= limit`. Check the workers’ inherited `DAF_CUTOFF_FILE` if set. Update the repo cutoff snapshot, both queue snapshots, `STATUS.md` and `AGENTS.md` §6.6. Keep the old date in the historical `DAF_LOG.md` entry. Search the owner’s live launch scripts and timers for the literal old date, since those are outside this checkout. [w1 cutoff](C:/Users/user/Desktop/dl-final-dafusion-uois/DA-Fusion/dafusion/dafusion/train_net.py:253) · [w2 cutoff](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/heads/w2_train.py:253) · [Repo cutoff instruction](C:/Users/user/Desktop/dl-final-dafusion-uois/AGENTS.md:99)

7. **Release sealed evaluation on evidence of drain.** Require both worker queues to have settled, both training entry points to be idle, and every `DONE` run from both streams to have valid dev artifacts. Finalize the score-free s44 checkpoint and availability record before opening any sealed output. Use the new winner-specific runner, manifest, lock and output root. Compare data, evaluator and merge-metric digests to the frozen pins before inference. Reuse matching cells, evaluate `LD_s44` once under its late-reference label, and leave a missing winner checkpoint’s seat unavailable. The old runner’s December 7 `FORCE` and `HARD_END` are separate hard-coded dates, and its trainer detection misses w2. [Sealed runbook](C:/Users/user/Desktop/dl-final-dafusion-uois/STATUS.md:33) · [Old runner](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/scripts/sealed_batch.sh:17)

## Claude must verify

- **Rule and training inputs.** Both local R15 copies hash to `bff240b6e8bf12d7b041b83c6cf8d7027af9c954d9e0376014648b4a72287f7e`. Verify the card copies, the train-only TOD staging against the 10,285-scene manifest, and the `v2meta.pth` initialization. For the 12k run, compare the resolved config against `LDRes_s33`. Expected substantive differences are `MAX_ITER=12000` and `CHECKPOINT_PERIOD=3000`, plus the output path. Verify batch 2, warmup 1,000, cosine, AMP, and both `model_0008999.pth` and `model_final.pth`.
- **Actual time and storage before publishing.** Measure recent comparable two-stream `START`→`DONE` times with dev evaluation active. Run `df -h /root/uois` and measure representative checkpoint, in-progress run and dev-prediction sizes. At the stated 73% usage, nominal free space is about **69 GB**. Six additions retain **12 checkpoint files** beyond the original queue. Budget for the original pending runs, simultaneous pre-prune peaks on both streams, dev predictions and sealed output. A completed run directory understates peak storage. [Worker pruning](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/scripts/daf_worker.sh:47)
- **Evaluation completeness.** Match every w2 `DONE` to its mirror in `logs/queue_daf_v100b.log`. For each completed run require two TOD-val JSONs with 2,100 images each, `SELECTED.txt`, the matching 748-image OCID-dev JSON, and valid TOD-val and OCID-dev merge summaries. Verify 5,251 adjacent pairs in the OCID-dev d2 cell. The evaluator can select `final` when the earlier candidate is absent, and its merge log alone does not prove both summaries succeeded. [w2 completion mirror](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/queue/daf_worker_w2.sh:39) · [Evaluator selection and merge](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/heads/eval_worker.sh:53)

## Risks and drop policy

- **Schedule drift.** The two last planned starts have only **12 and 10 minutes** of admission slack. Before w2 finishes its first R16 run, if measured speed projects the short run pushing `LCP_s33` to **06:25 or later**, omit `LDRes12k_s33` before the worker caches it and advance `LCP_s33`. If the short run has already started, `LCP_s33` is w2’s first full-run drop. On w1, `LDepthResCP_s11` is the first drop. Apply the same priority if projected disk headroom fails. Record the omitted cell and reason. A missing `LDRes_s22` also makes its s22 copy-paste delta unavailable.
- **Noon is a finish target.** The cutoff controls admission. An admitted run can overrun if it stalls. Compare live remaining iterations and measured throughput against noon before the last launches. At the supplied pace the plan uses **29 h 52 min of combined stream time** and leaves roughly 25 minutes of finish margin per stream.
- **Thursday afternoon is a plausible sealed start.** The two final trainings finish almost together. At one serial dev hour each, an otherwise empty backlog drains around **13:35**. Add prior backlog, polling and any failed dev evaluations to that estimate. The sealed release condition is the verified drain.
- **Scientific limits.** Keep the C-loss conclusion at “inconsistent across four paired seeds.” C−B already has two merge increases and two decreases. R16 adds neither a fifth seed nor evidence of equivalence. The frozen rule excludes s55, extra sealed seats, substitute checkpoints and sealed-score-driven retries. The new ablations and compute comparison belong in the dev section regardless of direction. [C−B results](C:/Users/user/Desktop/dl-final-dafusion-uois/RESULTS.md:146) · [Frozen panel restrictions](C:/Users/user/Desktop/dl-final-dafusion-uois/uois/results/R15_RULE.md:20)

## Confidence

**High** in the run definitions, paired comparisons and cutoff mechanics. **Moderate** in all six training finishes by noon. The 12k duration is a proportional estimate, and live throughput, free bytes, guard PIDs and eval backlog require Claude’s card-side checks. This is a read-only planning handoff.