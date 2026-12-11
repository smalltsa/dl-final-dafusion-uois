# r19 long-training control + classmate runs (2026-12-11)

Planner: Codex (gpt-6.2-astra, xhigh). Checked and executed by Claude. Registered in `uois/results/DAF_LOG.md` (r19) before any result.

## Why
Attack we could not answer: "baseline A is only under-trained (40k image-iterations), so any change looks good."

Comparison with older methods on the same OCID-dev images (12/11: saved predictions of the official TOD-trained UCN / MSMFormer weights, scored with our dev
protocol; 748 images, mean over the 720 with objects, 5,251 adjacent pairs; our own runs reproduce their recorded numbers exactly with this script):

| model | OF | BF | merge |
|---|---|---|---|
| A (4 seeds) | 80.76 | 71.57 | 25.74 |
| UCN | 87.84 | 76.94 | 13.46 |
| MSMFormer | 88.58 | 81.58 | 16.72 |
| LDResCP (4 seeds) | 89.19 | 85.03 | 14.60 |
| UCN+ (zoom-in refinement) | 90.69 | 83.49 | 8.49 |
| MSMFormer+ (zoom-in refinement) | 90.80 | 84.87 | 11.16 |

OCID-dev chose LDResCP, so its number is optimistic; one of its seeds (s22, OF 88.15) is below MSMFormer. Averaged over all 748 images (UCN's convention) the OF
values are LDResCP 88.76, UCN 88.29, MSMFormer 88.07.

## Claude's changes to the plan
- Keeper copies model-only checkpoints (with `_metadata`, re-read and compared) instead of full ones: /root has only 21 GB free.
- Classmate preflight: the "first-step loss within 1 %" test on a fixed batch is replaced by code / init / data / config digests plus the first 200 iterations against our
  same-seed run (each point within 25 %, mean within 12 %). Our own same-seed repeats differ by about 1-15 % per point, and A vs LDResCP differ by 3x at the start.
- Classmate checkpoint period 7,500 (resume granularity); it does not change the training.
- Section 4 (authors' post-processing on our 20k checkpoints) is not started.

The classmate package was tested end to end on our card (fresh install, 4-scene extraction compared byte by byte, full data check, 40-iteration run, kill + resume, packing).

---

# Codex plan (as received)

**Approve the four 60k runs as a paired OCID-dev control.** They test whether tripling the training budget closes LDResCP’s lead over A on two seeds. At batch 2, 60k sees 120,000 images, about 1.67 TOD epochs. The authors’ public recipe sees 600,000 samples. R15’s final model and checkpoint stay fixed. [Public training recipe](../DA-Fusion/README.md)

### 1. Owner-card launch

Claude should register r19 in `DAF_LOG.md` before launch, explicitly superseding r18’s stop date. Release both workers after the last r18 **training** finishes, estimated Sat 04:25 Taipei. Dev evaluation can drain concurrently. The crossed order delivers one complete seed first and puts each recipe on each worker once. [r18 registration](../uois/results/DAF_LOG.md)

| Worker | First | Second |
|---|---|---|
| w1 | `A60k_s11 A 11 60000` | `LDResCP60k_s22 B 22 60000` |
| w2 | `LDResCP60k_s11 B 11 60000` | `A60k_s22 A 22 60000` |

- Start fresh from `dafusion_swinT_dualinit_v2meta.pth`. Clone each 20k parent’s resolved settings, including batch 2, AMP, cosine LR and 1,000 warmup iterations. Append `SOLVER.CHECKPOINT_PERIOD 15000` last. For LDResCP retain `DC_MODE local_depth`, `BOUNDARY_SOURCE depth_res2` and copy-paste `True/0.5/3` under group B. [Worker overrides](../uois/queue/daf_worker_w2.sh) · [LDResCP queue settings](../uois/queue/runs_v100b_w2.txt)
- Set the owner-card **exclusive start/resume cutoff** to Sun 12/13 06:00. Replace both running guards and verify their PIDs, Taipei timestamps, cutoff file and live `w2_train.py`. At 16–19.2 hours/run, the second starts Sat 20:25–23:35. Audit old eligible queue rows before extending. [Guard](../uois/queue/deadline_guard.sh) · [Trainer cutoff](../DA-Fusion/dafusion/dafusion/train_net.py)
- Use a fresh `/opt` directory per run. Pre-create each symlink and verify `readlink -f` and `df` before releasing rows. Budget 5.25 GB per active run plus temporary writes. Four retained full checkpoint pairs cost 8.4 GB. Recheck `/root` **after r18**, allowing for predictions and logs. Copy the completed 45k checkpoint promptly, then final, config and log, to a distinct persistent path. Verify hashes. Copying through the run symlink writes back to `/opt`.
- **Gate checkpoint selection.** Require two valid 2,100-image TOD-val summaries for `model_0044999.pth` and `model_final.pth`. Higher unrounded OF wins, exact tie to 45k. The worker accepts final alone if the earlier score is missing and caches that choice. Verify pruning, w2’s mirrored `DONE`, and imported-run discovery before enabling evaluation. [Selection code](../uois/heads/eval_worker.sh)

### 2. Freeze the reading rule

For s11 and s22 separately, report OF, BF and d2 merge at both budgets. Compute each recipe’s `60k − 20k`, the equal-budget gap `G = LDResCP − A`, and `G60 − G20`, all in percentage points. Also show `A60 − LDResCP20` to answer whether extra training alone reaches the existing winner. Historical OF gaps are **+6.80 and +6.94**. Use unrounded OF for the sentences below. Show both seeds, their mean, BF and merge even when they disagree. Lower merge is better. [A rows](../results_table.csv) · [LDResCP rows](../results_table.csv)

| Condition on both seeds | Exact slide sentence |
|---|---|
| `G60 ≥ G20` | “LDResCP’s OCID-dev OF lead held or widened on both seeds at 60k.” |
| `0 < G60 < G20` | “The OF gap narrowed on both seeds, and LDResCP remained ahead at 60k.” |
| `G60 ≤ 0` | “At 60k, A matched or exceeded LDResCP’s OCID-dev OF on both seeds.” |
| `A60 < A20`, independently of gap | “A’s OCID-dev OF fell on both seeds under the longer schedule.” |
| Different outcomes or incomplete pair | “The 60k OF comparison was [s11 result] on s11 and [s22 result or missing] on s22.” |

These are descriptive two-seed findings on the dev set used for method selection. Exclude claims of convergence, statistical equivalence or a general effect of longer training.

### 3. Classmate handoff

Keep both members of each pair on one physical card. Confirm card count, VRAM, access window and transfer speed first. Proposed Taipei deadlines leave Thursday for central evaluation and Friday for slide freeze.

| Priority | Independent question and runs | Physical V100-hours | Checkpoints back by | If absent |
|---|---|---:|---|---|
| 1 | Does the equal-budget gap persist at s33? `A60k_s33`, `LDResCP60k_s33` | 28.3 serial or 19.2 concurrent | Tue 12/15 18:00 | “s33 replication missing.” |
| 2 | Does it persist at s44? `A60k_s44`, `LDResCP60k_s44` | 28.3 or 19.2 | Wed 12/16 18:00 | “s44 replication missing.” |
| 3 | Does copy-paste alone help deformable A at 60k? `A60k_s33`, `ACP60k_s33` | 28.3 or 19.2 standalone, 14.2 incremental with unit 1’s same-card A | Thu 12/17 12:00 | “Long-budget copy-paste attribution remains open.” |

Report external pairs by seed and machine alongside the owner pair. Unit 3 isolates one change with existing code. Drop it first. Exclude Swin-S and 120k from this slide cycle.

**Preflight before long runs.** Require exact patched-code and init hashes, matching Torch/CUDA, Detectron2 and deformable-attention build, normalized resolved configs, and identical sorted train manifests covering 10,285 scenes and 71,995 complete RGB/depth/mask triplets. Verify loaded tensors bitwise against init, including all 117 pixel-decoder tensors. For each recipe, replay a fixed seeded TOD batch on both machines. Require identical inputs/targets, first-step loss within 1% relative, then 40 finite AMP steps, an observed paste for LDResCP, and save/reload inference. Investigate discrepancies before launch. Measure peak VRAM with both processes before choosing concurrency. [Init checks](../uois/results/DAF_LOG.md) · [TOD mapper](../DA-Fusion/dafusion/dafusion/data/dataset_mappers/dafusion_mapper.py)

Send training code/configs, train manifest, public TOD instructions and verified init. Keep OCID assets, evaluation labels/manifests, sealed sets/results and owner credentials on the owner side. Return resolved config, log, environment hashes and both model-only checkpoints with original state-dict metadata. Verify strict reload and hashes before registering `DONE`.

### 4. Upstream post-processing

**Yes.** Use the existing TOD-selected **20k** A and LDResCP checkpoints at all four seeds, eight `model_final` files. Verify availability, especially old-card A weights. Rerun inference from the dev allowlist with `DAFUSION_KEEP_SOFT_MASKS=1`, `DAFUSION_CROP_TO_VALID=1` and `DAFUSION_POSTPROC_V2=configs/postproc/postproc_ocid.json`. Cropping precedes inference. Preserve our GT, 748 images, 720-image OF/BF denominator and 5,251 adjacency pairs. Use separate output tags. Report each checkpoint’s paired change under the complete inference recipe. Exclude threshold sweeps and full-OCID enumeration. [Upstream invocation](../DA-Fusion/README.md) · [Crop implementation](../DA-Fusion/dafusion/dafusion/eval/benchmark.py)

For the talk, the supplied matched-dev comparison is stronger than subtracting 89.19 from the paper’s 92.1. LDResCP led unrefined UCN and MSMFormer on mean OF/BF, trailed both refined versions on OF, and had higher merge than unrefined UCN. Label 92.1 separately with its split, backbone, training data and inference recipe.

**Confidence:** high on the comparisons and checkpoint logic. Timing and capacity are moderate-confidence estimates until Claude verifies live storage, checkpoint availability and classmate throughput.
