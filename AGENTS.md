# AGENTS.md — handover for AI agents (Codex, Claude Code) and teammates

Read this file first, then `STATUS.md` (what is running now) and `RESULTS.md` (all numbers).
Human overview in Traditional Chinese: `README.md`.

## 1. Project in one paragraph

NYCU Deep Learning final project, team work. Paper: **DA-Fusion** (teamROBI, Seoul National University, ICRA 2025),
RGB-D **unseen object instance segmentation (UOIS)**: segment every object on a table, including objects never seen
in training. Course requirements: change the dataset, change the architecture and/or loss, train ourselves, and keep
a record of every attempt. Our setup: train DA-Fusion with a **dual Swin-T** backbone (87.5M params) on **TOD**
(Tabletop Object Dataset, synthetic) instead of the paper's UOAIS-Sim, and test on real data (**OCID**, **OSD**).
Main question: can we cut the most common real-world failure, **two touching objects predicted as one** ("merge"),
without losing overall accuracy? Presentation Mon 12/21 (15 min + 5 min Q&A).

## 2. Repository map

| path | what it is | where it lives on the training card |
|---|---|---|
| `DA-Fusion/` | upstream repo @ c5bf9e0 (commit 1, MIT) + our changes (commit 2, `git show HEAD~N` to read them) | `/root/uois/repos/DA-Fusion` |
| `uois/daf_cfg/` | training configs: `tod_swinT_A/B/C.yaml` (group A/B/C), `dafusion_rgbd_tod_swinT.yaml` | `/root/uois/daf_cfg` |
| `uois/heads/` | our tools: `eval_daf.py` (dev evaluation), `merge_metric.py` (merge rate), `eval_daf_sealed.py`, `daf_patch_*.py` (how the code patches were applied), unit tests `test_*.py` | `/root/uois/heads` |
| `uois/scripts/` | data download/extraction, worker, cutoff, sealed-batch runner, smoke tests | `/root/uois/scripts` |
| `uois/queue/` | **snapshots** of the run lists `runs_v100b.txt` (worker w1) and `runs_v100b_w2.txt` (w2), dispatcher, deadline guard, cutoff file (the live files are on the card) | `/root/uois/queue` |
| `uois/results/DAF_LOG.md` | **attempt log** (env, fixes, every plan round r9-r18, deviations) | `/root/uois/results` |
| `uois/results/DECISION.md` | earlier selection rules (R4 -> R5), seed-11 screen, stage 1/2 decisions | same |
| `uois/results/R15_RULE.md` | **frozen final-model rule** (sha256 bff240b6e8bf12d7..., locked copy `R15_RULE.locked.md`) | same |
| `uois/results/daf_eval*/`, `r14_incoming/`, `old_card/` | archive of per-run **dev** evaluation summaries (json, `SELECTED.txt`, merge `summary.json`); `run_configs.json` = resolved config of 59 runs | `/root/uois/results/...` |
| `uois/results/tod_{train,val}_scenes_v1.txt` | frozen TOD split: 10,285 train scenes / 300 val scenes (random, seed 0) | same |
| `tools/compile_results.py` | rebuilds `RESULTS.md` + `results_table.csv` from the summaries | — |
| `tools/pull_results.sh` | copies new summaries from the card (needs the owner's SSH access) | — |

Not in the repo (too big or machine-specific): datasets (`/root/uois/data`, ~42 GB), checkpoints (`/root/uois/runs/daf/<run>/`,
`model_final.pth` + `model_0014999.pth` kept per run), predictions, venv, sealed results.

**This repo is PUBLIC.** `tools/check_public.py` blocks sealed / test results, IP addresses and personal emails: CI runs it on every
push and PR (`.github/workflows/public-check.yml`); enable the same check before each commit with `git config core.hooksPath .githooks`.

## 3. Data and splits

- **Train**: TOD `training_set`, 10,285 scenes x 7 views = 71,995 images (`tod_train_scenes_v1.txt`).
- **TOD-val**: 300 other TOD training scenes x 7 = 2,100 images (`tod_val_scenes_v1.txt`, 0 overlap with train).
  **Staging matters**: the TOD loader (`DA-Fusion/dafusion/dafusion/data/datasets/register_tabletop.py`) takes every `scene_*` in its
  root, so training points `DAFUSION_DATASETS` at a train-only folder (`/opt/uoisl/tod_train_v1/tabletop_dataset_v5_public/training_set`
  on the card = exactly the 10,285 train scenes, checked 12/08; set in `uois/queue/daf_worker_w2.sh`). `/opt` is not persistent on
  these instances: rebuild it from `tod_train_scenes_v1.txt` if it is gone. The full extraction would leak the 300 val scenes.
- **OCID**: 2,390 real images split by scene group into **dev** (28 groups, 748 images) and **sealed** (61 groups, 1,642 images,
  12,300 objects). 0 shared groups/images (verified 12/08, `DAF_LOG.md`). The split manifests and label packs
  (`ocid_{dev,sealed}_labels.npz`) stay on the card, not in this repo.
- **OSD** and **TOD-test-300**: sealed. TOD-test-300 = the first 300 of the 4,000 TOD test scenes sorted by
  sha256(`"DAFusion-r10-TOD300/" + scene_basename`), all 7 views = 2,100 images (`uois/scripts/make_tod300.py`).
- Who chooses what: **TOD-val chooses checkpoints, OCID-dev chooses methods.** Sealed sets are never used for a choice.
  An earlier frozen s44 panel (pre-registered 12/05) **already ran** on the sealed sets in whole or part
  (v100b SEALED_DONE, old card SEALED_PARTIAL); its scores exist on the cards but stay **closed** (`R15_RULE.md`).
- Held-out caveat for the report: the upstream code's depth-noise augmentation uses measured OCID/OSD sensor characteristics
  (`DA-Fusion/dafusion/dafusion/data/depth_noise.py`), and the upstream README lists OSD benchmark numbers. "Held out" in this
  project means our own images and scores were never used for a choice, not that upstream never saw these datasets.

## 4. Training and evaluation protocol

- Init: Mask2Former COCO instance Swin-T weights duplicated into the RGB and depth branches. **Known upstream bug we fixed**:
  loading a remapped `.pkl` leaves all 117 pixel-decoder tensors random; we save the init as `.pth` with module metadata
  (`dafusion_swinT_dualinit_v2meta.pth`). Details in `DAF_LOG.md` (12/02).
- Standard runs: 20,000 iterations, batch 2, base lr 1e-4 cosine, warmup 1,000, AMP, checkpoint every 2,500 (passed on the command
  line by `uois/scripts/daf_worker.sh`, which overrides the YAML's batch 1 / period 5,000). Exceptions: LCycle (7.5k), LDRes12k / LDResCP12k (12k).
  One run ≈ 5 h 20 min on a V100 32 GB with two trainings sharing the card.
- Checkpoint: the 3/4 checkpoint (`model_0014999` for 20k runs) vs `model_final`, higher TOD-val Overlap F wins, a tie goes to the
  earlier one (`uois/heads/eval_worker.sh`, result in `<run>__SELECTED.txt`).
- Eval: score > 0.50, no plane rejection, no TTA (`heads/eval_daf.py`, which imports UCN's `multilabel_metrics`: the UCN repo must
  be on the path, `--ucn_lib`). Metrics: Overlap F (OF), Boundary F (BF), P75, and **merge rate** (`heads/merge_metric.py`):
  share of adjacent GT object pairs (gap <= 3 px, key `<set>|stage0|d2`) predicted as one object.
- Run name = `<VARIANT>_s<seed>`. Variants and their one-change parents: table in `RESULTS.md`; resolved configs of 59 runs in
  `uois/results/run_configs.json`. Always compare **same seed**: the baseline's seed-to-seed spread is larger than most effects
  (A: OCID-dev merge 21.6 / 25.0 / 29.5 / 26.8 at s11 / s22 / s33 / s44). Variants with one seed are screens only.

## 5. What we found so far (dev data only; see RESULTS.md for every number)

- **Boundary loss (B) and contact-seam loss (C) do not help reliably**: B−A and C−B change sign across seeds on OCID-dev merge.
- **LOCAL fusion helps on real data, every seed**: replacing deformable cross-attention with a same-position 1x1 fusion
  (LOCAL−A, 4/4 seeds) gives OCID-dev OF +3.8..+4.3, BF +6.4..+7.7; merge −3.24..+0.04 pp (s11 is slightly higher).
- **Boundary head on the depth branch (DHEAD−B), 4/4 seeds**: OF +2.1..+3.8, BF +2.6..+4.7, merge −8.25..−1.24 pp.
- **Anchoring the fusion on depth (local_depth)**: 8/8 same-seed pairs better (LDepthRes−LOCAL, LDRes−LD): OF +0.30..+4.22,
  BF +1.43..+6.28, merge −8.00..−0.59 pp. With copy-paste on it is 7/8: LDepthResCP−LCP 4/4 (merge −5.98..−1.92), LDResCP−LDCP 3/4
  (s22 goes the other way: OF −0.71, BF −1.07, merge +3.39).
- **Copy-paste augmentation**: 16/16 same-seed pairs better on all three numbers (LCP−LOCAL, LDCP−LD, LDResCP−LDRes, LDepthResCP−LDepthRes,
  4 seeds each): OF +0.06..+2.84, BF +0.07..+4.08, merge −7.85..−0.36 pp (mean −3.95). The size varies a lot with the seed. Complete 12/10.
- Combined: **LDResCP** (local_depth fusion + depth-branch boundary head + copy-paste, the R15 winner) has a 4-seed OCID-dev mean of
  OF 89.19 / BF 85.03 / merge 14.60 vs A 80.76 / 71.57 / 25.74. OCID-dev chose these methods, so these numbers are optimistic;
  the sealed panel checks five of these models on unseen data, but with one training seed (s44) and without A.
- Is the boundary head needed on top? LDepthResCP (no head) − LDResCP, 4 seeds: merge −0.91 / +0.34 / +2.97 / −0.46 (mean +0.49),
  OF −0.89..+0.07. No clear effect; without s33 the two are about equal. FusedResCP (head on the fused features) is running to finish this question.
- 12k instead of 20k iterations, 4 seeds each (s11 / s22 / s33 / s44). LDRes12k−LDRes: merge −3.41 / −3.37 / −3.12 / −0.34, OF +1.46 / +0.79 / +0.17 / −0.53,
  BF +1.03 / +0.39 / −0.19 / −1.42, TOD-val OF −0.35..−0.58. LDResCP12k−LDResCP: merge −1.12 / −3.58 / −3.29 / −4.36 (mean −3.09),
  OF −0.49 / +0.98 / +0.04 / +0.93, BF −1.08 / +1.57 / −1.26 / +0.97, TOD-val OF −0.61..−0.78. So 40 % less training lowers merge on 8/8 pairs (fresh seeds s55-s88, r30: LDResCP12k-LDResCP -0.63 / +3.22 / -2.59 / -1.64, mean -0.41, 3/4),
  OF / BF move both ways and synthetic TOD-val is always a little worse. Exploratory. Update 12/14: the owner chose LDResCP12k as the
  final model for the talk (r24 amendment 1); the 20k LDResCP stays the pre-registered R15 winner.
- Depth-only input (DEPTH−A, s11 / s22): OCID-dev OF +4.46 / +4.09 but merge +1.81 / +2.19, and worse on TOD-val.
  Our interpretation (not tested): the depth branch transfers better from synthetic to real, but without RGB more touching objects are merged.
- Copy-paste on the original architecture (ACP − A, r18, 4 seeds): merge +1.66 / −4.02 / −4.25 / −4.13 (mean −2.69), but OF −1.02 / −0.87 / +0.72 / −0.27,
  BF −1.23 / −0.15 / +0.08 / −0.55. By the r18 rule the 16/16 above is **not** extended to A: copy-paste helps OF/BF only together with the
  same-position fusion; on A it only lowers merging.
- Final model choice: R15 rule (section 6) picked LDResCP; the talk presents LDResCP12k, an exploratory re-selection on OCID-dev
  (`notes/r24_final_model_rule_1214.md`, see `STATUS.md`). Current standings are computed in `RESULTS.md`.

## 6. Rules every agent must follow

1. **Sealed data stays closed.** Do not open, read, list contents of, or compute anything from OCID-sealed, OSD or TOD-test
   results (`/root/uois/sealed`, old card `sealed/`) until the R15 winner, its checkpoints and the completed/missing cells are
   written down. Never use a sealed number for any choice (model, checkpoint, threshold, retry).
2. **The R15 rule is frozen.** Do not change it after seeing results. It is applied once, at the first check at/after
   Wed 12/09 08:00 (Taipei). Any deviation from a plan is written into `uois/results/DAF_LOG.md` **before** its result exists,
   labelled exploratory.
3. Train on TOD train only. TOD-val chooses checkpoints, OCID-dev chooses methods. No test data in training or selection.
4. Report every result in the direction it came out; no cherry-picking seeds. Paired comparisons use the same seed.
5. **One writer for the card.** The queue files and running workers on the GPU card are managed by the repo owner's agent
   session. Teammates and their agents: propose changes (issue / PR / notes), do not edit live queue files on the card.
6. Training cutoff: no run may start after **Sun 12/13 06:00** (Taipei; moved by r16-r19, see DAF_LOG) — enforced by `queue/train_cutoff.txt` in `train_net.py`
   and by `deadline_guard.sh`.
7. Never commit datasets, checkpoints, sealed results, SSH details or personal information.

## 7. How to update and extend

- New results on the card -> `bash tools/pull_results.sh <ssh-host-alias>` (owner only) -> `python tools/compile_results.py`
  -> commit `uois/results/` + `RESULTS.md` + `results_table.csv`.
- New idea -> write it in `notes/` (brief: hypothesis, one-change parent, seeds, cost in GPU hours, what result would change
  our conclusion) and get it reviewed before any GPU time is spent.
- Code changes to DA-Fusion: add a config switch whose **default keeps the old behaviour** (pattern in `config.py`, all switches
  marked `DL-final`), add a smoke test (see `queue/smoke_r15.sh`), never change the behaviour of a running variant.

## 8. Working as Claude + Codex together

The owner's workflow (keep it): **Codex plans and reviews, Claude executes and verifies.**

- Codex (`codex` CLI, reads this AGENTS.md automatically): write plans and reviews to `notes/codex_<topic>_<date>.md`.
  Good jobs: design the next experiment, review a rule before it is frozen, check a results write-up against `RESULTS.md`.
- Claude Code (reads `CLAUDE.md`, which imports this file): run commands, apply changes, check Codex's claims against the code
  and the actual numbers, keep `DAF_LOG.md`, `STATUS.md` and `RESULTS.md` current.
- Each side checks the other: numbers quoted in any plan or slide must be traceable to `results_table.csv` or a json in
  `uois/results/`. Disagreements go into the note with both views; the owner decides.
