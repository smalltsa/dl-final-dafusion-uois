"""Build RESULTS.md and results_table.csv from the dev-set evaluation summaries in uois/results/.

Usage (from the repo root):  python tools/compile_results.py
Reads only dev data (TOD-val, OCID-dev). It never reads sealed / OSD / TOD-test results (they are not in this repo).

Bundles (a run may appear in several; files are merged per run, first bundle that has a given file wins,
and the SELECTED.txt of every bundle that has one must agree):
  uois/results/daf_eval            training card "v100b" (canonical)
  uois/results/r14_incoming/<run>  runs trained on the second (old) V100 and delivered 12/07
  uois/results/daf_eval_parents    parent runs copied for paired comparisons (partial: OCID-dev only)
  uois/results/old_card            summaries pulled from the old V100 (expired 12/08)

Checkpoint: the one named in <run>__SELECTED.txt (TOD-val Overlap F of the 3/4 checkpoint vs final; a tie goes to
the earlier one; see uois/heads/eval_worker.sh). Merge rate: merge_<set>/summary.json, exact key "<set>|stage0|d2",
field merged_pair_rate. Outputs are written only after every run has been read and checked.
"""
import csv
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "uois", "results")
N_IMAGES = {"todval": 2100, "ocid_dev": 748}

# Variant -> (one-change parent, description). Checked against uois/results/run_configs.json (resolved config.yaml of
# 59 runs) and the code in DA-Fusion/dafusion/dafusion (switches marked "DL-final"). The four old-card r14 runs without a
# dumped config (LD_s11, LDepthRes_s11, LRGB30_s11, LDepthResRGB30_s22) follow their queue lines in DAF_LOG.md.
VARIANTS = {
    "A": (None, "DA-Fusion-T baseline trained on TOD: dual Swin-T, deformable self (DS) + cross (DC) fusion, no boundary loss"),
    "B": ("A", "A + boundary head on fused res2 (BOUNDARY_WEIGHT 5, max-pool target downsampling)"),
    "C": ("B", "B + contact-seam weighting of boundary pixels (lambda 4, seam radius 3 px), same total positive weight as B"),
    "L2": ("C", "C with lambda 2"),
    "CGEO": ("C", "C + seam weights re-ranked by clean-depth gap"),
    "BNEAR": ("B", "B with nearest-neighbour target downsampling (upstream behaviour)"),
    "DHEAD": ("B", "B with the boundary head on the depth branch res2 (BOUNDARY_SOURCE depth_res2)"),
    "LOCAL": ("A", "A with DC_MODE local: same-position fusion norm(rgb + proj(cat(rgb, d))) instead of deformable cross-attention"),
    "BLOCAL": ("B", "B + DC_MODE local"),
    "LD": ("BLOCAL", "B + DC_MODE local + boundary head on depth res2 (= LOCAL + DHEAD)"),
    "LDepthRes": ("LOCAL", "A + DC_MODE local_depth: same-position fusion anchored on depth, norm(d + proj(cat(rgb, d)))"),
    "LDRes": ("LD", "LD with DC_MODE local_depth"),
    "LDCP": ("LD", "LD + copy-paste augmentation (p 0.5, n 3)"),
    "LDResCP": ("LDRes", "LDRes + copy-paste (p 0.5, n 3)"),
    "LDepthResCP": ("LDepthRes", "LDepthRes + copy-paste (p 0.5, n 3)"),
    "LDepthResRGB30": ("LDepthRes", "LDepthRes + RGB modality dropout 0.3"),
    "ACP": ("A", "A + copy-paste (p 0.5, n 3), fusion unchanged (r18 control)"),
    "LCP": ("LOCAL", "LOCAL + copy-paste (p 0.5, n 3)"),
    "LCP80": ("LOCAL", "LOCAL + copy-paste (p 0.8, n 5)"),
    "LRGB30": ("LOCAL", "LOCAL + RGB modality dropout 0.3"),
    "LRGB50": ("LOCAL", "LOCAL + RGB modality dropout 0.5"),
    "LFreeze": ("LOCAL", "LOCAL with the RGB Swin backbone frozen"),
    "LNormals": ("LOCAL", "LOCAL with depth encoded as depth + surface normals"),
    "LSupport": ("LOCAL", "LOCAL + support-surface (table) re-texturing augmentation"),
    "LCycle": ("LOCAL", "LOCAL, short schedule (7.5k iters, lr 3e-5, warmup 200)"),
    "LDRes12k": ("LDRes", "LDRes with 12k instead of 20k iterations (cosine compressed; selection ckpt model_0008999) - compute comparison"),
    "FusedResCP": ("LDResCP", "LDResCP with the boundary head on fused res2 instead of depth res2 (BOUNDARY_SOURCE fused)"),
    "LDResCP12k": ("LDResCP", "LDResCP with 12k instead of 20k iterations (selection ckpt model_0008999) - compute comparison"),
    "DEPTH": ("A", "depth-only input (single modality: the fusion stages are bypassed)"),
    "DepthB": ("DEPTH", "depth-only input + boundary head (weight 5)"),
    "RGB": ("A", "RGB-only input (single modality: the fusion stages are bypassed)"),
    "NODS": ("A", "A without the per-modality deformable self-attention (USE_DS False)"),
    "GPRIOR": ("A", "A + depth-distance geometry prior in attention"),
    "HOLE": ("A", "A without the depth-hole augmentation pattern"),
    "IMP90": ("A", "A with Mask2Former importance-sample ratio 0.9"),
    "DROPD": ("A", "A + depth modality dropout 0.15"),
    "A12k": ("A", "A with 12k instead of 20k iterations (r26 control for LDResCP12k; selection ckpt model_0008999)"),
    "A60k": ("A", "A with 60k instead of 20k iterations (r19 / r20: is the baseline only under-trained?)"),
    "ACP60k": ("ACP", "ACP with 60k iterations (r20, teammates' cards)"),
    "LDRes60k": ("LDRes", "LDRes with 60k iterations (r20, teammates' cards)"),
    "LDResCP60k": ("LDResCP", "LDResCP with 60k iterations (r19 / r20)"),
    "HoleMix": ("LDResCP", "LDResCP + mixed depth-hole augmentation (INPUT.DEPTH_HOLE_MIX, r22)"),
    "PairSep": ("LDResCP", "LDResCP + pair-separation loss on adjacent GT objects (MODEL.DAFUSION.PAIR_SEP_WEIGHT, r22)"),
    "ValidGate": ("LDResCP", "LDResCP + validity-gated depth residual in the fusion (MODEL.DAFUSION.VALID_GATE, r22)"),
    "UA": ("A", "A trained on UOAIS-Sim, the paper's training set, instead of TOD (r25; TOD-val is out of domain for this run)"),
    "ULDResCP": ("LDResCP", "LDResCP trained on UOAIS-Sim instead of TOD (r25; TOD-val is out of domain for this run)"),
    "SA12k": ("A12k", "A12k with dual Swin-S instead of Swin-T backbones (r29 supplement)"),
    "SLDResCP12k": ("LDResCP12k", "LDResCP12k with dual Swin-S instead of Swin-T backbones (r29 supplement)"),
}

# R15 (uois/results/R15_RULE.md): candidate list order is the last tie-break.
R15_CANDIDATES = ["LD", "LDepthRes", "LDCP", "LRGB50", "LDRes", "LDResCP"]
R15_SEEDS = ["s11", "s33"]

BUNDLES = [("v100b", os.path.join(RES, "daf_eval"), False),
           ("r14", os.path.join(RES, "r14_incoming"), True),
           ("parents", os.path.join(RES, "daf_eval_parents"), False),
           ("old_card", os.path.join(RES, "old_card"), False)]


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def collect_dirs():
    """run -> list of (bundle tag, directory) that hold its SELECTED.txt, in bundle order."""
    dirs = defaultdict(list)
    for tag, d, per_run_dir in BUNDLES:
        if not os.path.isdir(d):
            continue
        if per_run_dir:
            cands = [(n, os.path.join(d, n)) for n in sorted(os.listdir(d))]
        else:
            cands = [(m.group(1), d) for f in sorted(os.listdir(d)) for m in [re.match(r"^(.+_s\d+)__SELECTED\.txt$", f)] if m]
        for run, rd in cands:
            if os.path.exists(os.path.join(rd, f"{run}__SELECTED.txt")):
                dirs[run].append((tag, rd))
    return dirs


def first(run, dirs, rel):
    """First bundle that has file <rel> for this run -> (tag, path) or (None, None)."""
    for tag, rd in dirs:
        p = os.path.join(rd, rel)
        if os.path.exists(p):
            return tag, p
    return None, None


def read_run(run, dirs, problems):
    sels = {}
    for tag, rd in dirs:
        sels[tag] = open(os.path.join(rd, f"{run}__SELECTED.txt"), encoding="utf-8").read().split()[0]
    if len(set(sels.values())) != 1:
        problems.append(f"{run}: SELECTED.txt disagrees between bundles {sels}")
    ckpt = next(iter(sels.values())).replace(".pth", "")
    row = {"run": run, "variant": run.rsplit("_s", 1)[0], "seed": "s" + run.rsplit("_s", 1)[1], "ckpt": ckpt, "bundles": set()}
    for dset, key in (("todval", "tod"), ("ocid_dev", "ocid")):
        tag, jp = first(run, dirs, f"{run}__{ckpt}__{dset}.json")
        if jp:
            j = load_json(jp)
            bad = [f for f, want in (("data", dset), ("ckpt", ckpt + ".pth"), ("n_images", N_IMAGES[dset])) if j.get(f) != want]
            if j.get("tag") not in (None, f"{run}__{ckpt}"):
                bad.append("tag")
            if bad:
                problems.append(f"{run}: {os.path.relpath(jp, ROOT)} has unexpected {bad}")
            else:
                row[f"{key}_OF"] = 100 * j["Objects F-measure"]
                row[f"{key}_BF"] = 100 * j["Boundary F-measure"]
                row[f"{key}_P75"] = 100 * j["obj_detected_075_percentage"]
                row["bundles"].add(tag)
        tag, mp = first(run, dirs, os.path.join(f"{run}__{ckpt}__merge_{dset}", "summary.json"))
        if mp:
            s = load_json(mp)
            k = f"{dset}|stage0|d2"
            if k not in s:
                problems.append(f"{run}: {os.path.relpath(mp, ROOT)} lacks key {k!r}")
            else:
                v = s[k]
                if v.get("images") != N_IMAGES[dset]:
                    problems.append(f"{run}: {os.path.relpath(mp, ROOT)} images={v.get('images')} (want {N_IMAGES[dset]})")
                else:
                    row[f"{key}_merge"] = 100 * v["merged_pair_rate"]
                    row[f"{key}_merged_pairs"] = v["merged_pairs"]
                    row[f"{key}_missed"] = 100 * v["missed_rate"]
                    row[f"{key}_overseg"] = 100 * v["overseg_rate"]
                    row["bundles"].add(tag)
    row["bundles"] = "+".join(t for t, _, _ in BUNDLES if t in row["bundles"]) or "-"
    return row


def ocid_complete(r):
    return r is not None and all(k in r for k in ("ocid_OF", "ocid_BF", "ocid_merge"))


def f(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def sgn(x):
    return "–" if x is None else f"{x:+.2f}"


def r15_table(rows):
    """Implements R15_RULE.md. Returns (markdown lines, winner, notes)."""
    L = ["| candidate | s11 OF / BF / merge | s33 OF / BF / merge | mean merge | mean ΔOF vs LD | mean ΔBF vs LD | status |",
         "|---|---|---|---|---|---|---|"]
    ld = {s: rows.get(f"LD_{s}") for s in R15_SEEDS}
    ld_ok = all(ocid_complete(ld[s]) for s in R15_SEEDS)
    ranked = []
    for idx, c in enumerate(R15_CANDIDATES):
        cells, per_seed_lower, merges, bfs, ofs, dof, dbf = [], True, [], [], [], [], []
        for s in R15_SEEDS:
            r = rows.get(f"{c}_{s}")
            if ocid_complete(r):
                cells.append(f"{f(r['ocid_OF'])} / {f(r['ocid_BF'])} / {f(r['ocid_merge'])}")
                merges.append(r["ocid_merge"]); bfs.append(r["ocid_BF"]); ofs.append(r["ocid_OF"])
                if c != "LD" and ocid_complete(ld[s]):
                    dof.append(r["ocid_OF"] - ld[s]["ocid_OF"])
                    dbf.append(r["ocid_BF"] - ld[s]["ocid_BF"])
                    per_seed_lower &= r["ocid_merge"] < ld[s]["ocid_merge"]
            else:
                cells.append("pending / incomplete")
        complete = len(merges) == len(R15_SEEDS)
        mm = sum(merges) / len(merges) if complete else None
        mof = sum(dof) / len(dof) if len(dof) == len(R15_SEEDS) else None
        mbf = sum(dbf) / len(dbf) if len(dbf) == len(R15_SEEDS) else None
        if c == "LD":
            status = "reference (winner if no challenger qualifies)" if ld_ok else "INCOMPLETE reference: comparison unverifiable"
        elif not complete:
            status = "not eligible yet (seed missing)"
        elif not ld_ok:
            status = "unverifiable (LD incomplete)"
        elif per_seed_lower and mof >= 0 and mbf >= 0:
            status = "qualifies"
            # winner = lowest mean merge; ties -> highest mean BF -> highest mean OF -> list order
            ranked.append((mm, -sum(bfs) / len(bfs), -sum(ofs) / len(ofs), idx, c))
        else:
            why = [] if per_seed_lower else ["merge not below LD on every seed"]
            why += [] if mof >= 0 else ["mean ΔOF < 0"]
            why += [] if mbf >= 0 else ["mean ΔBF < 0"]
            status = "does not qualify (" + "; ".join(why) + ")"
        L.append(f"| {c} | {cells[0]} | {cells[1]} | {f(mm)} | {sgn(mof)} | {sgn(mbf)} | {status} |")
    ranked.sort()
    winner = ranked[0][4] if ranked else ("LD" if ld_ok else None)
    return L, ranked, winner


def main():
    dirs = collect_dirs()
    problems = []
    rows = {r: read_run(r, dirs[r], problems) for r in dirs}
    order = list(VARIANTS)
    unknown = sorted({rows[r]["variant"] for r in rows} - set(order))
    if unknown:
        problems.append(f"variants missing from VARIANTS: {unknown}")
    names = sorted(rows, key=lambda r: (order.index(rows[r]["variant"]) if rows[r]["variant"] in order else 99, rows[r]["seed"]))

    cols = ["run", "variant", "seed", "ckpt", "tod_OF", "tod_BF", "tod_merge", "ocid_OF", "ocid_BF", "ocid_P75",
            "ocid_merge", "ocid_merged_pairs", "ocid_missed", "ocid_overseg", "bundles"]
    csv_rows = [[(f"{rows[r][c]:.3f}" if isinstance(rows[r].get(c), float) else rows[r].get(c, "")) for c in cols] for r in names]

    L = ["# RESULTS — all dev-set numbers (auto-generated)", "",
         "Generated by `python tools/compile_results.py` from `uois/results/`. Do not edit by hand; re-run the script.", "",
         "- **TOD-val**: 300 held-out TOD training scenes x 7 views = 2,100 images (synthetic, same domain as training).",
         "- **OCID-dev**: 748 real OCID images, 28 scene groups (the dev split of our OCID split; the other 61 groups = sealed, not here).",
         "- **OF / BF** = Overlap / Boundary F-measure (%). **P75** = % of objects detected with F-measure above 0.75 "
         "(`obj_detected_075_percentage` of UCN's `multilabel_metrics`, used for every model).",
         "- **merge** = % of adjacent GT object pairs (gap <= 3 px, d = 2) predicted as one object (`merged_pairs` / 5,251 on OCID-dev). "
         "Lower is better. **missed / overseg** = % of GT objects lost / split.",
         "- Checkpoint per run (`*_SELECTED.txt`): the 3/4 checkpoint (`0014999` for 20k runs) vs `final`, higher TOD-val Overlap F wins, "
         "a tie goes to the earlier one.",
         "- Standard runs: 20k iterations, batch 2, base lr 1e-4 cosine, warmup 1,000, AMP, checkpoint every 2,500 "
         "(set by `uois/scripts/daf_worker.sh`). Exceptions: LCycle (7.5k iterations), A12k / LDRes12k / LDResCP12k / SA12k / SLDResCP12k (12k, checkpoint every 3,000), the *60k variants (60k iterations).",
         "- Eval protocol (all runs): score > 0.50, no plane rejection, no test-time augmentation.",
         "- Seeds s11 / s22 / s33 / s44 are training seeds. Seed-to-seed spread is large (A alone: OCID-dev merge "
         "21.6 / 25.0 / 29.5 / 26.8 at s11 / s22 / s33 / s44), so compare runs **with the same seed**. Single-seed variants are screens.", ""]

    if problems:
        L += ["## ⚠ Input problems (fix before using these tables)", ""] + [f"- {p}" for p in problems] + [""]

    L += ["## Final-model selection (R15 rule, frozen 12/08 00:35 in `uois/results/R15_RULE.md`)", "",
          "Candidates ranked on OCID-dev, seeds s11 + s33 only, selected checkpoints. A challenger qualifies if both seeds are complete, "
          "its merge is lower than LD on **each** seed, and its mean ΔOF >= 0 and mean ΔBF >= 0 vs LD. Winner = lowest mean merge; "
          "ties -> highest mean BF -> highest mean OF -> candidate list order. If none qualifies, the winner is LD.", ""]
    t, ranked, winner = r15_table(rows)
    L += t + [""]
    pending = [c for c in R15_CANDIDATES if not all(ocid_complete(rows.get(f"{c}_{s}")) for s in R15_SEEDS)]
    if ranked:
        L.append("Order among qualifying candidates: " + " < ".join(f"{c} ({m:.3f})" for m, _, _, _, c in ranked) + ".")
    L.append(f"Winner if the rule were applied to these inputs: **{winner or 'undetermined (LD incomplete)'}**"
             + (f" (still incomplete, hence not eligible: {', '.join(pending)})." if pending else "."))
    L += ["The rule is applied **once**, at the first check at/after Wed 12/09 08:00 Taipei; every candidate's inputs and eligibility "
          "are logged in `uois/results/DAF_LOG.md`. An incomplete challenger at that moment is not eligible.", ""]

    L += ["## Variants", "", "| variant | parent (one change) | what changes | seeds with results |", "|---|---|---|---|"]
    seeds_by_v = defaultdict(list)
    for r in names:
        seeds_by_v[rows[r]["variant"]].append(rows[r]["seed"])
    for v, (p, desc) in VARIANTS.items():
        L.append(f"| {v} | {p or '—'} | {desc} | {', '.join(seeds_by_v.get(v, [])) or 'none yet'} |")
    L += [""]

    L += ["## All runs", "",
          "| run | ckpt | TOD OF | TOD BF | TOD merge | OCID OF | OCID BF | OCID P75 | OCID merge | OCID missed | OCID overseg | bundles |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in names:
        x = rows[r]
        L.append(f"| {r} | {x['ckpt'].replace('model_', '')} | {f(x.get('tod_OF'))} | {f(x.get('tod_BF'))} | {f(x.get('tod_merge'))} | "
                 f"{f(x.get('ocid_OF'))} | {f(x.get('ocid_BF'))} | {f(x.get('ocid_P75'))} | {f(x.get('ocid_merge'))} | "
                 f"{f(x.get('ocid_missed'))} | {f(x.get('ocid_overseg'))} | {x['bundles']} |")
    L += ["", "`bundles` = where the numbers were read from (not necessarily the card that trained the run; see DAF_LOG.md).", ""]

    L += ["## Same-seed differences vs the one-change parent (OCID-dev, percentage points)", "",
          "Δ = run − parent with the same seed. Negative Δmerge is good, positive ΔOF / ΔBF is good.", "",
          "| variant | parent | seed | ΔOF | ΔBF | Δmerge |", "|---|---|---|---|---|---|"]
    for v, (p, _) in VARIANTS.items():
        if not p:
            continue
        for r in names:
            x = rows[r]
            pr = rows.get(f"{p}_{x['seed']}")
            if x["variant"] == v and ocid_complete(x) and ocid_complete(pr):
                L.append(f"| {v} | {p} | {x['seed']} | {sgn(x['ocid_OF'] - pr['ocid_OF'])} | {sgn(x['ocid_BF'] - pr['ocid_BF'])} | "
                         f"{sgn(x['ocid_merge'] - pr['ocid_merge'])} |")
    L += [""]

    # write both outputs only now, after everything was read and checked
    with open(os.path.join(ROOT, "results_table.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(csv_rows)
    with open(os.path.join(ROOT, "RESULTS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"{len(names)} runs -> RESULTS.md, results_table.csv; R15 winner on these inputs: {winner}; problems: {len(problems)}")
    for p in problems:
        print("  PROBLEM", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
