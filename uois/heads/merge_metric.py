"""Merge / over-segmentation / miss metric for UOIS (AGENT_TASK v2, section 5c).

Inputs: npz files written by uois_capture.py (pred0 = initial stage, pred1 = refined stage, gt = the repo
loader's processed GT, relname).  Object = any label != 0 (same as utils/evaluation.multilabel_metrics).

Definitions (d = dilation radius in px; two masks separated by a gap of g background px count as adjacent
iff g <= 2d - 1):
  adjacent pair : dilate(GT_a, d) & dilate(GT_b, d) non-empty        (image-space adjacency, NOT physical contact)
  merged pair   : one predicted mask covers > 50% of GT_a AND > 50% of GT_b
  merge event   : one predicted mask covers > 50% of >= 2 GT objects, at least one pair of them adjacent
  over-seg      : a GT object covered >= 20% by >= 2 different predicted masks
  missed        : a GT object with no predicted mask covering > 50%
A GT object can be both over-seg and missed (e.g. a 50/50 split); flags are kept separately, never summed.

usage:
  merge_metric.py --preds DIR [--preds DIR2 ...] --out OUTDIR [--d 1 2 4]
  merge_metric.py --selftest
"""
import os, sys, glob, csv, json, argparse, itertools
import numpy as np
import cv2

OCID_ROOT = os.environ.get("OCID_ROOT", "/workspace/uois/data/OCID-dataset")


def disk(d):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))


def analyse(pred, gt, d=2, raw=None):
    """Return (image_summary dict, list of pair dicts, list of per-object flag dicts)."""
    gt_ids = [int(i) for i in np.unique(gt) if i != 0]
    pr_ids = [int(i) for i in np.unique(pred) if i != 0]
    gmask = {g: gt == g for g in gt_ids}
    garea = {g: int(gmask[g].sum()) for g in gt_ids}
    # coverage[g][p] = |pred==p & gt==g| / |gt==g|
    cov = {g: {} for g in gt_ids}
    for g in gt_ids:
        vals, cnt = np.unique(pred[gmask[g]], return_counts=True)
        for v, c in zip(vals, cnt):
            if v != 0:
                cov[g][int(v)] = c / garea[g]
    k = disk(d)
    dil = {g: cv2.dilate(gmask[g].astype(np.uint8), k) > 0 for g in gt_ids}
    pairs = []
    adj_set = set()
    for a, b in itertools.combinations(gt_ids, 2):
        if (dil[a] & dil[b]).any():
            adj_set.add((a, b))
            merger = [p for p in cov[a] if cov[a][p] > 0.5 and cov[b].get(p, 0) > 0.5]
            p = merger[0] if merger else None
            pairs.append(dict(gt_a=a, gt_b=b, raw_a=raw.get(a) if raw else a, raw_b=raw.get(b) if raw else b,
                              merged=int(p is not None), pred_id=p if p is not None else -1,
                              cov_a=round(cov[a].get(p, 0), 4) if p is not None else round(max(cov[a].values(), default=0), 4),
                              cov_b=round(cov[b].get(p, 0), 4) if p is not None else round(max(cov[b].values(), default=0), 4),
                              area_a=garea[a], area_b=garea[b]))
    # merge events: predicted masks eating >= 2 GT objects with at least one adjacent pair among them
    events = []
    for p in pr_ids:
        eaten = [g for g in gt_ids if cov[g].get(p, 0) > 0.5]
        if len(eaten) >= 2 and any((a, b) in adj_set for a, b in itertools.combinations(sorted(eaten), 2)):
            events.append((p, eaten))
    flags = []
    for g in gt_ids:
        over = sum(1 for p, c in cov[g].items() if c >= 0.2) >= 2
        missed = not any(c > 0.5 for c in cov[g].values())
        flags.append(dict(gt=g, raw=raw.get(g) if raw else g, area=garea[g], overseg=int(over), missed=int(missed)))
    summ = dict(n_gt=len(gt_ids), n_pred=len(pr_ids), n_adj_pairs=len(pairs), n_merged_pairs=sum(x["merged"] for x in pairs),
                n_merge_events=len(events), n_objects_in_events=sum(len(e) for _, e in events),
                n_overseg=sum(f["overseg"] for f in flags), n_missed=sum(f["missed"] for f in flags))
    return summ, pairs, flags


def raw_id_map(relname, gt):
    """processed GT id -> raw OCID label id (mode of the raw label under the processed mask), for cross-frame dedup."""
    try:
        from PIL import Image
        p = os.path.join(OCID_ROOT, relname.replace("/rgb/", "/label/"))
        raw = np.array(Image.open(p))
        out = {}
        for g in np.unique(gt):
            if g == 0:
                continue
            v, c = np.unique(raw[gt == g], return_counts=True)
            out[int(g)] = int(v[c.argmax()])
        return out
    except Exception:
        return None


def scene_group(seq):
    return seq.replace("/top/", "/").replace("/bottom/", "/")


def run(pred_dirs, out, ds):
    os.makedirs(out, exist_ok=True)
    allsum = {}
    for pdir in pred_dirs:
        model = os.path.basename(pdir.rstrip("/"))
        files = sorted(glob.glob(pdir + "/*.npz"))
        for d in ds:
            img_rows, pair_rows, obj_rows = [], [], []
            for f in files:
                z = np.load(f, allow_pickle=False)
                rel = str(z["relname"]); seq = os.path.dirname(os.path.dirname(rel)); gt = z["gt"]
                raw = raw_id_map(rel, gt)
                for st in (0, 1):
                    s, pairs, flags = analyse(z[f"pred{st}"], gt, d=d, raw=raw)
                    base = dict(model=model, stage=st, d=d, scene_group=scene_group(seq), seq=seq, frame=os.path.basename(rel))
                    img_rows.append({**base, **s})
                    pair_rows += [{**base, **p} for p in pairs]
                    obj_rows += [{**base, **o} for o in flags]
            tag = f"{model}_d{d}"
            for name, rows in (("images", img_rows), ("pairs", pair_rows), ("objects", obj_rows)):
                if rows:
                    with open(f"{out}/{tag}_{name}.csv", "w", newline="") as fh:
                        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
            for st in (0, 1):
                I = [r for r in img_rows if r["stage"] == st]; P = [r for r in pair_rows if r["stage"] == st]
                merged = [p for p in P if p["merged"]]
                uniq = {(p["scene_group"], min(p["raw_a"], p["raw_b"]), max(p["raw_a"], p["raw_b"])) for p in merged}
                n_gt = sum(r["n_gt"] for r in I) or 1
                allsum[f"{model}|stage{st}|d{d}"] = dict(
                    images=len(I), gt_objects=sum(r["n_gt"] for r in I), adj_pairs=len(P), merged_pairs=len(merged),
                    merged_pair_rate=len(merged) / max(1, len(P)), merge_events=sum(r["n_merge_events"] for r in I),
                    unique_merged_pairs_dedup=len(uniq), scenes_with_merge=len({u[0] for u in uniq}),
                    overseg_rate=sum(r["n_overseg"] for r in I) / n_gt, missed_rate=sum(r["n_missed"] for r in I) / n_gt)
    json.dump(allsum, open(f"{out}/summary.json", "w"), indent=1)
    return allsum


# ---------------------------------------------------------------- self test (hand-computable cases)
def selftest():
    ok = True

    def check(name, got, exp):
        nonlocal ok
        good = all(got[k] == v for k, v in exp.items())
        ok &= good
        print(("PASS " if good else "FAIL ") + name, {k: got[k] for k in exp})

    H, W = 40, 60
    # 1) two touching 10x10 squares, one prediction covering both -> 1 adjacent pair, 1 merge, 1 event
    gt = np.zeros((H, W), np.int16); gt[10:20, 10:20] = 1; gt[10:20, 20:30] = 2
    pred = np.zeros_like(gt); pred[10:20, 10:30] = 5
    check("touching+merged", analyse(pred, gt, 2)[0], dict(n_adj_pairs=1, n_merged_pairs=1, n_merge_events=1, n_overseg=0, n_missed=0))
    # 2) perfect prediction -> adjacent but not merged
    check("touching+perfect", analyse(gt.copy(), gt, 2)[0], dict(n_adj_pairs=1, n_merged_pairs=0, n_merge_events=0, n_overseg=0, n_missed=0))
    # 3) gap rule: gap g adjacent iff g <= 2d-1  (d=2 -> g=3 adjacent, g=4 not)
    for g, exp in ((3, 1), (4, 0)):
        gt = np.zeros((H, W), np.int16); gt[10:20, 10:20] = 1; gt[10:20, 20 + g:30 + g] = 2
        check(f"gap{g}_d2", analyse(gt.copy(), gt, 2)[0], dict(n_adj_pairs=exp))
    gt = np.zeros((H, W), np.int16); gt[10:20, 10:20] = 1; gt[10:20, 22:32] = 2   # gap 2
    check("gap2_d1(not adj)", analyse(gt.copy(), gt, 1)[0], dict(n_adj_pairs=0))
    check("gap2_d2(adj)", analyse(gt.copy(), gt, 2)[0], dict(n_adj_pairs=1))
    # 4) three mutually adjacent objects merged by one mask -> 3 adjacent pairs, 3 merged pairs, 1 event (3 objects)
    gt = np.zeros((H, W), np.int16); gt[5:15, 5:15] = 1; gt[5:15, 15:25] = 2; gt[15:25, 5:25] = 3
    pred = np.zeros_like(gt); pred[5:25, 5:25] = 7
    check("three-way merge", analyse(pred, gt, 2)[0], dict(n_adj_pairs=3, n_merged_pairs=3, n_merge_events=1, n_objects_in_events=3))
    # 5) 50/50 split of one object -> over-seg AND missed (neither half > 50%)
    gt = np.zeros((H, W), np.int16); gt[10:20, 10:30] = 1
    pred = np.zeros_like(gt); pred[10:20, 10:20] = 1; pred[10:20, 20:30] = 2
    check("50/50 split", analyse(pred, gt, 2)[0], dict(n_overseg=1, n_missed=1, n_merged_pairs=0))
    # 6) 70/30 split -> over-seg but NOT missed
    pred = np.zeros_like(gt); pred[10:20, 10:24] = 1; pred[10:20, 24:30] = 2
    check("70/30 split", analyse(pred, gt, 2)[0], dict(n_overseg=1, n_missed=0))
    # 7) 85/15 split -> neither (second mask < 20%)
    pred = np.zeros_like(gt); pred[10:20, 10:27] = 1; pred[10:20, 27:30] = 2
    check("85/15 split", analyse(pred, gt, 2)[0], dict(n_overseg=0, n_missed=0))
    # 8) prediction covers 60% of A and 40% of B -> NOT a merge (B side <= 50%)
    gt = np.zeros((H, W), np.int16); gt[10:20, 10:20] = 1; gt[10:20, 20:30] = 2
    pred = np.zeros_like(gt); pred[10:20, 14:24] = 3; pred[10:20, 24:30] = 4
    check("60/40 straddle", analyse(pred, gt, 2)[0], dict(n_adj_pairs=1, n_merged_pairs=0, n_merge_events=0))
    # 9) non-adjacent objects merged (far apart) -> no adjacent pair, no event
    gt = np.zeros((H, W), np.int16); gt[5:10, 5:10] = 1; gt[30:35, 50:55] = 2
    pred = np.zeros_like(gt); pred[gt > 0] = 9
    check("far merge", analyse(pred, gt, 2)[0], dict(n_adj_pairs=0, n_merged_pairs=0, n_merge_events=0))
    # 10) object fully missed (pred background)
    gt = np.zeros((H, W), np.int16); gt[10:20, 10:20] = 1
    check("missed", analyse(np.zeros_like(gt), gt, 2)[0], dict(n_missed=1, n_overseg=0))
    print("SELFTEST", "ALL PASS" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="*", default=[])
    ap.add_argument("--out")
    ap.add_argument("--d", nargs="*", type=int, default=[1, 2, 4])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    print(json.dumps(run(a.preds, a.out, a.d), indent=1))
