"""[SEALED copy made by make_sealed_eval.py; dev runs keep using eval_daf.py]
Evaluate a trained DA-Fusion checkpoint (DL final), locked protocol of Codex round 3 (out_r3/codex.md, section 2).

Prediction: official DAFusionPredictor with the run's own config.yaml; RGB read like the training mapper
(detectron2 read_image, cfg.INPUT.FORMAT); raw depth in mm (imageio float32); dataset intrinsics by name.
Post-processing (the only one): keep Instances with score > 0.50 (top-100 from the config), pred_masks as given
(logit > 0); overlapping pixels go to the highest score, ties to the lower output index; labels 1..K, 0 = bg.
No plane_reject, no OCID override, no merging / size filters / TTA.
Scoring: UCN utils.evaluation.multilabel_metrics (same function as the UCN/MSMFormer reproduction), per image,
averaged over images that contain GT objects; empty views are reported separately (false-positive rate).
Writes merge_metric-compatible npz files (pred0 = pred1 = prediction, gt, relname).

usage: eval_daf.py --run RUN_DIR --ckpt model_0014999.pth --data todval|ocid_dev|osd [--limit N] [--tag TAG]
"""
import os, sys, json, time, argparse, glob
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True, choices=["todval", "ocid_dev", "osd", "ocid_sealed", "todtest"])
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--tag", default=None)
ap.add_argument("--thr", type=float, default=0.50)
ap.add_argument("--ucn_lib", default="/root/uois/repos/UnseenObjectClustering/lib")
ap.add_argument("--todval_root", default="/opt/uoisl/tod_val_v1/tabletop_dataset_v5_public/training_set")
ap.add_argument("--ocid_labels", default="/root/uois/results/ocid_dev_labels.npz")
ap.add_argument("--ocid_root", default="/opt/uoisl/OCID-dataset")
ap.add_argument("--osd_root", default="/opt/uoisl/OSD-0.20-depth")
ap.add_argument("--out_root", default="/root/uois")
ap.add_argument("--ocid_sealed_labels", required=True)
ap.add_argument("--todtest_root", required=True)
ap.add_argument("--pred_root", required=True)   # sealed predictions (npz)
ap.add_argument("--res_root", required=True)    # sealed result json, NOT results/daf_eval
a = ap.parse_args()

U = a.out_root
sys.path[:0] = [a.ucn_lib]
from utils.evaluation import multilabel_metrics  # noqa: E402  (UCN's metric, used for every model in this project)
from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import detection_utils as dutils  # noqa: E402
from dafusion.config import add_dafusion_config  # noqa: E402
from dafusion.engine.predictor import DAFusionPredictor  # noqa: E402
import imageio  # noqa: E402
from PIL import Image  # noqa: E402

run = os.path.normpath(a.run)
tag = a.tag or f"{os.path.basename(run)}__{os.path.splitext(a.ckpt)[0]}"
cfg = get_cfg(); add_dafusion_config(cfg)
cfg.set_new_allowed(True)
cfg.merge_from_file(os.path.join(run, "config.yaml"))
cfg.MODEL.WEIGHTS = os.path.join(run, a.ckpt)
cfg.freeze()
fmt = cfg.INPUT.FORMAT


def items():
    """yield (relname, rgb_path, depth_path, gt_label_array)"""
    if a.data in ("todval", "todtest"):
        root = a.todval_root if a.data == "todval" else a.todtest_root
        for scene in sorted(glob.glob(f"{root}/scene_*")):
            for v in range(7):
                rgb = f"{scene}/rgb_{v:05d}.jpeg"
                if not os.path.exists(rgb):
                    continue
                idx = np.array(Image.open(f"{scene}/segmentation_{v:05d}.png"))
                if idx.ndim == 3:
                    idx = idx[..., 0]
                gt = np.where(idx >= 2, idx, 0)          # 0 = background, 1 = table, >= 2 objects (TOD convention)
                yield f"{os.path.basename(scene)}/{v:05d}", rgb, f"{scene}/depth_{v:05d}.png", gt
    elif a.data in ("ocid_dev", "ocid_sealed"):
        z, root = np.load(a.ocid_labels if a.data == "ocid_dev" else a.ocid_sealed_labels), a.ocid_root   # 748 dev images; GT = the UCN loader's processed label (as in the repro)
        for rel, lab in zip(z["names"], z["labels"]):
            rel = str(rel)                              # e.g. ARID10/.../rgb/result_....png
            yield rel, f"{root}/{rel}", f"{root}/{rel.replace('/rgb/', '/depth/')}", lab
    else:
        root = a.osd_root
        for rgb in sorted(glob.glob(f"{root}/image_color/*.png")):
            name = os.path.basename(rgb)
            lab = np.array(Image.open(f"{root}/annotation/{name}"))
            yield name, rgb, f"{root}/disparity/{name}", lab


ds_name = {"todval": "tabletop", "ocid_dev": "ocid", "osd": "osd", "ocid_sealed": "ocid", "todtest": "tabletop"}[a.data]
pred_obj = DAFusionPredictor(cfg, dataset=ds_name)
out_dir = f"{a.pred_root}/{tag}/{a.data}"
os.makedirs(out_dir, exist_ok=True)


def to_label(inst, h, w):
    keep = (inst.scores > a.thr).nonzero().flatten().tolist() if len(inst) else []
    lab = np.zeros((h, w), np.int16)
    if not keep:
        return lab, 0
    scores = inst.scores[keep].numpy(); masks = inst.pred_masks[keep].numpy() > 0.5
    order = sorted(range(len(keep)), key=lambda i: (scores[i], -i))   # paint low score first; ties: lower index last (wins)
    for rank, i in enumerate(order):
        lab[masks[i]] = i + 1
    return lab, len(keep)


sums, n_obj_img, n_gt, empty = {}, 0, 0, {"n": 0, "with_pred": 0, "n_pred": 0}
t0 = time.time(); n = 0
for rel, rgb_p, d_p, gt in items():
    if a.limit and n >= a.limit:
        break
    rgb = dutils.read_image(rgb_p, format=fmt)
    depth = imageio.imread(d_p).astype(np.float32)
    inst = pred_obj(rgb, depth)
    pred, k = to_label(inst, *gt.shape)
    np.savez_compressed(f"{out_dir}/{rel.replace('/', '__').rsplit('.', 1)[0]}.npz", pred0=pred, pred1=pred,
                        gt=gt.astype(np.int16), relname=rel)
    g = len([i for i in np.unique(gt) if i != 0]); n_gt += g
    if g == 0:
        empty["n"] += 1; empty["with_pred"] += int(k > 0); empty["n_pred"] += k
    else:
        n_obj_img += 1
        for key, v in multilabel_metrics(pred, gt).items():
            sums[key] = sums.get(key, 0.0) + float(v)
    n += 1
    if n % 200 == 0:
        print(f"[{n}] {time.time() - t0:.0f}s  Overlap F {sums.get('Objects F-measure', 0) / max(n_obj_img, 1):.4f}", flush=True)
res = {k: v / max(n_obj_img, 1) for k, v in sorted(sums.items())}
res.update(tag=tag, run=run, ckpt=a.ckpt, data=a.data, thr=a.thr, n_images=n, n_images_with_objects=n_obj_img,
           n_gt_objects=n_gt, empty_views=empty["n"], empty_views_with_prediction=empty["with_pred"],
           empty_views_mean_predictions=empty["n_pred"] / max(empty["n"], 1), sec=time.time() - t0,
           input_format=fmt, protocol="codex_r3_locked: score>0.50, no plane_reject, no TTA; SEALED panel (Codex r9), one pass")
os.makedirs(a.res_root, exist_ok=True)
_dst = f"{a.res_root}/{tag}__{a.data}.json"
with open(_dst + ".tmp", "w") as _fh:
    json.dump(res, _fh, indent=1)
os.replace(_dst + ".tmp", _dst)   # atomic publish: a json exists only when complete
print("RESULT", tag, a.data, "n", n, "with objects", n_obj_img, "GT objects", n_gt,
      "Overlap F %.4f  Boundary F %.4f  %%75 %.4f" % (res.get("Objects F-measure", 0), res.get("Boundary F-measure", 0),
                                                    res.get("obj_detected_075_percentage", 0)),
      "| empty views", empty["n"], "with a prediction", empty["with_pred"], "| %.0f s" % res["sec"])
