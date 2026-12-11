"""r19-pp: OCID-dev with the authors' OCID inference recipe (crop to valid depth + postproc_v2), our GT and our metric.
usage: eval_daf_pp.py --run RUN_DIR --ckpt model_final.pth [--recipe authors|ours] [--limit N]. Dev only: images come from the dev label pack."""
import os, sys, json, time, argparse
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(k, "2")
for k in [k for k in os.environ if k.startswith("DAFUSION_") and k not in ("DAFUSION_DATASETS", "DAFUSION_CHECKPOINTS")]: del os.environ[k]
os.environ["DAFUSION_KEEP_SOFT_MASKS"] = "1"
import numpy as np, torch, imageio
torch.set_num_threads(2); os.nice(10)
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="model_final.pth")
ap.add_argument("--recipe", default="authors", choices=["authors", "ours"]); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
sys.path[:0] = ["/root/uois/repos/UnseenObjectClustering/lib"]
from utils.evaluation import multilabel_metrics
from detectron2.config import get_cfg
from detectron2.data import detection_utils as dutils
from dafusion.config import add_dafusion_config
from dafusion.engine.predictor import DAFusionPredictor
from dafusion.eval import postproc_v2 as pv2
from dafusion.eval.benchmark import pixel_area_cm2, valid_depth_bbox
P = json.load(open("/root/uois/repos/DA-Fusion/dafusion/configs/postproc/postproc_ocid.json")); P = {k: tuple(v) if isinstance(v, list) else v for k, v in P.items()}
run = os.path.normpath(a.run); tag = f"{os.path.basename(run)}__{a.ckpt[:-4]}"
cfg = get_cfg(); add_dafusion_config(cfg); cfg.set_new_allowed(True); cfg.merge_from_file(f"{run}/config.yaml"); cfg.MODEL.WEIGHTS = f"{run}/{a.ckpt}"; cfg.freeze()
net = DAFusionPredictor(cfg, dataset="ocid"); z = np.load("/root/uois/results/ocid_dev_labels.npz"); assert len(z["names"]) == 748
out = f"/opt/uoisl/preds_pp/{a.recipe}/{tag}" + (f"_limit{a.limit}" if a.limit else ""); os.makedirs(out, exist_ok=True)
def ours(inst, hw):
    keep = (inst.scores > .5).nonzero().flatten().tolist(); lab = np.zeros(hw, np.int16)
    if not keep: return lab
    s = inst.scores[keep].numpy(); m = inst.pred_masks[keep].numpy() > .5
    for i in sorted(range(len(keep)), key=lambda i: (s[i], -i)): lab[m[i]] = i + 1
    return lab
def authors(rgb, dep):   # mirrors benchmark._predict_raw (crop + paste back) and _finalize (v2 branch)
    h, w = dep.shape; y0, y1, x0, x1 = valid_depth_bbox(dep)
    if (y1 - y0) > 32 and (x1 - x0) > 32 and (y1 - y0, x1 - x0) != (h, w):
        inst = net(rgb[y0:y1, x0:x1], dep[y0:y1, x0:x1]); sub = inst.soft_masks; soft = torch.zeros((sub.shape[0], h, w), dtype=sub.dtype); soft[:, y0:y1, x0:x1] = sub
    else: inst = net(rgb, dep); soft = inst.soft_masks
    zm = dep.astype(np.float32) / 1000.; plane = pv2.fit_support_plane(zm) if P.get("plane_reject") else None
    return pv2.run(soft.numpy().astype(np.float32), inst.scores.numpy(), "ocid", P, area_cm2_map=pixel_area_cm2("ocid", dep, w, h), depth_valid=dep > 0, shape=(h, w), depth_z=zm, plane=plane).astype(np.int16)
sums, n, nobj, empty_pred, t0 = {}, 0, 0, 0, time.time()
for rel, gt in zip(z["names"], z["labels"]):
    if a.limit and n >= a.limit: break
    rel = str(rel); rgb = dutils.read_image(f"/opt/uoisl/OCID-dataset/{rel}", format=cfg.INPUT.FORMAT); dep = imageio.imread(f"/opt/uoisl/OCID-dataset/{rel.replace('/rgb/', '/depth/')}").astype(np.float32)
    assert dep.shape == gt.shape == rgb.shape[:2]
    pred = authors(rgb, dep) if a.recipe == "authors" else ours(net(rgb, dep), gt.shape)
    np.savez_compressed(f"{out}/{rel.replace('/', '__').rsplit('.', 1)[0]}.npz", pred0=pred, pred1=pred, gt=gt.astype(np.int16), relname=rel); n += 1
    if (gt != 0).any():
        nobj += 1
        for k, v in multilabel_metrics(pred, gt).items(): sums[k] = sums.get(k, 0.) + float(v)
    else: empty_pred += int((pred != 0).any())
res = {k: v / max(nobj, 1) for k, v in sorted(sums.items())}; res.update(tag=tag, recipe=a.recipe, postproc=P if a.recipe == "authors" else "score>0.50", n_images=n, n_images_with_objects=nobj, empty_views_with_prediction=empty_pred, sec=time.time() - t0)
R = "/root/uois/results/daf_eval_pp"; os.makedirs(R, exist_ok=True)
if not a.limit: json.dump(res, open(f"{R}/{tag}__{a.recipe}.json", "w"), indent=1, default=str)
print(f"RESULT {a.recipe} {tag} n {n}/{nobj} OF {100*res['Objects F-measure']:.2f} BF {100*res['Boundary F-measure']:.2f} | {res['sec']:.0f} s | max GPU {torch.cuda.max_memory_reserved()//2**20} MB | {out}", flush=True)
