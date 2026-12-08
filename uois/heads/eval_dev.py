"""OCID DEV-only evaluation of original UCN or UCN+head, mirroring fcn/test_dataset.test_segnet exactly
(clustering_features 100 seeds -> filter_labels_depth(0.5) for OCID -> metrics; crop refinement with the ORIGINAL
UCN crop network -> metrics). Per-image RNG fixed (seed = image index) so variants differ only by the head.
Never touches the sealed split. Writes merge_metric-compatible npz (pred0, pred1, gt, relname).

usage: eval_dev.py --tag orig                       (original UCN)
       eval_dev.py --tag HG_s11 --head runs/heads_s11/HG_step2000.pth
       eval_dev.py --cache_only                     (build the dev input cache once)
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from common import U, load_cfg, build_ucn, Head, HeadNet, CK_FULL, CK_CROP

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="orig")
ap.add_argument("--head", default=None)
ap.add_argument("--no_crop", action="store_true")
ap.add_argument("--cache_only", action="store_true")
ap.add_argument("--ocid", default="/opt/uoisl/OCID-dataset")
ap.add_argument("--cache", default="/opt/uoisl/ocid_dev_cache")
a = ap.parse_args()

cfg = load_cfg("TEST")
from fcn.test_dataset import clustering_features, filter_labels_depth, crop_rois, match_label_crop  # noqa: E402
from utils.evaluation import multilabel_metrics  # noqa: E402

DEV = sorted(l.strip() for l in open(f"{U}/old/results/splits/ocid_dev.txt") if l.strip())


def build_cache():
    import datasets
    from datasets.ocid_object import OCIDObject
    ds = OCIDObject("test")  # repo data/OCID symlink -> a.ocid, so sample['filename'] is relative ('ARID10/...')
    keep = [p for p in ds.image_paths if str(p).split("/data/OCID/", 1)[1].rsplit("/rgb/", 1)[0] in set(DEV)]
    ds.image_paths, ds._size = keep, len(keep)
    os.makedirs(a.cache, exist_ok=True)
    for i in range(len(ds)):
        s = ds[i]
        np.savez(f"{a.cache}/{i:04d}.npz", image=s["image_color"].numpy(), depth=s["depth"].numpy(),
                 label=s["label"].numpy(), filename=s["filename"])
    print("CACHED", len(ds), "dev images (expected 748)")


if a.cache_only or not os.path.exists(f"{a.cache}/0747.npz"):
    build_cache()
    if a.cache_only:
        sys.exit(0)

files = sorted(f for f in os.listdir(a.cache) if f.endswith(".npz"))
assert len(files) == 748, len(files)
ucn = build_ucn(CK_FULL)
head = None
if a.head:
    head = Head().cuda().eval()
    head.load_state_dict(torch.load(a.head, map_location="cuda"))
net = HeadNet(ucn, head).eval()
net_crop = None if a.no_crop else HeadNet(build_ucn(CK_CROP)).eval()

pred_dir = f"{U}/preds/{a.tag}"
os.makedirs(pred_dir, exist_ok=True)
sums = [{}, {}]
t0 = time.time()
for i, f in enumerate(files):
    z = np.load(f"{a.cache}/{f}")
    image = torch.from_numpy(z["image"])[None].cuda()
    depth = torch.from_numpy(z["depth"])[None].cuda()
    gt = z["label"].squeeze()
    torch.manual_seed(i); np.random.seed(i)
    features = net(image, None, depth).detach()
    out_label, _ = clustering_features(features, num_seeds=100)
    out_label = filter_labels_depth(out_label, depth, 0.5)
    prediction = out_label.squeeze().detach().cpu().numpy()
    m0 = multilabel_metrics(prediction, gt)
    out_label_refined = None
    if net_crop is not None:
        rgb_crop, out_label_crop, rois, depth_crop = crop_rois(image, out_label.clone(), depth)
        if rgb_crop.shape[0] > 0:
            features_crop = net_crop(rgb_crop, out_label_crop, depth_crop)
            labels_crop, _ = clustering_features(features_crop)
            out_label_refined, _ = match_label_crop(out_label, labels_crop.cuda(), out_label_crop, rois, depth_crop)
    pred1 = out_label_refined.squeeze().detach().cpu().numpy() if out_label_refined is not None else prediction.copy()
    m1 = multilabel_metrics(pred1, gt)
    for s_, m in ((0, m0), (1, m1)):
        for k, v in m.items():
            sums[s_][k] = sums[s_].get(k, 0) + float(v)
    rel = str(z["filename"])
    np.savez_compressed(f"{pred_dir}/{rel.replace('/', '__').replace('.png', '.npz')}", pred0=prediction.astype(np.int16),
                        pred1=pred1.astype(np.int16), gt=gt.astype(np.int16), relname=rel)
    if i % 100 == 0:
        print(f"[{i}/748] {time.time() - t0:.0f}s F0 {sums[0]['Objects F-measure'] / (i + 1):.4f}", flush=True)
res = {f"stage{s_}": {k: v / len(files) for k, v in sorted(sums[s_].items())} for s_ in (0, 1)}
res.update(tag=a.tag, head=a.head, n_images=len(files), sec=time.time() - t0)
os.makedirs(f"{U}/results/dev_eval", exist_ok=True)
json.dump(res, open(f"{U}/results/dev_eval/{a.tag}.json", "w"), indent=1)
print("RESULT", a.tag, "F0 %.4f F1 %.4f BF0 %.4f" % (res["stage0"]["Objects F-measure"], res["stage1"]["Objects F-measure"],
                                                     res["stage0"]["Boundary F-measure"]))
