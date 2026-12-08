"""CGEO acceptance (Codex r4 spec step 4): synthetic cases + 200 fixed augmented TOD train images.
Gate: valid seam cells >= 25% of all seam cells AND not every image constant -> GO, else skip the 20k run."""
import os, sys, json, numpy as np, torch, torch.nn.functional as F
import dafusion.modeling, dafusion.data  # noqa: F401
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog
from dafusion.config import add_dafusion_config
from dafusion.data.dataset_mappers.dafusion_mapper import DAFusionDatasetMapper
from dafusion.modeling.boundary_head import contact_boundary_target, contact_weighted_bce, seam_geometry_multiplier

OUT = "/root/uois/results/cgeo_check"; os.makedirs(OUT, exist_ok=True)
LAM, R, DOWN = 4.0, 3, "max"
dev = "cuda"
res = {}


def cells(masks, depth, hw):
    e, s = contact_boundary_target(masks, hw, R, DOWN); s = s * e
    st = {}
    mult = seam_geometry_multiplier(masks, depth, s, R, 7, st)
    return e, s, mult, st


# ---------------- synthetic: A|B touching (big depth gap), C|D touching (small gap), E alone
H = W = 64
m = torch.zeros(5, H, W, dtype=torch.bool, device=dev)
m[0, 8:28, 4:20] = 1; m[1, 8:28, 20:36] = 1; m[2, 36:56, 4:20] = 1; m[3, 36:56, 20:36] = 1; m[4, 20:40, 44:60] = 1
step = torch.full((H, W), 2000.0, device=dev)
for i, z in enumerate([1000, 1500, 1000, 1010, 1200]):
    step[m[i]] = z
flat = torch.full((H, W), 1000.0, device=dev)
hole = torch.zeros(H, W, device=dev)
logits = torch.randn(1, 1, 16, 16, device=dev, generator=torch.Generator(dev).manual_seed(0))
base = float(contact_weighted_bce(logits, [m], 5.0, LAM, R, DOWN))
ok = True
for name, d in (("flat", flat), ("hole", hole)):
    e, s, mult, st = cells(m, d, (16, 16))
    l = float(contact_weighted_bce(logits, [m], 5.0, LAM, R, DOWN, depths=[d]))
    good = bool((mult == 1).all()) and abs(l - base) < 1e-6
    ok &= good; res[f"syn_{name}"] = dict(all_one=bool((mult == 1).all()), loss=l, loss_C=base, pass_=good)
e, s, mult, st = cells(m, step, (16, 16))
seam_cells = s[0] > 0
ab = torch.zeros(16, 16, dtype=torch.bool, device=dev); ab[2:7, 4:6] = 1          # around the A|B seam (col 20 / 4)
cd = torch.zeros(16, 16, dtype=torch.bool, device=dev); cd[9:14, 4:6] = 1          # around the C|D seam
mab, mcd = mult[0][ab & seam_cells], mult[0][cd & seam_cells]
scored = seam_cells & (mult[0] != 1)
l = float(contact_weighted_bce(logits, [m], 5.0, LAM, R, DOWN, depths=[step]))
good = len(mab) > 0 and len(mcd) > 0 and float(mab.min()) > 1 > float(mcd.max()) and abs(float(mult[0][seam_cells].mean()) - 1) < 1e-5
ok &= good
res["syn_step"] = dict(AB_mult=[round(float(x), 3) for x in mab], CD_mult=[round(float(x), 3) for x in mcd],
                       seam_mean=float(mult[0][seam_cells].mean()), n_scored=int(scored.sum()), loss=l, pass_=good)
m1 = m[4:5]
e, s, mult, st = cells(m1, step, (16, 16))
l1 = float(contact_weighted_bce(logits, [m1], 5.0, LAM, R, DOWN, depths=[step])); l0 = float(contact_weighted_bce(logits, [m1], 5.0, LAM, R, DOWN))
good = bool((mult == 1).all()) and abs(l1 - l0) < 1e-6; ok &= good
res["syn_noseam"] = dict(all_one=bool((mult == 1).all()), pass_=good)
print("SYNTHETIC", "ALL PASS" if ok else "FAILED", json.dumps(res, indent=0)[:1500])

# ---------------- 200 fixed augmented TOD train images
cfg = get_cfg(); add_dafusion_config(cfg); cfg.set_new_allowed(True)
cfg.merge_from_file("/root/uois/daf_cfg/tod_swinT_C.yaml"); cfg.MODEL.DAFUSION.BOUNDARY_SEAM_GEOMETRY = True; cfg.freeze()
mapper = DAFusionDatasetMapper(cfg, is_train=True)
dicts = DatasetCatalog.get(cfg.DATASETS.TRAIN[0])
pick = np.random.RandomState(0).permutation(len(dicts))
np.random.seed(0); torch.manual_seed(0)
tot = dict(images=0, with_seam=0, seam_cells=0, geo_cells=0, varied=0, const_with_geo=0)
mults, shown = [], 0
for j in pick:
    if tot["images"] >= 200:
        break
    dd = mapper(dicts[int(j)])
    if dd is None:
        continue
    tot["images"] += 1
    gm = dd["instances"].gt_masks.to(dev); sd = dd["seam_depth"].to(dev)
    h0, w0 = gm.shape[-2:]; Hp, Wp = (h0 + 31) // 32 * 32, (w0 + 31) // 32 * 32
    pm = torch.zeros((len(gm), Hp, Wp), dtype=torch.bool, device=dev); pm[:, :h0, :w0] = gm
    pd = torch.zeros((Hp, Wp), device=dev); pd[:h0, :w0] = sd
    if len(gm) == 0:
        continue
    e, s, mult, st = cells(pm, pd, (Hp // 4, Wp // 4))
    if s.sum() > 0:
        tot["with_seam"] += 1
    tot["seam_cells"] += int(s.sum()); tot["geo_cells"] += int(st.get("geo_cells", 0))
    sc = s[0] > 0
    if st.get("geo_cells", 0) >= 2:
        v = mult[0][sc & (mult[0] != 1)]
        if len(v) and float(v.max() - v.min()) > 1e-6:
            tot["varied"] += 1; mults += v.tolist()
        else:
            tot["const_with_geo"] += 1
        if abs(float(mult[0][sc].mean()) - 1) > 1e-4:
            print("WEIGHT NOT CONSERVED", j, float(mult[0][sc].mean()))
    if shown < 4 and s.sum() > 20:                         # overlay: clean depth + GT edges + weighted seam cells
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        img = dd["image"].permute(1, 2, 0).numpy()
        ids = (gm.float() * torch.arange(1, len(gm) + 1, device=dev)[:, None, None]).amax(0).cpu().numpy()
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        ax[0].imshow(img); ax[0].set_title("augmented RGB")
        dv = sd.cpu().numpy(); ax[1].imshow(np.where(dv > 0, dv, np.nan), cmap="viridis")
        eg = (F.max_pool2d(torch.tensor(ids)[None, None].float(), 3, 1, 1) != -F.max_pool2d(-torch.tensor(ids)[None, None].float(), 3, 1, 1))[0, 0]
        ax[1].contour(eg.numpy(), levels=[0.5], colors="r", linewidths=0.4); ax[1].set_title("clean depth (mm) + GT instance edges (red)")
        mm = np.where(sc.cpu().numpy(), mult[0].cpu().numpy(), np.nan)
        ax[2].set_facecolor("black"); im = ax[2].imshow(mm, cmap="coolwarm", vmin=0.5, vmax=1.5); ax[2].set_title(f"CGEO multiplier, {int(sc.sum())} seam cells, mult {float(mult[0][sc].min()):.2f}-{float(mult[0][sc].max()):.2f}")
        plt.colorbar(im, ax=ax[2]); [(a.set_xticks([]), a.set_yticks([])) for a in ax]; plt.tight_layout()
        plt.savefig(f"{OUT}/overlay_{shown}.png", dpi=80); plt.close(); shown += 1
cov = tot["geo_cells"] / max(1, tot["seam_cells"])
tot.update(coverage=cov, mult_quantiles=np.quantile(mults, [0, .25, .5, .75, 1]).round(3).tolist() if mults else None,
           gate="GO" if (cov >= 0.25 and tot["varied"] > 0) else "SKIP")
json.dump(dict(synthetic=res, tod200=tot), open(f"{OUT}/cgeo_check.json", "w"), indent=1)
print("TOD200", json.dumps(tot))
