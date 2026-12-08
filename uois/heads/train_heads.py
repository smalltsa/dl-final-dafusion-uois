"""Train H0 / H2D / HG residual heads together on ONE frozen UCN forward per batch (identical minibatches).

usage: train_heads.py --seed 11 --steps 2000 [--variants H0 H2D HG] [--bs 4] [--workers 4] [--out DIR] [--probe]
TOD train = training_set (scene folders); held-out diagnostics = TOD test_set (fixed 64 images, never OCID).
"""
import os, sys, time, json, argparse, random
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from common import U, load_cfg, build_ucn, Head, ucn_embedding, CK_FULL
from sampling import contact_band, geo_score, sample_labels

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--variants", nargs="+", default=["H0", "H2D", "HG"])
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--r", type=int, default=5)
ap.add_argument("--M", type=int, default=300)
ap.add_argument("--tod", default="/opt/uoisl/tabletop")
ap.add_argument("--out", default=None)
ap.add_argument("--probe", action="store_true", help="100 steps, timing breakdown only")
ap.add_argument("--eval_every", type=int, default=500)
a = ap.parse_args()
if a.probe:
    a.steps = 100
out = a.out or f"{U}/runs/heads_s{a.seed}" + ("_probe" if a.probe else "")
os.makedirs(out, exist_ok=True)
log = open(f"{out}/log.txt", "a")
def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); log.write(s + "\n"); log.flush()

cfg = load_cfg("TRAIN")
from datasets.tabletop_object import TableTopObject, compute_xyz  # noqa: E402
from networks.embedding import EmbeddingLoss  # noqa: E402
cv2.setNumThreads(0)


class TOD(TableTopObject):
    """UCN's own loader (same augmentation) + clean, un-noised XYZ for the sampling score only."""
    def __getitem__(self, idx):
        s = super().__getitem__(idx)
        scene_dir = self.scene_dirs[idx // self.NUM_VIEWS_PER_SCENE]
        d = cv2.imread(os.path.join(scene_dir, "depth_%05d.png" % (idx % self.NUM_VIEWS_PER_SCENE)), cv2.IMREAD_ANYDEPTH)
        s["xyz_clean"] = torch.from_numpy(compute_xyz((d / 1000.).astype(np.float32), self.params)).permute(2, 0, 1)
        return s


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def worker_init(wid):
    np.random.seed((torch.initial_seed() + wid) % 2 ** 32)


seed_all(a.seed)
train = TOD("train", a.tod)
g_loader = torch.Generator(); g_loader.manual_seed(a.seed)
loader = torch.utils.data.DataLoader(train, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     worker_init_fn=worker_init, generator=g_loader, persistent_workers=True,
                                     pin_memory=True)
ucn = build_ucn(CK_FULL)
for p in ucn.parameters():
    p.requires_grad_(False)
crit = EmbeddingLoss(cfg.TRAIN.EMBEDDING_ALPHA, cfg.TRAIN.EMBEDDING_DELTA, cfg.TRAIN.EMBEDDING_LAMBDA_INTRA,
                     cfg.TRAIN.EMBEDDING_LAMBDA_INTER, cfg.TRAIN.EMBEDDING_METRIC, cfg.TRAIN.EMBEDDING_NORMALIZATION)
heads, opts, gens = {}, {}, {}
for i, v in enumerate(a.variants):
    torch.manual_seed(a.seed)  # identical head init across variants
    heads[v] = Head().cuda().train()
    opts[v] = torch.optim.Adam(heads[v].parameters(), lr=a.lr)
    gens[v] = torch.Generator(device="cuda"); gens[v].manual_seed(a.seed * 100 + i)  # independent sampling RNG
say("ARGS", json.dumps(vars(a)), "train images", len(train), "heads params", sum(p.numel() for p in heads[a.variants[0]].parameters()))

# held-out TOD test images (fixed)
test = TOD("test", a.tod)
test.params = dict(test.params, use_data_augmentation=False)  # copy: the module-level dict is shared with train
cfg.MODE = "TEST"  # no RGB augmentation for held-out
rs = np.random.RandomState(0)
hold_idx = rs.choice(len(test), 64, replace=False).tolist()
hold = [test[i] for i in hold_idx]
cfg.MODE = "TRAIN"


@torch.no_grad()
def heldout(step):
    from fcn.test_dataset import clustering_features
    from merge_metric import analyse
    res = {v: dict(loss=0.0, merged=0, adj=0, overseg=0, missed=0, objs=0) for v in ["orig"] + a.variants}
    for s in hold:
        img, xyz = s["image_color"][None].cuda(), s["depth"][None].cuda()
        L = s["label"].cuda()
        n = ucn_embedding(ucn, img, xyz)
        for v in res:
            e = n if v == "orig" else heads[v].eval()(n)
            lab = L.clone()
            res[v]["loss"] += crit(e, lab[None].float())[0].item() / len(hold)
            torch.manual_seed(0); np.random.seed(0)
            pred, _ = clustering_features(e, num_seeds=100)
            summ, _, _ = analyse(pred[0].cpu().numpy().astype(np.int32), L[0].cpu().numpy().astype(np.int32), d=2)
            for k_ in ("merged", "adj", "overseg", "missed", "objs"):
                res[v][k_] += summ[{"merged": "n_merged_pairs", "adj": "n_adj_pairs", "overseg": "n_overseg",
                                    "missed": "n_missed", "objs": "n_gt"}[k_]]
            if v != "orig":
                heads[v].train()
    for v, r_ in res.items():
        say(f"HELDOUT step {step} {v}: loss {r_['loss']:.4f} merged {r_['merged']}/{r_['adj']} "
            f"({100 * r_['merged'] / max(1, r_['adj']):.2f}%) overseg {r_['overseg']}/{r_['objs']} missed {r_['missed']}")
    return res


stats = {v: dict(fg_clusters_gtN=0, band_px=0, band_le_M=0, no_band=0) for v in a.variants}
tm = dict(data=0.0, backbone=0.0, geo=0.0, heads=0.0)
hist = []
if not a.probe:
    hist.append(dict(step=0, heldout=heldout(0)))
step, t_last = 0, time.time()
torch.cuda.reset_peak_memory_stats()
while step < a.steps:
    for s in loader:
        t0 = time.time(); tm["data"] += t0 - t_last
        img = s["image_color"].cuda(non_blocking=True); xyz = s["depth"].cuda(non_blocking=True)
        L = s["label"][:, 0].cuda(non_blocking=True).long(); xyzc = s["xyz_clean"].cuda(non_blocking=True)
        n = ucn_embedding(ucn, img, xyz); torch.cuda.synchronize(); t1 = time.time(); tm["backbone"] += t1 - t0
        band = contact_band(L, a.r)
        g, frac = geo_score(L, xyzc, band, a.r) if "HG" in a.variants else (band.float(), 1.0)
        torch.cuda.synchronize(); t2 = time.time(); tm["geo"] += t2 - t1
        msg = []
        for v in a.variants:
            lab = sample_labels(L, v, band, g, gens[v], M=a.M, stats=stats[v])
            e = heads[v](n)
            loss, li, le = crit(e, lab[:, None])
            opts[v].zero_grad(set_to_none=True); loss.backward(); opts[v].step()
            msg.append(f"{v} {loss.item():.4f}")
        torch.cuda.synchronize(); t_last = time.time(); tm["heads"] += t_last - t2
        step += 1
        if step % 20 == 0 or step <= 3:
            say(f"step {step} | " + " | ".join(msg) + f" | band_pair_frac {frac:.2f} | "
                + " ".join(f"{k} {1000 * v / step:.0f}ms" for k, v in tm.items())
                + f" | peakVRAM {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G")
        if not a.probe and (step % a.eval_every == 0 or step == a.steps):
            for v in a.variants:
                torch.save(heads[v].state_dict(), f"{out}/{v}_step{step}.pth")
            hist.append(dict(step=step, heldout=heldout(step)))
            json.dump(dict(args=vars(a), hist=hist, stats=stats), open(f"{out}/summary.json", "w"), indent=1)
        if step >= a.steps:
            break
say("STATS", json.dumps(stats))
say("TIMING per step (ms)", json.dumps({k: round(1000 * v / step) for k, v in tm.items()}),
    "peakVRAM_GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
json.dump(dict(args=vars(a), hist=hist, stats=stats, timing_ms={k: 1000 * v / step for k, v in tm.items()},
               peak_vram_gb=torch.cuda.max_memory_allocated() / 2 ** 30), open(f"{out}/summary.json", "w"), indent=1)
say("DONE")
