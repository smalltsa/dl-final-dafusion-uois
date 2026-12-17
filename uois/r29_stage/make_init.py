"""r29 (12/16): build / verify a dual-branch init with module version metadata (same recipe as dafusion_swinT_dualinit_v2meta.pth).
usage: make_init.py verify CFG WEIGHTS            (load into a fresh CPU model, count tensors that arrive unchanged)
       make_init.py make   CFG REMAPPED.pkl DST   (CFG only gives the module metadata)"""
import sys, pickle, collections
import numpy as np, torch
torch.set_num_threads(2)
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from dafusion.config import add_dafusion_config
import dafusion  # noqa: F401  (registers the meta arch)

def build(cfgfile):
    cfg = get_cfg(); add_dafusion_config(cfg); cfg.merge_from_file(cfgfile)
    cfg.MODEL.DEVICE = "cpu"; cfg.freeze()
    return build_model(cfg)

def grp(k): return ".".join(k.split(".")[:2])

if sys.argv[1] == "make":
    cfgfile, src, dst = sys.argv[2:5]
    p = pickle.load(open(src, "rb"))["model"]
    model = build(cfgfile)
    od = collections.OrderedDict((k, v if torch.is_tensor(v) else torch.from_numpy(np.asarray(v))) for k, v in p.items())
    od._metadata = model.state_dict()._metadata
    torch.save({"model": od, "__note__": "r29 12/16: Mask2Former COCO instance Swin-S, backbone duplicated into swin_rgb / swin_d by tools/remap_coco_init.py, saved with the model's module version metadata (same recipe as dafusion_swinT_dualinit_v2meta.pth)"}, dst)
    print("MADE", dst, len(od), "tensors", dict(collections.Counter(grp(k) for k in od)), "meta", len(od._metadata))
else:
    cfgfile, w = sys.argv[2:4]
    model = build(cfgfile)
    nparam = sum(p.numel() for p in model.parameters())
    DetectionCheckpointer(model).load(w)
    after = model.state_dict()
    ck = torch.load(w, map_location="cpu", weights_only=False)["model"]
    ok = collections.Counter(); bad = []
    for k, v in ck.items():
        if k in after and after[k].shape == v.shape and torch.equal(after[k], v): ok[grp(k)] += 1
        else: bad.append(k)
    fresh = collections.Counter(".".join(k.split(".")[:3]) for k in after if k not in ck)
    print("VERIFY", w.split("/")[-1], "params %.1fM" % (nparam / 1e6), "arrived", dict(ok), "not_arrived", len(bad), bad[:8])
    print("  model-only (fresh) groups", dict(fresh))
