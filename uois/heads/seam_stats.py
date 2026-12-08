"""Real-data check of the B/C targets: run TOD train records through DA-Fusion's own mapper (with augmentation), then count
stride-4 edge / seam positives with 'nearest' (repo) vs 'max' downsampling. usage: seam_stats.py N"""
import sys, logging, random, torch
logging.disable(logging.CRITICAL)
from detectron2.data import DatasetCatalog
import dafusion.train_net as tn
from dafusion.data.dataset_mappers.dafusion_mapper import DAFusionDatasetMapper
from dafusion.modeling.boundary_head import contact_boundary_target
cfg = tn.setup(type("A", (), dict(config_file="/root/uois/daf_cfg/tod_swinT_C.yaml", opts=[], eval_only=False, num_gpus=1, resume=False))())
recs = DatasetCatalog.get("tabletop_train"); random.seed(0); recs = random.sample(recs, int(sys.argv[1]))
mapper = DAFusionDatasetMapper(cfg, True)
tot = {k: 0.0 for k in ["n", "with_seam", "inst", "en", "sn", "em", "sm", "cells"]}
for r in recs:
    d = mapper(r)
    if d is None or "instances" not in d: continue
    m = d["instances"].gt_masks
    m = m.tensor if hasattr(m, "tensor") else m
    H, W = m.shape[-2:]; hw = ((H + 31) // 32 * 8, (W + 31) // 32 * 8)
    en, sn = contact_boundary_target(m.bool(), hw, 3, "nearest"); em, sm = contact_boundary_target(m.bool(), hw, 3, "max")
    tot["n"] += 1; tot["inst"] += len(m); tot["with_seam"] += float(sm.sum() > 0); tot["cells"] += hw[0] * hw[1]
    for k, v in (("en", en), ("sn", sn), ("em", em), ("sm", sm)): tot[k] += float(v.sum())
n = tot["n"]
print(f"images {int(n)}  inst/img {tot['inst']/n:.2f}  images with a seam {100*tot['with_seam']/n:.1f}%")
print(f"stride-4 positives per image: nearest edge {tot['en']/n:.0f} seam {tot['sn']/n:.0f} | max edge {tot['em']/n:.0f} seam {tot['sm']/n:.0f}")
print(f"seam share of edge positives (max): {100*tot['sm']/tot['em']:.1f}%   edge cells kept by nearest vs max: {100*tot['en']/tot['em']:.1f}%   seam kept: {100*tot['sn']/max(1,tot['sm']):.1f}%")
print(f"edge positives / all cells (max): {100*tot['em']/tot['cells']:.2f}%")
