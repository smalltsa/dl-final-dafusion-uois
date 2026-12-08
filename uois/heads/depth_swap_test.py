"""DEPTH variant check (Codex r4): with depth fixed, replacing the RGB image must not change the prediction."""
import sys, numpy as np, torch, imageio
from detectron2.config import get_cfg
from detectron2.data import detection_utils as dutils
from dafusion.config import add_dafusion_config
from dafusion.engine.predictor import DAFusionPredictor
run = sys.argv[1]
cfg = get_cfg(); add_dafusion_config(cfg); cfg.set_new_allowed(True); cfg.merge_from_file(run + "/config.yaml")
cfg.MODEL.WEIGHTS = run + "/model_final.pth"; cfg.freeze()
p = DAFusionPredictor(cfg, dataset="ocid")
z = np.load("/root/uois/results/ocid_dev_labels.npz"); rel = str(z["names"][0]); root = "/opt/uoisl/OCID-dataset"
rgb = dutils.read_image(f"{root}/{rel}", format=cfg.INPUT.FORMAT); d = imageio.imread(f"{root}/{rel.replace('/rgb/', '/depth/')}").astype(np.float32)
a = p(rgb, d); b = p(np.random.RandomState(0).randint(0, 255, rgb.shape).astype(rgb.dtype), d)
print("DEPTH swap test: n", len(a), len(b), "max|score diff|", float((a.scores - b.scores).abs().max()) if len(a) == len(b) and len(a) else "n/a",
      "mask equal", bool((a.pred_masks == b.pred_masks).all()) if len(a) == len(b) else False)
