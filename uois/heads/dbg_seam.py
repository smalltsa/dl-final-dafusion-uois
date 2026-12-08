import numpy as np, torch, torch.nn.functional as F
import dafusion.modeling, dafusion.data  # noqa
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog
from dafusion.config import add_dafusion_config
from dafusion.data.dataset_mappers.dafusion_mapper import DAFusionDatasetMapper
from dafusion.modeling.boundary_head import contact_boundary_target
cfg = get_cfg(); add_dafusion_config(cfg); cfg.set_new_allowed(True)
cfg.merge_from_file("/root/uois/daf_cfg/tod_swinT_C.yaml"); cfg.MODEL.DAFUSION.BOUNDARY_SEAM_GEOMETRY = True; cfg.freeze()
mapper = DAFusionDatasetMapper(cfg, is_train=True); dicts = DatasetCatalog.get(cfg.DATASETS.TRAIN[0])
pick = np.random.RandomState(0).permutation(len(dicts)); np.random.seed(0); torch.manual_seed(0)
for j in pick:
    dd = mapper(dicts[int(j)])
    if dd is None: continue
    gm = dd["instances"].gt_masks.cuda()
    if len(gm) == 0: continue
    h0, w0 = gm.shape[-2:]; Hp, Wp = (h0 + 31)//32*32, (w0 + 31)//32*32
    pm = torch.zeros((len(gm), Hp, Wp), dtype=torch.bool, device="cuda"); pm[:, :h0, :w0] = gm
    e, s = contact_boundary_target(pm, (Hp//4, Wp//4), 3, "max")
    if (s*e).sum() <= 20: continue
    print("file", dicts[int(j)]["file_name"], "size", h0, w0, "n inst", len(gm))
    for i in range(len(gm)):
        ys, xs = gm[i].nonzero(as_tuple=True)
        print(f" inst {i}: area {len(ys)} bbox y{int(ys.min())}-{int(ys.max())} x{int(xs.min())}-{int(xs.max())}")
    m = gm.float()[:, None]
    for a in range(len(gm)):
        for b in range(a+1, len(gm)):
            for k in range(0, 12):
                d = F.max_pool2d(m[a:a+1], 2*k+1, 1, k) if k else m[a:a+1]
                if (d[0, 0] * m[b, 0]).sum() > 0:
                    print(f" pair {a}-{b}: chessboard gap <= {k}px"); break
    break
