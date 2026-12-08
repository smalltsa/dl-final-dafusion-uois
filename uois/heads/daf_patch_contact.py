"""Patch the DA-Fusion clone (V100b) for the DL-final B/C experiments. Idempotent.

1. boundary_head.py: new contact-aware target/weighting (our change, C) + selectable target downsampling.
2. dafusion_model.py: pass the new config values into BoundaryHead.
3. config.py: three new keys (defaults reproduce the repo head exactly):
     MODEL.DAFUSION.BOUNDARY_CONTACT_WEIGHT = 1.0   # lambda; 1.0 = generic boundary (B)
     MODEL.DAFUSION.BOUNDARY_CONTACT_RADIUS = 2     # px at input resolution
     MODEL.DAFUSION.BOUNDARY_TARGET_DOWN = "nearest" # repo default; "max" keeps every edge cell at stride 4
"""
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/root/uois/repos/DA-Fusion/dafusion/dafusion"


def patch(path, old, new, tag):
    s = open(path).read()
    if tag in s:
        print("already patched:", path); return
    assert s.count(old) == 1, (path, s.count(old))
    open(path, "w").write(s.replace(old, new))
    print("patched:", path)


# ---- 1. boundary_head.py -------------------------------------------------------------------------
BH = f"{ROOT}/modeling/boundary_head.py"
NEW_FUNCS = '''

# ---- DL-final patch (contact-weighted boundary supervision) -----------------------------------------
def _downsample(b, out_hw, mode):
    """(C,H,W) {0,1} map -> (C,h,w). 'nearest' = repo behaviour (keeps 1 of every s x s pixels, so a
    1-px edge mostly disappears at stride 4); 'max' = a cell is positive if it contains any edge pixel."""
    if b.shape[-2:] == tuple(out_hw):
        return b
    if mode == "max":
        return F.adaptive_max_pool2d(b.unsqueeze(0), out_hw).squeeze(0)
    return F.interpolate(b.unsqueeze(0), size=out_hw, mode="nearest").squeeze(0)


def contact_boundary_target(gt_masks, out_hw, radius=2, down="nearest"):
    """(N,H,W) bool GT instance masks -> (edge, seam), each (1,h,w) in {0,1}.

    edge = union of per-instance morphological gradients (identical to instance_boundary_target).
    seam = edge pixels of instance i lying within `radius` px (square window) of a DIFFERENT instance j,
    i.e. the boundary between two touching / nearly touching objects. Background, table and padding are
    never instances here, so object-vs-background contours are edge but not seam.
    """
    dev = gt_masks.device if gt_masks is not None else "cpu"
    if gt_masks is None or len(gt_masks) == 0:
        z = torch.zeros((1, *out_hw), dtype=torch.float32, device=dev)
        return z, z.clone()
    m = gt_masks.float().unsqueeze(1)                                  # (N,1,H,W)
    dil = F.max_pool2d(m, 3, stride=1, padding=1)
    ero = -F.max_pool2d(-m, 3, stride=1, padding=1)
    edges = (dil - ero).clamp(0, 1)                                    # (N,1,H,W)
    near = F.max_pool2d(m, 2 * radius + 1, stride=1, padding=radius)   # (N,1,H,W) instance dilated by r
    others = near.sum(0, keepdim=True) - near                          # how many OTHER instances are near
    seam = (edges * (others > 0).float()).amax(dim=0)                  # (1,H,W)
    edge = edges.amax(dim=0)
    return _downsample(edge, out_hw, down), _downsample(seam, out_hw, down)


def contact_weighted_bce(logits, gt_masks_list, pos_weight=5.0, contact_weight=1.0, radius=2, down="nearest",
                         stats=None):
    """BCE on instance edges. Negatives weight 1, positives weight pos_weight * a, where per image
    a = lambda * k on seam pixels and k on the other edge pixels, k = N_pos / (lambda * N_seam + N_other),
    so every image keeps the same TOTAL positive weight as the generic head (lambda = 1 -> a = 1 everywhere,
    exactly the repo loss). Images without seams are therefore unchanged."""
    h, w = logits.shape[-2:]
    tg, wt = [], []
    for g in gt_masks_list:
        e, s = contact_boundary_target(g, (h, w), radius, down)
        e, s = e.to(logits.device), s.to(logits.device)
        s = s * e
        n_pos, n_s = e.sum(), s.sum()
        n_o = n_pos - n_s
        if contact_weight != 1.0 and n_s > 0:
            k = n_pos / (contact_weight * n_s + n_o)
            a = torch.where(s > 0, contact_weight * k, k)
        else:
            a = torch.ones_like(e)
        tg.append(e)
        wt.append(torch.where(e > 0, pos_weight * a, torch.ones_like(e)))
        if stats is not None:
            stats["pos"] = stats.get("pos", 0.0) + float(n_pos); stats["seam"] = stats.get("seam", 0.0) + float(n_s)
            stats["pix"] = stats.get("pix", 0.0) + float(e.numel())
    tgt = torch.stack(tg).to(logits.dtype)
    weight = torch.stack(wt).to(logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, tgt, weight=weight)
'''
patch(BH, '''class BoundaryHead(nn.Module):''', NEW_FUNCS.lstrip("\n") + '''

class BoundaryHead(nn.Module):''', "def contact_weighted_bce")
patch(BH, '''    def __init__(self, in_dim, hidden=64):
        super().__init__()''', '''    def __init__(self, in_dim, hidden=64, contact_weight=1.0, contact_radius=2, target_down="nearest"):
        super().__init__()
        # DL-final patch: lambda for seam pixels (1.0 = repo head), seam radius, target downsampling
        self.contact_weight, self.contact_radius, self.target_down = contact_weight, contact_radius, target_down
        self.stats = {}''', "self.contact_weight, self.contact_radius")
patch(BH, '''        h, w = logits.shape[-2:]
        tgt = torch.stack([instance_boundary_target(g, (h, w)) for g in gt_masks_list]).to(
            logits.dtype)                                              # (B,1,h,w)
        pw = torch.as_tensor(pos_weight, device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, tgt, pos_weight=pw)''', '''        # DL-final patch: contact-weighted (lambda = 1 and down = 'nearest' reproduce the original loss)
        self.stats = {}
        return contact_weighted_bce(logits, gt_masks_list, pos_weight, self.contact_weight,
                                    self.contact_radius, self.target_down, self.stats)''', "DL-final patch: contact-weighted")

# ---- 2. dafusion_model.py ------------------------------------------------------------------------
DM = f"{ROOT}/modeling/meta_arch/dafusion_model.py"
patch(DM, '''            "boundary_head": (BoundaryHead(backbone.output_shape()["res2"].channels,
                                          cfg.MODEL.DAFUSION.BOUNDARY_HIDDEN)''', '''            "boundary_head": (BoundaryHead(backbone.output_shape()["res2"].channels,
                                          cfg.MODEL.DAFUSION.BOUNDARY_HIDDEN,
                                          contact_weight=cfg.MODEL.DAFUSION.BOUNDARY_CONTACT_WEIGHT,  # DL-final
                                          contact_radius=cfg.MODEL.DAFUSION.BOUNDARY_CONTACT_RADIUS,
                                          target_down=cfg.MODEL.DAFUSION.BOUNDARY_TARGET_DOWN)''', "BOUNDARY_CONTACT_WEIGHT")

# ---- 3. config.py --------------------------------------------------------------------------------
CF = f"{ROOT}/config.py"
patch(CF, '''    cfg.MODEL.DAFUSION.BOUNDARY_HIDDEN = 64''', '''    cfg.MODEL.DAFUSION.BOUNDARY_HIDDEN = 64
    # DL-final patch: contact-weighted boundary supervision (defaults = repo behaviour)
    cfg.MODEL.DAFUSION.BOUNDARY_CONTACT_WEIGHT = 1.0
    cfg.MODEL.DAFUSION.BOUNDARY_CONTACT_RADIUS = 2
    cfg.MODEL.DAFUSION.BOUNDARY_TARGET_DOWN = "nearest"''', "BOUNDARY_CONTACT_WEIGHT")
