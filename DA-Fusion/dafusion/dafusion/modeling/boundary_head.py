"""Auxiliary instance-boundary supervision.

Why this and not another representation change. By elimination (docs/EXPERIMENTS.md Tracks 10d-10g)
the OCID ceiling is **under-segmentation of touching objects** in the model's own predictions:
    * the model emits FEWER instances than exist -- 8.4 vs 8.9 GT in the bucket holding 81% of OCID
      -- so the precision loss is not spurious detections (Track 10f);
    * ten runs across four unrelated encoder/fusion mechanisms all cap at ~88.2 and refuse to stack
      (Track 10e);
    * the decoder's query count is exonerated (it under-counts, it does not over-count);
    * post-processing is exonerated -- `merge_overlaps` is inert and `refined_mask` already *helps*
      by +4 (Track 10g);
    * eval protocol / annotations are exonerated -- OCID is pixel-aligned (dx=0.0, Track 9c).
What is left is the **training objective**: nothing in it ever asks the model to separate two
adjacent instances. Boundary F-measure runs 4-8 points below Overlap F on every benchmark, which is
the direct symptom.

The head predicts a per-pixel "is this an instance boundary" map from the pixel decoder's
high-resolution mask features, supervised by the morphological edges of the GT instance masks.
Boundaries are free supervision -- derived from masks already loaded -- and the signal is
sensor-invariant in a way appearance is not: a real depth/instance discontinuity looks like a
synthetic one far more than real RGB looks like rendered RGB, so it should survive sim->real.

Deliberately an AUXILIARY loss, not a change to mask prediction: it shapes the shared features so
adjacent instances become separable, while leaving Mask2Former's decoder, matcher and mask losses
exactly as the paper specifies.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def instance_boundary_target(gt_masks, out_hw):
    """(N,H,W) bool GT instance masks -> (1,h,w) float boundary map in {0,1}.

    Uses each instance's own morphological gradient, then unions them, so the boundary BETWEEN two
    touching objects is marked twice over and never cancels -- that seam is exactly the signal we
    want. A union-then-edge would miss it entirely, since the union of two touching masks has no
    internal edge.
    """
    if gt_masks is None or len(gt_masks) == 0:
        return torch.zeros((1, *out_hw), dtype=torch.float32, device=(
            gt_masks.device if gt_masks is not None else "cpu"))
    m = gt_masks.float().unsqueeze(1)                                  # (N,1,H,W)
    # 3x3 max-pool minus min-pool == morphological gradient == 1-px boundary ring per instance
    dil = F.max_pool2d(m, 3, stride=1, padding=1)
    ero = -F.max_pool2d(-m, 3, stride=1, padding=1)
    edges = (dil - ero).clamp(0, 1)                                    # (N,1,H,W)
    b = edges.amax(dim=0)                                              # (1,H,W) union over instances
    if b.shape[-2:] != tuple(out_hw):
        b = F.interpolate(b.unsqueeze(0), size=out_hw, mode="nearest").squeeze(0)
    return b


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


def seam_geometry_multiplier(gt_masks, depth, cell_seam, radius, win=7, stats=None):
    """DL-final CGEO. gt_masks (N,H,W) padded, depth (H,W) clean mm (0 = hole / padding), cell_seam (1,h,w) {0,1}
    = C's seam cells. Returns (1,h,w) multiplier: 0.5 + q on scored seam cells (mean exactly 1), 1 elsewhere."""
    h, w = cell_seam.shape[-2:]
    mult = torch.ones_like(cell_seam)
    if gt_masks is None or len(gt_masks) < 2 or depth is None:
        return mult
    N, H, W = gt_masks.shape
    m = gt_masks.float().unsqueeze(1)
    dil = F.max_pool2d(m, 3, stride=1, padding=1)
    ero = -F.max_pool2d(-m, 3, stride=1, padding=1)
    edges = (dil - ero).clamp(0, 1)
    near = F.max_pool2d(m, 2 * radius + 1, stride=1, padding=radius)
    others = near.sum(0, keepdim=True) - near
    seam = (edges * (others > 0).float()).amax(dim=0)[0]                 # (H,W) full-res seam of C
    ys, xs = seam.nonzero(as_tuple=True)
    if len(ys) == 0:
        return mult
    ids = (m.squeeze(1) * torch.arange(1, N + 1, device=m.device, dtype=m.dtype)[:, None, None]).amax(0).long()
    p = win // 2
    ids_p = F.pad(ids, (p, p, p, p))                                      # 0 = background / outside
    dep_p = F.pad(depth.float(), (p, p, p, p))                            # 0 = invalid
    off = torch.arange(-p, p + 1, device=m.device)
    dy, dx = torch.meshgrid(off, off, indexing="ij")
    Y = ys[None, :] + p + dy.reshape(-1, 1); X = xs[None, :] + p + dx.reshape(-1, 1)
    P_id, P_d = ids_p[Y, X], dep_p[Y, X]                                  # (win*win, S)
    S = P_id.shape[1]
    cnt = torch.zeros(S, N + 1, device=m.device).scatter_add_(1, P_id.t(), torch.ones_like(P_d.t()))
    cnt[:, 0] = -1.0                                                      # never pick background / table
    key = cnt * (N + 2) - torch.arange(N + 1, device=m.device, dtype=cnt.dtype)   # tie -> lower id
    top = key.topk(2, dim=1).indices                                       # (S,2)
    ok = (cnt.gather(1, top) > 0).all(1)
    meds = []
    for j in (0, 1):
        sel = (P_id == top[:, j][None, :]) & (P_d > 0)
        meds.append(torch.nanmedian(torch.where(sel, P_d, torch.full_like(P_d, float("nan"))), dim=0).values)
    ok = ok & torch.isfinite(meds[0]) & torch.isfinite(meds[1])
    score = torch.zeros(H, W, device=m.device); valid = torch.zeros(H, W, device=m.device)
    sc = (torch.log(meds[0].clamp_min(1e-3)) - torch.log(meds[1].clamp_min(1e-3))).abs()
    score[ys[ok], xs[ok]] = sc[ok]; valid[ys[ok], xs[ok]] = 1.0
    s_sum = F.adaptive_avg_pool2d(score[None, None], (h, w))[0]          # same cell partition as _downsample
    v_sum = F.adaptive_avg_pool2d(valid[None, None], (h, w))[0]
    cells = (cell_seam > 0) & (v_sum > 0)
    n = int(cells.sum())
    if stats is not None:
        stats["geo_cells"] = stats.get("geo_cells", 0.0) + float(n)
        stats["geo_seam_cells"] = stats.get("geo_seam_cells", 0.0) + float((cell_seam > 0).sum())
    if n < 2:
        return mult
    cs = (s_sum[cells] / v_sum[cells])
    u, inv, c = torch.unique(cs, return_inverse=True, return_counts=True)  # sorted ascending
    rank = (torch.cumsum(c, 0).float() - (c.float() - 1) / 2)[inv]          # average rank, 1-based
    q = (rank - 0.5) / n
    mult[cells] = (0.5 + q).to(mult.dtype)
    if stats is not None and len(u) > 1:
        stats["geo_images_varied"] = stats.get("geo_images_varied", 0.0) + 1.0
    return mult


def contact_weighted_bce(logits, gt_masks_list, pos_weight=5.0, contact_weight=1.0, radius=2, down="nearest",
                         stats=None, depths=None, geom_win=7):
    """BCE on instance edges. Negatives weight 1, positives weight pos_weight * a, where per image
    a = lambda * k on seam pixels and k on the other edge pixels, k = N_pos / (lambda * N_seam + N_other),
    so every image keeps the same TOTAL positive weight as the generic head (lambda = 1 -> a = 1 everywhere,
    exactly the repo loss). Images without seams are therefore unchanged."""
    h, w = logits.shape[-2:]
    tg, wt = [], []
    for i_img, g in enumerate(gt_masks_list):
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
        if depths is not None and n_s > 0:                 # DL-final CGEO: re-rank seam weights, total kept
            a = a * seam_geometry_multiplier(g.to(logits.device), depths[i_img], s, radius, geom_win, stats)
        tg.append(e)
        wt.append(torch.where(e > 0, pos_weight * a, torch.ones_like(e)))
        if stats is not None:
            stats["pos"] = stats.get("pos", 0.0) + float(n_pos); stats["seam"] = stats.get("seam", 0.0) + float(n_s)
            stats["pix"] = stats.get("pix", 0.0) + float(e.numel())
    tgt = torch.stack(tg).to(logits.dtype)
    weight = torch.stack(wt).to(logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, tgt, weight=weight)


class BoundaryHead(nn.Module):
    """Tiny conv head predicting instance boundaries from mask features."""

    def __init__(self, in_dim, hidden=64, contact_weight=1.0, contact_radius=2, target_down="nearest"):
        super().__init__()
        # DL-final patch: lambda for seam pixels (1.0 = repo head), seam radius, target downsampling
        self.contact_weight, self.contact_radius, self.target_down = contact_weight, contact_radius, target_down
        self.stats = {}
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden, 3, padding=1), nn.GroupNorm(1, hidden), nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )
        # Start with a strong negative bias: boundaries are ~2-5% of pixels, so predicting "not a
        # boundary" everywhere is the correct prior and keeps the auxiliary term from dominating
        # early training before the features can support it.
        nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, feats):
        return self.net(feats)

    def loss(self, logits, gt_masks_list, pos_weight=5.0, depths=None):
        """Weighted BCE against instance-edge targets, averaged over the batch.

        pos_weight compensates the ~20:1 background:boundary imbalance; without it the head
        trivially predicts all-zero and the term contributes no gradient.
        """
        # DL-final patch: contact-weighted (lambda = 1 and down = 'nearest' reproduce the original loss)
        self.stats = {}
        return contact_weighted_bce(logits, gt_masks_list, pos_weight, self.contact_weight,
                                    self.contact_radius, self.target_down, self.stats,
                                    depths=depths, geom_win=getattr(self, "geom_win", 7))
