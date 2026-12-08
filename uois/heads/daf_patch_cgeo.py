"""DL-final CGEO (Codex round 4, priority 1): depth-gap reweighting INSIDE the contact seam of C.
    MODEL.DAFUSION.BOUNDARY_SEAM_GEOMETRY = False (default: C unchanged)
Spec (out_r4 "CGEO 的具體規格"):
 1. mapper keeps the CLEAN (pre-noise) TOD depth in mm, warped with the SAME sampled transforms as the GT masks.
    To get bit-identical nearest sampling to the masks (uint8 -> PIL NEAREST inside apply_segmentation), depth is
    packed into uint8 [hi, lo, 0] bytes, warped, unpacked. FixedSizeCrop pads segmentations with 0 = invalid depth.
 2. for every full-resolution seam pixel of C: 7x7 window, the two foreground ids with most pixels (tie -> lower id),
    median of each id's VALID depth in the window, score = |log(z1/z2)|; background/table (id 0), holes and padding
    (depth 0) excluded. A stride-4 seam cell averages the valid scores inside it.
 3. per image, among seam cells with a valid score: average ranks for ties, q = (rank - 0.5) / n (mean 0.5), C's seam
    weight x (0.5 + q). Cells without a score x 1; n < 2 or all scores equal -> all x 1. So non-seam weights, the
    per-image seam total and the per-image positive total are exactly C's.
usage: python daf_patch_cgeo.py REPO_ROOT  (idempotent)
"""
import sys, os
root = os.path.join(sys.argv[1], "dafusion", "dafusion")


def patch(rel, pairs):
    p = os.path.join(root, rel); s = open(p).read()
    for old, new in pairs:
        if new in s:
            continue
        assert s.count(old) == 1, (rel, old[:70], s.count(old))
        s = s.replace(old, new)
    open(p, "w").write(s); print("patched", rel)


patch("config.py", [(
    '    cfg.MODEL.DAFUSION.BOUNDARY_SOURCE = "fused"     # "depth_res2": boundary head on the depth branch res2\n',
    '    cfg.MODEL.DAFUSION.BOUNDARY_SOURCE = "fused"     # "depth_res2": boundary head on the depth branch res2\n'
    '    cfg.MODEL.DAFUSION.BOUNDARY_SEAM_GEOMETRY = False  # True: CGEO, re-rank seam weights by clean-depth gap\n')])

patch("data/dataset_mappers/dafusion_mapper.py", [
    ('        self.augmentations = T.AugmentationList(build_augmentation(cfg, is_train))\n',
     '        self.augmentations = T.AugmentationList(build_augmentation(cfg, is_train))\n'
     '        # DL-final CGEO: carry the clean (pre-noise) depth, warped exactly like the GT masks\n'
     '        self.seam_geometry = bool(cfg.MODEL.DAFUSION.BOUNDARY_SEAM_GEOMETRY) and is_train\n'),
    ('        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))\n',
     '        if self.seam_geometry and depth_mm is not None:\n'
     '            _d = np.clip(np.rint(depth_mm), 0, 65535).astype(np.uint16)\n'
     '            _pk = np.stack([(_d >> 8).astype(np.uint8), (_d & 255).astype(np.uint8),\n'
     '                            np.zeros(_d.shape, np.uint8)], axis=-1)\n'
     '            _pk = transforms.apply_segmentation(_pk)          # same PIL-NEAREST path as the masks; pad -> 0\n'
     '            dataset_dict["seam_depth"] = torch.as_tensor(\n'
     '                _pk[..., 0].astype(np.float32) * 256.0 + _pk[..., 1].astype(np.float32))\n'
     '        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))\n'),
])

patch("modeling/boundary_head.py", [
    ('def contact_weighted_bce(logits, gt_masks_list, pos_weight=5.0, contact_weight=1.0, radius=2, down="nearest",\n'
     '                         stats=None):\n',
     'def seam_geometry_multiplier(gt_masks, depth, cell_seam, radius, win=7, stats=None):\n'
     '    """DL-final CGEO. gt_masks (N,H,W) padded, depth (H,W) clean mm (0 = hole / padding), cell_seam (1,h,w) {0,1}\n'
     '    = C\'s seam cells. Returns (1,h,w) multiplier: 0.5 + q on scored seam cells (mean exactly 1), 1 elsewhere."""\n'
     '    h, w = cell_seam.shape[-2:]\n'
     '    mult = torch.ones_like(cell_seam)\n'
     '    if gt_masks is None or len(gt_masks) < 2 or depth is None:\n'
     '        return mult\n'
     '    N, H, W = gt_masks.shape\n'
     '    m = gt_masks.float().unsqueeze(1)\n'
     '    dil = F.max_pool2d(m, 3, stride=1, padding=1)\n'
     '    ero = -F.max_pool2d(-m, 3, stride=1, padding=1)\n'
     '    edges = (dil - ero).clamp(0, 1)\n'
     '    near = F.max_pool2d(m, 2 * radius + 1, stride=1, padding=radius)\n'
     '    others = near.sum(0, keepdim=True) - near\n'
     '    seam = (edges * (others > 0).float()).amax(dim=0)[0]                 # (H,W) full-res seam of C\n'
     '    ys, xs = seam.nonzero(as_tuple=True)\n'
     '    if len(ys) == 0:\n'
     '        return mult\n'
     '    ids = (m.squeeze(1) * torch.arange(1, N + 1, device=m.device, dtype=m.dtype)[:, None, None]).amax(0).long()\n'
     '    p = win // 2\n'
     '    ids_p = F.pad(ids, (p, p, p, p))                                      # 0 = background / outside\n'
     '    dep_p = F.pad(depth.float(), (p, p, p, p))                            # 0 = invalid\n'
     '    off = torch.arange(-p, p + 1, device=m.device)\n'
     '    dy, dx = torch.meshgrid(off, off, indexing="ij")\n'
     '    Y = ys[None, :] + p + dy.reshape(-1, 1); X = xs[None, :] + p + dx.reshape(-1, 1)\n'
     '    P_id, P_d = ids_p[Y, X], dep_p[Y, X]                                  # (win*win, S)\n'
     '    S = P_id.shape[1]\n'
     '    cnt = torch.zeros(S, N + 1, device=m.device).scatter_add_(1, P_id.t(), torch.ones_like(P_d.t()))\n'
     '    cnt[:, 0] = -1.0                                                      # never pick background / table\n'
     '    key = cnt * (N + 2) - torch.arange(N + 1, device=m.device, dtype=cnt.dtype)   # tie -> lower id\n'
     '    top = key.topk(2, dim=1).indices                                       # (S,2)\n'
     '    ok = (cnt.gather(1, top) > 0).all(1)\n'
     '    meds = []\n'
     '    for j in (0, 1):\n'
     '        sel = (P_id == top[:, j][None, :]) & (P_d > 0)\n'
     '        meds.append(torch.nanmedian(torch.where(sel, P_d, torch.full_like(P_d, float("nan"))), dim=0).values)\n'
     '    ok = ok & torch.isfinite(meds[0]) & torch.isfinite(meds[1])\n'
     '    score = torch.zeros(H, W, device=m.device); valid = torch.zeros(H, W, device=m.device)\n'
     '    sc = (torch.log(meds[0].clamp_min(1e-3)) - torch.log(meds[1].clamp_min(1e-3))).abs()\n'
     '    score[ys[ok], xs[ok]] = sc[ok]; valid[ys[ok], xs[ok]] = 1.0\n'
     '    s_sum = F.adaptive_avg_pool2d(score[None, None], (h, w))[0]          # same cell partition as _downsample\n'
     '    v_sum = F.adaptive_avg_pool2d(valid[None, None], (h, w))[0]\n'
     '    cells = (cell_seam > 0) & (v_sum > 0)\n'
     '    n = int(cells.sum())\n'
     '    if stats is not None:\n'
     '        stats["geo_cells"] = stats.get("geo_cells", 0.0) + float(n)\n'
     '        stats["geo_seam_cells"] = stats.get("geo_seam_cells", 0.0) + float((cell_seam > 0).sum())\n'
     '    if n < 2:\n'
     '        return mult\n'
     '    cs = (s_sum[cells] / v_sum[cells])\n'
     '    u, inv, c = torch.unique(cs, return_inverse=True, return_counts=True)  # sorted ascending\n'
     '    rank = (torch.cumsum(c, 0).float() - (c.float() - 1) / 2)[inv]          # average rank, 1-based\n'
     '    q = (rank - 0.5) / n\n'
     '    mult[cells] = (0.5 + q).to(mult.dtype)\n'
     '    if stats is not None and len(u) > 1:\n'
     '        stats["geo_images_varied"] = stats.get("geo_images_varied", 0.0) + 1.0\n'
     '    return mult\n\n\n'
     'def contact_weighted_bce(logits, gt_masks_list, pos_weight=5.0, contact_weight=1.0, radius=2, down="nearest",\n'
     '                         stats=None, depths=None, geom_win=7):\n'),
    ('    for g in gt_masks_list:\n'
     '        e, s = contact_boundary_target(g, (h, w), radius, down)\n',
     '    for i_img, g in enumerate(gt_masks_list):\n'
     '        e, s = contact_boundary_target(g, (h, w), radius, down)\n'),
    ('            a = torch.where(s > 0, contact_weight * k, k)\n'
     '        else:\n'
     '            a = torch.ones_like(e)\n',
     '            a = torch.where(s > 0, contact_weight * k, k)\n'
     '        else:\n'
     '            a = torch.ones_like(e)\n'
     '        if depths is not None and n_s > 0:                 # DL-final CGEO: re-rank seam weights, total kept\n'
     '            a = a * seam_geometry_multiplier(g.to(logits.device), depths[i_img], s, radius, geom_win, stats)\n'),
    ('    def loss(self, logits, gt_masks_list, pos_weight=5.0):\n',
     '    def loss(self, logits, gt_masks_list, pos_weight=5.0, depths=None):\n'),
    ('        return contact_weighted_bce(logits, gt_masks_list, pos_weight, self.contact_weight,\n'
     '                                    self.contact_radius, self.target_down, self.stats)\n',
     '        return contact_weighted_bce(logits, gt_masks_list, pos_weight, self.contact_weight,\n'
     '                                    self.contact_radius, self.target_down, self.stats,\n'
     '                                    depths=depths, geom_win=getattr(self, "geom_win", 7))\n'),
])

patch("modeling/meta_arch/dafusion_model.py", [
    ('                b_logits = self.boundary_head(b_feat)\n'
     '                losses["loss_boundary"] = self.boundary_weight * self.boundary_head.loss(\n'
     '                    b_logits, [t["masks"] for t in targets])\n',
     '                b_logits = self.boundary_head(b_feat)\n'
     '                sd = None\n'
     '                if "seam_depth" in batched_inputs[0]:      # DL-final CGEO: clean depth padded like the masks\n'
     '                    h_pad, w_pad = images.tensor.shape[-2:]\n'
     '                    sd = []\n'
     '                    for x in batched_inputs:\n'
     '                        d = x["seam_depth"].to(self.device)\n'
     '                        pd_ = torch.zeros((h_pad, w_pad), dtype=torch.float32, device=self.device)\n'
     '                        pd_[: d.shape[0], : d.shape[1]] = d\n'
     '                        sd.append(pd_)\n'
     '                losses["loss_boundary"] = self.boundary_weight * self.boundary_head.loss(\n'
     '                    b_logits, [t["masks"] for t in targets], depths=sd)\n'),
])
print("done")
