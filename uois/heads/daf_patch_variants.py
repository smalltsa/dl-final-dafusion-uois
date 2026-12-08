"""DL-final variant switches (Codex round 4), all OFF by default so the existing runs' behaviour is unchanged.
    MODEL.DAFUSION.USE_DS          True  | False            NODS : skip the per-modality DS blocks, raw Swin features go to DC
    MODEL.DAFUSION.DC_MODE         "deformable" | "local"   LOCAL: replace DC by same-position fusion norm(r + out_proj(cat(r, d)))
    MODEL.DAFUSION.BOUNDARY_SOURCE "fused" | "depth_res2"   DHEAD: boundary head on the depth branch's res2 (before fusion)
    INPUT_TYPE "depth" fix: the depth-only path now applies the depth adapter and no longer runs the RGB branch.
usage: python daf_patch_variants.py REPO_ROOT   (idempotent; refuses to run if an anchor text is missing)
"""
import sys, os
root = os.path.join(sys.argv[1], "dafusion", "dafusion")


def patch(rel, pairs):
    p = os.path.join(root, rel); s = open(p).read()
    for old, new in pairs:
        if new in s:
            continue                                   # already applied
        assert s.count(old) == 1, (rel, old[:70], s.count(old))
        s = s.replace(old, new)
    open(p, "w").write(s); print("patched", rel)


patch("config.py", [(
    '    cfg.MODEL.DAFUSION.BOUNDARY_TARGET_DOWN = "nearest"\n',
    '    cfg.MODEL.DAFUSION.BOUNDARY_TARGET_DOWN = "nearest"\n'
    '    # DL-final round-4 variant switches (defaults = repo behaviour)\n'
    '    cfg.MODEL.DAFUSION.USE_DS = True                 # False: NODS (no per-modality DS before DC)\n'
    '    cfg.MODEL.DAFUSION.DC_MODE = "deformable"        # "local": same-position fusion instead of DC\n'
    '    cfg.MODEL.DAFUSION.BOUNDARY_SOURCE = "fused"     # "depth_res2": boundary head on the depth branch res2\n')])

patch("modeling/fusion/fusion_stage.py", [
    ('import torch.nn as nn\n', 'import torch\nimport torch.nn as nn\n'),
    ('class FusionStage(nn.Module):\n',
     'class LocalFusion(nn.Module):\n'
     '    """DL-final LOCAL: same-position fusion in place of DC (no cross-position sampling / attention).\n'
     '    Keeps DC\'s output projection, RGB residual and GroupNorm: f = norm(r + out_proj(cat(r, d)))."""\n'
     '    def __init__(self, dim):\n'
     '        super().__init__()\n'
     '        self.out_proj = nn.Conv2d(2 * dim, dim, 1)\n'
     '        self.norm = nn.GroupNorm(1, dim)\n\n'
     '    def forward(self, f_rgb, f_d, depth_tokens=None):\n'
     '        return self.norm(f_rgb + self.out_proj(torch.cat([f_rgb, f_d], dim=1)))\n\n\n'
     'class FusionStage(nn.Module):\n'),
    ('                 geom_prior=False, geom_per_head=False, geom_max_pairs=8_000_000):\n',
     '                 geom_prior=False, geom_per_head=False, geom_max_pairs=8_000_000,\n'
     '                 use_ds=True, dc_mode="deformable"):\n'),
    ('        self.ds_rgb = DeformableSelfAttention(dim, **kw)\n'
     '        self.ds_d = DeformableSelfAttention(dim, **kw)\n'
     '        self.dc = DeformableCrossAttention(dim, **kw)\n',
     '        self.ds_rgb = DeformableSelfAttention(dim, **kw) if use_ds else None\n'
     '        self.ds_d = DeformableSelfAttention(dim, **kw) if use_ds else None\n'
     '        assert dc_mode in ("deformable", "local"), dc_mode\n'
     '        self.dc = DeformableCrossAttention(dim, **kw) if dc_mode == "deformable" else LocalFusion(dim)\n'),
    ('        f_rgb = self.ds_rgb(f_rgb, depth_tokens)\n'
     '        f_d = self.ds_d(f_d, depth_tokens)\n',
     '        if self.ds_rgb is not None:\n'
     '            f_rgb = self.ds_rgb(f_rgb, depth_tokens)\n'
     '            f_d = self.ds_d(f_d, depth_tokens)\n'),
])

patch("modeling/backbone/dual_fusion_backbone.py", [
    ('                    geom_max_pairs=cfg.MODEL.DAFUSION.GEOM_MAX_PAIRS,\n                )\n',
     '                    geom_max_pairs=cfg.MODEL.DAFUSION.GEOM_MAX_PAIRS,\n'
     '                    use_ds=cfg.MODEL.DAFUSION.USE_DS,\n'
     '                    dc_mode=cfg.MODEL.DAFUSION.DC_MODE,\n                )\n'),
    ('    def forward(self, rgb, depth=None):\n'
     '        fr = self.swin_rgb(rgb)\n'
     '        if self.input_type == "rgb":\n'
     '            return fr\n'
     '        if self.input_type == "depth":\n'
     '            return self.swin_rgb(depth) if depth is not None else fr\n',
     '    def forward(self, rgb, depth=None):\n'
     '        if self.input_type == "depth" and depth is not None:\n'
     '            # DL-final fix: depth-only goes through the adapter (4 -> 3 channels) into the single Swin;\n'
     '            # the RGB image is not used at all (the original code ran swin_rgb(rgb) first and fed the\n'
     '            # raw 4-channel depth into the 3-channel stem).\n'
     '            return self.swin_rgb(self.depth_adapter(depth) if self.depth_adapter is not None else depth)\n'
     '        fr = self.swin_rgb(rgb)\n'
     '        if self.input_type in ("rgb", "depth"):\n'
     '            return fr\n'),
    ('        fd = self.swin_d(depth_in)\n',
     '        fd = self.swin_d(depth_in)\n'
     '        self.last_depth_res2 = fd["res2"]       # DL-final DHEAD reads this (training only)\n'),
])

patch("modeling/meta_arch/dafusion_model.py", [
    ('        test_topk_per_image: int,\n    ):\n',
     '        test_topk_per_image: int,\n        boundary_source: str = "fused",\n    ):\n'),
    ('        self.boundary_weight = boundary_weight\n',
     '        self.boundary_weight = boundary_weight\n'
     '        assert boundary_source in ("fused", "depth_res2"), boundary_source\n'
     '        self.boundary_source = boundary_source   # DL-final DHEAD\n'),
    ('            "test_topk_per_image": cfg.TEST.DETECTIONS_PER_IMAGE,\n        }\n',
     '            "test_topk_per_image": cfg.TEST.DETECTIONS_PER_IMAGE,\n'
     '            "boundary_source": cfg.MODEL.DAFUSION.BOUNDARY_SOURCE,\n        }\n'),
    ('                b_logits = self.boundary_head(features["res2"])\n',
     '                b_feat = features["res2"] if self.boundary_source == "fused" else self.backbone.last_depth_res2\n'
     '                b_logits = self.boundary_head(b_feat)\n'),
])
print("done")
