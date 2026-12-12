"""One fusion stage: DS on each modality, then DC across them -> fused f_i.

    f'_rgb = DS_rgb(f_rgb)
    f'_d   = DS_d(f_d)
    f_i    = DC(f'_rgb, f'_d)

Channel count is preserved (C_i in, C_i out) so the fused multi-scale features drop
straight into the unchanged Mask2Former pixel decoder.
"""
import torch
import torch.nn as nn

from .deformable_self_attention import DeformableSelfAttention
from .deformable_cross_attention import DeformableCrossAttention
from .geometry_prior import GeometryPrior


class LocalFusion(nn.Module):
    """DL-final LOCAL: same-position fusion in place of DC (no cross-position sampling / attention).
    Keeps DC's output projection, RGB residual and GroupNorm: f = norm(r + out_proj(cat(r, d)))."""
    def __init__(self, dim):
        super().__init__()
        self.out_proj = nn.Conv2d(2 * dim, dim, 1)
        self.norm = nn.GroupNorm(1, dim)

    def forward(self, f_rgb, f_d, depth_tokens=None):
        return self.norm(f_rgb + self.out_proj(torch.cat([f_rgb, f_d], dim=1)))


class LocalFusionDepth(LocalFusion):
    """DL-final r13 LDepthRes: same-position fusion anchored on DEPTH: f = norm(d + out_proj(cat(r, d))).
    Same parameters/shapes as LocalFusion (out_proj 2C->C, GroupNorm), only the residual stream changes."""
    def forward(self, f_rgb, f_d, depth_tokens=None, validity=None):
        # r22 ValidGate: where depth was not measured, the residual stream falls back to RGB:
        # residual = v * d + (1 - v) * r, v = measured fraction pooled to this stage (None = original LDepthRes).
        residual = f_d if validity is None else validity * f_d + (1.0 - validity) * f_rgb
        return self.norm(residual + self.out_proj(torch.cat([f_rgb, f_d], dim=1)))


class FusionStage(nn.Module):
    def __init__(self, dim, num_heads=8, n_groups=4, stride=2, range_factor=2.0, use_rpb=True,
                 geom_prior=False, geom_per_head=False, geom_max_pairs=8_000_000,
                 use_ds=True, dc_mode="deformable", valid_gate=False):
        super().__init__()
        self.valid_gate = bool(valid_gate)   # r22 ValidGate, only with dc_mode local_depth
        assert not self.valid_gate or dc_mode == "local_depth", "VALID_GATE needs DC_MODE local_depth"
        # ONE GeometryPrior shared by all three attention modules in the stage: the depth-distance
        # decay is a property of the scene, not of which module is looking at it, so sharing keeps
        # the learned decay consistent within a stage (and is 3x fewer params).
        self.geom = GeometryPrior(num_heads, per_head=geom_per_head,
                                  max_pairs=geom_max_pairs) if geom_prior else None
        kw = dict(num_heads=num_heads, n_groups=n_groups, stride=stride,
                  range_factor=range_factor, use_rpb=use_rpb, geom_prior=self.geom)
        self.ds_rgb = DeformableSelfAttention(dim, **kw) if use_ds else None
        self.ds_d = DeformableSelfAttention(dim, **kw) if use_ds else None
        assert dc_mode in ("deformable", "local", "local_depth"), dc_mode  # DL-final r13
        if dc_mode == "local_depth":  # DL-final r13
            self.dc = LocalFusionDepth(dim)
        else:
            self.dc = DeformableCrossAttention(dim, **kw) if dc_mode == "deformable" else LocalFusion(dim)

    def forward(self, f_rgb, f_d, depth_tokens=None, validity=None):
        if self.ds_rgb is not None:
            f_rgb = self.ds_rgb(f_rgb, depth_tokens)
            f_d = self.ds_d(f_d, depth_tokens)
        if self.valid_gate:
            return self.dc(f_rgb, f_d, depth_tokens, validity)
        return self.dc(f_rgb, f_d, depth_tokens)
