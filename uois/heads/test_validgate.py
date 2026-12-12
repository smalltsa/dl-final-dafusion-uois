"""r22 ValidGate CPU test (needs detectron2 + the card configs: run in the card venv).

Run: python uois/heads/test_validgate.py <path to DA-Fusion/dafusion> <group B yaml>
"""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, sys.argv[1])
from detectron2.config import get_cfg  # noqa: E402
from detectron2.modeling import build_backbone  # noqa: E402

from dafusion.config import add_dafusion_config  # noqa: E402
from dafusion.modeling.fusion.fusion_stage import FusionStage, LocalFusion, LocalFusionDepth  # noqa: E402

ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


torch.manual_seed(0)
C, H, W = 8, 6, 10
r, d = torch.randn(2, C, H, W), torch.randn(2, C, H, W)
f = LocalFusionDepth(C).eval()
plain = LocalFusion(C).eval()
plain.load_state_dict(f.state_dict())
with torch.no_grad():
    base = f(r, d)
    check("all-valid reproduces LDepthRes exactly", torch.equal(f(r, d, None, torch.ones(2, 1, H, W)), base))
    check("all-invalid gives the RGB residual (= LocalFusion)", torch.allclose(f(r, d, None, torch.zeros(2, 1, H, W)), plain(r, d), atol=1e-6))
    f.norm = nn.Identity()                       # GroupNorm mixes the whole map; check the residual itself
    v = torch.zeros(2, 1, H, W)
    v[..., : W // 2] = 1.0
    out = f(r, d, None, v)
    proj = f.out_proj(torch.cat([r, d], 1))
    left_ok = torch.allclose(out[..., : W // 2], (d + proj)[..., : W // 2], atol=1e-6)
    right_ok = torch.allclose(out[..., W // 2:], (r + proj)[..., W // 2:], atol=1e-6)
    check("half-valid map switches the residual spatially", left_ok and right_ok)

try:
    FusionStage(C, use_ds=False, dc_mode="local", valid_gate=True)
    check("VALID_GATE refuses a DC mode other than local_depth", False)
except AssertionError:
    check("VALID_GATE refuses a DC mode other than local_depth", True)
check("no new parameters", set(FusionStage(C, use_ds=False, dc_mode="local_depth", valid_gate=True).state_dict())
      == set(FusionStage(C, use_ds=False, dc_mode="local_depth").state_dict()))


def backbone(gate):
    cfg = get_cfg()
    add_dafusion_config(cfg)
    cfg.merge_from_file(sys.argv[2])
    cfg.merge_from_list(["MODEL.DAFUSION.DC_MODE", "local_depth", "MODEL.DAFUSION.BOUNDARY_SOURCE", "depth_res2",
                         "MODEL.DAFUSION.VALID_GATE", gate])
    return build_backbone(cfg).eval()


off, on = backbone(False), backbone(True)
missing = on.load_state_dict(off.state_dict(), strict=True)
rgb = torch.randn(1, 3, 224, 224)
depth = torch.randn(1, 4, 224, 224)
depth[:, 3] = 1.0
with torch.no_grad():
    a, b = off(rgb, depth), on(rgb, depth)
    check("backbone: all-valid depth -> gate on == gate off (every stage, exact)", all(torch.equal(a[k], b[k]) for k in a),
          ", ".join(f"{k} {tuple(a[k].shape)}" for k in a))
    holes = depth.clone()
    holes[:, 3, :, 112:] = 0.0
    a2, b2 = off(rgb, holes), on(rgb, holes)
    diff = {k: (a2[k] - b2[k]).abs().max().item() for k in a2}
    check("backbone: holes change the gated output", all(v > 0 for v in diff.values()), str({k: round(v, 4) for k, v in diff.items()}))
    check("backbone: outputs finite", all(torch.isfinite(b2[k]).all() for k in b2))

print(f"{sum(ok)}/{len(ok)} PASS")
sys.exit(0 if all(ok) else 1)
