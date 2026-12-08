"""Hand-checkable tests for the contact-weighted boundary loss (DL-final patch)."""
import torch
import torch.nn.functional as F
from dafusion.modeling.boundary_head import (instance_boundary_target, contact_boundary_target,
                                             contact_weighted_bce, BoundaryHead)

torch.manual_seed(0)
H = W = 64


def two_boxes(gap):
    m = torch.zeros(2, H, W, dtype=torch.bool)
    m[0, 16:48, 8:30] = True
    m[1, 16:48, 30 + gap:52 + gap] = True
    return m


ok = True
def check(name, cond, info=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, info)
    ok &= bool(cond)


# 1. touching boxes, full resolution: seam = edge pixels within 2 px of the other box
e, s = contact_boundary_target(two_boxes(0), (H, W), radius=2, down="nearest")
cols = torch.nonzero(s[0])[:, 1].unique().tolist()
# box0 edge ring = cols 7..30 (gradient covers 1 px outside & inside); seam must sit around the contact col 29/30
check("touching: seam columns near the contact", min(cols) >= 27 and max(cols) <= 32, f"cols={cols}")
check("touching: seam rows inside the overlap span", set(torch.nonzero(s[0])[:, 0].unique().tolist()) <= set(range(15, 49)))
check("edge identical to repo target", torch.equal(e, instance_boundary_target(two_boxes(0), (H, W))))

# 2. gap boundary cases: box0's outer edge pixel is 1 px outside it, i.e. exactly `gap` px from box1,
#    so seam iff gap <= radius. radius 3 == merge_metric's d=2 adjacency (gap <= 2d-1 = 3).
for r, gap, expect in [(2, 2, True), (2, 3, False), (3, 3, True), (3, 4, False), (3, 10, False)]:
    _, s = contact_boundary_target(two_boxes(gap), (H, W), radius=r, down="nearest")
    check(f"radius {r} gap {gap}: seam present == {expect}", bool(s.sum() > 0) == expect, f"seam px {int(s.sum())}")

# 3. lambda = 1 (any down) reproduces the repo loss exactly when down = nearest
logits = torch.randn(2, 1, H // 4, W // 4)
masks = [two_boxes(0), two_boxes(10)]
ref = F.binary_cross_entropy_with_logits(
    logits, torch.stack([instance_boundary_target(g, (H // 4, W // 4)) for g in masks]), pos_weight=torch.tensor(5.0))
new = contact_weighted_bce(logits, masks, 5.0, 1.0, 2, "nearest")
check("lambda=1 + nearest == repo BoundaryHead.loss", torch.allclose(ref, new), f"{ref.item():.6f} vs {new.item():.6f}")
head = BoundaryHead(8)
check("patched BoundaryHead.loss default == repo", torch.allclose(head.loss(logits, masks), ref))

# 4. no seam -> lambda has no effect; total positive weight preserved with a seam
lg = torch.randn(1, 1, H // 4, W // 4)
b = contact_weighted_bce(lg, [two_boxes(10)], 5.0, 1.0, 2, "max")
c = contact_weighted_bce(lg, [two_boxes(10)], 5.0, 4.0, 2, "max")
check("no seam: C == B", torch.allclose(b, c))
lg = torch.zeros(1, 1, H // 4, W // 4, requires_grad=True)
st = {}
contact_weighted_bce(lg, [two_boxes(0)], 5.0, 4.0, 2, "max", st).backward()
g = -lg.grad[0, 0] * lg.numel()                   # positive pixels: grad = -w * (1 - 0.5); negatives: +w * 0.5
e, s = contact_boundary_target(two_boxes(0), (H // 4, W // 4), 2, "max")
e, s = e[0] > 0, (s[0] > 0) & (e[0] > 0)
w_pos = g[e] / 0.5
check("total positive weight preserved (= 5 * N_pos)", abs(w_pos.sum().item() - 5 * e.sum().item()) < 1e-3,
      f"{w_pos.sum().item():.3f} vs {5 * e.sum().item()}")
ratio = (g[s].mean() / g[e & ~s].mean()).item()
check("seam / other-edge weight ratio == lambda (4)", abs(ratio - 4.0) < 1e-4, f"ratio {ratio:.4f}; stats {st}")

# 5. empty image
z = contact_weighted_bce(torch.randn(1, 1, 16, 16), [torch.zeros(0, H, W, dtype=torch.bool)], 5.0, 4.0, 2, "max")
check("empty masks: finite loss", torch.isfinite(z).item())

# 6. how much of the edge survives stride-4 nearest vs max (the repo's target uses nearest)
en, sn = contact_boundary_target(two_boxes(0), (H // 4, W // 4), 2, "nearest")
em, sm = contact_boundary_target(two_boxes(0), (H // 4, W // 4), 2, "max")
print(f"INFO stride-4 positives: nearest edge {int(en.sum())} seam {int(sn.sum())} | max edge {int(em.sum())} seam {int(sm.sum())}")
print("ALL_OK" if ok else "SOME_FAILED")
