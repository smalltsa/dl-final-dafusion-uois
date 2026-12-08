"""Hand-checkable tests for sampling.py (toy scenes)."""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import torch
from sampling import contact_band, geo_score, sample_labels, normals_per_side
dev = "cuda"
H, W = 60, 80
L = torch.zeros(1, H, W, dtype=torch.long, device=dev)
L[0, 10:50, 10:40] = 1          # object 1
L[0, 10:50, 40:70] = 2          # object 2 touching at column 40
L[0, 52:58, 5:15] = 3           # object 3 isolated (gap to obj1 = rows 50,51 -> 2 px)
r = 3
band = contact_band(L, r)
# obj1 band: columns 37..39 (within 3 px of col 40), rows 10..49 -> 3*40 = 120 ; obj2: cols 40..42 -> 120
b1 = (band & (L == 1)).sum().item(); b2 = (band & (L == 2)).sum().item()
# obj3 rows 52..57 cols 5..14; obj1 rows 10..49 cols 10..39: obj3 rows 52,53 within 3 rows of row 49? 52-49=3 yes, 53-49=4 no
#   -> obj3 band = row 52, cols 7..14 (cols within 3 of col>=10 -> col>=7) = 8 px ; obj1 band also gains rows 47..49 cols 10..17 (cols<=14+3)
b3 = (band & (L == 3)).sum().item()
print("band obj1/obj2/obj3", b1, b2, b3)
assert b2 == 120 and b3 == 8, (b2, b3)
assert b1 == 120 + 8, b1  # obj1 row 49 (52-49=3), cols 10..17 within 3 px of obj3 cols 5..14 -> 8 extra
# geometry: obj2 0.10 m further than obj1, both fronto-parallel; z=1.0 vs 1.1
xyz = torch.zeros(1, 3, H, W, device=dev)
ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
z = torch.ones(H, W, device=dev); z[L[0] == 2] = 1.1
xyz[0, 0] = (xs - W / 2) * z / 100; xyz[0, 1] = (ys - H / 2) * z / 100; xyz[0, 2] = z
n, ok = normals_per_side(xyz, L)
print("normal z mean (obj1)", n[0, 2][(L[0] == 1) & ok[0]].mean().item(), "ok frac", ok[0][L[0] > 0].float().mean().item())
g, frac = geo_score(L, xyz, band, r, tau_z=0.05)
g12 = g[0][(band[0]) & (L[0] == 1) & (xs >= 37)]
print("g obj1 contact (expect dz/z=0.1/1=0.1 -> /0.05 -> clip 1.0)", g12.min().item(), g12.max().item(), "pair frac", round(frac, 3))
assert abs(g12.min().item() - 1.0) < 1e-4
# same depth -> g ~ 0
z2 = torch.ones(H, W, device=dev); xyz2 = xyz.clone(); xyz2[0, 2] = z2; xyz2[0, 0] = (xs - W / 2) / 100; xyz2[0, 1] = (ys - H / 2) / 100
g2, _ = geo_score(L, xyz2, band, r)
print("g same plane (expect ~0)", g2[band].max().item())
assert g2[band].max().item() < 1e-3
# sampling counts
gen = torch.Generator(device=dev); gen.manual_seed(0)
st = dict(fg_clusters_gtN=0, band_px=0, band_le_M=0, no_band=0)
lab = sample_labels(L, "H2D", band, g, gen, N=500, M=100, stats=st)
for k in range(4):
    nk = (L == k).sum().item(); sk = (lab == k).sum().item()
    print("cluster", k, "pixels", nk, "sampled", sk)
    assert sk == min(nk, 500)
s1 = (lab == 1) & band
print("obj1 sampled in band", s1.sum().item(), "(>=100 expected: 100 special + uniform share)", st)
assert s1.sum().item() >= 100
lab0 = sample_labels(L, "H0", band, g, gen, N=500, M=100)
print("H0 obj1 in band", ((lab0 == 1) & band).sum().item(), "(uniform expectation 500*144/1200=60)")
# Head zero-init identity
from common import Head
import torch.nn.functional as F
h = Head().to(dev); x = F.normalize(torch.randn(2, 64, 20, 30, device=dev), dim=1)
print("head identity err", (h(x) - x).abs().max().item())
assert (h(x) - x).abs().max().item() < 1e-6
print("ALL_OK")
