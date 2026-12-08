"""GPU contact band, geometric score and per-cluster pixel sampling (Codex-reviewed design v2).

Variants (only the choice of the M 'special' pixels per foreground cluster differs; background always uniform):
  H0   : all N pixels uniform over the object (= original UCN sampling)
  H2D  : M pixels uniform inside the contact band (object pixels within r px of a DIFFERENT foreground object)
  HG   : M pixels inside the same band, probability proportional to g_geo + eps (geometry only, no RGB term)
The other N-M pixels are uniform over the rest of the object, without replacement. Objects with <= N pixels keep all
pixels (as UCN). If the band has <= M pixels, all band pixels are taken (H2D == HG there) and the rest is uniform.
"""
import math
import torch
import torch.nn.functional as F


def contact_band(L, r):
    """L: [B,H,W] long, 0 = background. Band = foreground pixel with another foreground id within a (2r+1)^2 window."""
    fg = L > 0
    big = 1 << 20
    mx = F.max_pool2d(torch.where(fg, L, -1).float()[:, None], 2 * r + 1, 1, r)[:, 0]
    mn = -F.max_pool2d(-torch.where(fg, L, big).float()[:, None], 2 * r + 1, 1, r)[:, 0]
    Lf = L.float()
    return fg & ((mx > Lf) | (mn < Lf))


def _shift(x, dy, dx, fill):
    """out[y,x] = x[y+dy, x+dx] (no wrap), x: [B,H,W] or [B,C,H,W]."""
    out = torch.full_like(x, fill)
    H, W = x.shape[-2:]
    ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
    xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
    out[..., yd, xd] = x[..., ys, xs]
    return out


def normals_per_side(xyz, L, step=2):
    """xyz: [B,3,H,W] clean, L: [B,H,W]. Finite differences only between pixels of the same label (per-side normals)."""
    valid = xyz[:, 2] > 0
    def diff(dy, dx):
        q = _shift(xyz, dy, dx, 0.0)
        ok = (_shift(L, dy, dx, -1) == L) & valid & (_shift(valid.float(), dy, dx, 0.0) > 0)
        return q - xyz, ok
    dr, okr = diff(0, step); dl, okl = diff(0, -step)
    dd, okd = diff(step, 0); du, oku = diff(-step, 0)
    vx = torch.where(okr[:, None], dr, -dl); okx = okr | okl
    vy = torch.where(okd[:, None], dd, -du); oky = okd | oku
    n = torch.cross(vx, vy, dim=1)
    n = F.normalize(n, dim=1)
    ok = okx & oky & (n.norm(dim=1) > 0.5)
    return n, ok


def geo_score(L, xyz, band, r, tau_z=0.05):
    """Mean over the (2r+1)^2 window of cross-side geometry between p (band) and pixels q of a DIFFERENT fg object:
       g = max(clip(mean |z_q - z_p| / z_p / tau_z, 0, 1), mean angle(n_p, n_q) / 90deg). Returns g [B,H,W] (0 off band)
       and the fraction of band pixels with at least one valid cross-side pair."""
    z = xyz[:, 2]
    zv = z > 0
    n, nok = normals_per_side(xyz, L)
    acc_dz = torch.zeros_like(z); cnt_z = torch.zeros_like(z)
    acc_an = torch.zeros_like(z); cnt_a = torch.zeros_like(z)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            Lq = _shift(L, dy, dx, 0)
            other = band & (Lq > 0) & (Lq != L)
            zq = _shift(z, dy, dx, 0.0)
            vz = other & zv & (zq > 0)
            acc_dz += torch.where(vz, (zq - z).abs() / z.clamp(min=1e-3), 0.0); cnt_z += vz
            nq = _shift(n, dy, dx, 0.0); nokq = _shift(nok.float(), dy, dx, 0.0) > 0
            va = other & nok & nokq
            cos = (n * nq).sum(1).clamp(-1, 1)
            acc_an += torch.where(va, torch.acos(cos), 0.0); cnt_a += va
    gz = (acc_dz / cnt_z.clamp(min=1) / tau_z).clamp(0, 1)
    ga = (acc_an / cnt_a.clamp(min=1)) / (math.pi / 2)
    g = torch.maximum(gz, ga.clamp(0, 1)) * band
    has_pair = ((cnt_z + cnt_a) > 0) & band
    frac = has_pair.sum().item() / max(1, band.sum().item())
    return g, frac


def _pick(idx, w, k, gen):
    """Weighted sampling of k items from idx without replacement (Efraimidis-Spirakis), w>0."""
    if k >= idx.numel():
        return idx
    u = torch.rand(idx.numel(), device=idx.device, generator=gen).clamp_(1e-12, 1.0)
    keys = torch.log(u) / w
    return idx[torch.topk(keys, k).indices]


def sample_labels(L, variant, band, g, gen, N=1000, M=300, eps=1e-3, stats=None):
    """Returns [B,H,W] long labels with -1 = ignored (UCN convention)."""
    B = L.shape[0]
    out = torch.full_like(L, -1)
    flat_L, flat_out = L.view(B, -1), out.view(B, -1)
    flat_band, flat_g = band.view(B, -1), g.view(B, -1)
    for b in range(B):
        for k in torch.unique(flat_L[b]).tolist():
            idx = torch.nonzero(flat_L[b] == k).squeeze(1)
            n = idx.numel()
            if n <= N:
                flat_out[b, idx] = k
                continue
            special = idx[:0]
            if variant != "H0" and k > 0:
                cand_mask = flat_band[b, idx]
                cand = idx[cand_mask]
                if cand.numel() > 0:
                    w = torch.ones(cand.numel(), device=L.device) if variant == "H2D" else flat_g[b, cand] + eps
                    special = _pick(cand, w, M, gen)
                if stats is not None:
                    stats["fg_clusters_gtN"] += 1
                    stats["band_px"] += cand.numel()
                    stats["band_le_M"] += int(cand.numel() <= M)
                    stats["no_band"] += int(cand.numel() == 0)
            rest_mask = torch.ones(n, dtype=torch.bool, device=L.device)
            if special.numel():
                rest_mask[torch.isin(idx, special)] = False
            rest = idx[rest_mask]
            uni = _pick(rest, torch.ones(rest.numel(), device=L.device), N - special.numel(), gen)
            flat_out[b, special] = k
            flat_out[b, uni] = k
    return out
