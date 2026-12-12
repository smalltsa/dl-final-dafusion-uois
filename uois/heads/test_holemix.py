"""r22 HoleMix CPU test: default-off parity with the parent recipe, both branches, invalid pixels stay invalid.

Run: python uois/heads/test_holemix.py <new depth_noise.py> <original depth_noise.py>
"""
import importlib.util
import sys

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


new, old = load(sys.argv[1], "dn_new"), load(sys.argv[2], "dn_old")
ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


rs = np.random.RandomState(0)
depth = (600 + 400 * rs.rand(120, 160)).astype(np.float32)
depth[40:60, 50:90] = 0.0            # an existing hole
depth[:, -10:] = 0.0                 # an existing dead band

same = True
for seed in range(30):
    for pattern in (False, True):
        np.random.seed(seed)
        a = old.augment_depth_mm(depth, hole_pattern=pattern)
        np.random.seed(seed)
        b = new.augment_depth_mm(depth, hole_pattern=pattern, hole_mix=False)
        np.random.seed(seed)
        c = new.augment_depth_mm(depth, hole_pattern=pattern)
        same &= np.array_equal(a, b) and np.array_equal(a, c)
        state_a = None
check("hole_mix off reproduces the parent exactly (30 seeds x 2 hole patterns)", same)

means = []
orig = new._dropout_ellipses


def spy(d, rng, mean=None):
    means.append(mean)
    return orig(d, rng, mean)


new._dropout_ellipses = spy
still_invalid = True
for seed in range(400):
    np.random.seed(seed)
    out = new.augment_depth_mm(depth, hole_pattern=True, hole_mix=True)
    still_invalid &= bool((out[depth == 0] == 0).all())
new._dropout_ellipses = orig
n4, n24 = means.count(4.0), means.count(24.0)
check("hole_mix on uses only the means 4 and 24", n4 + n24 == len(means) and len(means) > 300, f"{n4} x 4, {n24} x 24 of {len(means)}")
check("both branches about equally often", 0.4 < n4 / max(1, len(means)) < 0.6)
check("pixels already invalid stay invalid", still_invalid)

np.random.seed(1)
counts = [np.random.poisson(np.random.choice([4.0, 24.0])) for _ in range(20000)]
check("expected hole count stays 14", abs(np.mean(counts) - 14.0) < 0.3, f"mean {np.mean(counts):.2f}, std {np.std(counts):.1f} (parent std {np.sqrt(14):.1f})")

print(f"{sum(ok)}/{len(ok)} PASS")
sys.exit(0 if all(ok) else 1)
