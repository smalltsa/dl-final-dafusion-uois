"""r22 PairSep CPU test (needs detectron2: run in the card venv).

Run: python uois/heads/test_pairsep.py <path to DA-Fusion/dafusion>
"""
import sys

import torch

sys.path.insert(0, sys.argv[1])
from dafusion.modeling.criterion import SetCriterion  # noqa: E402

ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


class FixedMatcher:
    def __init__(self, indices):
        self.indices = indices

    def __call__(self, outputs, targets):
        return self.indices


def crit(weight, indices=None):
    return SetCriterion(1, FixedMatcher(indices), {"loss_ce": 1.0}, 0.1, ["labels"], 100, 3.0, 0.75,
                        pairsep_weight=weight)


H = W = 64
h = w = 16


def squares(gap):
    """Two 16x16 GT squares side by side with `gap` background columns between them."""
    m = torch.zeros(2, H, W, dtype=torch.bool)
    m[0, 16:32, 8:24] = True
    m[1, 16:32, 24 + gap:40 + gap] = True
    return m


def small(mask):
    return torch.nn.functional.interpolate(mask[None, None].float(), size=(h, w), mode="area")[0, 0] > 0.5


Q = 4
masks = squares(0)
indices = [(torch.tensor([2, 0]), torch.tensor([0, 1]))]     # query 2 <-> object 0, query 0 <-> object 1
targets = [{"labels": torch.zeros(2, dtype=torch.long), "masks": masks}]
c = crit(1.0, indices)

correct = torch.full((1, Q, h, w), -5.0)
correct[0, 2][small(masks[0])] = 5.0
correct[0, 0][small(masks[1])] = 5.0
merged = torch.full((1, Q, h, w), -5.0)
merged[0, 2][small(masks[0]) | small(masks[1])] = 5.0
lc = c.loss_pairsep({"pred_masks": correct}, targets, indices, 2)["loss_pairsep"]
lm = c.loss_pairsep({"pred_masks": merged}, targets, indices, 2)["loss_pairsep"]
check("correct masks score below a merged mask", lc.item() < lm.item(), f"correct {lc.item():.3f}, merged {lm.item():.3f}")

perm = torch.tensor([3, 1, 0, 2])                 # new query k = old query perm[k]
inv = torch.argsort(perm)
permuted = merged[:, perm]
idx_p = [(inv[indices[0][0]], indices[0][1])]
lp = c.loss_pairsep({"pred_masks": permuted}, targets, idx_p, 2)["loss_pairsep"]
check("query permutation leaves the loss unchanged", torch.allclose(lp, lm), f"{lp.item():.4f} vs {lm.item():.4f}")

flat = torch.zeros(1, Q, h, w, requires_grad=True)   # all logits 0 -> hinge 1 on every pixel of an adjacent pair
for gap, adjacent in ((3, True), (4, False)):
    t = [{"labels": torch.zeros(2, dtype=torch.long), "masks": squares(gap)}]
    val = c.loss_pairsep({"pred_masks": flat}, t, indices, 2)["loss_pairsep"].item()
    check(f"gap {gap} px -> {'adjacent' if adjacent else 'not adjacent'} (merge_metric: adjacent iff gap <= 3 at d=2)",
          abs(val - (1.0 if adjacent else 0.0)) < 1e-6, f"loss {val:.3f}")

far = [{"labels": torch.zeros(2, dtype=torch.long), "masks": squares(20)}]
z = c.loss_pairsep({"pred_masks": flat}, far, indices, 2)["loss_pairsep"]
z.backward()
check("no adjacent pair -> differentiable zero", z.item() == 0.0 and flat.grad is not None and flat.grad.abs().sum() == 0)

one = [{"labels": torch.zeros(1, dtype=torch.long), "masks": masks[:1]}]
z1 = c.loss_pairsep({"pred_masks": flat}, one, [(torch.tensor([2]), torch.tensor([0]))], 1)["loss_pairsep"]
check("single object -> zero", z1.item() == 0.0)

g = merged.clone().requires_grad_(True)
c.loss_pairsep({"pred_masks": g}, targets, indices, 2)["loss_pairsep"].backward()
check("gradient pushes the merging query down on the neighbour", g.grad[0, 2][small(masks[1])].mean() > 0
      and g.grad[0, 0][small(masks[1])].mean() < 0)

logits = torch.zeros(1, Q, 2)
out = {"pred_logits": logits, "pred_masks": merged, "aux_outputs": [{"pred_logits": logits, "pred_masks": merged}]}
keys_on = set(crit(1.0, indices)(out, targets))
keys_off = set(crit(0.0, indices)(out, targets))
check("weight > 0: final-layer loss_pairsep only (no aux copy)", "loss_pairsep" in keys_on and not any(k.startswith("loss_pairsep_") for k in keys_on))
check("weight 0: no PairSep key and no kernel buffer", "loss_pairsep" not in keys_off and not hasattr(crit(0.0), "pairsep_kernel"))
check("kernel buffer is not saved in checkpoints", "pairsep_kernel" not in crit(1.0).state_dict())

print(f"{sum(ok)}/{len(ok)} PASS")
sys.exit(0 if all(ok) else 1)
