"""Shared pieces for the contact-head experiments (V100b, /root/uois).

Frozen UCN RGB-D (rgbd_add epoch16) backbone + a residual embedding head:
    e' = normalize(n + h(n)),  n = normalize(fcn(rgb) + fcn_depth(xyz))   (n = original UCN embedding)
h = conv3x3-ReLU-conv3x3-ReLU-conv3x3(linear, weight & bias zero-init)  ->  at step 0, e' == original UCN.
"""
import os, sys, io, contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F

U = "/root/uois"
REPO = f"{U}/repos/UnseenObjectClustering"
sys.path[:0] = [f"{REPO}/lib", f"{REPO}/tools"]
from fcn.config import cfg, cfg_from_file  # noqa: E402

CK = f"{U}/ckpt/ucn/checkpoints/seg_resnet34_8s_embedding_cosine_rgbd_add_"
CK_FULL = CK + "sampling_epoch_16.checkpoint.pth"
CK_CROP = CK + "crop_sampling_epoch_16.checkpoint.pth"


def load_cfg(mode):
    cfg_from_file(f"{U}/old/configs/ucn_rgbd_add_eval.yml")
    cfg.MODE = mode
    cfg.TEST.VISUALIZE = False
    cfg.TRAIN.EMBEDDING_SAMPLING = False  # dense labels; contact-aware sampling is done on the GPU
    cfg.TRAIN.SYN_CROP = False
    cfg.device = torch.device("cuda:0")
    cfg.gpu_id = 0
    cfg.instance_id = 0
    return cfg


def build_ucn(path):
    import networks
    with contextlib.redirect_stdout(io.StringIO()):  # update_model prints every key
        net = networks.__dict__["seg_resnet34_8s_embedding"](2, 64, torch.load(path, map_location="cpu"))
    return net.cuda().eval()


class Head(nn.Module):
    def __init__(self, c=64, hidden=64):
        super().__init__()
        self.c1 = nn.Conv2d(c, hidden, 3, padding=1)
        self.c2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.c3 = nn.Conv2d(hidden, c, 3, padding=1)
        nn.init.zeros_(self.c3.weight)
        nn.init.zeros_(self.c3.bias)

    def forward(self, n):
        return F.normalize(n + self.c3(F.relu(self.c2(F.relu(self.c1(n))))), p=2, dim=1)


@torch.no_grad()
def ucn_embedding(net, img, xyz):
    """Original UCN embedding (identical to SEGNET.forward in eval mode)."""
    return F.normalize(net.fcn(img) + net.fcn_depth(xyz), p=2, dim=1)


class HeadNet(nn.Module):
    """Drop-in for UCN's network in test code: forward(img, label, depth) -> normalized embedding."""

    def __init__(self, ucn, head=None):
        super().__init__()
        self.ucn, self.head = ucn, head

    @torch.no_grad()
    def forward(self, img, label=None, depth=None):
        n = ucn_embedding(self.ucn, img, depth)
        return n if self.head is None else self.head(n)
