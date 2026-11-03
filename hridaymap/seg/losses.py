"""Dice + cross-entropy, plus the topology-aware soft clDice (Shit et al., CVPR 2021).

clDice rewards keeping the vessel *skeleton* intact, so thin distal arteries
stay connected instead of breaking into pieces.
"""
import torch
import torch.nn.functional as F
from monai.losses import DiceCELoss


def _soft_erode(x):
    p1 = -F.max_pool3d(-x, (3, 1, 1), 1, (1, 0, 0))
    p2 = -F.max_pool3d(-x, (1, 3, 1), 1, (0, 1, 0))
    p3 = -F.max_pool3d(-x, (1, 1, 3), 1, (0, 0, 1))
    return torch.min(torch.min(p1, p2), p3)


def _soft_dilate(x):
    return F.max_pool3d(x, 3, 1, 1)


def soft_skeleton(x, iters=5):
    opened = _soft_dilate(_soft_erode(x))
    skel = F.relu(x - opened)
    for _ in range(iters):
        x = _soft_erode(x)
        opened = _soft_dilate(_soft_erode(x))
        delta = F.relu(x - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(prob, target, iters=5, smooth=1.0):
    """prob, target: (B, 1, D, H, W) foreground probability / binary label."""
    skel_p, skel_t = soft_skeleton(prob, iters), soft_skeleton(target, iters)
    tprec = ((skel_p * target).sum() + smooth) / (skel_p.sum() + smooth)
    tsens = ((skel_t * prob).sum() + smooth) / (skel_t.sum() + smooth)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


class SegLoss(torch.nn.Module):
    """DiceCE (+ alpha * clDice when alpha > 0). Takes logits (B,2,...) and labels (B,1,...)."""

    def __init__(self, cldice_alpha=0.0, iters=5):
        super().__init__()
        self.dicece = DiceCELoss(to_onehot_y=True, softmax=True)
        self.alpha, self.iters = cldice_alpha, iters

    def forward(self, logits, labels):
        loss = self.dicece(logits, labels)
        if self.alpha > 0:
            fg = torch.softmax(logits.float(), 1)[:, 1:2]
            loss = (1 - self.alpha) * loss + self.alpha * soft_cldice(fg, labels.float(), self.iters)
        return loss
