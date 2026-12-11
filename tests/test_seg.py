import numpy as np
import torch

from hridaymap.config import Config
from hridaymap.seg.infer import predict_probability
from hridaymap.seg.losses import SegLoss, soft_cldice
from hridaymap.seg.metrics import all_metrics, dice
from hridaymap.seg.model import build_model


def test_loss_backward_with_cldice():
    model = build_model("tiny")
    x = torch.rand(1, 1, 32, 32, 32)
    y = torch.zeros(1, 1, 32, 32, 32)
    y[:, :, 14:18, 14:18, :] = 1
    loss = SegLoss(cldice_alpha=0.3)(model(x), y)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_cldice_rewards_connectivity():
    y = torch.zeros(1, 1, 24, 24, 24)
    y[:, :, 10:14, 10:14, :] = 1
    broken = y.clone()
    broken[:, :, :, :, 10:14] = 0
    assert soft_cldice(y, y) < soft_cldice(broken, y)


def test_predict_with_tta_shapes():
    cfg = Config(patch_size=(32, 32, 32))
    model = build_model("tiny").eval()
    prob, dis = predict_probability(model, np.random.rand(40, 36, 30).astype(np.float32) * 500, cfg)
    assert prob.shape == dis.shape == (40, 36, 30)
    assert 0 <= prob.min() and prob.max() <= 1


def test_metrics():
    a = np.zeros((20, 20, 20), bool)
    a[5:15, 8:12, 8:12] = True
    m = all_metrics(a, a, (0.5, 0.5, 0.5))
    assert m["dice"] == 1.0 and m["hd95_mm"] == 0.0 and m["fragments"] == 1
    assert dice(a, np.zeros_like(a)) == 0.0


def test_identical_even_width_tubes_have_perfect_connectivity():
    a = np.zeros((12, 16, 20), bool)
    a[2:10, 6:10, 3:18] = True
    assert all_metrics(a, a, (1, 1, 1))["cldice"] == 1.
