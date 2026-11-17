import pytest
import torch
import torch.nn.functional as F

from src.eval.metrics import beam_metrics
from src.train.losses import stage1_loss


def _batch(n: int = 16, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    q = torch.rand(n, 64, generator=g) + 0.1
    q_star = q.amax(dim=1, keepdim=True)
    return {"quality": q, "quality_norm": q / q_star, "b_star": q.argmax(dim=1), "good": q >= 0.95 * q_star}


def test_losses_match_hand_written_formulas():
    b = _batch()
    z = torch.randn(16, 64)
    assert torch.allclose(stage1_loss("mse", z, b), ((z - b["quality_norm"]) ** 2).mean())
    assert torch.allclose(stage1_loss("ce", z, b), -torch.log_softmax(z, 1).gather(1, b["b_star"][:, None]).mean())
    y = b["good"].float()
    manual_bce = -(y * F.logsigmoid(z) + (1 - y) * F.logsigmoid(-z)).mean()
    assert torch.allclose(stage1_loss("bce", z, b), manual_bce, atol=1e-6)
    with pytest.raises(ValueError):
        stage1_loss("focal", z, b)


def test_ce_toy_example_values():
    b = {"b_star": torch.tensor([1])}
    for probs, expected in (([0.05, 0.60, 0.30, 0.05], 0.511), ([0.05, 0.30, 0.60, 0.05], 1.204)):
        assert stage1_loss("ce", torch.log(torch.tensor([probs])), b).item() == pytest.approx(expected, abs=1e-3)


def test_perfect_scores_give_perfect_metrics():
    b = _batch()
    m = beam_metrics(b["quality"], b["quality"], b["b_star"], "mse", [0.95, 0.9], train_ratio=0.95)
    assert m["top1_acc"] == 1.0 and m["hit1@0.95"] == 1.0 and m["quality_ratio_top1"] == pytest.approx(1.0)
    assert m["set_cover"] == 1.0 and m["set_size"] == pytest.approx(m["good_size@0.95"])


def test_worst_scores_miss_best_beam():
    b = _batch()
    m = beam_metrics(-b["quality"], b["quality"], b["b_star"], "ce", [0.95], train_ratio=0.95)
    assert m["top1_acc"] == 0.0 and m["top5_acc"] == 0.0
    assert "set_size" not in m
