"""train_step 的 CPU 测试 (scaler 不启用时的路径). fp16 + GradScaler 的路径要在服务器 GPU 上用小作业验证."""

import pytest
import torch
import torch.nn as nn

from src.train.train_stage1 import AMP_DTYPES, AMP_NAMES, train_step


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 64)

    def forward(self, batch):
        return self.fc(batch["x"])


def _setup(seed: int = 0):
    torch.manual_seed(seed)
    model = TinyNet()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    batch = {"x": torch.randn(16, 4), "b_star": torch.randint(0, 64, (16,))}
    return model, opt, scaler, batch


@pytest.mark.parametrize("grad_clip", [0.0, 1.0])
def test_train_step_reduces_loss(grad_clip):
    model, opt, scaler, batch = _setup()
    losses = [train_step(model, batch, opt, scaler, "ce", None, None, "cpu", grad_clip)[0] for _ in range(20)]
    assert losses[-1] < losses[0]
    assert train_step(model, batch, opt, scaler, "ce", None, None, "cpu", grad_clip)[1] == 16


def test_grad_clip_limits_update_norm():
    model, opt, scaler, batch = _setup()
    before = [p.detach().clone() for p in model.parameters()]
    train_step(model, batch, opt, scaler, "ce", None, None, "cpu", grad_clip=1e-3)
    step_norm = torch.sqrt(sum(((p - b) ** 2).sum() for p, b in zip(model.parameters(), before)))
    assert step_norm <= 0.5 * 1e-3 + 1e-7                         # lr × 裁剪后的梯度范数


def test_non_finite_loss_raises():
    model, opt, scaler, batch = _setup()
    batch["x"][0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        train_step(model, batch, opt, scaler, "ce", None, None, "cpu", 1.0)


def test_evaluate_reports_per_scenario():
    from omegaconf import OmegaConf

    from src.train.train_stage1 import evaluate

    class Echo(nn.Module):                                   # 直接把真实速率当作打分: 所有指标都应为满分
        def forward(self, batch):
            return batch["quality"]

    g = torch.Generator().manual_seed(0)
    loader = []
    for scen in (0, 1, 1):
        q = torch.rand(4, 64, generator=g) + 0.1
        loader.append({"quality": q, "b_star": q.argmax(dim=1), "scenario": torch.full((4,), scen)})
    cfg = OmegaConf.create({"loss": {"name": "ce"}, "labels": {"train_ratio": 0.9, "eval_ratios": [0.9]}})
    m = evaluate(Echo(), loader, cfg, torch.device("cpu"), None, None, ["scenario31", "scenario32"])
    assert m["top1_acc"] == 1.0 and m["hit1@0.9"] == 1.0
    assert {k: v["n"] for k, v in m["per_scenario"].items()} == {"scenario31": 4, "scenario32": 8}
    assert "per_scenario" not in evaluate(Echo(), loader, cfg, torch.device("cpu"), None, None, ["scenario31"])


def test_amp_options():
    assert set(AMP_DTYPES) == {"bf16", "fp16", "none"}
    assert AMP_NAMES[AMP_DTYPES["fp16"]] == "fp16" and AMP_NAMES[AMP_DTYPES["none"]] == "fp32"
