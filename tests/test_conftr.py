"""conformal training (只训练输出层): features() 与 forward 一致、特征导出、平滑校准 / 预测在极限下等于
posthoc.py 的硬版本、损失可微, 以及 "导出特征 → 训练输出层 → 交给 run_posthoc" 的端到端流程 (人造小数据)."""

import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.conformal.conftr import COVERED, conformal_rank, conftr_loss, smooth_threshold, soft_sets, soft_sort_desc
from src.conformal.posthoc import beam_costs, calibrate, prediction_sets, target_mask
from src.conformal.run_posthoc import load_outputs
from src.conformal.train_conftr_head import build_head
from src.conformal.sweep_conftr_head import main as sweep_main
from src.conformal.train_conftr_head import main as train_main
from src.eval.export_features import main as export_features_main
from src.models.jstsp_net import JSTSPNet
from test_conformal import _synthetic
from test_export_outputs import _make_run
from test_jstsp_net import IN_CH, MODS, _inputs


@pytest.mark.parametrize("backbone", ["r2d", "r3d"])
def test_features_then_head_equals_forward(backbone):
    model = JSTSPNet(MODS, IN_CH, frames=5, gps_frames=2, n_layers=1, backbone=backbone).eval()
    batch = _inputs(hw=32)
    with torch.no_grad():
        f = model.features(batch)
        assert f.shape == (2, 512)
        assert torch.equal(model.head(f), model(batch))


def test_soft_sort_matches_hard_sort_and_has_gradients():
    x = torch.rand(50, dtype=torch.float64)
    assert torch.allclose(soft_sort_desc(x, 1e-5), torch.sort(x, descending=True).values, atol=1e-3)
    y = x.clone().requires_grad_(True)
    soft_sort_desc(y, 0.05)[10].backward()
    assert torch.isfinite(y.grad).all() and (y.grad.abs() > 1e-6).sum() > 1   # 梯度分散到多个元素


def test_conformal_rank():
    assert conformal_rank(9, 0.1) == 9 and conformal_rank(199, 0.05) == 190 and conformal_rank(8, 0.1) is None


def _probs_and_good(n=400, seed=0):
    logits, quality, b_star = _synthetic(n, seed)
    probs = torch.softmax(torch.from_numpy(logits).double(), dim=1)
    good = torch.from_numpy(target_mask(quality, b_star, "good", 0.9))
    return logits, probs, good, b_star


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.3])
@pytest.mark.parametrize("min_size", [0, 1])
def test_hard_limit_reproduces_posthoc_sets(alpha, min_size):
    """T → 0、硬排序时, 训练里模拟的校准 + 预测与 posthoc.py 的 thr 方法逐个波束一致."""
    logits, probs, good, _ = _probs_and_good()
    tau = smooth_threshold(probs[:200], good[:200], alpha, 1e-3, min_size, hard=True)
    sets_train = soft_sets(probs[200:], tau, 1e-9, min_size) >= 0.5
    costs = beam_costs(logits, "ce", "thr")
    q = calibrate(costs[:200], good[:200].numpy(), alpha, min_size)
    sets_posthoc = prediction_sets(costs[200:], q, min_size)
    assert np.array_equal(sets_train.numpy(), sets_posthoc)


def test_soft_threshold_is_close_to_hard():
    _, probs, good, _ = _probs_and_good()
    hard = smooth_threshold(probs[:200], good[:200], 0.1, 1e-3, 1, hard=True)
    soft = smooth_threshold(probs[:200], good[:200], 0.1, 1e-4, 1, hard=False)
    assert abs(float(soft - hard)) < 1e-2


def test_always_covered_calibration_gives_top1_only():
    probs = torch.softmax(torch.randn(100, 64, dtype=torch.float64), dim=1)
    good = torch.zeros_like(probs, dtype=torch.bool)
    good[torch.arange(100), probs.argmax(dim=1)] = True           # 最高分波束总是好波束
    tau = smooth_threshold(probs, good, 0.1, 1e-3, min_size=1)
    assert float(tau) == pytest.approx(COVERED, abs=1e-6)
    assert torch.allclose(soft_sets(probs, tau, 0.02, 1).sum(dim=1), torch.ones(100, dtype=torch.float64))


def test_conftr_loss_is_differentiable():
    _, probs, good, b_star = _probs_and_good()
    logits = torch.randn(400, 64, requires_grad=True)
    loss, stats = conftr_loss(logits, good, 0.1, 0.02, 0.01, 0.01, b_star=torch.from_numpy(b_star))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert (logits.grad[:200].abs().sum() > 0) and (logits.grad[200:].abs().sum() > 0)   # 校准和预测两半都有梯度
    assert set(stats) == {"tau", "soft_size", "soft_miss"}
    with pytest.raises(ValueError):
        conftr_loss(logits, good, 0.1, 0.02, 0.01, 0.01, ce_weight=1.0)                 # 加交叉熵需要 b_star


def test_cov_weight_zero_is_the_size_only_objective():
    _, probs, good, _ = _probs_and_good()
    logits = torch.log(probs).float()                                       # softmax(log p) = p
    loss, _ = conftr_loss(logits, good, 0.1, 0.02, 0.01, size_weight=1.0, cov_weight=0.0)
    tau = smooth_threshold(probs[:200].float(), good[:200], 0.1, 0.01, 1)
    size = soft_sets(probs[200:].float(), tau, 0.02, 1).sum(dim=1)
    assert float(loss) == pytest.approx(float(torch.log(torch.relu(size - 1).mean() + 1e-8)), rel=1e-4)
    with pytest.raises(ValueError):
        conftr_loss(logits, good, 0.1, 0.02, 0.01, size_weight=0.0, cov_weight=0.0)


def test_export_features_and_train_head_end_to_end(tmp_path):
    run, model, datasets = _make_run(tmp_path)
    export_features_main([str(run), "--device", "cpu", "--num-workers", "0"])
    z = np.load(run / "features_best.npz")
    head = build_head(torch.load(run / "head_best.pt", weights_only=True)).eval()
    for split in ("train", "val", "test"):
        assert z[f"{split}_features"].shape == (len(datasets[split]), 512)
    model.eval()
    with torch.no_grad():
        ref = torch.cat([model(b) for b in DataLoader(datasets["val"], batch_size=4)])
        assert torch.allclose(head(torch.from_numpy(z["val_features"])), ref, atol=1e-5)

    out_dir = tmp_path / "conftr"
    best = train_main([str(run), "--name", "t", "--out-dir", str(out_dir), "--epochs", "2", "--batch-size", "40",
                       "--val-trials", "5", "--alpha", "0.1"])
    out = out_dir / "t"
    assert {"config.json", "log.jsonl", "head.pt", "outputs_best.npz"} <= {p.name for p in out.iterdir()}
    log = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["epoch"] for r in log] == [0, 1, 2]
    assert best["val_size"] == min(r["val_size"] for r in log)
    d = load_outputs(out)                                                   # 可以直接交给 run_posthoc
    assert d["loss_name"] == "ce" and d["val_logits"].shape == (len(datasets["val"]), 64)
    assert np.array_equal(d["test_b_star"], z["test_b_star"])

    rows = sweep_main([str(run), "--prefix", "s", "--out-dir", str(out_dir), "--objectives", "0:1", "1:0.5",
                       "--lrs", "1e-4", "--ce-weights", "0", "--epochs", "1", "--batch-size", "40",
                       "--val-trials", "3", "--alpha", "0.1"])
    assert [r["cov_weight"] for r in sorted(rows, key=lambda r: r["name"])] == [0.0, 1.0]
    assert rows == sorted(rows, key=lambda r: r["val_size"])               # 按验证集平均集合大小排序
    summary = json.loads((out_dir / "s_summary.json").read_text(encoding="utf-8"))
    assert len(summary["results"]) == 2 and (out_dir / "s_c0_l1_lr0.0001_ce0" / "stdout.txt").exists()
    cfg = json.loads((out_dir / "s_c0_l1_lr0.0001_ce0" / "config.json").read_text(encoding="utf-8"))
    assert cfg["cov_weight"] == 0.0 and cfg["size_weight"] == 1.0
