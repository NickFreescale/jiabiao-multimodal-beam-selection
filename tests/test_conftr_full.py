"""整个网络的 conformal training: 梯度缓存算出的梯度与一次放进整个 batch 相同、dropout 重放、BatchNorm 固定,
分块采样, 两组学习率, 以及 "CE 模型 → 训练 → 交给 run_posthoc" 的端到端流程 (人造小数据, 极小的网络)."""

import json

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.conformal.conftr import conftr_loss
from src.conformal.grad_cache import cached_backward, set_train_mode
from src.conformal.run_posthoc import load_outputs
from src.conformal.train_conftr_full import ChunkedBatchSampler, build_optimizer
from src.conformal.train_conftr_full import main as full_main
from src.conformal.train_conftr_head import val_conformal
from src.eval.export_outputs import predict
from test_export_outputs import _make_run


class ToyNet(nn.Module):
    """卷积 + BatchNorm + dropout + 输出层, 输出 64 维."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(4 * 4 * 4, 64)
        with torch.no_grad():                                      # 让 running 统计量不是初始的 0 / 1
            self.bn.running_mean.uniform_(-0.5, 0.5)
            self.bn.running_var.uniform_(0.5, 2.0)

    def forward(self, batch):
        x = F.relu(self.bn(self.conv(batch["x"])))
        return self.head(self.drop(x.flatten(1)))


def _data(n=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, 4, 4, generator=g)
    b = torch.randint(0, 64, (n,), generator=g)
    return x, b


def _loss_fn(b):
    tgt = F.one_hot(b, 64).bool()
    return lambda logits: conftr_loss(logits, tgt, 0.2, 0.02, 0.01, 0.1, 1.0, 1, 0.1, b)


def _chunks(x, sizes):
    out, s = [], 0
    for k in sizes:
        out.append({"x": x[s:s + k]})
        s += k
    return out


def _grads(model):
    return [p.grad.clone() for p in model.parameters()]


SCALER = torch.amp.GradScaler("cpu", enabled=False)


def test_grad_cache_equals_full_batch_gradient():
    """没有 dropout、BatchNorm 固定时: 分块两遍前向的梯度 = 一次放进整个 batch 的梯度 (块大小不必整除)."""
    torch.manual_seed(0)
    model = ToyNet()
    x, b = _data()
    set_train_mode(model, freeze_bn=True)
    ref_loss, _ = _loss_fn(b)(model({"x": x}).float())
    ref_loss.backward()
    ref = _grads(model)
    model.zero_grad(set_to_none=True)
    loss, stats = cached_backward(model, _chunks(x, [4, 4, 2]), _loss_fn(b), torch.device("cpu"), None, SCALER)
    assert loss == pytest.approx(ref_loss.item(), rel=1e-6)
    assert stats["replay_diff"] == 0.0
    for g, r in zip(_grads(model), ref):
        assert torch.allclose(g, r, atol=1e-7, rtol=1e-5)


def test_grad_cache_replays_dropout():
    """有 dropout 时: 第二遍重放第一遍的随机数, 梯度 = 同样的随机数下逐块求导的梯度; 之后的随机数状态也相同."""
    model = ToyNet(p=0.5)
    x, b = _data()
    set_train_mode(model, freeze_bn=True)
    chunks = _chunks(x, [3, 3, 4])
    torch.manual_seed(1)
    ref_loss, _ = _loss_fn(b)(torch.cat([model(c) for c in chunks]).float())
    ref_loss.backward()
    ref, ref_rng = _grads(model), torch.get_rng_state()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(1)
    loss, stats = cached_backward(model, chunks, _loss_fn(b), torch.device("cpu"), None, SCALER)
    assert stats["replay_diff"] == 0.0 and loss == pytest.approx(ref_loss.item(), rel=1e-6)
    assert torch.equal(torch.get_rng_state(), ref_rng)
    for g, r in zip(_grads(model), ref):
        assert torch.allclose(g, r, atol=1e-7, rtol=1e-5)


def test_non_finite_logit_gradient_raises():
    """损失有限但它对输出的梯度含 nan (损失本身的问题, 不是 fp16 溢出): 立即报错, 不做第二遍."""
    model = ToyNet()
    x, _ = _data()
    bad = lambda logits: ((logits[0, 0] * 0).sqrt(), {})                    # sqrt 在 0 处导数为 inf, 乘 0 得 nan
    with pytest.raises(FloatingPointError, match="梯度含 inf / nan"):
        cached_backward(model, _chunks(x, [5, 5]), bad, torch.device("cpu"), None, SCALER)
    assert all(p.grad is None for p in model.parameters())


def test_frozen_batchnorm_keeps_running_stats_but_trains_affine():
    model = ToyNet()
    x, b = _data()
    before = (model.bn.running_mean.clone(), model.bn.running_var.clone())
    set_train_mode(model, freeze_bn=True)
    assert model.training and model.drop.training and not model.bn.training
    cached_backward(model, _chunks(x, [5, 5]), _loss_fn(b), torch.device("cpu"), None, SCALER)
    assert torch.equal(model.bn.running_mean, before[0]) and torch.equal(model.bn.running_var, before[1])
    assert model.bn.weight.grad is not None and model.bn.weight.grad.abs().sum() > 0


def test_unfrozen_batchnorm_updates_running_stats_once_per_step():
    """BatchNorm 照常训练: running 统计量只由第二遍更新, 与逐块普通前向一次的结果相同."""
    model = ToyNet()
    x, b = _data()
    chunks = _chunks(x, [5, 5])
    ref = ToyNet()
    ref.load_state_dict(model.state_dict())
    set_train_mode(ref, freeze_bn=False)
    for c in chunks:
        ref(c)
    set_train_mode(model, freeze_bn=False)
    cached_backward(model, chunks, _loss_fn(b), torch.device("cpu"), None, SCALER)
    assert torch.allclose(model.bn.running_mean, ref.bn.running_mean)
    assert torch.allclose(model.bn.running_var, ref.bn.running_var)
    assert int(model.bn.num_batches_tracked) == len(chunks)


def test_chunked_batch_sampler():
    s = ChunkedBatchSampler(23, 10, 4, torch.Generator().manual_seed(0))
    chunks = list(s)
    assert len(chunks) == len(s) == 6 and s.chunks_per_batch == 3
    assert [len(c) for c in chunks] == [4, 4, 2, 4, 4, 2]                  # 2 个 batch, 剩下 3 个样本丢弃
    flat = [i for c in chunks for i in c]
    assert len(set(flat)) == 20 and set(flat) <= set(range(23))
    assert flat != [i for c in s for i in c]                               # 每个 epoch 重新打乱
    with pytest.raises(ValueError):
        ChunkedBatchSampler(5, 10, 4, torch.Generator())


def test_build_optimizer_two_learning_rates():
    model = ToyNet()
    opt = build_optimizer(model, 1e-5, 1e-4, 0.01)
    groups = {g["name"]: g for g in opt.param_groups}
    assert groups["backbone"]["lr"] == 1e-5 and groups["head"]["lr"] == 1e-4
    assert {id(p) for p in groups["head"]["params"]} == {id(p) for p in model.head.parameters()}
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))     # 每个参数恰好在一组里


def test_train_full_end_to_end(tmp_path):
    run, model, datasets = _make_run(tmp_path)
    out_dir = tmp_path / "conftr_full"
    best = full_main([str(run), "--name", "t", "--out-dir", str(out_dir), "--epochs", "2", "--max-steps", "2",
                      "--batch-size", "40", "--chunk-size", "6", "--val-trials", "5", "--alpha", "0.1",
                      "--device", "cpu", "--num-workers", "0", "--eval-batch-size", "8"])
    out = out_dir / "t"
    assert {"config.json", "config.yaml", "data.json", "log.jsonl", "best.pt", "last.pt", "outputs_best.npz",
            "summary.json"} <= {p.name for p in out.iterdir()}
    log = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["epoch"] for r in log] == [0, 1, 2]
    assert all(r["steps"] == 2 and r["replay_diff"] == 0.0 and r["skipped_steps"] == 0 for r in log[1:])
    assert best["val_size"] == min(r["val_size"] for r in log)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["target"] == "best" and cfg["bn"] == "frozen" and cfg["chunks_per_batch"] == 7

    # epoch 0 就是原来的 CE 模型: 验证集结果与直接用它的输出算的相同
    pred = predict(model, torch.utils.data.DataLoader(datasets["val"], batch_size=8), torch.device("cpu"), None)
    ref = val_conformal(pred["logits"], pred["quality"], pred["b_star"], pred["scenario"], 0.1, 0.9, 1, 5, 0, "best")
    assert log[0]["val_size"] == pytest.approx(ref["val_size"]) and log[0]["val_coverage"] == ref["val_coverage"]

    # 训练改动了主体和输出层; BatchNorm 固定, running 统计量与 CE 模型相同
    last = torch.load(out / "last.pt", weights_only=False)["model"]
    src = torch.load(run / "best.pt", weights_only=False)["model"]
    assert not torch.equal(last["head.4.weight"], src["head.4.weight"])
    assert not torch.equal(last["branches.camera.encode.0.weight"], src["branches.camera.encode.0.weight"])
    bn_keys = [k for k in src if k.endswith(("running_mean", "running_var"))]
    assert bn_keys and all(torch.equal(last[k], src[k]) for k in bn_keys)

    d = load_outputs(out)                                                   # 可以直接交给 run_posthoc
    assert d["loss_name"] == "ce" and d["backbone"] == "r2d+conftr_full"
    assert d["test_logits"].shape == (len(datasets["test"]), 64)
    assert int(np.load(out / "outputs_best.npz")["epoch"]) == best["epoch"]

    with pytest.raises(SystemExit, match="已有训练记录"):                    # 不覆盖已有的结果
        full_main([str(run), "--name", "t", "--out-dir", str(out_dir), "--device", "cpu", "--num-workers", "0"])
