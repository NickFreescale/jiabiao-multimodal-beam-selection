"""梯度缓存 (gradient cache; Gao et al., "Scaling Deep Contrastive Learning Batch Size under Memory Limited
Setup", RepL4NLP 2021): 显存只够放几个样本时, 也能算出一个大 batch 的 "不可分解" 损失的梯度.

ConfTr 的损失不能拆成每个样本各自的损失之和 (前一半样本定出的阈值 τ 影响后一半每个样本的集合),
所以不能用普通的梯度累积。做法 (一个 batch 分成若干块, 每块几个样本):
  1. 第一遍: 不求导, 逐块前向, 只保留输出 logits (N, 64); 同时记下每块开始前的随机数状态;
  2. 在全部 N 个 logits 上算损失, 求出损失对每个 logit 的梯度 g (N, 64);
  3. 第二遍: 逐块恢复随机数状态、重新前向 (这次求导), 对 Σ out · g 反向, 参数的梯度在各块之间累加。
链式法则保证第 3 步累加出的梯度 = 损失对参数的梯度。前提是两遍前向的输出完全相同:
  - dropout: 恢复随机数状态, 两遍丢弃相同的神经元;
  - BatchNorm: 用 set_train_mode(model, freeze_bn=True) 固定为评估模式 (用已有的 running mean / var,
    不再更新; 缩放和偏移参数照常训练)。不固定时每块用自己 (这几个样本) 的统计量归一化, 两遍仍然一致,
    但梯度对应的是 "分块归一化" 的网络; running 统计量在第一遍后恢复, 每步只由第二遍更新一次。
显存只取决于每块的样本数 (第二遍与普通训练一块相同); 计算量多一遍不求导的前向, 约为普通训练的 1.3 倍。
GPU 上卷积等运算不保证逐位可复现, 两遍输出可能有极小的差异, 由统计量 replay_diff 记录 (CPU 上为 0)。
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm


def set_train_mode(model: nn.Module, freeze_bn: bool) -> None:
    """model.train(); freeze_bn 时把所有 BatchNorm 层设为评估模式 (仍可训练其缩放和偏移参数)."""
    model.train()
    if freeze_bn:
        for m in model.modules():
            if isinstance(m, _BatchNorm):
                m.eval()


class RngState:
    """记下 CPU 和 (若在 GPU 上) 当前显卡的随机数状态, 之后可以恢复, 使 dropout 重放出同样的结果."""

    def __init__(self, device: torch.device):
        self.device = device
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    def restore(self) -> None:
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda, self.device)


def _to(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def cached_backward(model: nn.Module, chunks: list[dict[str, torch.Tensor]],
                    loss_fn: Callable[[torch.Tensor], tuple[torch.Tensor, dict]], device: torch.device,
                    amp_dtype: torch.dtype | None, scaler: torch.amp.GradScaler) -> tuple[float, dict]:
    """对一个 batch (分成 chunks) 算损失并把梯度累加到参数的 .grad 上 (调用前先 zero_grad, 之后自己 step).

    loss_fn: 输入全部 logits (N, 64, float32, 与 chunks 的样本顺序一致), 返回 (标量损失, 统计量)。
    混合精度时两遍前向都在 autocast 下进行; 第二遍经 scaler 放大后反向 (fp16 时由 GradScaler 处理下溢)。
    返回 (损失, 统计量 + replay_diff = 两遍 logits 的最大绝对差)。
    """
    def forward(chunk: dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            return model(_to(chunk, device)).float()

    # BatchNorm 照常训练时 (未固定), 第一遍前向也会更新 running 统计量; 先存下来, 第一遍后恢复, 只让第二遍更新一次
    bn_stats = [(m, {k: getattr(m, k).clone() for k in ("running_mean", "running_var", "num_batches_tracked")})
                for m in model.modules() if isinstance(m, _BatchNorm) and m.training and m.track_running_stats]
    states, outs = [], []
    with torch.no_grad():                                                  # 第一遍: 不保留中间结果
        for chunk in chunks:
            states.append(RngState(device))
            outs.append(forward(chunk))
        for m, saved in bn_stats:
            for k, v in saved.items():
                getattr(m, k).copy_(v)
    logits = torch.cat(outs).requires_grad_(True)
    loss, stats = loss_fn(logits)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"损失为 {loss.item()}")
    (grad,) = torch.autograd.grad(loss, logits)
    if not torch.isfinite(grad).all():                 # 与 fp16 反向时的溢出区分开: 这里出问题说明损失本身有问题
        raise FloatingPointError("损失对输出的梯度含 inf / nan")

    replay_diff, start = 0.0, 0
    for chunk, state, first in zip(chunks, states, outs):                  # 第二遍: 逐块重新前向并反向
        state.restore()
        out = forward(chunk)
        g = grad[start:start + len(out)]
        start += len(out)
        replay_diff = max(replay_diff, float((out.detach() - first).abs().max()))
        scaler.scale((out * g).sum()).backward()
    return loss.item(), {**stats, "replay_diff": replay_diff}
