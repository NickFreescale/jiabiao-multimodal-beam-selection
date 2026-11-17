"""阶段一评估指标. 三种损失的输出都按 "越大越好" 排序, 因此用同一套指标比较.

Q_b 是衡量波束好坏的量 (labels.quality: 功率或速率), Q* = max_b Q_b。
  top{k}_acc          前 k 个波束里有没有 b*
  hit{k}@{ratio}      前 k 个波束里有没有好波束 (Q_b >= ratio · Q*)
  quality_ratio_top1  选第 1 个波束时 Q_b / Q* 的平均值 (quality = rate 时即速率比)
  good_size@{ratio}   真实好波束集合的平均大小 (参考)
  set_size / set_cover   仅 mse / bce: 模型自己给出的集合 (mse: 预测值 >= train_ratio · 最大值;
                      bce: sigmoid > 0.5) 的平均大小, 以及其中包含好波束的比例
"""

from __future__ import annotations

import torch


@torch.no_grad()
def beam_metrics(out: torch.Tensor, quality: torch.Tensor, b_star: torch.Tensor, loss_name: str,
                 ratios: list[float], train_ratio: float, ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, float]:
    order = out.argsort(dim=1, descending=True)
    q_star = quality.amax(dim=1)
    m: dict[str, torch.Tensor] = {}
    for k in ks:
        m[f"top{k}_acc"] = (order[:, :k] == b_star[:, None]).any(dim=1).float().mean()
    m["quality_ratio_top1"] = (quality.gather(1, order[:, :1]).squeeze(1) / q_star).mean()
    for ratio in ratios:
        good = quality >= ratio * q_star[:, None]
        m[f"good_size@{ratio}"] = good.sum(dim=1).float().mean()
        for k in ks:
            m[f"hit{k}@{ratio}"] = good.gather(1, order[:, :k]).any(dim=1).float().mean()

    if loss_name in ("mse", "bce"):
        if loss_name == "mse":
            pred = out.clamp_min(0)
            pred_set = pred >= train_ratio * pred.amax(dim=1, keepdim=True)
        else:
            pred_set = torch.sigmoid(out) > 0.5
        good = quality >= train_ratio * q_star[:, None]
        m["set_size"] = pred_set.sum(dim=1).float().mean()
        m["set_cover"] = (pred_set & good).any(dim=1).float().mean()
    return {k: float(v) for k, v in m.items()}
