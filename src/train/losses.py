"""阶段一的三种损失. 模型输出 out: (B, 64), 三种损失下都满足 "数值越大 = 越值得选".

Q_b 是衡量波束好坏的量 (labels.quality: 功率或速率), Q* = max_b Q_b。
  mse  回归:   out_b 预测 Q_b / Q*                  L = mean_b (out_b − Q_b/Q*)²
  ce   单标签: out 是 logits, softmax 后为 "是最优波束" 的概率      L = −log softmax(out)_{b*}
  bce  多标签: out 是 logits, sigmoid 后为 "是好波束" 的概率
               L = −mean_b [ y_b·log σ(out_b) + (1 − y_b)·log(1 − σ(out_b)) ]
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

LOSSES = ("mse", "ce", "bce")


def stage1_loss(name: str, out: torch.Tensor, batch: dict[str, torch.Tensor],
                pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    if name == "mse":
        return F.mse_loss(out, batch["quality_norm"])
    if name == "ce":
        return F.cross_entropy(out, batch["b_star"])
    if name == "bce":
        #关闭参数pos_weight
        return F.binary_cross_entropy_with_logits(out, batch["good"].float(), pos_weight=pos_weight)
    raise ValueError(f"未知损失 {name!r}; 可选: {LOSSES}")
