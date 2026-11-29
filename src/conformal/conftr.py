"""Conformal training (ConfTr; Stutz et al., "Learning Optimal Conformal Classifiers", ICLR 2022) 的可微分版本,
目标改为 "集合里至少有一个好波束".

下文的 "好波束" 指传入的目标掩码 good (每个样本一行, True = 覆盖到它就算成功)。传入好波束掩码即 good 目标;
传入只有最优波束 b* 为 True 的 one-hot 掩码即 best 目标 (见 posthoc.target_mask), 公式不变。

训练时在每个 mini-batch 上模拟一次 post-hoc conformal (论文 §3.1), 两步都换成平滑版本, 使梯度能传回模型:
  前一半, calibration (论文 SmoothCal):
      m_i = 好波束中最大的概率; 若最高分波束本身就是好波束 (至少试探 min_size 个的规则下必然覆盖), m_i 记为 2;
      τ = m 中第 k 大的值, k = ⌈(n+1)(1−α)⌉。与 src/conformal/posthoc.py 的 thr 方法 + min_size 规则完全对应
      (那里的代价是 1 − p, 阈值 q = 1 − τ)。第 k 大用平滑排序 (NeuralSort, Grover et al. ICLR 2019) 计算,
      dispersion → 0 时回到普通排序。
  后一半, prediction (论文 SmoothPred):
      波束 k 进入集合的程度 C_k = σ((p_k − τ) / T); 分数最高的 min_size 个波束 C = 1。T → 0 时回到硬阈值。
  损失 (论文式 (3)–(5)):
      Ω     = max(0, Σ_k C_k − κ)              集合大小中超过 κ 个的部分 (κ = 1: 不惩罚只试探 1 个)
      L_cov = 1 − max_{k ∈ 好波束} C_k           集合里没有好波束的程度。论文式 (5) 只有一个正确类别,
                                               这里推广为 "覆盖任意一个好波束即可"
      loss  = log( mean(w_cov · L_cov + λ · Ω) ) [+ ce_weight · 交叉熵]
              w_cov = 0 即论文式 (3) 的基本版 (只惩罚集合大小, 覆盖率靠每个 batch 内的校准保证);
              w_cov > 0 即论文式 (4) 加上覆盖项; 交叉熵为可选项, 论文默认不用
训练时得到的 τ 不保留; 训练后仍要用 posthoc.py 在单独的校准数据上重新校准, 才有严格的覆盖保证 (论文 §3.1)。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

COVERED = 2.0          # 必然被覆盖的校准样本的 m 值, 大于任何概率


def soft_sort_desc(x: torch.Tensor, dispersion: float) -> torch.Tensor:
    """NeuralSort 松弛排序: 返回 x 从大到小 "软排序" 后的值 (n,). dispersion → 0 时等于 torch.sort 的结果.

    第 i 行的权重 softmax(((n + 1 − 2i) · x − A·1) / dispersion), A_jl = |x_j − x_l|, 近似 "第 i 大" 的指示向量。
    """
    n = x.shape[0]
    a = (x[:, None] - x[None, :]).abs().sum(dim=1)                                   # (n,)
    scale = n + 1 - 2 * torch.arange(1, n + 1, device=x.device, dtype=x.dtype)        # (n,)
    weights = torch.softmax((scale[:, None] * x[None, :] - a[None, :]) / dispersion, dim=1)
    return weights @ x


def conformal_rank(n: int, alpha: float) -> int | None:
    """阈值取 m 的第 k 大, k = ⌈(n+1)(1−α)⌉; k > n 时返回 None (阈值为 −∞, 即全部波束)."""
    k = math.ceil((n + 1) * (1 - alpha))
    return None if k > n else k


def forced_mask(probs: torch.Tensor, min_size: int) -> torch.Tensor:
    """必然放进集合的波束: 每个样本概率最高的 min_size 个."""
    mask = torch.zeros_like(probs, dtype=torch.bool)
    if min_size > 0:
        mask.scatter_(1, probs.topk(min_size, dim=1).indices, True)
    return mask


def smooth_threshold(probs: torch.Tensor, good: torch.Tensor, alpha: float, dispersion: float,
                     min_size: int = 1, hard: bool = False) -> torch.Tensor:
    """校准: 由校准样本的概率 (n, 64) 和好波束掩码得到概率阈值 τ (标量, 可微)."""
    if not good.any(dim=1).all():
        raise ValueError("有样本没有任何好波束")
    m = probs.masked_fill(~good, -1.0).max(dim=1).values
    if min_size > 0:
        always = (good & forced_mask(probs, min_size)).any(dim=1)
        m = torch.where(always, torch.full_like(m, COVERED), m)
    k = conformal_rank(len(m), alpha)
    if k is None:
        return probs.new_tensor(-1.0)                       # 校准样本太少: 阈值低于一切概率, 集合为全部波束
    ranked = torch.sort(m, descending=True).values if hard else soft_sort_desc(m, dispersion)
    return ranked[k - 1]


def soft_sets(probs: torch.Tensor, tau: torch.Tensor, temperature: float, min_size: int = 1) -> torch.Tensor:
    """预测: 每个波束进入集合的程度 (N, 64) ∈ [0, 1]; 概率最高的 min_size 个波束固定为 1."""
    c = torch.sigmoid((probs - tau) / temperature)
    if min_size > 0:
        c = torch.where(forced_mask(probs, min_size), torch.ones_like(c), c)
    return c


def conftr_loss(logits: torch.Tensor, good: torch.Tensor, alpha: float, temperature: float, dispersion: float,
                size_weight: float, kappa: float = 1.0, min_size: int = 1, ce_weight: float = 0.0,
                b_star: torch.Tensor | None = None, hard_quantile: bool = False,
                cov_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """一个 mini-batch 的 ConfTr 损失: 前一半校准, 后一半预测并计算损失. 返回 (损失, 统计量).

    cov_weight 为覆盖项 L_cov 的权重 (0 = 论文式 (3) 的基本版, 只惩罚集合大小)。
    """
    if cov_weight == 0 and size_weight == 0:
        raise ValueError("cov_weight 和 size_weight 不能同时为 0")
    n = len(logits)
    if n < 4:
        raise ValueError("batch 太小, 无法一半校准一半预测")
    half = n // 2
    probs = torch.softmax(logits.float(), dim=1)
    tau = smooth_threshold(probs[:half], good[:half], alpha, dispersion, min_size, hard_quantile)
    c = soft_sets(probs[half:], tau, temperature, min_size)
    size = c.sum(dim=1)
    omega = F.relu(size - kappa)
    l_cov = 1.0 - c.masked_fill(~good[half:], 0.0).max(dim=1).values
    loss = torch.log(torch.mean(cov_weight * l_cov + size_weight * omega) + 1e-8)
    if ce_weight > 0:
        if b_star is None:
            raise ValueError("ce_weight > 0 时需要 b_star")
        loss = loss + ce_weight * F.cross_entropy(logits.float(), b_star)
    stats = {"tau": float(tau.detach()), "soft_size": float(size.detach().mean()),
             "soft_miss": float(l_cov.detach().mean())}
    return loss, stats
