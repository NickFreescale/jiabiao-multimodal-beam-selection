"""由 64 维接收功率构造阶段一的训练目标.

衡量波束好坏的量 Q_b (配置 labels.quality), 待与通信老师确认:
  power  Q_b = P_b                     直接用接收功率, 不需要底噪 (当前默认)
  rate   Q_b = R_b = log2(1 + s_b)     速率, 需要 SNR 与底噪 σ²
三者对波束的排序相同, 所以 b* 与交叉熵训练不受影响; 但 "≥ ratio · 最优" 圈出的好波束集合不同。
log2(1+x) 是凹函数, 按功率判为好的波束按速率也一定是好的, 即功率定义更严格 (更保守)。

记号: Q* = max_b Q_b。
  b*            = argmax_b Q_b                 (交叉熵的标签, 0..63)
  good[ratio]   = {b : Q_b >= ratio · Q*}      (多标签分类的标签, 最优波束一定在其中)
  quality_norm  = Q_b / Q*  ∈ [0, 1]            (回归的目标)

SNR 的算法 (labels.snr_mode, 只在 quality = rate 时使用):
  p_over_noise   s_b = P_b / σ²                (学长确认)
  p_minus_noise  s_b = max(P_b − σ², 0) / σ²
"""

from __future__ import annotations

import numpy as np

QUALITIES = ("power", "rate")
SNR_MODES = ("p_over_noise", "p_minus_noise")


def estimate_noise_floor(power: np.ndarray, percentile: float = 1.0) -> float:
    """底噪估计: 全部波束功率的低分位数 (忽略 NaN)."""
    return float(np.nanpercentile(power, percentile))


def power_to_snr(power: np.ndarray, noise: float, mode: str) -> np.ndarray:
    if mode == "p_over_noise":
        return power / noise
    if mode == "p_minus_noise":
        return np.clip(power - noise, 0, None) / noise
    raise ValueError(f"未知 snr_mode {mode!r}; 可选: {SNR_MODES}")


def power_to_quality(power: np.ndarray, quality: str, noise: float | None = None,
                     snr_mode: str = "p_over_noise") -> np.ndarray:
    if quality == "power":
        return power
    if quality == "rate":
        if noise is None:
            raise ValueError("quality = rate 需要底噪 noise")
        return np.log2(1 + power_to_snr(power, noise, snr_mode))
    raise ValueError(f"未知 quality {quality!r}; 可选: {QUALITIES}")


def make_targets(power: np.ndarray, ratio: float, quality: str = "power", noise: float | None = None,
                 snr_mode: str = "p_over_noise") -> dict[str, np.ndarray]:
    """power: (N, 64), 可含 NaN.

    返回 (均按全部 N 行给出, 无效行的标签无意义):
      valid         (N,)     bool     功率向量无 NaN 且 Q* > 0
      b_star        (N,)     int64    0..63
      quality       (N, 64)  float32  Q_b
      quality_norm  (N, 64)  float32  Q_b / Q*
      good          (N, 64)  bool     Q_b >= ratio · Q*
    """
    q = power_to_quality(power.astype(np.float64), quality, noise, snr_mode)
    finite = np.isfinite(q).all(axis=1)
    q = np.where(finite[:, None], q, 0.0)
    q_star = q.max(axis=1)
    valid = finite & (q_star > 0)
    safe_q_star = np.where(valid, q_star, 1.0)[:, None]
    return {
        "valid": valid,
        "b_star": q.argmax(axis=1).astype(np.int64),
        "quality": q.astype(np.float32),
        "quality_norm": (q / safe_q_star).astype(np.float32),
        "good": q >= ratio * q_star[:, None],
    }
