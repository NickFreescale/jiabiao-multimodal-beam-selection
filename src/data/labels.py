"""由 64 维接收功率构造阶段一的训练目标.

原则: 遵循 DeepSense 官方做法。DeepSense 的功率读数包含噪声, 官方 (Charan et al., "Multi-Modal Beam
Prediction Challenge 2022", arXiv:2209.07519, §V-B 式 (7)) 把每个场景测量值中的最小功率作为该场景的
底噪 P_v, 计算功率比时先减去 P_v。

衡量波束好坏的量 Q_b (配置 labels.quality):
  rate   Q_b = R_b = log2(1 + s_b)     速率 (香农公式, bit/s/Hz; 默认)
  power  Q_b = P_b                     原始功率读数 (含底噪, 比值被底噪压缩, 判断偏宽松; 仅作对比)
两者对波束的排序相同, 所以 b* 与交叉熵训练不受影响; 但 "≥ ratio · 最优" 圈出的好波束集合不同。
log 的底数不影响好波束集合 (比值中底数会约掉), 只影响速率数值的单位。

记号: Q* = max_b Q_b。
  b*            = argmax_b Q_b                 (交叉熵的标签, 0..63)
  good[ratio]   = {b : Q_b >= ratio · Q*}      (多标签分类的标签, 最优波束一定在其中)
  quality_norm  = Q_b / Q*  ∈ [0, 1]            (回归的目标)

SNR 的算法 (labels.snr_mode, 只在 quality = rate 时使用), σ² 即底噪 P_v:
  p_minus_noise  s_b = max(P_b − σ², 0) / σ²   (DeepSense 官方, 默认; 底噪取场景最小值时 max 不起作用)
  p_over_noise   s_b = P_b / σ²                (读数被当作纯信号功率时的写法, 仅作对比)
"""

from __future__ import annotations

import numpy as np

QUALITIES = ("power", "rate")
SNR_MODES = ("p_over_noise", "p_minus_noise")


def scenario_min_noise(power: np.ndarray) -> float:
    """DeepSense 官方底噪: 场景全部测量值中的最小功率 (忽略 NaN)."""
    return float(np.nanmin(power))


def estimate_noise_floor(power: np.ndarray, percentile: float = 1.0) -> float:
    """另一种底噪估计: 功率的低分位数 (忽略 NaN), 仅作对比."""
    return float(np.nanpercentile(power, percentile))


def power_to_snr(power: np.ndarray, noise: float, mode: str) -> np.ndarray:
    if mode == "p_over_noise":
        return power / noise
    if mode == "p_minus_noise":
        return np.clip(power - noise, 0, None) / noise
    raise ValueError(f"未知 snr_mode {mode!r}; 可选: {SNR_MODES}")


def power_to_quality(power: np.ndarray, quality: str, noise: float | None = None,
                     snr_mode: str = "p_minus_noise") -> np.ndarray:
    if quality == "power":
        return power
    if quality == "rate":
        if noise is None:
            raise ValueError("quality = rate 需要底噪 noise")
        return np.log2(1 + power_to_snr(power, noise, snr_mode))
    raise ValueError(f"未知 quality {quality!r}; 可选: {QUALITIES}")


def make_targets(power: np.ndarray, ratio: float, quality: str = "rate", noise: float | None = None,
                 snr_mode: str = "p_minus_noise") -> dict[str, np.ndarray]:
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
