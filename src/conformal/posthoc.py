"""Split conformal prediction for beam selection (post-hoc: 模型已训练好, 只用它在校准集上的输出定阈值).

目标 (target), 即 "集合算覆盖成功" 的含义:
  good  集合里至少有一个好波束 (R_b ≥ ratio · R*)。基站试探集合里的波束、用实测最好的那个通信,
        就能以不低于 1−α 的概率拿到最优速率的 ratio 倍以上 —— 这是项目要的 "速率可靠性" 保证。
  best  集合里包含最优波束 b* (经典的分类覆盖, 作为参照)。

集合的构造方法 (method)。每种方法给每个波束一个代价 e_b, 代价越小越优先放进集合; 集合 = {b : e_b ≤ q}:
  topk  e_b = 波束按分数从高到低的名次 (1 = 最高)。集合就是分数最高的 k 个, k 对所有样本相同 (非自适应的基线)。
        名次是整数, 覆盖率只能一级一级地跳, 所以常常超出 1−α。
  topk_rand  e_b = 名次 − U, U ~ 均匀分布 [0, 1), 每个样本抽一个 (随机化打破并列, Vovk et al. 2005)。
        代价变成连续的, q 一般不是整数, 每个样本试探 ⌊q + U⌋ 个, 即以恰当的概率在 k 和 k+1 之间选择,
        覆盖率正好落在 [1−α, 1−α + 1/(n+1)] 内。需要传入随机数发生器 rng。
  thr   e_b = 1 − p_b, p_b 为该波束的概率。集合 = 概率 ≥ 1 − q 的波束 (Sadinle et al. 2019 的 LAC / THR)。
  aps   e_b = 从概率最高的波束累加到 b (含 b) 的概率之和。集合 = 累计概率不超过 q 的前若干个波束
        (Romano et al. 2020 的 APS, 不做随机化)。
  概率: CE 模型用 softmax; BCE 模型用 sigmoid (aps 时再归一化, 使 64 个概率之和为 1)。

校准: 每个校准样本的不一致分数 E_i = min_{b ∈ 目标} e_ib, 即 "最容易被放进集合的那个目标波束" 的代价;
  q = E 中第 ⌈(n+1)(1−α)⌉ 小的值 (超过 n 时 q = +∞, 集合取全部 64 个)。
  新样本的集合覆盖目标 ⇔ 它的 E ≤ q。只要校准样本和新样本可交换, 覆盖率 ≥ 1−α, 且 (分数无并列时)
  ≤ 1−α + 1/(n+1)。见 Vovk et al. 2005; Angelopoulos & Bates 2021, "A Gentle Introduction to Conformal Prediction"。

两个实用的扩展:
  最少试探 min_size 个波束: 代价最小的 min_size 个波束 (即分数最高的) 总是放进集合, 不会出现空集合。
    校准时同样考虑这条规则: 若某个目标波束本来就在这 min_size 个之内, 该样本必然被覆盖, 令 E_i = −∞。
    于是 "集合覆盖目标 ⇔ E_i ≤ q" 仍然成立, 保证不变, 而且比 "先校准、事后再补上最高分波束" 的集合更小。
  分组校准 (Mondrian conformal, Vovk et al. 2005): 每组 (如每个场景) 只用本组的校准样本各算一个 q,
    新样本用所属组的 q。只要组内样本可交换, 每一组的覆盖率都 ≥ 1−α (不只是所有组的平均)。
"""

from __future__ import annotations

import math

import numpy as np

METHODS = ("topk", "topk_rand", "thr", "aps")
TARGETS = ("good", "best")


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))                  # 数值稳定的写法


def beam_probs(logits: np.ndarray, loss_name: str, normalize: bool = False) -> np.ndarray:
    """模型输出 → 每个波束的概率. CE: softmax; BCE: sigmoid (normalize=True 时除以总和)."""
    logits = logits.astype(np.float64)
    if loss_name == "ce":
        return softmax(logits)
    if loss_name == "bce":
        p = sigmoid(logits)
        return p / p.sum(axis=1, keepdims=True) if normalize else p
    raise ValueError(f"不支持的 loss_name {loss_name!r}")


def beam_costs(logits: np.ndarray, loss_name: str, method: str,
               rng: np.random.Generator | None = None) -> np.ndarray:
    """(N, 64) 的代价 e_b, 越小越优先放进集合; 集合 = {b : e_b ≤ q}. topk_rand 需要 rng, 其余方法不用."""
    if method in ("topk", "topk_rand"):
        order = np.argsort(-logits, axis=1, kind="stable")    # 分数并列时编号小的在前
        rank = np.empty_like(order)
        rank[np.arange(len(order))[:, None], order] = np.arange(1, logits.shape[1] + 1)
        rank = rank.astype(np.float64)
        if method == "topk":
            return rank
        if rng is None:
            raise ValueError("topk_rand 需要随机数发生器 rng")
        return rank - rng.random(len(rank))[:, None]          # 同一样本的 64 个波束减去同一个 U
    if method == "thr":
        return 1.0 - beam_probs(logits, loss_name)
    if method == "aps":
        p = beam_probs(logits, loss_name, normalize=True)
        order = np.argsort(-p, axis=1, kind="stable")
        rows = np.arange(len(p))[:, None]
        cum = np.empty_like(p)
        cum[rows, order] = np.cumsum(p[rows, order], axis=1)
        return cum
    raise ValueError(f"未知 method {method!r}; 可选: {METHODS}")


def good_mask(quality: np.ndarray, ratio: float) -> np.ndarray:
    """好波束: 质量 (速率) 不低于该样本最优值的 ratio 倍."""
    return quality >= ratio * quality.max(axis=1, keepdims=True)


def target_mask(quality: np.ndarray, b_star: np.ndarray, target: str, ratio: float) -> np.ndarray:
    if target == "good":
        return good_mask(quality, ratio)
    if target == "best":
        m = np.zeros(quality.shape, dtype=bool)
        m[np.arange(len(b_star)), b_star] = True
        return m
    raise ValueError(f"未知 target {target!r}; 可选: {TARGETS}")


def forced_mask(costs: np.ndarray, min_size: int) -> np.ndarray:
    """总是放进集合的波束: 每个样本代价最小的 min_size 个 (并列时编号小的在前)."""
    m = np.zeros(costs.shape, dtype=bool)
    if min_size > 0:
        order = np.argsort(costs, axis=1, kind="stable")[:, :min_size]
        m[np.arange(len(costs))[:, None], order] = True
    return m


def nonconformity(costs: np.ndarray, target: np.ndarray, min_size: int = 0) -> np.ndarray:
    """E_i = 目标波束中最小的代价; 若有目标波束必然被放进集合 (min_size 规则), E_i = −∞."""
    if not target.any(axis=1).all():
        raise ValueError("有样本没有任何目标波束")
    e = np.where(target, costs, np.inf).min(axis=1)
    if min_size > 0:
        e = np.where((target & forced_mask(costs, min_size)).any(axis=1), -np.inf, e)
    return e


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """第 ⌈(n+1)(1−α)⌉ 小的分数; 超过 n 时返回 +∞ (校准样本太少, 无法以 1−α 的把握排除任何波束)."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha 必须在 (0, 1) 之间, 当前为 {alpha}")
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def calibrate(costs: np.ndarray, target: np.ndarray, alpha: float, min_size: int = 0) -> float:
    return conformal_quantile(nonconformity(costs, target, min_size), alpha)


def calibrate_by_group(costs: np.ndarray, target: np.ndarray, groups: np.ndarray, alpha: float,
                       min_size: int = 0) -> dict[int, float]:
    """分组校准: 每组各自的 q (组 → q)."""
    return {int(g): calibrate(costs[groups == g], target[groups == g], alpha, min_size) for g in np.unique(groups)}


def group_thresholds(groups: np.ndarray, q_by_group: dict[int, float]) -> np.ndarray:
    """每个样本使用所属组的 q; 校准集里没有出现过的组用 +∞ (试探全部波束, 最保守)."""
    return np.array([q_by_group.get(int(g), math.inf) for g in groups], dtype=np.float64)


def prediction_sets(costs: np.ndarray, q: float | np.ndarray, min_size: int = 0) -> np.ndarray:
    """(N, 64) 布尔矩阵: True = 放进集合 (要试探的波束). q 可以是一个数, 也可以是每个样本一个 (分组校准)."""
    sets = costs <= np.reshape(np.asarray(q, dtype=np.float64), (-1, 1))
    if min_size > 0:
        sets |= forced_mask(costs, min_size)
    return sets


def set_metrics(sets: np.ndarray, quality: np.ndarray, b_star: np.ndarray, ratio: float) -> dict[str, float]:
    """集合的覆盖率与大小.

    coverage_good  集合里有好波束的比例          coverage_best  集合里有最优波束的比例
    size_mean / size_median / size_p90 / size_max  集合大小 (要试探的波束数)
    empty          空集合的比例                  rate_ratio     试探集合后选实测最好的波束, 速率 / 最优速率 的平均
    """
    size = sets.sum(axis=1)
    best_in_set = np.where(sets, quality, -np.inf).max(axis=1)
    rate_ratio = np.where(size > 0, best_in_set / quality.max(axis=1), 0.0)
    return {
        "n": int(len(sets)),
        "coverage_good": float((sets & good_mask(quality, ratio)).any(axis=1).mean()),
        "coverage_best": float(sets[np.arange(len(sets)), b_star].mean()),
        "size_mean": float(size.mean()),
        "size_median": float(np.median(size)),
        "size_p90": float(np.percentile(size, 90)),
        "size_max": int(size.max()),
        "empty": float((size == 0).mean()),
        "rate_ratio": float(rate_ratio.mean()),
    }


def split_trials(n: int, n_trials: int, calib_frac: float = 0.5, seed: int = 0, groups: np.ndarray | None = None):
    """重复随机地把 n 个样本分成 校准 / 评估 两部分, 每次产出 (calib_idx, eval_idx).

    给出 groups (如场景编号) 时按组分层: 每组各自按 calib_frac 划分, 各组的校准样本数在每次都相同。
    """
    rng = np.random.default_rng(seed)
    for _ in range(n_trials):
        if groups is None:
            perm = rng.permutation(n)
            n_cal = int(round(n * calib_frac))
            cal = perm[:n_cal]
        else:
            parts = []
            for g in np.unique(groups):
                idx = rng.permutation(np.flatnonzero(groups == g))
                parts.append(idx[:int(round(len(idx) * calib_frac))])
            cal = np.concatenate(parts)
        cal = np.sort(cal)
        yield cal, np.setdiff1d(np.arange(n), cal)
