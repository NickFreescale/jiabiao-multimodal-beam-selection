"""post-hoc conformal: 分位数、三种集合构造、覆盖率保证 (人造的可交换数据) 和命令行端到端."""

import json
import math

import numpy as np
import pytest

from src.conformal.posthoc import (METHODS, TARGETS, beam_costs, beam_probs, calibrate, calibrate_by_group,
                                   conformal_quantile, forced_mask, good_mask, group_thresholds, nonconformity,
                                   prediction_sets, set_metrics, split_trials, target_mask)
from src.conformal.run_posthoc import main as run_main


def test_conformal_quantile_uses_finite_sample_rank():
    s = np.arange(1.0, 10.0)                                   # n = 9
    assert conformal_quantile(s, 0.1) == 9.0                   # ⌈10 × 0.9⌉ = 9 → 第 9 小
    assert conformal_quantile(s, 0.5) == 5.0                   # ⌈10 × 0.5⌉ = 5
    assert conformal_quantile(np.arange(8.0), 0.1) == math.inf # ⌈9 × 0.9⌉ = 9 > 8
    with pytest.raises(ValueError):
        conformal_quantile(s, 0.0)


def _logits(n=50, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 64))


def test_topk_sets_are_the_k_highest_scores():
    x = _logits()
    sets = prediction_sets(beam_costs(x, "ce", "topk"), 3)
    assert (sets.sum(axis=1) == 3).all()
    top3 = np.argsort(-x, axis=1)[:, :3]
    assert all(set(np.flatnonzero(s)) == set(t) for s, t in zip(sets, top3))


def test_thr_sets_are_probability_thresholds():
    x = _logits()
    p = beam_probs(x, "ce")
    assert np.allclose(p.sum(axis=1), 1)
    sets = prediction_sets(beam_costs(x, "ce", "thr"), 0.98)
    assert np.array_equal(sets, p >= 0.02 - 1e-12)


@pytest.mark.parametrize("loss", ["ce", "bce"])
def test_aps_sets_are_prefixes_of_the_ranking(loss):
    x = _logits()
    costs = beam_costs(x, loss, "aps")
    order = np.argsort(-x, axis=1, kind="stable")
    for q in (0.2, 0.5, 0.9):
        sets = prediction_sets(costs, q)
        ranked = np.take_along_axis(sets, order, axis=1)       # 按分数从高到低排的成员关系
        assert (np.diff(ranked.astype(int), axis=1) <= 0).all() # 一旦出现 False, 后面都是 False


def test_bce_probabilities():
    x = _logits()
    p = beam_probs(x, "bce")
    assert ((p > 0) & (p < 1)).all()
    assert np.allclose(beam_probs(x, "bce", normalize=True).sum(axis=1), 1)


def _synthetic(n, seed, noise=1.0):
    """可交换的人造样本: 速率在真实最优波束附近衰减, 模型分数 = 带噪声的速率 (noise 越大越难)."""
    rng = np.random.default_rng(seed)
    centre = rng.integers(0, 64, n)
    width = rng.uniform(1.0, 4.0, n)
    quality = np.exp(-np.abs(np.arange(64)[None] - centre[:, None]) / width[:, None])
    quality = quality + 0.05 * rng.random((n, 64))
    logits = 4 * quality + rng.normal(scale=noise, size=(n, 64))
    return logits, quality, quality.argmax(axis=1)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("alpha", [0.1, 0.3])
def test_marginal_coverage_guarantee(method, target, alpha):
    logits, quality, b_star = _synthetic(3000, seed=1)
    costs = beam_costs(logits, "ce", method, np.random.default_rng(11))
    tgt = target_mask(quality, b_star, target, 0.9)
    covered, n_cal = [], 300
    for cal, ev in split_trials(len(logits), 200, calib_frac=n_cal / len(logits), seed=2):
        q = calibrate(costs[cal], tgt[cal], alpha)
        sets = prediction_sets(costs[ev], q)
        covered.append((sets & tgt[ev]).any(axis=1).mean())
    mean_cov = float(np.mean(covered))
    assert mean_cov >= 1 - alpha - 0.01                        # 保证: 平均覆盖率 ≥ 1−α
    if method != "topk":                                       # 连续分数时还有上界 1−α + 1/(n+1)
        assert mean_cov <= 1 - alpha + 1 / (n_cal + 1) + 0.02


# ----------------------------------------------------------------------------- 随机化 top-k
def test_topk_rand_requires_rng():
    with pytest.raises(ValueError):
        beam_costs(_logits(), "ce", "topk_rand")


def test_topk_rand_probes_k_or_k_plus_1_beams_in_the_right_proportion():
    x = _logits(n=20000)
    sets = prediction_sets(beam_costs(x, "ce", "topk_rand", np.random.default_rng(0)), 1.4)
    size = sets.sum(axis=1)
    assert set(np.unique(size)) == {1, 2}                      # ⌊1.4 + U⌋ 只能是 1 或 2
    assert abs((size == 2).mean() - 0.4) < 0.02                # U ≥ 0.6 的概率为 0.4
    top2 = np.argsort(-x, axis=1)[:, :2]
    assert sets[np.arange(len(x)), top2[:, 0]].all()           # 一定包含分数最高的波束
    assert (sets.sum(axis=1) == sets[np.arange(len(x))[:, None], top2].sum(axis=1)).all()  # 只在前 2 名里选


def test_topk_rand_hits_the_target_where_plain_topk_overshoots():
    logits, quality, b_star = _synthetic(4000, seed=14)
    tgt = target_mask(quality, b_star, "good", 0.9)
    plain = beam_costs(logits, "ce", "topk")
    hit = [(tgt & (plain <= k)).any(axis=1).mean() for k in range(1, 65)]
    k = next(i for i in range(63) if hit[i + 1] - hit[i] > 0.03)          # 找一级足够高的 "台阶"
    alpha = 1 - (hit[k] + hit[k + 1]) / 2                                  # 目标定在台阶中间
    rand = beam_costs(logits, "ce", "topk_rand", np.random.default_rng(15))
    res = {"topk": ([], []), "topk_rand": ([], [])}
    for cal, ev in split_trials(len(logits), 100, calib_frac=0.25, seed=16):
        for name, costs in (("topk", plain), ("topk_rand", rand)):
            sets = prediction_sets(costs[ev], calibrate(costs[cal], tgt[cal], alpha))
            res[name][0].append((sets & tgt[ev]).any(axis=1).mean())
            res[name][1].append(sets.sum(axis=1).mean())
    cov_plain, size_plain = map(np.mean, res["topk"])
    cov_rand, size_rand = map(np.mean, res["topk_rand"])
    assert cov_plain > 1 - alpha + 0.01                        # 整数 k: 只能跳到上一级台阶, 超额覆盖
    assert 1 - alpha - 0.01 <= cov_rand <= 1 - alpha + 0.01    # 随机化: 正好达到目标
    assert size_rand < size_plain                              # 而且平均试探的波束更少


# ----------------------------------------------------------------------------- 至少试探 min_size 个波束
@pytest.mark.parametrize("method", METHODS)
def test_min_size_always_includes_the_top_scored_beam(method):
    x = _logits()
    costs = beam_costs(x, "ce", method, np.random.default_rng(12))
    assert np.array_equal(np.flatnonzero(forced_mask(costs, 1)) % 64, x.argmax(axis=1))   # 每行一个: 分数最高的
    sets = prediction_sets(costs, -math.inf, min_size=1)                                    # 阈值最小时只剩它
    assert (sets.sum(axis=1) == 1).all() and sets[np.arange(len(x)), x.argmax(axis=1)].all()
    assert (prediction_sets(costs, 0.5, min_size=2).sum(axis=1) >= 2).all()


def test_nonconformity_is_minus_inf_when_a_forced_beam_is_a_target():
    costs = np.array([[0.1, 0.5, 0.9], [0.1, 0.5, 0.9]])
    target = np.array([[True, False, False], [False, False, True]])
    assert np.array_equal(nonconformity(costs, target, min_size=1), [-math.inf, 0.9])
    assert np.array_equal(nonconformity(costs, target, min_size=0), [0.1, 0.9])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("alpha", [0.1, 0.3])
def test_min_size_keeps_the_guarantee_and_beats_patching_afterwards(method, alpha):
    logits, quality, b_star = _synthetic(3000, seed=4)
    costs = beam_costs(logits, "ce", method, np.random.default_rng(13))
    tgt = target_mask(quality, b_star, "good", 0.9)
    cov, size_aware, size_patched = [], [], []
    for cal, ev in split_trials(len(logits), 200, calib_frac=0.1, seed=5):
        sets = prediction_sets(costs[ev], calibrate(costs[cal], tgt[cal], alpha, min_size=1), min_size=1)
        patched = prediction_sets(costs[ev], calibrate(costs[cal], tgt[cal], alpha), min_size=1)  # 事后才补上
        assert sets.any(axis=1).all()                          # 不会有空集合
        cov.append((sets & tgt[ev]).any(axis=1).mean())
        size_aware.append(sets.sum(axis=1).mean())
        size_patched.append(patched.sum(axis=1).mean())
    assert np.mean(cov) >= 1 - alpha - 0.01
    assert np.mean(size_aware) <= np.mean(size_patched) + 1e-9


def test_top1_alone_when_it_already_meets_the_target():
    logits, quality, b_star = _synthetic(2000, seed=6, noise=0.2)   # 噪声小: 最高分波束几乎总是好波束
    costs = beam_costs(logits, "ce", "thr")
    tgt = target_mask(quality, b_star, "good", 0.9)
    assert (tgt & forced_mask(costs, 1)).any(axis=1).mean() > 0.8
    q = calibrate(costs, tgt, alpha=0.3, min_size=1)
    assert q == -math.inf
    assert (prediction_sets(costs, q, min_size=1).sum(axis=1) == 1).all()


# ----------------------------------------------------------------------------- 分组 (每个场景各自) 校准
def test_stratified_split_keeps_each_group_fraction():
    groups = np.repeat([0, 1, 2], [100, 41, 7])
    for cal, ev in split_trials(len(groups), 5, calib_frac=0.5, seed=0, groups=groups):
        assert np.array_equal(np.bincount(groups[cal], minlength=3), [50, 20, 4])   # round(20.5) = 20, round(3.5) = 4
        assert len(np.intersect1d(cal, ev)) == 0 and len(cal) + len(ev) == len(groups)


def test_group_thresholds_and_per_sample_q():
    assert np.array_equal(group_thresholds(np.array([0, 1, 2]), {0: 0.3, 1: 0.7}), [0.3, 0.7, math.inf])
    costs = np.array([[0.2, 0.6], [0.2, 0.6]])
    assert np.array_equal(prediction_sets(costs, np.array([0.3, 0.7])), [[True, False], [True, True]])


@pytest.mark.parametrize("method", ["thr", "aps"])
def test_group_calibration_covers_every_group(method):
    """两组难度不同: 共用一个阈值时难的一组覆盖不足, 分组校准后每组都达标."""
    ea = _synthetic(2000, seed=7, noise=0.5)
    ha = _synthetic(2000, seed=8, noise=2.5)
    logits, quality, b_star = (np.concatenate([a, b]) for a, b in zip(ea, ha))
    groups = np.repeat([0, 1], 2000)
    costs = beam_costs(logits, "ce", method)
    tgt = target_mask(quality, b_star, "good", 0.9)
    alpha = 0.1
    joint, grouped = {0: [], 1: []}, {0: [], 1: []}
    for cal, ev in split_trials(len(logits), 100, calib_frac=0.25, seed=9, groups=groups):
        s_joint = prediction_sets(costs[ev], calibrate(costs[cal], tgt[cal], alpha, 1), 1)
        q_ev = group_thresholds(groups[ev], calibrate_by_group(costs[cal], tgt[cal], groups[cal], alpha, 1))
        s_group = prediction_sets(costs[ev], q_ev, 1)
        for g in (0, 1):
            m = groups[ev] == g
            joint[g].append((s_joint[m] & tgt[ev][m]).any(axis=1).mean())
            grouped[g].append((s_group[m] & tgt[ev][m]).any(axis=1).mean())
    assert np.mean(joint[1]) < 1 - alpha - 0.02                # 共用阈值: 难的一组明显不够
    for g in (0, 1):
        assert np.mean(grouped[g]) >= 1 - alpha - 0.01         # 分组校准: 每组都达标


def test_too_few_calibration_samples_give_full_sets():
    logits, quality, b_star = _synthetic(5, seed=3)
    costs = beam_costs(logits, "ce", "thr")
    q = calibrate(costs, target_mask(quality, b_star, "good", 0.9), alpha=0.05)
    assert q == math.inf
    assert prediction_sets(costs, q).all()


def test_nonconformity_is_the_cheapest_target_beam():
    costs = np.array([[0.5, 0.1, 0.9], [0.3, 0.8, 0.2]])
    target = np.array([[True, False, True], [False, True, False]])
    assert np.allclose(nonconformity(costs, target), [0.5, 0.8])
    with pytest.raises(ValueError):
        nonconformity(costs, np.zeros_like(target))


def test_set_metrics_hand_example():
    quality = np.array([[1.0, 0.95, 0.2, 0.1], [0.3, 1.0, 0.5, 0.92]])
    b_star = quality.argmax(axis=1)
    sets = np.array([[False, True, False, False],             # 只有次优 (0.95 ≥ 0.9): 覆盖好波束, 未覆盖最优
                     [False, False, False, False]])           # 空集
    m = set_metrics(sets, quality, b_star, 0.9)
    assert m["coverage_good"] == 0.5 and m["coverage_best"] == 0.0
    assert m["size_mean"] == 0.5 and m["empty"] == 0.5 and m["size_max"] == 1
    assert m["rate_ratio"] == pytest.approx((0.95 + 0.0) / 2)
    assert np.array_equal(good_mask(quality, 0.9), [[True, True, False, False], [False, True, False, True]])


def test_run_posthoc_end_to_end(tmp_path):
    run = tmp_path / "runs" / "1_fake-ce"
    run.mkdir(parents=True)
    arrays = {}
    for i, split in enumerate(("val", "test")):
        logits, quality, b_star = _synthetic(400, seed=10 + i)
        arrays.update({f"{split}_logits": logits.astype(np.float32), f"{split}_quality": quality.astype(np.float32),
                       f"{split}_b_star": b_star, f"{split}_scenario": np.arange(400) % 2,
                       f"{split}_row": np.arange(400)})
    np.savez_compressed(run / "outputs_best.npz", scenarios=np.array(["scenario31", "scenario32"]),
                        loss_name=np.array("ce"), backbone=np.array("r2d"), epoch=np.array(3),
                        train_ratio=np.array(0.9), quality_kind=np.array("rate"), **arrays)
    out = tmp_path / "res.json"
    results = run_main([str(run), "--alphas", "0.1", "--trials", "20", "--out", str(out)])
    assert len(results) == len(METHODS)
    for r in results:
        assert r["n_calib"] == 200 and r["n_eval"] == 200 and r["n_trials"] == 20
        assert set(r["per_scenario"]) == {"scenario31", "scenario32"}
        assert 0 <= r["overall"]["coverage_good"]["mean"] <= 1
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert len(saved["results"]) == len(METHODS)
    val = run_main([str(run), "--alphas", "0.1", "--calib", "val", "--methods", "thr", "--out", str(out)])
    assert val[0]["n_trials"] == 1 and val[0]["n_calib"] == 400 and val[0]["n_eval"] == 400
    grp = run_main([str(run), "--alphas", "0.1", "--group", "scenario", "--trials", "10", "--out", str(out)])
    for r in grp:
        assert r["group"] == "scenario" and r["min_size"] == 1
        assert set(r["q_median"]) == {"scenario31", "scenario32"}
        assert r["overall"]["empty"]["mean"] == 0.0             # 默认至少试探 1 个波束
