import numpy as np
import pytest

from src.data.labels import estimate_noise_floor, make_targets, power_to_quality, power_to_snr, scenario_min_noise

NOISE = 0.125
SETTINGS = [("power", None, "p_over_noise"), ("rate", NOISE, "p_over_noise"), ("rate", NOISE, "p_minus_noise")]


def _power(n: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (NOISE + rng.random((n, 64)) * 0.5).astype(np.float32)


@pytest.mark.parametrize("quality,noise,snr_mode", SETTINGS)
def test_best_beam_is_always_good_and_matches_power_argmax(quality, noise, snr_mode):
    p = _power()
    t = make_targets(p, 0.9, quality, noise, snr_mode)
    assert t["valid"].all()
    np.testing.assert_array_equal(t["b_star"], p.argmax(axis=1))   # 三种量的排序相同
    assert t["good"][np.arange(len(t["b_star"])), t["b_star"]].all()
    np.testing.assert_allclose(t["quality_norm"].max(axis=1), 1.0, rtol=1e-6)


def test_power_quality_needs_no_noise_and_uses_power_ratio():
    p = np.array([[0.10, 0.20, 0.185, 0.17]])
    t = make_targets(p, 0.9, "power")
    assert t["good"].astype(int).tolist() == [[0, 1, 1, 0]]          # 0.9 × 0.20 = 0.18
    np.testing.assert_allclose(t["quality"], p, rtol=1e-6)


def test_power_good_set_is_subset_of_rate_good_set():
    # log2(1+x) 是凹函数: 功率达到 ratio·P* 的波束, 速率一定达到 ratio·R*
    p = _power(200)
    for ratio in (0.8, 0.9, 0.95):
        g_power = make_targets(p, ratio, "power")["good"]
        g_rate = make_targets(p, ratio, "rate", NOISE, "p_over_noise")["good"]
        assert not (g_power & ~g_rate).any()
        assert g_rate.sum() > g_power.sum()


def test_deepsense_floor_is_scenario_minimum_and_needs_no_clipping():
    p = _power()
    p[3, 7] = np.nan
    noise = scenario_min_noise(p)
    assert noise == np.nanmin(p)
    finite = np.isfinite(p).all(axis=1)
    assert (p[finite] >= noise).all()                    # 所有读数都不低于底噪, max(…, 0) 不会触发
    t = make_targets(p, 0.9, "rate", noise, "p_minus_noise")
    assert t["valid"].sum() == finite.sum()


def test_raw_power_ratio_is_looser_than_deepsense_rate_ratio():
    # 读数含底噪时, 直接比读数会把信号更弱的波束也算成好波束
    p = np.array([[0.1166, 0.180, 0.162]])
    t_power = make_targets(p, 0.9, "power")
    t_rate = make_targets(p, 0.9, "rate", 0.1166, "p_minus_noise")
    assert t_power["good"].tolist() == [[False, True, True]]
    assert t_rate["good"].tolist() == [[False, True, False]]


@pytest.mark.parametrize("quality,noise,snr_mode", SETTINGS)
def test_good_set_shrinks_as_ratio_grows(quality, noise, snr_mode):
    p = _power()
    sizes = [make_targets(p, r, quality, noise, snr_mode)["good"].sum() for r in (0.5, 0.8, 0.95, 1.0)]
    assert sizes == sorted(sizes, reverse=True)


def test_toy_example_from_discussion():
    t = make_targets(np.array([[0.13, 0.30, 0.29, 0.14]]), 0.95, "rate", noise=1.0, snr_mode="p_over_noise")
    assert t["b_star"].tolist() == [1]
    assert t["good"].astype(int).tolist() == [[0, 1, 1, 0]]


def test_nan_and_below_floor_rows_are_invalid():
    p = _power(3)
    p[0, 5] = np.nan
    p[1] = NOISE * 0.9                                   # 全部低于底噪 -> p_minus_noise 下 R* = 0
    t = make_targets(p, 0.95, "rate", NOISE, "p_minus_noise")
    assert t["valid"].tolist() == [False, False, True]
    assert np.isfinite(t["quality"]).all() and np.isfinite(t["quality_norm"]).all()
    assert make_targets(p, 0.95, "power")["valid"].tolist() == [False, True, True]


def test_snr_modes_quality_errors_and_noise_floor():
    p = np.array([0.125, 0.25])
    np.testing.assert_allclose(power_to_snr(p, NOISE, "p_over_noise"), [1.0, 2.0])
    np.testing.assert_allclose(power_to_snr(p, NOISE, "p_minus_noise"), [0.0, 1.0])
    np.testing.assert_allclose(power_to_quality(p, "rate", NOISE), np.log2([1.0, 2.0]))   # 默认 p_minus_noise
    np.testing.assert_allclose(power_to_quality(p, "rate", NOISE, "p_over_noise"), np.log2([2.0, 3.0]))
    with pytest.raises(ValueError):
        power_to_snr(p, NOISE, "dB")
    with pytest.raises(ValueError):
        power_to_quality(p, "rate")                      # rate 需要底噪
    with pytest.raises(ValueError):
        power_to_quality(p, "snr_db", NOISE)
    assert estimate_noise_floor(np.array([[np.nan, 1.0, 2.0]]), percentile=0) == 1.0
