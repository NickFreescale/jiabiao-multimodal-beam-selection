import numpy as np
import pytest

from src.data.gps import gps_features, latlon_to_jstsp, latlon_to_local

BS = (33.420306, -111.929108)


def _track(n: int = 20) -> np.ndarray:
    """沿北偏东方向行驶的车, 离基站 10–90 m."""
    t = np.linspace(0, 1, n)
    return np.stack([BS[0] + 0.0001 + 0.0006 * t, BS[1] + 0.0002 + 0.0003 * t], axis=1)


def test_latlon_to_local():
    out = latlon_to_local(np.array([33.4203, 33.4213]), np.array([-111.9291, -111.9291]), 33.4203, -111.9291)
    np.testing.assert_allclose(out[0], [0, 0], atol=1e-6)
    assert abs(out[1, 0]) < 1e-6 and 110 < out[1, 1] < 112   # 纬度 0.001° ≈ 111 m


def test_jstsp_projection_shrinks_north_south_by_sin_latitude():
    # 式 (11) 是投影到赤道平面: 东西距离不变, 南北距离缩为 sin(纬度) 倍 (此处约 0.55)
    ll = _track()
    d_jstsp = np.hypot(*latlon_to_jstsp(ll[:, 0], ll[:, 1], *BS).T)
    east, north = latlon_to_local(ll[:, 0], ll[:, 1], *BS).T
    expected = np.hypot(east, north * np.sin(np.radians(BS[0])))
    np.testing.assert_allclose(d_jstsp, expected, rtol=1e-3)


def test_jstsp_minmax_uses_fit_rows_only():
    ll = _track()
    fit = np.arange(10)
    feats, info = gps_features(ll, BS, "jstsp", fit_rows=fit)
    assert feats.dtype == np.float32 and feats.shape == (20, 2)
    np.testing.assert_allclose(feats[fit].min(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(feats[fit].max(axis=0), 1, atol=1e-6)
    assert (feats[10:] > 1).any()                            # 拟合范围外的点可以超出 [0, 1]
    assert info["mode"] == "jstsp" and len(info["min"]) == 2


def test_local_mode_and_unknown_mode():
    ll = _track()
    feats, info = gps_features(ll, BS, "local", fit_rows=np.arange(20))
    np.testing.assert_allclose(feats, latlon_to_local(ll[:, 0], ll[:, 1], *BS) / 100, rtol=1e-6)
    with pytest.raises(ValueError):
        gps_features(ll, BS, "utm", fit_rows=np.arange(20))
