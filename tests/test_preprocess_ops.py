import numpy as np
import pytest

from src.data.preprocess import lidar_bev, radar_maps, read_ply


def test_radar_maps_shape_and_normalisation():
    rng = np.random.default_rng(0)
    iq = (rng.standard_normal((4, 256, 250)) + 1j * rng.standard_normal((4, 256, 250))).astype(np.complex64)
    out = radar_maps(iq, n_angle=64, out_hw=(256, 256))
    assert out.shape == (2, 256, 256) and out.dtype == np.float16
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out.astype(np.float32).mean(axis=(1, 2)), 0, atol=1e-2)


def test_radar_single_target_peaks_at_its_range_bin():
    n = np.arange(256)
    iq = np.tile(np.exp(2j * np.pi * 40 * n / 256), (4, 250, 1)).transpose(0, 2, 1)  # 距离 bin 40 的单目标
    ra = radar_maps(iq.astype(np.complex64), n_angle=64, out_hw=(64, 256))[0].astype(np.float32)
    assert ra.max(axis=0).argmax() == 40


def _points() -> np.ndarray:
    # x, y, z, intensity; 最后一个点超出 ±64 m
    return np.array([[0.1, 0.1, 0.0, 10], [0.1, 0.1, 4.0, 200], [-63.9, -63.9, -2.0, 300], [100.0, 0.0, 1.0, 5]],
                    dtype=np.float32)


def test_lidar_bev_default_is_single_density_channel():
    bev = lidar_bev(_points(), size=256, half_range=64.0, z_range=(-2.0, 10.0)).astype(np.float32)
    assert bev.shape == (1, 256, 256)
    assert (bev[0] > 0).sum() == 2                       # 超出范围的点被丢弃, 前两点落在同一栅格
    assert bev[0, 128, 128] > bev[0, 0, 0] > 0           # 2 个点的栅格比 1 个点的更密


def test_lidar_bev_height_intensity_channels():
    bev = lidar_bev(_points(), 256, 64.0, (-2.0, 10.0), channels=("height", "intensity", "density"))
    bev = bev.astype(np.float32)
    assert bev.shape == (3, 256, 256)
    assert bev[0, 128, 128] == np.float32(np.float16(0.5))   # 最大高度 4 m -> (4+2)/12
    assert bev[0, 0, 0] == 0
    assert bev[1, 128, 128] == np.float32(np.float16(200 / 255))
    assert bev[1, 0, 0] == 1.0                                # 强度 300 截断到 1
    with pytest.raises(ValueError):
        lidar_bev(_points(), 256, 64.0, (-2.0, 10.0), channels=("color",))


def test_read_ply(tmp_path):
    p = tmp_path / "x.ply"
    p.write_text("ply\nformat ascii 1.0\nelement vertex 2\nproperty double x\nproperty double y\n"
                 "property double z\nproperty ushort intensity\nend_header\n1.5 2.5 3.5 7\n-1 0 2 9\n")
    np.testing.assert_allclose(read_ply(str(p)), [[1.5, 2.5, 3.5, 7], [-1, 0, 2, 9]])
    q = tmp_path / "no_intensity.ply"
    q.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n"
                 "property float z\nend_header\n1 2 3\n")
    np.testing.assert_allclose(read_ply(str(q)), [[1, 2, 3, 0]])
