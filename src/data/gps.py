"""车辆 GPS 经纬度 -> 模型输入坐标.

两种表示 (配置 data.gps_mode):
  jstsp  按 JSTSP 2024 §IV-D: 经纬度 (弧度) 转直角坐标 x = R·cosθ·cosφ, y = R·cosθ·sinφ (式 11),
         取车相对基站的 (Δx, Δy), 再逐轴 Min-Max 归一化到 [0, 1] (式 12)
  local  以基站为原点的 (东, 北) 米制坐标, 除以 LOCAL_SCALE 后大致落在 [-1, 1]
"""

from __future__ import annotations

import math

import numpy as np

EARTH_R = 6_371_000.0          # 地球半径 (m)
LOCAL_SCALE = 100.0
GPS_MODES = ("jstsp", "local")


def latlon_to_local(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """经纬度 -> 以 (lat0, lon0) 为原点的 (东, 北) 米制坐标; 百米尺度内等距投影误差可忽略."""
    east = np.radians(lon - lon0) * EARTH_R * math.cos(math.radians(lat0))
    north = np.radians(lat - lat0) * EARTH_R
    return np.stack([east, north], axis=-1).astype(np.float32)


def latlon_to_jstsp(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """JSTSP 式 (11): 车与基站各自转为 (x, y) 后相减, 单位 m (需 float64 精度)."""
    def xy(la, lo):
        la, lo = np.radians(np.asarray(la, dtype=np.float64)), np.radians(np.asarray(lo, dtype=np.float64))
        return np.stack([EARTH_R * np.cos(la) * np.cos(lo), EARTH_R * np.cos(la) * np.sin(lo)], axis=-1)
    return xy(lat, lon) - xy(lat0, lon0)


def minmax_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐轴的最小值与范围 (范围为 0 时取 1, 避免除零)."""
    lo, hi = x.min(axis=0), x.max(axis=0)
    return lo, np.where(hi > lo, hi - lo, 1.0)


def gps_offsets(latlon: np.ndarray, bs_latlon: tuple[float, float], mode: str) -> np.ndarray:
    """第一步: 车辆经纬度 (N, 2) → 相对本场景基站的 (N, 2) 坐标 (m, float64)."""
    lat, lon = latlon[:, 0], latlon[:, 1]
    if mode == "local":
        return latlon_to_local(lat, lon, *bs_latlon).astype(np.float64)
    if mode == "jstsp":
        return latlon_to_jstsp(lat, lon, *bs_latlon)
    raise ValueError(f"未知 gps_mode {mode!r}; 可选: {GPS_MODES}")


def gps_scaler(fit_offsets: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """第二步的参数: 返回 (lo, rng), 模型输入 = (坐标 − lo) / rng.

    jstsp: 在 fit_offsets (所有场景 train 划分用到的 GPS 帧) 上逐轴 Min-Max; local: 除以 LOCAL_SCALE。
    """
    if mode == "jstsp":
        return minmax_fit(fit_offsets)
    return np.zeros(2), np.full(2, LOCAL_SCALE)


def gps_features(latlon: np.ndarray, bs_latlon: tuple[float, float], mode: str,
                 fit_rows: np.ndarray) -> tuple[np.ndarray, dict]:
    """单个场景: latlon (N, 2) 车辆纬度 / 经度; fit_rows 是用来估计 Min-Max 范围的行 (只用 train 划分).

    返回 (N, 2) float32 的模型输入, 以及记录换算参数的 dict。
    """
    d = gps_offsets(latlon, bs_latlon, mode)
    lo, rng = gps_scaler(d[fit_rows], mode)
    return ((d - lo) / rng).astype(np.float32), {"mode": mode, "min": lo.tolist(), "range": rng.tolist()}
