"""S0 数据预处理: DeepSense 6G 场景原始数据 -> 逐帧缓存 (.npy, 训练时内存映射读取).

CSV 中每一行 (一个时刻) 只处理一次; 5 帧历史窗口在训练时按行号拼接, 不重复存储。

输出目录:
  meta.csv     行号、index、seq_index、时间戳、官方波束标签、GPS 是否插值、功率向量是否含 NaN
  power.npy    (N, 64)        float32  原始接收功率 (保留 NaN; SNR / 标签在训练时按配置计算)
  camera.npy   (N, 3, H, W)   uint8
  lidar.npy    (N, C, S, S)   float16  鸟瞰图, 通道由 --bev-channels 决定 (density / height / intensity)
  radar.npy    (N, 2, A, R)   float16  通道 0 = 距离-角度图, 通道 1 = 距离-速度图
  gps_latlon.npy (N, 2)       float64  车辆纬度 / 经度 (训练时由 src.data.gps 按配置换算)
  info.json    预处理参数与统计 (含基站经纬度)

默认尺寸按 JSTSP 2024 §IV-D: 相机、雷达、LiDAR 都缩放到 256×256, LiDAR 为 1 通道。

用法 (在项目根目录):
  python -m src.data.preprocess --raw scenario31_new/scenario31 --out data/processed/scenario31
  python -m src.data.preprocess --raw ... --out ... --limit 300     # 只处理前 300 行, 快速检查
"""

from __future__ import annotations

import argparse
import io
import json
import math
import pathlib
import time
from datetime import datetime
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

N_BEAMS = 64
DENSITY_CAP = 256              # 单个 BEV 栅格内点数的归一化上限
INTENSITY_CAP = 255.0          # 反射强度的归一化上限 (场景 31 中 99% 的点 <= 121)
BEV_CHANNELS = ("density", "height", "intensity")


# ----------------------------------------------------------------------------- 单模态处理
def load_image(path: str, size: tuple[int, int]) -> np.ndarray:
    """JPEG -> (3, H, W) uint8, 双线性缩放到 size = (H, W)."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()


def read_ply(path: str) -> np.ndarray:
    """ASCII PLY -> (N, 4) float32 的 x, y, z, intensity (文件里没有 intensity 时该列为 0)."""
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"end_header")
    header = data[:end].decode("ascii").splitlines()
    n_vertex = next(int(line.split()[2]) for line in header if line.startswith("element vertex"))
    if n_vertex == 0:
        return np.zeros((0, 4), dtype=np.float32)
    names = [line.split()[-1] for line in header if line.startswith("property")]
    cols = ["x", "y", "z"] + (["intensity"] if "intensity" in names else [])
    body = data[data.index(b"\n", end) + 1:]
    pts = pd.read_csv(io.BytesIO(body), sep=" ", header=None, names=names,
                      usecols=cols, dtype=np.float32, engine="c")[cols].to_numpy()
    if pts.shape[1] == 3:
        pts = np.concatenate([pts, np.zeros((len(pts), 1), dtype=np.float32)], axis=1)
    return pts


def lidar_bev(points: np.ndarray, size: int, half_range: float, z_range: tuple[float, float],
              channels: tuple[str, ...] = ("density",)) -> np.ndarray:
    """点云 (N, 4) -> (len(channels), size, size) 鸟瞰图, 覆盖以 LiDAR 为中心 ±half_range 米的正方形.

    density:   点密度 log(1+n) / log(1+DENSITY_CAP), 截断到 [0, 1]
    height:    栅格内最大高度, 按 z_range 线性归一化到 [0, 1] (空栅格为 0)
    intensity: 栅格内最大反射强度 / INTENSITY_CAP, 截断到 [0, 1]
    JSTSP §IV-B 用 height / intensity / density 三个量, §IV-D 输入模型时为 1 通道, 默认只取 density。
    """
    keep = (np.abs(points[:, 0]) < half_range) & (np.abs(points[:, 1]) < half_range)
    x, y, z, inten = (points[keep, k] for k in range(4))
    cell = 2 * half_range / size
    ix = np.clip(((x + half_range) / cell).astype(np.int64), 0, size - 1)
    iy = np.clip(((y + half_range) / cell).astype(np.int64), 0, size - 1)
    flat = iy * size + ix
    maps = []
    for ch in channels:
        if ch == "density":
            count = np.bincount(flat, minlength=size * size).astype(np.float32)
            maps.append(np.minimum(np.log1p(count) / math.log1p(DENSITY_CAP), 1.0))
        elif ch in ("height", "intensity"):
            if ch == "height":
                val = np.clip((z - z_range[0]) / (z_range[1] - z_range[0]), 0, 1)
            else:
                val = np.clip(inten / INTENSITY_CAP, 0, 1)
            m = np.zeros(size * size, dtype=np.float32)
            np.maximum.at(m, flat, val.astype(np.float32))
            maps.append(m)
        else:
            raise ValueError(f"未知 BEV 通道 {ch!r}; 可选: {BEV_CHANNELS}")
    return np.stack(maps).reshape(len(channels), size, size).astype(np.float16)


def _resize(m: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """二维 float 数组按面积平均缩放到 hw = (H, W)."""
    return np.asarray(Image.fromarray(m.astype(np.float32)).resize((hw[1], hw[0]), Image.BOX))


def radar_maps(iq: np.ndarray, n_angle: int, out_hw: tuple[int, int]) -> np.ndarray:
    """原始 I/Q (接收天线, 采样/chirp, chirp) -> (2, H, W) 的距离-角度图与距离-速度图.

    距离 FFT 沿采样维; 角度 FFT 沿天线维 (补零到 n_angle); 速度 FFT 沿 chirp 维。
    两张图都是 (角度或速度, 距离) 排布, 幅度取 log1p 后缩放到 out_hw, 再逐图标准化。
    """
    rng = np.fft.fft(iq, axis=1)                                                       # (Rx, 距离, chirp)
    ra = np.abs(np.fft.fftshift(np.fft.fft(rng, n=n_angle, axis=0), axes=0)).sum(axis=2)   # (角度, 距离)
    rv = np.abs(np.fft.fftshift(np.fft.fft(rng, axis=2), axes=2)).sum(axis=0).T           # (速度, 距离)
    out = np.stack([_resize(np.log1p(m), out_hw) for m in (ra, rv)])
    mean = out.mean(axis=(1, 2), keepdims=True)
    std = out.std(axis=(1, 2), keepdims=True)
    return ((out - mean) / (std + 1e-6)).astype(np.float16)


def process_frame(paths: tuple[str, str, str], params: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一个时刻的相机、LiDAR、雷达 -> 缓存张量 (在子进程中运行)."""
    cam, lidar, radar = paths
    return (
        load_image(cam, params["img_size"]),
        lidar_bev(read_ply(lidar), params["bev_size"], params["bev_range"], params["bev_z"],
                  params["bev_channels"]),
        radar_maps(np.load(radar, allow_pickle=False), params["radar_angle_bins"], params["radar_size"]),
    )


# ----------------------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="场景目录 (包含 unit1/、unit2/ 和 CSV)")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--csv", help="CSV 文件名; 默认取场景目录下唯一的 .csv")
    ap.add_argument("--limit", type=int, help="只处理前 N 行 (调试用)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--img-size", type=int, nargs=2, default=[256, 256], metavar=("H", "W"))
    ap.add_argument("--bev-size", type=int, default=256)
    ap.add_argument("--bev-range", type=float, default=64.0, help="BEV 覆盖 ±range 米")
    ap.add_argument("--bev-z", type=float, nargs=2, default=[-2.0, 10.0], metavar=("ZMIN", "ZMAX"))
    ap.add_argument("--bev-channels", nargs="+", default=["density"], choices=BEV_CHANNELS,
                    help="BEV 通道及顺序, 如 density 或 height intensity density")
    ap.add_argument("--radar-angle-bins", type=int, default=64)
    ap.add_argument("--radar-size", type=int, nargs=2, default=[256, 256], metavar=("H", "W"))
    args = ap.parse_args()

    raw = pathlib.Path(args.raw)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.csv:
        csv_path = raw / args.csv
    else:
        csvs = sorted(raw.glob("*.csv"))
        if len(csvs) != 1:
            raise SystemExit(f"{raw} 下有 {len(csvs)} 个 CSV, 请用 --csv 指定")
        csv_path = csvs[0]

    df = pd.read_csv(csv_path).sort_values("index").reset_index(drop=True)
    if args.limit:
        df = df.iloc[: args.limit].reset_index(drop=True)
    n = len(df)

    def resolve(rel: str) -> str:
        return str(raw / rel.removeprefix("./"))

    t0 = time.time()
    print(f"[1/3] 功率与 GPS: {n} 行 ({csv_path.name})")
    power = np.stack([np.loadtxt(resolve(r), dtype=np.float32, ndmin=1) for r in df["unit1_pwr_60ghz"]])
    if power.shape != (n, N_BEAMS):
        raise SystemExit(f"功率向量形状 {power.shape} != ({n}, {N_BEAMS})")
    bs = np.loadtxt(resolve(df["unit1_loc"].iloc[0]))
    ue = np.stack([np.loadtxt(resolve(r), dtype=np.float64) for r in df["unit2_loc"]])
    np.save(out / "power.npy", power)
    np.save(out / "gps_latlon.npy", ue)
    (out / "gps.npy").unlink(missing_ok=True)                  # 旧版缓存存的是米制坐标, 已改为训练时换算

    params = {
        "img_size": tuple(args.img_size), "bev_size": args.bev_size, "bev_range": args.bev_range,
        "bev_z": tuple(args.bev_z), "bev_channels": tuple(args.bev_channels),
        "radar_angle_bins": args.radar_angle_bins, "radar_size": tuple(args.radar_size),
    }
    h, w = params["img_size"]
    cam = np.lib.format.open_memmap(out / "camera.npy", "w+", np.uint8, (n, 3, h, w))
    bev = np.lib.format.open_memmap(out / "lidar.npy", "w+", np.float16,
                                    (n, len(args.bev_channels), args.bev_size, args.bev_size))
    rad = np.lib.format.open_memmap(out / "radar.npy", "w+", np.float16, (n, 2, *params["radar_size"]))

    print(f"[2/3] 相机 / LiDAR / 雷达: {args.workers} 个进程")
    tasks = [(resolve(c), resolve(l), resolve(r))
             for c, l, r in zip(df["unit1_rgb"], df["unit1_lidar"], df["unit1_radar"])]
    with Pool(args.workers) as pool:
        frames = pool.imap(partial(process_frame, params=params), tasks, chunksize=8)
        for i, (c, b, r) in enumerate(tqdm(frames, total=n, unit="帧")):
            cam[i], bev[i], rad[i] = c, b, r
    for arr in (cam, bev, rad):
        arr.flush()
    del cam, bev, rad

    print("[3/3] meta.csv / info.json")
    meta = pd.DataFrame({
        "row": np.arange(n),
        "index": df["index"],
        "seq_index": df["seq_index"],
        "time_stamp": df["time_stamp"],
        "beam_official": df["unit1_beam"],
        "gps_interpolated": df.get("unit2_interpolated_position", pd.Series(0, index=df.index)).fillna(0).astype(int),
        "power_has_nan": np.isnan(power).any(axis=1).astype(int),
    })
    meta.to_csv(out / "meta.csv", index=False)
    info = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "raw": str(raw.resolve()), "csv": csv_path.name, "n_rows": n,
        "n_sequences": int(meta["seq_index"].nunique()),
        "n_power_nan": int(meta["power_has_nan"].sum()),
        "n_gps_interpolated": int(meta["gps_interpolated"].sum()),
        "bs_latlon": [float(bs[0]), float(bs[1])],
        "params": params,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
