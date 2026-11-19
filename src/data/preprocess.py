"""S0 数据预处理: DeepSense 6G 场景原始数据 -> 逐帧缓存 (.npy, 训练时内存映射读取).

CSV 中每一行 (一个时刻) 只处理一次; 5 帧历史窗口在训练时按行号拼接, 不重复存储。

两种风格 (--style):
  basic  相机只缩放; LiDAR 鸟瞰图通道由 --bev-channels 决定; 雷达 = 距离-角度图 + 距离-速度图 (2 通道)
  jstsp  按 JSTSP 2024 §IV 复现:
         相机   模糊 → Retinex 增强 (MSRCR) → 缩放 → 背景分割 (每段轨迹的逐像素中值作背景, 背景涂品红, 见图 2)
         LiDAR  高度 / 强度 / 密度三通道鸟瞰图 → 减去全场景平均 (背景滤除) → 按亮度公式合成 1 通道
         雷达   距离谱幅度 × 多普勒谱幅度 = 距离-多普勒图 (RDM), 4 根天线取平均, 1 通道
         (通道数 3 / 1 / 1 与 §IV-D 和表 IV 的参数量一致)

输出目录:
  meta.csv     行号、index、seq_index、时间戳、官方波束标签、GPS 是否插值、功率向量是否含 NaN
  power.npy    (N, 64)        float32  原始接收功率 (保留 NaN; SNR / 标签在训练时按配置计算)
  camera.npy   (N, 3, H, W)   uint8
  lidar.npy    (N, C, S, S)   float16  鸟瞰图 (basic: C = len(--bev-channels); jstsp: C = 1)
  radar.npy    (N, C, A, R)   float16  basic: 距离-角度图、距离-速度图; jstsp: RDM
  gps_latlon.npy (N, 2)       float64  车辆纬度 / 经度 (训练时由 src.data.gps 按配置换算)
  info.json    预处理参数与统计 (含基站经纬度)

用法 (在项目根目录):
  python -m src.data.preprocess --raw scenario31_new/scenario31 --out data/processed/scenario31
  python -m src.data.preprocess --raw scenario31_new/scenario31 --out data/processed/scenario31_jstsp --style jstsp
  python -m src.data.preprocess --raw ... --out ... --limit 300     # 只处理前 300 行, 快速检查
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import pathlib
import time
from datetime import datetime
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from tqdm import tqdm

N_BEAMS = 64
DENSITY_CAP = 256              # 单个 BEV 栅格内点数的归一化上限
INTENSITY_CAP = 255.0          # 反射强度的归一化上限 (场景 31 中 99% 的点 <= 121)
BEV_CHANNELS = ("density", "height", "intensity")
STYLES = ("basic", "jstsp")
JSTSP_BEV_CHANNELS = ("height", "intensity", "density")   # §IV-B: 依次映射到 R、G、B
LUMA = (0.299, 0.587, 0.114)                               # RGB → 灰度 (ITU-R BT.601)
MAGENTA = (255, 0, 255)                                    # 图 2(d): 被遮住的背景显示为品红
RDM_DYNAMIC_RANGE_DB = 60.0                                # 距离-多普勒图的分贝动态范围 (论文未给出)


# ----------------------------------------------------------------------------- 相机
def load_image(path: str, size: tuple[int, int]) -> np.ndarray:
    """JPEG -> (3, H, W) uint8, 双线性缩放到 size = (H, W)."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()


def msrcr(img: np.ndarray, sigmas: tuple[float, ...] = (15, 80, 250), alpha: float = 125.0, beta: float = 46.0,
          gain: float = 192.0, offset: float = -30.0, clip: tuple[float, float] = (1, 99)) -> np.ndarray:
    """多尺度 Retinex + 颜色恢复 (MSRCR, Jobson et al. 1997; 参数取常用默认值): (H, W, 3) uint8 → 同形状 uint8.

    论文 §IV-A 只说用 Retinex [38] 增强, 未给变体和参数。
    """
    pil = Image.fromarray(img)
    i = img.astype(np.float32) + 1.0
    log_i = np.log(i)
    msr = np.zeros_like(i)
    for s in sigmas:                                        # 各尺度: log(图像) − log(高斯模糊后的"光照")
        msr += log_i - np.log(np.asarray(pil.filter(ImageFilter.GaussianBlur(s)), dtype=np.float32) + 1.0)
    msr /= len(sigmas)
    crf = beta * (np.log(alpha * i) - np.log(i.sum(axis=2, keepdims=True)))   # 颜色恢复因子
    out = gain * (msr * crf + offset)
    lo, hi = np.percentile(out, clip)                       # 去掉两端 1% 后拉伸到 0–255
    return (np.clip((out - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def load_image_jstsp(path: str, size: tuple[int, int], blur_radius: float) -> np.ndarray:
    """§IV-A 的前两步: 高斯模糊 → Retinex 增强, 再缩放到 size. 背景分割要用整段轨迹, 在 background_masks 中做."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if blur_radius > 0:
            im = im.filter(ImageFilter.GaussianBlur(blur_radius))
        enhanced = Image.fromarray(msrcr(np.asarray(im)))
    return np.asarray(enhanced.resize((size[1], size[0]), Image.BILINEAR), dtype=np.uint8).transpose(2, 0, 1).copy()


def background_masks(frames: np.ndarray, threshold: float, dilate: int) -> np.ndarray:
    """§IV-A 第三步, 背景差分: 一段轨迹的帧 (n, 3, H, W) uint8 → 前景遮罩 (n, H, W) bool.

    基准帧取整段的逐像素中值 (车在移动, 每个像素大部分时间是背景); 与基准帧的平均通道差 > threshold 判为前景,
    3×3 中值滤波去掉孤立噪点, 再用 dilate×dilate 最大值滤波把车身连成整块。
    """
    bg = np.median(frames, axis=0)
    diff = np.abs(frames.astype(np.float32) - bg).mean(axis=1)
    masks = []
    for fg in diff > threshold:
        im = Image.fromarray(fg.astype(np.uint8) * 255).filter(ImageFilter.MedianFilter(3))
        if dilate > 1:
            im = im.filter(ImageFilter.MaxFilter(dilate | 1))   # 滤波窗口必须是奇数
        masks.append(np.asarray(im) > 0)
    return np.stack(masks)


def apply_masks(frames: np.ndarray, masks: np.ndarray, fill: tuple[int, int, int] = MAGENTA) -> np.ndarray:
    """遮罩外 (背景) 的像素涂成 fill."""
    out = frames.copy()
    for k in range(3):
        out[:, k][~masks] = fill[k]
    return out


# ----------------------------------------------------------------------------- LiDAR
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


def lidar_background_filter(bev3: np.ndarray, out: np.ndarray, enabled: bool = True, chunk: int = 256) -> None:
    """§IV-B 背景滤除: 场景内全部帧的平均鸟瞰图作背景, 每帧减去背景 (负值截为 0), 只留下运动目标附近的点;
    再把 (高度, 强度, 密度) 三通道按亮度公式合成 1 通道写入 out (N, 1, S, S) (§IV-D: LiDAR 输入为 1 通道).
    """
    n = len(bev3)
    background = np.zeros(bev3.shape[1:], dtype=np.float64)
    if enabled:
        for s in range(0, n, chunk):
            background += bev3[s:s + chunk].astype(np.float64).sum(axis=0)
        background /= n
    luma = np.asarray(LUMA, dtype=np.float64)[:, None, None]
    for s in range(0, n, chunk):
        d = np.clip(bev3[s:s + chunk].astype(np.float64) - background, 0, None)
        out[s:s + chunk, 0] = (d * luma).sum(axis=1).astype(np.float16)


# ----------------------------------------------------------------------------- 雷达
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


def _db_norm(x: np.ndarray, axes: tuple[int, ...], dynamic_range: float) -> np.ndarray:
    """复数幅度 → 分贝, 把 [最大值 − dynamic_range, 最大值] 线性映射到 [0, 1]."""
    db = 20 * np.log10(np.abs(x) + 1e-12)
    top = db.max(axis=axes, keepdims=True)
    return np.clip((db - (top - dynamic_range)) / dynamic_range, 0, 1)


def radar_rdm(iq: np.ndarray, out_hw: tuple[int, int], dynamic_range: float = RDM_DYNAMIC_RANGE_DB) -> np.ndarray:
    """§IV-C 距离-多普勒矩阵 (RDM): 原始 I/Q (接收天线, 采样/chirp, chirp) -> (1, H, W), 值在 [0, 1].

    每根天线: 距离 FFT 的幅度 (距离 × chirp, 即距离谱) 与沿 chirp 的多普勒 FFT 幅度 (距离 × 多普勒, 即速度矩阵)
    各换成分贝并取 dynamic_range 的动态范围归一化到 [0, 1], 再逐点相乘; 4 根天线取平均, 排成 (多普勒, 距离)
    后缩放到 out_hw。最后以第 99.5 百分位为上限归一化, 让最亮的零速度线 (静止物体) 饱和, 运动目标拉开层次。
    原始 I/Q 数值很小 (距离谱幅度中位数约 0.004), 不能用 log1p 压缩 (此时 log1p(x) ≈ x)。
    """
    rng = np.fft.fft(iq, axis=1)
    magnitude = _db_norm(rng, (1, 2), dynamic_range)
    velocity = _db_norm(np.fft.fftshift(np.fft.fft(rng, axis=2), axes=2), (1, 2), dynamic_range)
    rdm = _resize((magnitude * velocity).mean(axis=0).T, out_hw)                       # (多普勒, 距离)
    return np.clip(rdm / max(float(np.percentile(rdm, 99.5)), 1e-12), 0, 1)[None].astype(np.float16)


# ----------------------------------------------------------------------------- 逐帧处理
def process_frame(paths: tuple[str, str, str], params: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一个时刻的相机、LiDAR、雷达 -> 缓存张量 (在子进程中运行).

    jstsp 风格下, 相机还没做背景分割、LiDAR 还是三通道且没做背景滤除, 这两步要用多帧, 在主进程里完成。
    """
    cam, lidar, radar = paths
    points = read_ply(lidar)
    iq = np.load(radar, allow_pickle=False)
    bev_args = (params["bev_size"], params["bev_range"], params["bev_z"])
    if params["style"] == "jstsp":
        return (load_image_jstsp(cam, params["img_size"], params["blur_radius"]),
                lidar_bev(points, *bev_args, JSTSP_BEV_CHANNELS),
                radar_rdm(iq, params["radar_size"]))
    return (load_image(cam, params["img_size"]),
            lidar_bev(points, *bev_args, params["bev_channels"]),
            radar_maps(iq, params["radar_angle_bins"], params["radar_size"]))


# ----------------------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="场景目录 (包含 unit1/、unit2/ 和 CSV)")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--csv", help="CSV 文件名; 默认取场景目录下唯一的 .csv")
    ap.add_argument("--limit", type=int, help="只处理前 N 行 (调试用)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--style", choices=STYLES, default="basic", help="basic 或 jstsp (按 JSTSP 2024 §IV 复现)")
    ap.add_argument("--img-size", type=int, nargs=2, default=[256, 256], metavar=("H", "W"))
    ap.add_argument("--bev-size", type=int, default=256)
    ap.add_argument("--bev-range", type=float, default=64.0, help="BEV 覆盖 ±range 米")
    ap.add_argument("--bev-z", type=float, nargs=2, default=[-2.0, 10.0], metavar=("ZMIN", "ZMAX"))
    ap.add_argument("--bev-channels", nargs="+", default=["density"], choices=BEV_CHANNELS,
                    help="basic 风格的 BEV 通道及顺序, 如 density 或 height intensity density")
    ap.add_argument("--radar-angle-bins", type=int, default=64)
    ap.add_argument("--radar-size", type=int, nargs=2, default=[256, 256], metavar=("H", "W"))
    ap.add_argument("--blur-radius", type=float, default=2.0, help="jstsp: Retinex 前的高斯模糊半径 (原图像素)")
    ap.add_argument("--mask-threshold", type=float, default=25.0, help="jstsp: 与背景的平均通道差超过它判为前景")
    ap.add_argument("--mask-dilate", type=int, default=9, help="jstsp: 前景遮罩的膨胀窗口 (像素, 奇数)")
    ap.add_argument("--no-camera-mask", action="store_true", help="jstsp: 不做背景分割 (消融用)")
    ap.add_argument("--no-lidar-filter", action="store_true", help="jstsp: 不做 LiDAR 背景滤除 (消融用)")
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
    jstsp = args.style == "jstsp"

    def resolve(rel: str) -> str:
        return str(raw / rel.removeprefix("./"))

    t0 = time.time()
    print(f"[1/4] 功率与 GPS: {n} 行 ({csv_path.name})")
    power = np.stack([np.loadtxt(resolve(r), dtype=np.float32, ndmin=1) for r in df["unit1_pwr_60ghz"]])
    if power.shape != (n, N_BEAMS):
        raise SystemExit(f"功率向量形状 {power.shape} != ({n}, {N_BEAMS})")
    bs = np.loadtxt(resolve(df["unit1_loc"].iloc[0]))
    ue = np.stack([np.loadtxt(resolve(r), dtype=np.float64) for r in df["unit2_loc"]])
    np.save(out / "power.npy", power)
    np.save(out / "gps_latlon.npy", ue)
    (out / "gps.npy").unlink(missing_ok=True)                  # 旧版缓存存的是米制坐标, 已改为训练时换算

    params = {
        "style": args.style, "img_size": tuple(args.img_size), "bev_size": args.bev_size,
        "bev_range": args.bev_range, "bev_z": tuple(args.bev_z),
        "bev_channels": JSTSP_BEV_CHANNELS if jstsp else tuple(args.bev_channels),
        "radar_angle_bins": args.radar_angle_bins, "radar_size": tuple(args.radar_size),
    }
    if jstsp:
        params.update(blur_radius=args.blur_radius, camera_mask=not args.no_camera_mask,
                      mask_threshold=args.mask_threshold, mask_dilate=args.mask_dilate,
                      lidar_filter=not args.no_lidar_filter)
    h, w = params["img_size"]
    s = args.bev_size
    cam = np.lib.format.open_memmap(out / "camera.npy", "w+", np.uint8, (n, 3, h, w))
    bev_path = out / ("lidar_bev3.tmp.npy" if jstsp else "lidar.npy")        # jstsp: 先存三通道, 滤除后再合成
    bev = np.lib.format.open_memmap(bev_path, "w+", np.float16, (n, len(params["bev_channels"]), s, s))
    rad = np.lib.format.open_memmap(out / "radar.npy", "w+", np.float16,
                                    (n, 1 if jstsp else 2, *params["radar_size"]))

    # 子进程里的数学库 (OpenBLAS 等) 只用 1 个线程: 进程之间已经并行, 每个进程再按 CPU 核数开线程
    # 只会多占内存 (每个线程都预留缓冲区; 内存紧张时会报 "OpenBLAS error: Memory allocation still failed")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    print(f"[2/4] 逐帧处理相机 / LiDAR / 雷达 ({args.style}): {args.workers} 个进程")
    tasks = [(resolve(c), resolve(l), resolve(r))
             for c, l, r in zip(df["unit1_rgb"], df["unit1_lidar"], df["unit1_radar"])]
    with Pool(args.workers) as pool:
        frames = pool.imap(partial(process_frame, params=params), tasks, chunksize=8)
        for i, (c, b, r) in enumerate(tqdm(frames, total=n, unit="帧")):
            cam[i], bev[i], rad[i] = c, b, r

    if jstsp:
        print("[3/4] 多帧处理: 相机背景分割 (每段轨迹) + LiDAR 背景滤除 (全场景)")
        if params["camera_mask"]:
            seq = df["seq_index"].to_numpy()
            for sid in tqdm(pd.unique(seq), unit="段"):
                rows = np.flatnonzero(seq == sid)
                segment = np.asarray(cam[rows])
                cam[rows] = apply_masks(segment, background_masks(segment, args.mask_threshold, args.mask_dilate))
        lidar = np.lib.format.open_memmap(out / "lidar.npy", "w+", np.float16, (n, 1, s, s))
        lidar_background_filter(bev, lidar, enabled=params["lidar_filter"])
        lidar.flush()
        del lidar
    for arr in (cam, bev, rad):
        arr.flush()
    del cam, bev, rad
    if jstsp:
        gc.collect()                                           # Windows 上要先释放内存映射才能删除文件
        bev_path.unlink()

    print("[4/4] meta.csv / info.json")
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
