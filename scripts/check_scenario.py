"""逐个文件检查一个 DeepSense 6G 场景 (Testbed 5) 的原始数据是否完整、可读.

检查内容: CSV 行数 / 轨迹 / 空值; 引用的文件是否存在; 64 维功率 (NaN、官方标签是否等于 nanargmax+1);
雷达 .npy 形状 / 类型 / 是否有限; LiDAR .ply 点数与文件头是否一致、点云水平范围; JPEG 能否解码、尺寸;
车辆 GPS 能否读取、与基站的距离。

用法 (在项目根目录):
  python scripts/check_scenario.py scenario32_new
  python scripts/check_scenario.py scenario34_new/scenario34 --csv scenario34.csv
"""

from __future__ import annotations

import argparse
import math
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image


def show(title: str, items: list, k: int = 8) -> None:
    print(f"  {title}: {len(items)}" + (f"  例如 {items[:k]}" if items else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", help="场景目录 (包含 unit1/、unit2/ 和 CSV)")
    ap.add_argument("--csv", help="CSV 文件名; 默认取目录下唯一的 .csv")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = pathlib.Path(args.raw)
    csv = root / args.csv if args.csv else next(iter(sorted(root.glob("*.csv"))))
    df = pd.read_csv(csv).sort_values("index").reset_index(drop=True)
    n = len(df)
    t0 = time.time()

    def p(rel: str) -> pathlib.Path:
        return root / rel.removeprefix("./")

    def pmap(fn, items):
        with ThreadPoolExecutor(args.workers) as ex:
            return list(ex.map(fn, items))

    # ---- CSV
    print(f"== CSV {csv.name}: {n} 行, {len(df.columns)} 列")
    print("  空值:", {c: int(v) for c, v in df.isna().sum().items() if v})
    idx = df["index"].to_numpy()
    show("重复的 index", df["index"][df["index"].duplicated()].tolist())
    seq = df.groupby("seq_index").size()
    print(f"  轨迹 {len(seq)} 段, 每段 {seq.min()}–{seq.max()} 帧 (中位数 {int(seq.median())})")
    steps = [int((np.diff(g["index"].to_numpy()) != 1).sum()) for _, g in df.groupby("seq_index")]
    print(f"  轨迹内 index 不连续的次数: {sum(steps)}")
    if "unit2_interpolated_position" in df:
        print(f"  GPS 插值的样本: {int((df['unit2_interpolated_position'] == 1).sum())}")
    for c in ("unit1_rgb", "unit1_pwr_60ghz", "unit1_lidar", "unit1_radar", "unit1_loc", "unit2_loc"):
        show(f"缺失的文件 [{c}]", [r for r in df[c] if not p(r).exists()])

    # ---- 64 维功率
    def read_pwr(rel):
        try:
            v = np.loadtxt(p(rel), dtype=np.float64, ndmin=1)
            return v if v.shape == (64,) else None
        except Exception:
            return None

    pw = pmap(read_pwr, df["unit1_pwr_60ghz"])
    print("== 64 维功率")
    show("无法读取或不是 64 个数", [r for r, v in zip(df["unit1_pwr_60ghz"], pw) if v is None])
    P = np.stack([v if v is not None else np.full(64, np.nan) for v in pw])
    nan_rows = np.flatnonzero(np.isnan(P).any(axis=1))
    show("含 NaN 的样本 (index)", idx[nan_rows].tolist())
    ok = ~np.isnan(P).all(axis=1)
    best = np.full(n, -1)
    best[ok] = np.nanargmax(P[ok], axis=1) + 1
    wrong = np.flatnonzero(ok & (best != df["unit1_beam"].to_numpy()))
    show("官方标签 != nanargmax+1 (index)", idx[wrong].tolist())
    print(f"    其中含 NaN 的: {len(np.intersect1d(wrong, nan_rows))}")
    print(f"  功率范围 {np.nanmin(P):.4f} – {np.nanmax(P):.4f} (场景最小值即 DeepSense 官方底噪); "
          f"每个样本最强波束的中位数 {np.nanmedian(np.nanmax(P, axis=1)):.4f}")

    # ---- 雷达
    def radar_info(rel):
        try:
            a = np.load(p(rel), mmap_mode="r", allow_pickle=False)
            return f"{a.shape} {a.dtype}", bool(np.isfinite(a).all()), not bool(np.any(a))
        except Exception as e:
            return f"读取失败 {type(e).__name__}", False, False

    rad = pmap(radar_info, df["unit1_radar"])
    print("== 雷达")
    print("  形状 / 类型:", pd.Series([r[0] for r in rad]).value_counts().to_dict())
    show("含非有限值", [f for f, r in zip(df["unit1_radar"], rad) if not r[1]])
    show("全为 0", [f for f, r in zip(df["unit1_radar"], rad) if r[2]])

    # ---- LiDAR
    def ply_info(rel):
        try:
            data = p(rel).read_bytes()
            end = data.find(b"end_header\n")
            header = data[:end].decode("ascii", "replace").splitlines()
            nv = next(int(line.split()[2]) for line in header if line.startswith("element vertex"))
            body = data[end + len(b"end_header\n"):]
            lines = body.count(b"\n") + (0 if body.endswith(b"\n") or not body else 1)
            return nv, lines
        except Exception as e:
            return None, repr(e)[:80]

    ply = pmap(ply_info, df["unit1_lidar"])
    print("== LiDAR")
    show("解析失败", [(f, r[1]) for f, r in zip(df["unit1_lidar"], ply) if r[0] is None], 3)
    show("点数与文件头不一致", [(f, r) for f, r in zip(df["unit1_lidar"], ply) if r[0] is not None and r[0] != r[1]], 3)
    nv = np.array([r[0] for r in ply if r[0] is not None])
    print(f"  每帧点数 {nv.min()} / {int(np.median(nv))} / {nv.max()} (最少 / 中位数 / 最多)")
    sample = df["unit1_lidar"].iloc[np.random.default_rng(0).choice(n, min(40, n), replace=False)]
    pts = np.concatenate([pd.read_csv(p(r), sep=" ", header=None, skiprows=8, usecols=[0, 1, 2]).to_numpy()
                          for r in sample])
    horiz = np.hypot(pts[:, 0], pts[:, 1])
    print(f"  点云水平距离 50% / 90% / 99%: {np.percentile(horiz, [50, 90, 99]).round(1).tolist()} m; "
          f"|x|,|y| < 64 m 的点占 {np.mean((np.abs(pts[:, 0]) < 64) & (np.abs(pts[:, 1]) < 64)):.3f}")

    # ---- 相机
    def img_info(rel):
        try:
            with open(p(rel), "rb") as f:
                f.seek(-2, 2)
                eoi = f.read(2) == b"\xff\xd9"
            with Image.open(p(rel)) as im:
                im.load()
                return f"{im.size} {im.mode}", eoi
        except Exception as e:
            return f"解码失败 {type(e).__name__}", False

    img = pmap(img_info, df["unit1_rgb"])
    print("== 相机")
    print("  尺寸 / 模式:", pd.Series([r[0] for r in img]).value_counts().to_dict())
    show("缺少 JPEG 结束标记", [f for f, r in zip(df["unit1_rgb"], img) if not r[1]])

    # ---- GPS
    print("== GPS")
    bs = np.loadtxt(p(df["unit1_loc"].iloc[0]))
    print(f"  基站纬度 / 经度: {bs.tolist()}")

    def gps(rel):
        try:
            v = np.loadtxt(p(rel))
            return v if v.shape == (2,) else np.full(2, np.nan)
        except Exception:
            return np.full(2, np.nan)

    G = np.stack(pmap(gps, df["unit2_loc"]))
    show("车辆 GPS 无法读取或为 NaN (index)", idx[np.flatnonzero(~np.isfinite(G).all(axis=1))].tolist())
    dy = np.radians(G[:, 0] - bs[0]) * 6_371_000
    dx = np.radians(G[:, 1] - bs[1]) * 6_371_000 * math.cos(math.radians(bs[0]))
    d = np.hypot(dx, dy)
    print(f"  车与基站距离 {np.nanmin(d):.1f} / {np.nanmedian(d):.1f} / {np.nanmax(d):.1f} m (最小 / 中位数 / 最大)")
    print(f"用时 {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
