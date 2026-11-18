"""阶段一数据集: 前 frames 帧 (t-frames+1 … t) 的多模态输入 -> 时刻 t 的波束标签.

读取 src.data.preprocess 生成的逐帧缓存, 划分为 train / val / test (配置 data.split):
  random    逐样本随机划分, 与 JSTSP 2024 一致, 便于和论文比较; 但相邻样本的 5 帧窗口有 4 帧相同,
            测试样本几乎都有 "近似重复" 的样本在训练集里, 分数偏乐观
  sequence  按 seq_index 整段划分, 测试集里的轨迹训练时完全没见过, 是更严格的检验
GPS 按 JSTSP 只取窗口的前 gps_frames 帧 (默认 2 帧, 即 t-4、t-3)。
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.gps import gps_features
from src.data.labels import estimate_noise_floor, make_targets, scenario_min_noise

SPLITS = ("train", "val", "test")
SPLIT_MODES = ("random", "sequence")
IMAGE_FILES = {"camera": "camera.npy", "lidar": "lidar.npy", "radar": "radar.npy"}


# ----------------------------------------------------------------------------- 窗口与划分
def window_rows(meta: pd.DataFrame, frames: int) -> np.ndarray:
    """可作为预测目标的行号: 该行及其前 frames-1 行属于同一 seq_index 且 index 逐一连续."""
    idx = meta["index"].to_numpy()
    seq = meta["seq_index"].to_numpy()
    rows = np.arange(frames - 1, len(meta))
    win = rows[:, None] - np.arange(frames - 1, -1, -1)              # (n, frames), 最后一列是 t
    ok = (seq[win] == seq[rows][:, None]).all(axis=1) & (np.diff(idx[win], axis=1) == 1).all(axis=1)
    return rows[ok]


def _check_nonempty(out: dict[str, np.ndarray], what: str) -> dict[str, np.ndarray]:
    empty = [name for name, r in out.items() if len(r) == 0]
    if empty:
        raise ValueError(f"划分 {empty} 没有分到任何{what}; 调整 fractions 或使用更多数据")
    return out


def split_random(rows: np.ndarray, fractions: list[float], seed: int) -> dict[str, np.ndarray]:
    """把样本行号随机打乱后按比例切成 train / val / test."""
    perm = np.random.default_rng(seed).permutation(rows)
    cuts = np.round(np.cumsum(fractions)[:-1] / np.sum(fractions) * len(perm)).astype(int)
    return _check_nonempty({name: np.sort(part) for name, part in zip(SPLITS, np.split(perm, cuts))}, "样本")


def split_sequences(seq_of_rows: np.ndarray, rows: np.ndarray, fractions: list[float],
                    seed: int) -> dict[str, np.ndarray]:
    """把 seq_index 随机打乱后按样本数比例整段分配给 train / val / test, 返回各划分的样本行号."""
    seqs, sizes = np.unique(seq_of_rows, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(seqs))
    seqs, share = seqs[order], sizes[order] / sizes.sum()
    mid = np.cumsum(share) - share / 2                                  # 每段轨迹在累计样本数中的中点
    bounds = np.cumsum(fractions) / np.sum(fractions)
    which = np.minimum(np.searchsorted(bounds, mid, side="right"), len(SPLITS) - 1)
    _check_nonempty({name: seqs[which == k] for k, name in enumerate(SPLITS)}, "轨迹")
    return {name: np.sort(rows[np.isin(seq_of_rows, seqs[which == k])]) for k, name in enumerate(SPLITS)}


# ----------------------------------------------------------------------------- 数据集
class BeamWindowDataset(Dataset):
    """返回 dict: 图像类模态 (T, C, H, W)、gps (gps_frames, 2), 以及 b_star / good / quality / quality_norm / row."""

    def __init__(self, processed_dir: str | pathlib.Path, rows: np.ndarray, targets: dict[str, np.ndarray],
                 frames: int, modalities: list[str], gps: np.ndarray | None = None, gps_frames: int = 2):
        self.dir = pathlib.Path(processed_dir)
        self.rows = rows
        self.targets = targets
        self.frames = frames
        self.image_modalities = [m for m in modalities if m != "gps"]
        self.gps = gps if "gps" in modalities else None
        self.gps_frames = gps_frames
        self._arrays: dict[str, np.ndarray] | None = None    # 每个 DataLoader 进程首次取样时各自打开内存映射

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_arrays"] = None                              # 不把内存映射序列化给子进程
        return state

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        if self._arrays is None:
            self._arrays = {m: np.load(self.dir / IMAGE_FILES[m], mmap_mode="r") for m in self.image_modalities}
        r = int(self.rows[i])
        start = r - self.frames + 1
        item = {m: torch.from_numpy(np.array(a[start: r + 1])) for m, a in self._arrays.items()}   # 复制出只读内存映射
        if self.gps is not None:
            item["gps"] = torch.from_numpy(self.gps[start: start + self.gps_frames])
        item["b_star"] = torch.tensor(self.targets["b_star"][r])
        item["good"] = torch.from_numpy(self.targets["good"][r])
        item["quality"] = torch.from_numpy(self.targets["quality"][r])
        item["quality_norm"] = torch.from_numpy(self.targets["quality_norm"][r])
        item["row"] = torch.tensor(r)
        return item


def build_datasets(data_cfg, label_cfg) -> tuple[dict[str, BeamWindowDataset], dict]:
    """按配置构造 train / val / test.

    底噪默认按 DeepSense 官方取整个场景的最小功率 (noise_floor = scenario_min, 一个处理目录即一个场景);
    GPS 的 Min-Max 范围只用 train 划分估计。
    """
    root = pathlib.Path(data_cfg.processed_dir)
    if not (root / "gps_latlon.npy").exists():
        raise SystemExit(f"{root} 是旧版预处理缓存 (缺少 gps_latlon.npy), 请重新运行 python -m src.data.preprocess")
    meta = pd.read_csv(root / "meta.csv")
    power = np.load(root / "power.npy")
    frames, gps_frames = int(data_cfg.frames), int(data_cfg.gps_frames)
    if not 1 <= gps_frames <= frames:
        raise SystemExit(f"data.gps_frames 必须在 1..{frames} 之间, 当前为 {gps_frames}")

    # 候选样本: 5 帧窗口合格且功率无 NaN (这一步与底噪无关, 可以先划分)
    windows = window_rows(meta, frames)
    candidates = windows[np.isfinite(power[windows]).all(axis=1)]
    sc = data_cfg.split
    fractions, seed = list(sc.fractions), int(sc.seed)
    if len(fractions) != len(SPLITS):
        raise SystemExit(f"data.split.fractions 需要 {len(SPLITS)} 个数 (train / val / test), 当前为 {fractions}")
    if sc.mode == "random":
        split = split_random(candidates, fractions, seed)
    elif sc.mode == "sequence":
        split = split_sequences(meta["seq_index"].to_numpy()[candidates], candidates, fractions, seed)
    else:
        raise SystemExit(f"data.split.mode 必须是 {SPLIT_MODES} 之一, 当前为 {sc.mode!r}")

    quality = label_cfg.quality
    noise = None                                                    # 只有 quality = rate 才需要底噪
    if quality == "rate":
        if label_cfg.noise_floor == "scenario_min":                 # DeepSense 官方: 整个场景的最小功率
            noise = scenario_min_noise(power)
        elif label_cfg.noise_floor == "auto":                       # 对比用: train 划分功率的 1% 分位数
            noise = estimate_noise_floor(power[split["train"]])
        else:
            noise = float(label_cfg.noise_floor)
    targets = make_targets(power, float(label_cfg.train_ratio), quality, noise, label_cfg.snr_mode)
    split = {name: rows[targets["valid"][rows]] for name, rows in split.items()}   # 去掉 Q* = 0 的样本

    bs_latlon = tuple(json.loads((root / "info.json").read_text(encoding="utf-8"))["bs_latlon"])
    gps_offsets = np.arange(gps_frames) - (frames - 1)              # 窗口前 gps_frames 帧相对 t 的偏移
    gps_fit_rows = np.unique((split["train"][:, None] + gps_offsets).ravel())
    gps, gps_info = gps_features(np.load(root / "gps_latlon.npy"), bs_latlon, data_cfg.gps_mode, gps_fit_rows)

    datasets, counts = {}, {}
    for name in SPLITS:
        rows = split[name][: int(data_cfg.subset)] if data_cfg.subset else split[name]
        datasets[name] = BeamWindowDataset(root, rows, targets, frames, list(data_cfg.modalities), gps, gps_frames)
        counts[name] = len(rows)

    train_good = targets["good"][datasets["train"].rows]
    n_pos = int(train_good.sum())
    shapes = {m: tuple(np.load(root / IMAGE_FILES[m], mmap_mode="r").shape[1:])
              for m in data_cfg.modalities if m != "gps"}
    seq = meta["seq_index"].to_numpy()
    info = {
        "quality": quality,
        "noise_floor": noise,
        "counts": counts,
        "split": {"mode": sc.mode, "seed": seed, "fractions": fractions},
        "n_window_rows": int(len(windows)),
        "n_dropped_invalid": int(len(windows) - sum(len(r) for r in split.values())),
        "mean_good_train": float(train_good.sum(axis=1).mean()),
        "bce_pos_weight": float((train_good.size - n_pos) / max(n_pos, 1)),
        "shapes": shapes,
        "gps": gps_info,
        "seq_per_split": {name: np.unique(seq[r]).tolist() for name, r in split.items()},
        "split_rows": {name: r.tolist() for name, r in split.items()},
    }
    return datasets, info
