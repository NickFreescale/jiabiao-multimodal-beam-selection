"""导出训练好的模型在 val / test 上的输出, 供 post-hoc conformal 使用 (模型不再训练, 只做一次前向).

用法 (在项目根目录; 服务器上放进 Slurm 作业, 用 GPU 跑):
  python -m src.eval.export_outputs runs/79398_all-ce runs/79399_all-bce-auto runs/79400_all-bce-nowt
  可选: --ckpt best.pt (默认) | --splits val test (默认) | --device auto | --num-workers 4 | --amp config

每个 run 目录下生成 outputs_<checkpoint 名>.npz (例如 outputs_best.npz), 内容:
  scenarios            (S,)      场景名, 与下面的 scenario 编号一一对应
  loss_name, backbone, epoch, train_ratio, quality_kind
  {split}_logits       (N, 64)   float32  模型输出, 越大越好 (CE: softmax 之前的 logit; BCE: sigmoid 之前的 logit)
  {split}_quality      (N, 64)   float32  每个波束的真实质量 (labels.quality, 默认是速率 log2(1+SNR))
  {split}_b_star       (N,)      int64    最优波束
  {split}_scenario     (N,)      int64    场景编号
  {split}_row          (N,)      int64    样本在该场景预处理数据中的行号 (5 帧窗口的最后一帧)

导出时自动核对两件事, 任何一项不符都会报错退出:
  1. 按 config.yaml 重建的数据划分与训练时保存的 data.json 完全相同;
  2. (checkpoint 为 best.pt 时) 用导出的 logits 重算的 top-1 / top-3 与 final.json 一致。
     GPU 上的数值误差可能让极个别分数几乎相同的样本换位, 允许相差不超过 2 个样本。
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.data.dataset import build_datasets
from src.eval.metrics import beam_metrics
from src.train.train_stage1 import AMP_DTYPES, AMP_NAMES, build_model, to_device

ITEM_KEYS = ("quality", "b_star", "scenario", "row")


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device,
            amp_dtype: torch.dtype | None) -> dict[str, np.ndarray]:
    """对一个划分做前向, 返回 logits 和标签 (顺序与数据集一致)."""
    model.eval()
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in ("logits", *ITEM_KEYS)}
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            logits = model(batch)
        parts["logits"].append(logits.float().cpu())
        for k in ITEM_KEYS:
            parts[k].append(batch[k].cpu())
    out = {k: torch.cat(v).numpy() for k, v in parts.items()}
    out["logits"] = out["logits"].astype(np.float32)
    out["quality"] = out["quality"].astype(np.float32)
    for k in ("b_star", "scenario", "row"):
        out[k] = out[k].astype(np.int64)
    return out


def check_against_final(pred: dict[str, np.ndarray], ref: dict, loss_name: str, train_ratio: float) -> list[str]:
    """用导出的 logits 重算 top-1 / top-3, 与 final.json 中同一划分的结果比较; 返回不一致的说明."""
    m = beam_metrics(torch.from_numpy(pred["logits"]), torch.from_numpy(pred["quality"]),
                     torch.from_numpy(pred["b_star"]), loss_name, [train_ratio], train_ratio)
    n = len(pred["b_star"])
    problems = []
    for k in ("top1_acc", "top3_acc"):
        diff = abs(m[k] - ref[k]) * n
        print(f"    {k}: 导出 {m[k]:.4f}  final.json {ref[k]:.4f}  相差 {diff:.1f} 个样本")
        if diff > 2 + 1e-6:
            problems.append(f"{k} 相差 {diff:.1f} 个样本")
    return problems


def export_run(run_dir: pathlib.Path, ckpt_name: str, splits: list[str], device: torch.device,
               num_workers: int, amp: str, batch_size: int | None) -> pathlib.Path:
    cfg = OmegaConf.load(run_dir / "config.yaml")
    datasets, info = build_datasets(cfg.data, cfg.labels)
    saved = json.loads((run_dir / "data.json").read_text(encoding="utf-8"))
    if json.loads(json.dumps(info["split_rows"])) != saved["split_rows"]:
        raise SystemExit(f"{run_dir}: 重建的数据划分与训练时的 data.json 不同, 请检查 data/processed 是否被改动")

    model = build_model(cfg, info)
    state = torch.load(run_dir / ckpt_name, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.to(device)
    amp_key = str(cfg.train.amp) if amp == "config" else amp
    amp_dtype = AMP_DTYPES[amp_key] if device.type == "cuda" else None
    backbone = OmegaConf.select(cfg, "model.backbone", default="r2d") if cfg.model.encoder == "jstsp" else cfg.model.encoder
    print(f"== {run_dir.name}  {ckpt_name} (epoch {state['epoch']})  损失 {cfg.loss.name}  结构 {backbone}  "
          f"精度 {AMP_NAMES[amp_dtype]}  场景 {info['scenarios']}")

    final = None
    if ckpt_name == "best.pt" and (run_dir / "final.json").exists():
        final = json.loads((run_dir / "final.json").read_text(encoding="utf-8"))
        if final["best_epoch"] != state["epoch"]:
            raise SystemExit(f"{run_dir}: best.pt 的 epoch {state['epoch']} 与 final.json 的 {final['best_epoch']} 不同")

    train_ratio = float(cfg.labels.train_ratio)
    arrays: dict[str, np.ndarray] = {}
    problems = []
    for split in splits:
        loader = DataLoader(datasets[split], batch_size=batch_size or int(cfg.train.batch_size), shuffle=False,
                            num_workers=num_workers, pin_memory=device.type == "cuda")
        pred = predict(model, loader, device, amp_dtype)
        print(f"  {split}: {len(pred['b_star'])} 个样本")
        if final is not None:
            problems += [f"{split} {p}" for p in check_against_final(pred, final[split], cfg.loss.name, train_ratio)]
        arrays.update({f"{split}_{k}": v for k, v in pred.items()})
    if problems:
        raise SystemExit(f"{run_dir}: 导出的结果与 final.json 不一致: {'; '.join(problems)}")

    out = run_dir / f"outputs_{pathlib.Path(ckpt_name).stem}.npz"
    np.savez_compressed(out, scenarios=np.array(info["scenarios"]), loss_name=np.array(str(cfg.loss.name)),
                        backbone=np.array(str(backbone)), epoch=np.array(int(state["epoch"])),
                        train_ratio=np.array(train_ratio), quality_kind=np.array(str(cfg.labels.quality)), **arrays)
    print(f"  已保存 {out}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="训练输出目录, 如 runs/79398_all-ce")
    ap.add_argument("--ckpt", default="best.pt", help="checkpoint 文件名 (默认 best.pt)")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int,
                    default=max(int(os.environ.get("SLURM_CPUS_PER_TASK", "5")) - 1, 0))
    ap.add_argument("--amp", default="config", choices=["config", *AMP_DTYPES],
                    help="混合精度; config = 与训练时相同 (V100 上是 fp16)")
    ap.add_argument("--batch-size", type=int, default=None, help="默认与训练时相同")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    for run in args.runs:
        export_run(pathlib.Path(run), args.ckpt, args.splits, device, args.num_workers, args.amp, args.batch_size)


if __name__ == "__main__":
    main()
