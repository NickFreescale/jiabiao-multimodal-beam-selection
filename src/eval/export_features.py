"""导出训练好的模型在 train / val / test 上的特征 (输出 MLP 之前的 512 维向量), 供 "只训练输出层" 的 conformal training.

用法 (项目根目录; 服务器上放进 Slurm 作业, 用 GPU 跑):
  python -m src.eval.export_features runs/79398_all-ce
  可选: --ckpt best.pt (默认) | --splits train val test (默认) | --device auto | --num-workers 4 | --amp config

每个 run 目录下生成两个文件:
  features_best.npz   scenarios, loss_name, backbone, epoch, train_ratio, quality_kind, feature_dim 以及
                      {split}_features (N, 512) float32   输出 MLP 之前的特征
                      {split}_quality  (N, 64)  float32   每个波束的真实质量 (默认速率)
                      {split}_b_star / {split}_scenario / {split}_row   与 outputs_best.npz 相同
  head_best.pt        输出 MLP 的权重 (state_dict), conformal training 以它作为初始值

导出时核对: 数据划分与训练时的 data.json 相同; 用 "特征 → 输出 MLP" 重算的 val / test top-1 / top-3
与 final.json 一致 (GPU 数值误差可能让个别并列样本换位, 允许相差不超过 2 个样本)。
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
from src.eval.export_outputs import ITEM_KEYS, check_against_final
from src.train.train_stage1 import AMP_DTYPES, AMP_NAMES, build_model, to_device


@torch.no_grad()
def predict_features(model, loader: DataLoader, device: torch.device,
                     amp_dtype: torch.dtype | None) -> dict[str, np.ndarray]:
    """对一个划分做前向, 返回特征、对应的 logits (= head(特征), 只用于核对) 和标签."""
    model.eval()
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in ("features", "logits", *ITEM_KEYS)}
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            feats = model.features(batch)
            logits = model.head(feats)
        parts["features"].append(feats.float().cpu())
        parts["logits"].append(logits.float().cpu())
        for k in ITEM_KEYS:
            parts[k].append(batch[k].cpu())
    out = {k: torch.cat(v).numpy() for k, v in parts.items()}
    for k in ("features", "logits", "quality"):
        out[k] = out[k].astype(np.float32)
    for k in ("b_star", "scenario", "row"):
        out[k] = out[k].astype(np.int64)
    return out


def export_run(run_dir: pathlib.Path, ckpt_name: str, splits: list[str], device: torch.device,
               num_workers: int, amp: str, batch_size: int | None) -> pathlib.Path:
    cfg = OmegaConf.load(run_dir / "config.yaml")
    if cfg.model.encoder != "jstsp":
        raise SystemExit(f"{run_dir}: 只支持 JSTSP 网络 (model.encoder=jstsp), 当前为 {cfg.model.encoder}")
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
    backbone = OmegaConf.select(cfg, "model.backbone", default="r2d")
    print(f"== {run_dir.name}  {ckpt_name} (epoch {state['epoch']})  损失 {cfg.loss.name}  结构 {backbone}  "
          f"精度 {AMP_NAMES[amp_dtype]}")

    final = None
    if ckpt_name == "best.pt" and (run_dir / "final.json").exists():
        final = json.loads((run_dir / "final.json").read_text(encoding="utf-8"))

    train_ratio = float(cfg.labels.train_ratio)
    arrays: dict[str, np.ndarray] = {}
    problems = []
    for split in splits:
        loader = DataLoader(datasets[split], batch_size=batch_size or int(cfg.train.batch_size), shuffle=False,
                            num_workers=num_workers, pin_memory=device.type == "cuda")
        pred = predict_features(model, loader, device, amp_dtype)
        print(f"  {split}: {len(pred['b_star'])} 个样本, 特征 {pred['features'].shape[1]} 维")
        if final is not None and split in final:
            problems += [f"{split} {p}" for p in check_against_final(pred, final[split], cfg.loss.name, train_ratio)]
        arrays.update({f"{split}_{k}": v for k, v in pred.items() if k != "logits"})
    if problems:
        raise SystemExit(f"{run_dir}: 用特征重算的结果与 final.json 不一致: {'; '.join(problems)}")

    stem = pathlib.Path(ckpt_name).stem
    out = run_dir / f"features_{stem}.npz"
    np.savez_compressed(out, scenarios=np.array(info["scenarios"]), loss_name=np.array(str(cfg.loss.name)),
                        backbone=np.array(str(backbone)), epoch=np.array(int(state["epoch"])),
                        train_ratio=np.array(train_ratio), quality_kind=np.array(str(cfg.labels.quality)),
                        feature_dim=np.array(int(arrays[f"{splits[0]}_features"].shape[1])), **arrays)
    head_path = run_dir / f"head_{stem}.pt"
    torch.save({k: v.cpu() for k, v in model.head.state_dict().items()}, head_path)
    print(f"  已保存 {out} 和 {head_path}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="训练输出目录, 如 runs/79398_all-ce")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int,
                    default=max(int(os.environ.get("SLURM_CPUS_PER_TASK", "5")) - 1, 0))
    ap.add_argument("--amp", default="config", choices=["config", *AMP_DTYPES])
    ap.add_argument("--batch-size", type=int, default=None, help="默认与训练时相同")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    for run in args.runs:
        export_run(pathlib.Path(run), args.ckpt, args.splits, device, args.num_workers, args.amp, args.batch_size)


if __name__ == "__main__":
    main()
