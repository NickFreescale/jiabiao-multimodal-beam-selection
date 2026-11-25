"""阶段一训练: 前 5 帧多模态输入 -> 64 维输出, 损失可选 mse / ce / bce.

用法 (在项目根目录):
  python -m src.train.train_stage1 --config configs/stage1.yaml
  python -m src.train.train_stage1 --config configs/stage1.yaml configs/smoke.yaml       # 笔记本冒烟测试
  python -m src.train.train_stage1 --config configs/stage1.yaml loss.name=bce data.split.mode=sequence
多个 --config 按顺序合并, 之后的 key=value 覆盖其中任意字段。

输出 runs/<run_name>/:
  config.yaml   合并后的配置 (含自动估计的底噪)
  data.json     样本数、底噪、轨迹划分
  log.jsonl     每个 epoch 一行: 训练损失、验证指标、耗时、显存
  best.pt / last.pt
  final.json    最优 checkpoint 在 val / test 上的指标
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.data.dataset import build_datasets
from src.eval.metrics import beam_metrics
from src.models.beam_net import BeamNet
from src.models.jstsp_net import JSTSPNet
from src.train.losses import LOSSES, stage1_loss


def load_config(paths: list[str], overrides: list[str]):
    cfg = OmegaConf.merge(*[OmegaConf.load(p) for p in paths], OmegaConf.from_dotlist(overrides))
    if cfg.loss.name not in LOSSES:
        raise SystemExit(f"loss.name 必须是 {LOSSES} 之一, 当前为 {cfg.loss.name!r}")
    return cfg


def build_model(cfg, data_info: dict) -> torch.nn.Module:
    """按配置创建模型 (在 CPU 上). 训练和 src/eval/export_outputs.py 共用, 保证两边结构一致."""
    mc = cfg.model
    in_channels = {m: s[0] for m, s in data_info["shapes"].items() if m != "gps"}     # 单帧形状 (C, H, W)
    if mc.encoder == "jstsp":                                  # JSTSP 2024 结构复现 (src/models/jstsp_net.py)
        return JSTSPNet(list(cfg.data.modalities), in_channels, int(cfg.data.frames), int(cfg.data.gps_frames),
                        int(mc.n_layers), int(mc.n_heads), float(mc.dropout), bool(mc.pretrained),
                        OmegaConf.select(cfg, "model.fuse", default="add"),
                        OmegaConf.select(cfg, "model.backbone", default="r2d"))   # 旧配置没有此项, 即 2D
    return BeamNet(list(cfg.data.modalities), in_channels, int(cfg.data.frames), mc.encoder, int(mc.d_model),
                   int(mc.n_layers), int(mc.n_heads), float(mc.dropout), int(mc.token_grid), bool(mc.pretrained),
                   bool(mc.grad_ckpt), int(cfg.data.gps_frames))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


# 混合精度 (train.amp): bf16 适合 L40S 等较新的显卡; V100 不支持 bf16, 用 fp16 (配合 GradScaler); none = fp32
AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}
AMP_NAMES = {torch.bfloat16: "bf16", torch.float16: "fp16", None: "fp32"}


def train_step(model, batch, opt, scaler, loss_name, pos_weight, amp_dtype, device_type, grad_clip) -> tuple[float, int]:
    """一步训练: 混合精度前向 → fp32 计算损失 → 反向 → 梯度裁剪 → 更新参数. 返回 (损失, batch 大小).

    fp16 的数值范围小, 很小的梯度会变成 0, 所以由 GradScaler 先把损失放大再反向, 更新前再缩回;
    梯度出现 inf / nan 时它会跳过这一步并调小放大倍数。bf16 和 fp32 时 scaler 不启用, 等同于普通的反向和更新。
    """
    with torch.autocast(device_type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
        out = model(batch)
    loss = stage1_loss(loss_name, out.float(), batch, pos_weight)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"损失为 {loss.item()}")
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    if grad_clip:
        scaler.unscale_(opt)                                    # 裁剪前先把梯度缩回真实大小
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(opt)
    scaler.update()
    return loss.item(), len(out)


@torch.no_grad()
def evaluate(model, loader, cfg, device, amp_dtype, pos_weight, scenario_names: list[str] | None = None) -> dict:
    """在一个划分上评估. 多个场景时另外给出 per_scenario: {场景名: 指标} (对应论文表 III 的各列)."""
    model.eval()
    outs, qualities, b_stars, scens, losses = [], [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            out = model(batch)
        out = out.float()
        losses.append(stage1_loss(cfg.loss.name, out, batch, pos_weight).item() * len(out))
        outs.append(out.cpu())
        qualities.append(batch["quality"].cpu())
        b_stars.append(batch["b_star"].cpu())
        scens.append(batch["scenario"].cpu())
    out, quality, b_star, scen = torch.cat(outs), torch.cat(qualities), torch.cat(b_stars), torch.cat(scens)
    ratios = list(dict.fromkeys([float(cfg.labels.train_ratio), *map(float, cfg.labels.eval_ratios)]))
    train_ratio = float(cfg.labels.train_ratio)
    metrics = beam_metrics(out, quality, b_star, cfg.loss.name, ratios, train_ratio)
    metrics["loss"] = sum(losses) / len(out)
    if scenario_names and len(scenario_names) > 1:
        metrics["per_scenario"] = {
            name: {**beam_metrics(out[m], quality[m], b_star[m], cfg.loss.name, ratios, train_ratio), "n": int(m.sum())}
            for k, name in enumerate(scenario_names) if (m := scen == k).any()
        }
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", required=True, help="一个或多个 YAML, 之后可跟 key=value 覆盖")
    args, extra = ap.parse_known_args()
    sys.stdout.reconfigure(line_buffering=True)
    paths = [c for c in args.config if "=" not in c]          # nargs="+" 会把后面的 key=value 一并收进来
    overrides = [c for c in args.config if "=" in c] + extra
    cfg = load_config(paths, overrides)
    tc = cfg.train
    seed_everything(int(tc.seed))

    if tc.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(tc.device)
    if tc.amp not in AMP_DTYPES:
        raise SystemExit(f"train.amp 必须是 {tuple(AMP_DTYPES)} 之一, 当前为 {tc.amp!r}")
    amp_dtype = AMP_DTYPES[tc.amp] if device.type == "cuda" else None    # 混合精度只在 GPU 上启用
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype is torch.float16)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    # ---- 数据
    datasets, data_info = build_datasets(cfg.data, cfg.labels)
    scenario_names = data_info["scenarios"]
    if data_info["noise_floor"] is not None:
        cfg.labels.noise_floor = data_info["noise_floor"]      # 单场景: 记录实际使用的底噪, 便于复现
    noises = {k: v for k, v in data_info["noise_floors"].items() if v is not None}
    noise_txt = ("底噪 " + ", ".join(f"{k} {v:.4f}" for k, v in noises.items())) if noises else "不使用底噪"
    print(f"场景 {scenario_names}  样本数 {data_info['counts']}  好坏按 {data_info['quality']} ({noise_txt})  "
          f"train 平均好波束数 {data_info['mean_good_train']:.2f}  丢弃无效标签 {data_info['n_dropped_invalid']}")
    loader_kw = dict(batch_size=int(tc.batch_size), num_workers=int(tc.num_workers),
                     pin_memory=device.type == "cuda", persistent_workers=int(tc.num_workers) > 0)
    g = torch.Generator().manual_seed(int(tc.seed))
    train_loader = DataLoader(datasets["train"], shuffle=True, drop_last=True, generator=g, **loader_kw)
    val_loader = DataLoader(datasets["val"], shuffle=False, **loader_kw)
    test_loader = DataLoader(datasets["test"], shuffle=False, **loader_kw)
    if len(train_loader) == 0:
        raise SystemExit("train 样本数少于一个 batch, 请减小 train.batch_size 或增大 data.subset")

    # ---- 模型 / 优化器
    mc = cfg.model
    model = build_model(cfg, data_info).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    pos_weight = None
    if cfg.loss.name == "bce" and cfg.loss.bce_pos_weight is not None:
        w = data_info["bce_pos_weight"] if cfg.loss.bce_pos_weight == "auto" else float(cfg.loss.bce_pos_weight)
        cfg.loss.bce_pos_weight = w
        pos_weight = torch.tensor(w, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(tc.lr), weight_decay=float(tc.weight_decay))
    steps_per_epoch = len(train_loader) if tc.max_steps_per_epoch is None else min(len(train_loader),
                                                                                   int(tc.max_steps_per_epoch))
    total_steps = steps_per_epoch * int(tc.epochs)
    warmup = min(int(tc.warmup_steps), max(total_steps // 10, 1))
    if tc.scheduler == "cosine":                               # 预热后一次余弦退火到 0
        period = max(total_steps - warmup, 1)
    elif tc.scheduler == "cyclic_cosine":                      # JSTSP: 循环余弦退火, 每 cycle_epochs 个 epoch 重启
        period = max(int(tc.cycle_epochs) * steps_per_epoch, 1)
    else:
        raise SystemExit(f"train.scheduler 必须是 cosine 或 cyclic_cosine, 当前为 {tc.scheduler!r}")

    def lr_lambda(step: int) -> float:                         # 线性预热 + 余弦退火 (可循环)
        if step < warmup:
            return (step + 1) / warmup
        s = step - warmup
        if tc.scheduler == "cyclic_cosine":
            s %= period
        return 0.5 * (1 + math.cos(math.pi * s / period))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # ---- 输出目录
    run_name = tc.run_name or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{cfg.loss.name}_{mc.encoder}"
    run_dir = pathlib.Path(tc.out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config.yaml")
    (run_dir / "data.json").write_text(json.dumps(data_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"设备 {device}  精度 {AMP_NAMES[amp_dtype]}  参数 {n_params:.1f} M  "
          f"每 epoch {steps_per_epoch} 步  输出 {run_dir}")

    # ---- 训练
    # 选模型的指标 (val 上越大越好): 默认 hit1@train_ratio, 即第 1 个波束就是好波束的比例; 复现论文时用 top3_acc
    select = OmegaConf.select(cfg, "train.select_metric", default=None) or f"hit1@{float(cfg.labels.train_ratio)}"
    best = -1.0
    log_f = open(run_dir / "log.jsonl", "a", encoding="utf-8")
    for epoch in range(1, int(tc.epochs) + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0, total, n_seen = time.time(), 0.0, 0
        for step, batch in enumerate(train_loader):
            if step >= steps_per_epoch:
                break
            batch = to_device(batch, device)
            try:
                loss_val, n = train_step(model, batch, opt, scaler, cfg.loss.name, pos_weight, amp_dtype,
                                         device.type, float(tc.grad_clip or 0))
            except FloatingPointError as e:
                raise SystemExit(f"epoch {epoch} step {step}: {e}, 停止训练") from e
            sched.step()
            total += loss_val * n
            n_seen += n
        train_time = time.time() - t0

        val = evaluate(model, val_loader, cfg, device, amp_dtype, pos_weight)
        rec = {
            "epoch": epoch, "train_loss": total / n_seen, "lr": sched.get_last_lr()[0],
            "train_s": round(train_time, 1), "samples_per_s": round(n_seen / train_time, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None,
            **{f"val_{k}": v for k, v in val.items()},
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(f"epoch {epoch:3d}  train_loss {rec['train_loss']:.4f}  val_loss {val['loss']:.4f}  "
              f"val_top1 {val['top1_acc']:.3f}  val_top3 {val['top3_acc']:.3f}  val_{select} {val[select]:.3f}  "
              f"{rec['samples_per_s']:.0f} 样本/s  显存 {rec['peak_mem_gb']} GB")

        ckpt = {"model": model.state_dict(), "config": OmegaConf.to_container(cfg), "epoch": epoch, "val": val}
        torch.save(ckpt, run_dir / "last.pt")
        if val[select] > best:
            best = val[select]
            torch.save(ckpt, run_dir / "best.pt")
    log_f.close()

    # ---- 用最优 checkpoint 评估 val / test
    state = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    final = {"best_epoch": state["epoch"], "select_metric": select,
             "val": evaluate(model, val_loader, cfg, device, amp_dtype, pos_weight, scenario_names),
             "test": evaluate(model, test_loader, cfg, device, amp_dtype, pos_weight, scenario_names)}
    (run_dir / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    t = final["test"]
    print(f"最优 epoch {final['best_epoch']}  test: top1 {t['top1_acc']:.3f}  top3 {t['top3_acc']:.3f}  "
          f"{select} {t[select]:.3f}  quality_ratio_top1 {t['quality_ratio_top1']:.3f}")
    for name, m in t.get("per_scenario", {}).items():                # 多场景: 逐个场景的 test 结果 (论文表 III)
        print(f"  {name} (n={m['n']}): top1 {m['top1_acc']:.3f}  top3 {m['top3_acc']:.3f}  "
              f"{select} {m[select]:.3f}  quality_ratio_top1 {m['quality_ratio_top1']:.3f}")


if __name__ == "__main__":
    main()
