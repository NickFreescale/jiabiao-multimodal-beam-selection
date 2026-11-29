"""整个网络一起做 conformal training (ConfTr): 从训练好的 CE 模型出发 (如 runs/79398_all-ce/best.pt),
全部参数继续训练, 损失为 src/conformal/conftr.py 的 conftr_loss (与只训练输出层的版本相同).

ConfTr 每个 batch 要一半校准、一半预测, batch 需要几百到上千个样本, 而整个网络训练时一张 V100 只放得下几十个。
因此用梯度缓存 (src/conformal/grad_cache.py): 每个 batch 分成每块 --chunk-size 个样本, 两遍前向。
显存只取决于每块的样本数 (每块 8 个时与阶段一 CE 训练的显存相同), 梯度与一次放进整个 batch 相同。

用法 (项目根目录; 目录里要有 CE 训练的 config.yaml、data.json 和 best.pt; 服务器上用 scripts/train_conftr_full.sh):
  python -m src.conformal.train_conftr_full runs/79398_all-ce --name b1000 --batch-size 1000
主要参数 (默认值见 --help):
  --target best         best = 集合里有最优波束 b* (默认); good = 集合里至少有一个好波束
                        训练、挑选 epoch 时验证集上的 conformal 都用同一个目标
  --alpha 0.05          训练时模拟的 conformal 失败率 (目标覆盖率 1−α)
  --batch-size 1000     每个 batch 一半校准、一半预测; 不必是 --chunk-size 的整数倍 (每个 batch 的最后一块可以小一些)
  --chunk-size 8        每块的样本数, 决定显存
  --epochs 15
  --lr-backbone 1e-5    主体 (输出层以外的全部参数) 的学习率; CE 训练到最优 epoch 时的学习率约为 1e-5
  --lr-head 1e-4        输出层 (model.head) 的学习率, 与只训练输出层时验证集最好的一组相同
  --weight-decay 0.01  --grad-clip 1.0   与 CE 训练相同 (AdamW), 学习率不变
  --bn frozen           frozen = BatchNorm 固定为评估模式 (默认): 用 CE 训练留下的 running mean / var, 不再更新,
                        缩放和偏移照常训练; 两遍前向严格一致, 训练时的输出与校准、测试时一致。train = 照常训练
  --cov-weight 1  --size-weight 0.1  --ce-weight 0.1  --temperature 0.02  --dispersion 0.01  --kappa 1  --min-size 1
                        损失的参数, 含义见 src/conformal/conftr.py; 默认值取自只训练输出层、best 目标时
                        验证集最好的一组 (runs/conftr/sweep_best_c1_l0.1_lr0.0001_ce0.1)
  --max-steps N         每个 epoch 最多训练 N 个 batch (测速用)
  --amp config          混合精度: config = 与 CE 训练时相同; 作业脚本按显卡自动选 fp16 (V100) 或 bf16

输出 runs/conftr_full/<name>/:
  config.json        全部参数和来源
  config.yaml, data.json   CE 训练的配置和数据划分 (复制过来, 使本目录也能交给 src/eval/export_outputs.py)
  log.jsonl          每个 epoch 一行 (epoch 0 = 未训练的 CE 模型): 训练损失、τ、软集合大小、两遍前向的最大差异、
                     梯度范数、fp16 跳过的步数、速度、显存峰值; 验证集上硬 conformal 的平均集合大小和覆盖率
                     (thr, 与训练相同的 target、α 和 min-size, 按场景分层对半分 --val-trials 次)、top-1 / top-3 / hit1
  best.pt            验证集平均集合大小最小的 epoch (训练后都没有变小时即 epoch 0, 也就是原来的 CE 模型)
  last.pt            最后一个 epoch
  outputs_best.npz   best.pt 在 val / test 上的输出, 格式与 src/eval/export_outputs.py 相同, 可直接评估:
                     python -m src.conformal.run_posthoc runs/conftr_full/<name> --target best
  summary.json       最优 epoch、epoch 0 与最优 epoch 的验证集指标、总耗时
挑选 epoch 只用验证集。测试集只在最后导出, 不参与任何选择。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Sampler

from src.conformal.conftr import conftr_loss
from src.conformal.grad_cache import cached_backward, set_train_mode
from src.conformal.posthoc import TARGETS, target_mask
from src.conformal.train_conftr_head import val_conformal
from src.data.dataset import build_datasets
from src.eval.export_outputs import predict
from src.train.train_stage1 import AMP_DTYPES, AMP_NAMES, build_model

BN_MODES = ("frozen", "train")
MAX_SKIP_RUN = 20      # fp16 时连续这么多步都因梯度溢出被跳过 (放大倍数已减半 20 次) 就停止: 不是普通的溢出


class ChunkedBatchSampler(Sampler[list[int]]):
    """每个 epoch 随机打乱后切成 n // batch_size 个 batch (不满一个 batch 的样本丢弃), 每个 batch 再依次切成
    每块 chunk_size 个 (最后一块可以少一些)。逐块产出样本编号, 连续 chunks_per_batch 块组成一个 batch。"""

    def __init__(self, n: int, batch_size: int, chunk_size: int, generator: torch.Generator):
        if not 0 < chunk_size <= batch_size <= n:
            raise ValueError(f"需要 0 < chunk_size ({chunk_size}) ≤ batch_size ({batch_size}) ≤ 样本数 ({n})")
        self.n, self.batch_size, self.chunk_size, self.generator = n, batch_size, chunk_size, generator
        self.batches = n // batch_size
        self.chunks_per_batch = math.ceil(batch_size / chunk_size)

    def __len__(self) -> int:
        return self.batches * self.chunks_per_batch

    def __iter__(self):
        perm = torch.randperm(self.n, generator=self.generator).tolist()
        for b in range(self.batches):
            idx = perm[b * self.batch_size:(b + 1) * self.batch_size]
            for s in range(0, self.batch_size, self.chunk_size):
                yield idx[s:s + self.chunk_size]


def build_optimizer(model: torch.nn.Module, lr_backbone: float, lr_head: float,
                    weight_decay: float) -> torch.optim.AdamW:
    """两组参数: 输出层 model.head 用 lr_head, 其余 (主体) 用 lr_backbone."""
    head = list(model.head.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW([{"params": backbone, "lr": lr_backbone, "name": "backbone"},
                              {"params": head, "lr": lr_head, "name": "head"}], weight_decay=weight_decay)


def val_metrics(pred: dict[str, np.ndarray], args, ratio: float) -> dict[str, float]:
    """验证集上的硬 conformal (与只训练输出层时挑 epoch 的方法相同) 加 top-3."""
    r = val_conformal(pred["logits"], pred["quality"], pred["b_star"], pred["scenario"], args.alpha, ratio,
                      args.min_size, args.val_trials, args.seed, args.target)
    top3 = np.argsort(-pred["logits"], axis=1)[:, :3]
    r["val_top3"] = float((top3 == pred["b_star"][:, None]).any(axis=1).mean())
    return r


def parse_args(argv: list[str] | None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="CE 训练的输出目录 (含 config.yaml、data.json、best.pt), 如 runs/79398_all-ce")
    ap.add_argument("--name", required=True, help="输出子目录名, 保存在 --out-dir 下")
    ap.add_argument("--out-dir", default="runs/conftr_full")
    ap.add_argument("--ckpt", default="best.pt", help="出发的 checkpoint (默认 best.pt)")
    ap.add_argument("--target", default="best", choices=TARGETS)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-steps", type=int, default=None, help="每个 epoch 最多训练几个 batch (测速用)")
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0, help="0 = 不裁剪")
    ap.add_argument("--bn", default="frozen", choices=BN_MODES)
    ap.add_argument("--temperature", type=float, default=0.02)
    ap.add_argument("--dispersion", type=float, default=0.01)
    ap.add_argument("--size-weight", type=float, default=0.1)
    ap.add_argument("--cov-weight", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--min-size", type=int, default=1)
    ap.add_argument("--ratio", type=float, default=None, help="好波束门槛, 默认取 CE 训练时的 train_ratio")
    ap.add_argument("--hard-quantile", action="store_true")
    ap.add_argument("--val-trials", type=int, default=50)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="config", choices=["config", *AMP_DTYPES])
    ap.add_argument("--num-workers", type=int, default=max(int(os.environ.get("SLURM_CPUS_PER_TASK", "5")) - 1, 0))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    t_start = time.time()
    torch.manual_seed(args.seed)

    src = pathlib.Path(args.run)
    out = pathlib.Path(args.out_dir) / args.name
    if (out / "log.jsonl").exists():
        raise SystemExit(f"{out} 里已有训练记录, 请换一个 --name")
    cfg = OmegaConf.load(src / "config.yaml")
    if cfg.loss.name != "ce":
        raise SystemExit(f"{src}: 损失为 {cfg.loss.name}, ConfTr 需要 softmax 概率, 只支持 CE 模型")
    if args.batch_size < 4:
        raise SystemExit("--batch-size 至少为 4 (一半校准、一半预测)")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    amp_key = str(cfg.train.amp) if args.amp == "config" else args.amp
    amp_dtype = AMP_DTYPES[amp_key] if device.type == "cuda" else None
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype is torch.float16)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    # ---- 数据: 与 CE 训练完全相同的划分
    datasets, info = build_datasets(cfg.data, cfg.labels)
    saved = json.loads((src / "data.json").read_text(encoding="utf-8"))
    if json.loads(json.dumps(info["split_rows"])) != saved["split_rows"]:
        raise SystemExit(f"{src}: 重建的数据划分与训练时的 data.json 不同, 请检查 data/processed 是否被改动")
    ratio = float(cfg.labels.train_ratio) if args.ratio is None else args.ratio
    n_train = len(datasets["train"])
    if not 0 < args.chunk_size <= args.batch_size <= n_train:
        raise SystemExit(f"需要 0 < --chunk-size ({args.chunk_size}) ≤ --batch-size ({args.batch_size}) "
                         f"≤ 训练样本数 ({n_train})")
    gen = torch.Generator().manual_seed(args.seed)
    sampler = ChunkedBatchSampler(n_train, args.batch_size, args.chunk_size, gen)
    workers = dict(num_workers=args.num_workers, pin_memory=cuda, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(datasets["train"], batch_sampler=sampler, **workers)
    eval_loaders = {s: DataLoader(datasets[s], batch_size=args.eval_batch_size, shuffle=False, **workers)
                    for s in ("val", "test")}
    steps_per_epoch = sampler.batches if args.max_steps is None else min(sampler.batches, args.max_steps)

    # ---- 模型: 载入 CE 权重
    model = build_model(cfg, info)
    state = torch.load(src / args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.to(device)
    opt = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    backbone = (OmegaConf.select(cfg, "model.backbone", default="r2d") if cfg.model.encoder == "jstsp"
                else str(cfg.model.encoder))

    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "config.yaml", out / "config.yaml")
    shutil.copy(src / "data.json", out / "data.json")
    conf = {**vars(args), "ratio": ratio, "device_used": str(device), "amp_used": AMP_NAMES[amp_dtype],
            "source": str(src / args.ckpt), "source_epoch": int(state["epoch"]), "n_train": n_train,
            "steps_per_epoch": steps_per_epoch, "chunks_per_batch": sampler.chunks_per_batch,
            "n_params_m": round(n_params, 2), "created": datetime.now().isoformat(timespec="seconds")}
    (out / "config.json").write_text(json.dumps(conf, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"设备 {device}  精度 {AMP_NAMES[amp_dtype]}  参数 {n_params:.1f} M  出发点 {src / args.ckpt} "
          f"(epoch {state['epoch']})  目标 {args.target}  α {args.alpha}")
    print(f"batch {args.batch_size} = {sampler.chunks_per_batch} 块 × 每块最多 {args.chunk_size} 个  "
          f"每 epoch {steps_per_epoch} 步  BatchNorm {args.bn}  学习率 主体 {args.lr_backbone} / 输出层 {args.lr_head}  "
          f"输出 {out}")

    def save(name: str, epoch: int, rec: dict) -> None:
        torch.save({"model": model.state_dict(), "epoch": epoch, "val": rec, "conftr": conf,
                    "config": OmegaConf.to_container(cfg)}, out / name)

    def evaluate_val() -> dict:
        t0 = time.time()
        r = val_metrics(predict(model, eval_loaders["val"], device, amp_dtype), args, ratio)
        return {**r, "val_s": round(time.time() - t0, 1)}

    def make_loss(chunks: list[dict[str, torch.Tensor]]):
        b_star = torch.cat([c["b_star"] for c in chunks])
        quality = torch.cat([c["quality"] for c in chunks])
        tgt = torch.from_numpy(target_mask(quality.numpy(), b_star.numpy(), args.target, ratio)).to(device)
        b_star = b_star.to(device)
        return lambda logits: conftr_loss(logits, tgt, args.alpha, args.temperature, args.dispersion,
                                          args.size_weight, args.kappa, args.min_size, args.ce_weight, b_star,
                                          args.hard_quantile, args.cov_weight)

    log_f = open(out / "log.jsonl", "w", encoding="utf-8")
    rec = {"epoch": 0, **evaluate_val()}
    log_f.write(json.dumps(rec) + "\n")
    log_f.flush()
    first, best = rec, rec
    save("best.pt", 0, rec)
    print(f"epoch   0 (CE 模型)  验证集: 集合 {rec['val_size']:.3f}  覆盖 {rec['val_coverage']:.3f}  "
          f"top1 {rec['val_top1']:.3f}  top3 {rec['val_top3']:.3f}  hit1 {rec['val_hit1']:.3f}")

    skip_run = 0                                                   # 连续被跳过的步数 (跨 epoch 累计)
    for epoch in range(1, args.epochs + 1):
        set_train_mode(model, freeze_bn=args.bn == "frozen")
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        losses, stats, norms, skipped, n_seen, step = [], [], [], 0, 0, 0
        chunks, n_in = [], 0
        for chunk in train_loader:
            chunks.append(chunk)
            n_in += len(chunk["b_star"])
            if n_in < args.batch_size:
                continue
            opt.zero_grad(set_to_none=True)
            try:
                loss, st = cached_backward(model, chunks, make_loss(chunks), device, amp_dtype, scaler)
            except FloatingPointError as e:
                raise SystemExit(f"epoch {epoch} step {step}: {e}, 停止训练") from e
            norm = None
            if args.grad_clip:
                scaler.unscale_(opt)                                # 裁剪前先把梯度缩回真实大小
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < scale:   # fp16 梯度溢出: 这一步被跳过, 放大倍数减半
                skipped += 1
                skip_run += 1
                print(f"  epoch {epoch} 第 {step + 1} 步: fp16 梯度溢出, 跳过; 放大倍数 {scale:g} → "
                      f"{scaler.get_scale():g}")
                if skip_run >= MAX_SKIP_RUN:
                    raise SystemExit(f"连续 {skip_run} 步因 fp16 梯度溢出被跳过 (放大倍数已降到 {scaler.get_scale():g}), "
                                     f"参数没有更新, 停止训练")
            else:
                skip_run = 0
                if norm is not None:
                    norms.append(norm)
            losses.append(loss)
            stats.append(st)
            n_seen += n_in
            chunks, n_in = [], 0
            step += 1
            if step >= steps_per_epoch:
                break
        train_s = time.time() - t0

        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               **{f"train_{k}": float(np.mean([s[k] for s in stats])) for k in stats[0] if k != "replay_diff"},
               "replay_diff": max(s["replay_diff"] for s in stats),
               "grad_norm": float(np.mean(norms)) if norms else None, "steps": step, "skipped_steps": skipped,
               "amp_scale": scaler.get_scale() if scaler.is_enabled() else None,
               "train_s": round(train_s, 1), "samples_per_s": round(n_seen / train_s, 1),
               "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if cuda else None,
               **evaluate_val()}
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        save("last.pt", epoch, rec)
        mark = ""
        if rec["val_size"] < best["val_size"]:
            best, mark = rec, "  *"
            save("best.pt", epoch, rec)
        print(f"epoch {epoch:3d}  loss {rec['train_loss']:.4f}  τ {rec['train_tau']:.4f}  "
              f"软集合 {rec['train_soft_size']:.2f}  两遍差异 {rec['replay_diff']:.1e}  跳过 {skipped}/{step}  "
              f"{rec['samples_per_s']:.0f} 样本/s  显存 {rec['peak_mem_gb']} GB  验证集: 集合 {rec['val_size']:.3f}  "
              f"覆盖 {rec['val_coverage']:.3f}  top1 {rec['val_top1']:.3f}  top3 {rec['val_top3']:.3f}{mark}")
    log_f.close()

    # ---- 用最优 epoch 导出 val / test 的输出 (测试集只在这里用到)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=False)["model"])
    arrays = {}
    for split, loader in eval_loaders.items():
        arrays.update({f"{split}_{k}": v for k, v in predict(model, loader, device, amp_dtype).items()})
    np.savez_compressed(out / "outputs_best.npz", scenarios=np.array(info["scenarios"]), loss_name=np.array("ce"),
                        backbone=np.array(f"{backbone}+conftr_full"), epoch=np.array(int(best["epoch"])),
                        train_ratio=np.array(ratio), quality_kind=np.array(str(cfg.labels.quality)), **arrays)
    summary = {"best_epoch": best["epoch"], "epoch0": first, "best": best,
               "total_min": round((time.time() - t_start) / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n最优 epoch {best['epoch']}  验证集集合 {first['val_size']:.3f} → {best['val_size']:.3f}  "
          f"覆盖 {best['val_coverage']:.3f}  共 {summary['total_min']} 分钟  已保存到 {out}")
    return best


if __name__ == "__main__":
    main()
