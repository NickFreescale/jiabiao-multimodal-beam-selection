"""只训练输出 MLP 的 conformal training (ConfTr). 主体网络冻结, 输入为 src/eval/export_features.py 导出的特征,
因此 batch 可以很大 (论文多数数据集选 100 或 500), 在 CPU 上就能训练.

用法 (项目根目录; 目录里要有 features_best.npz 和 head_best.pt):
  python -m src.conformal.train_conftr_head runs/79398_all-ce --name a05_lam001
主要参数 (默认值见 --help):
  --target good         训练目标: good = 集合里至少有一个好波束 (默认); best = 集合里有最优波束 b*
                        挑选 epoch 时验证集上的 conformal 也用同一个目标
  --alpha 0.05          训练时模拟的 conformal 失败率 (目标覆盖率 1−α)
  --batch-size 500      每个 batch 一半校准、一半预测
  --epochs 30  --lr 5e-4  --weight-decay 0  --seed 0
  --temperature 0.02    soft_sets 的温度 T (概率单位)
  --dispersion 0.01     平滑排序的 dispersion (概率单位)
  --size-weight 0.01    集合大小损失的权重 λ
  --cov-weight 1        覆盖项 (集合里没有好波束) 的权重; 0 = 论文式 (3) 的基本版, 只惩罚集合大小
  --kappa 1             不惩罚的集合大小
  --ce-weight 0         额外加交叉熵的权重 (0 = 论文的纯 ConfTr)
  --min-size 1          至少试探的波束数, 训练和挑选模型时都使用
  --hard-quantile       校准用普通排序 (只在最高分附近有梯度), 默认用平滑排序

输出 runs/conftr/<name>/:
  config.json        全部参数和来源
  log.jsonl          每个 epoch 一行 (epoch 0 = 未训练的初始 head): 训练损失、验证集上硬 conformal 的平均集合大小 /
                     覆盖率、验证集 top-1 与 hit1@ratio
  head.pt            验证集平均集合大小最小的 epoch 的 head 权重
  outputs_best.npz   该 head 在 val / test 上的输出, 格式与 src/eval/export_outputs.py 相同,
                     可直接用 python -m src.conformal.run_posthoc runs/conftr/<name> 评估
挑选模型只用验证集: 每个 epoch 在验证集上按场景分层对半分, 一半校准、一半预测 (thr, 同样的 α 和 min-size),
重复 --val-trials 次取平均集合大小。测试集只在最后导出, 不参与任何选择。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

from src.conformal.conftr import conftr_loss
from src.conformal.posthoc import (TARGETS, beam_costs, calibrate, good_mask, prediction_sets, set_metrics,
                                   split_trials, target_mask)


def build_head(state: dict[str, torch.Tensor]) -> nn.Sequential:
    """按 state_dict 的形状重建输出 MLP (与 JSTSPNet.head 相同: Linear-ReLU-Linear-ReLU-Linear)."""
    dims = [state["0.weight"].shape[1], state["0.weight"].shape[0], state["2.weight"].shape[0],
            state["4.weight"].shape[0]]
    head = nn.Sequential(nn.Linear(dims[0], dims[1]), nn.ReLU(), nn.Linear(dims[1], dims[2]), nn.ReLU(),
                         nn.Linear(dims[2], dims[3]))
    head.load_state_dict(state)
    return head


def load_features(run: pathlib.Path) -> dict:
    with np.load(run / "features_best.npz") as z:
        d = {k: z[k] for k in z.files}
    d["scenarios"] = [str(s) for s in d["scenarios"]]
    for k in ("loss_name", "backbone", "quality_kind"):
        d[k] = str(d[k])
    d["train_ratio"] = float(d["train_ratio"])
    return d


@torch.no_grad()
def head_logits(head: nn.Module, feats: np.ndarray) -> np.ndarray:
    head.eval()
    return head(torch.from_numpy(feats)).numpy()


def val_conformal(logits: np.ndarray, quality: np.ndarray, b_star: np.ndarray, scenario: np.ndarray, alpha: float,
                  ratio: float, min_size: int, trials: int, seed: int, target: str = "good") -> dict[str, float]:
    """验证集上的硬 conformal (thr): 按场景分层对半分, 重复 trials 次, 返回平均集合大小、覆盖率等.

    target 决定校准和覆盖率按哪种目标算: good = 集合里有好波束, best = 集合里有最优波束。
    """
    costs = beam_costs(logits, "ce", "thr")
    tgt = target_mask(quality, b_star, target, ratio)
    sizes, covs = [], []
    for cal, ev in split_trials(len(logits), trials, 0.5, seed, groups=scenario):
        sets = prediction_sets(costs[ev], calibrate(costs[cal], tgt[cal], alpha, min_size), min_size)
        m = set_metrics(sets, quality[ev], b_star[ev], ratio)
        sizes.append(m["size_mean"])
        covs.append(m["coverage_good" if target == "good" else "coverage_best"])
    good = good_mask(quality, ratio)
    top1 = logits.argmax(axis=1)
    return {"val_size": float(np.mean(sizes)), "val_coverage": float(np.mean(covs)),
            "val_top1": float((top1 == b_star).mean()), "val_hit1": float(good[np.arange(len(top1)), top1].mean())}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="含 features_best.npz 和 head_best.pt 的目录, 如 runs/79398_all-ce")
    ap.add_argument("--name", required=True, help="输出子目录名, 保存在 --out-dir 下")
    ap.add_argument("--out-dir", default="runs/conftr")
    ap.add_argument("--target", default="good", choices=TARGETS,
                    help="good = 集合里至少有一个好波束; best = 集合里有最优波束 b*")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=0.02)
    ap.add_argument("--dispersion", type=float, default=0.01)
    ap.add_argument("--size-weight", type=float, default=0.01)
    ap.add_argument("--cov-weight", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--min-size", type=int, default=1)
    ap.add_argument("--ratio", type=float, default=None, help="好波束门槛, 默认取训练时的 train_ratio")
    ap.add_argument("--hard-quantile", action="store_true")
    ap.add_argument("--val-trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):                     # 被 sweep 重定向到内存时没有 reconfigure
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    torch.manual_seed(args.seed)

    src = pathlib.Path(args.run)
    d = load_features(src)
    ratio = d["train_ratio"] if args.ratio is None else args.ratio
    head = build_head(torch.load(src / "head_best.pt", map_location="cpu", weights_only=True))
    x_train = torch.from_numpy(d["train_features"])
    tgt_train = torch.from_numpy(target_mask(d["train_quality"], d["train_b_star"], args.target, ratio))
    b_train = torch.from_numpy(d["train_b_star"])
    n = len(x_train)
    if args.batch_size > n:
        raise SystemExit(f"batch-size {args.batch_size} 大于训练样本数 {n}")

    out = pathlib.Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(args), "ratio": ratio, "source_backbone": d["backbone"], "source_loss": d["loss_name"],
           "source_epoch": int(d["epoch"]), "n_train": n, "created": datetime.now().isoformat(timespec="seconds")}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    def evaluate_val() -> dict[str, float]:
        return val_conformal(head_logits(head, d["val_features"]), d["val_quality"], d["val_b_star"],
                             d["val_scenario"], args.alpha, ratio, args.min_size, args.val_trials, args.seed,
                             args.target)

    opt = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    gen = torch.Generator().manual_seed(args.seed)
    log_f = open(out / "log.jsonl", "w", encoding="utf-8")
    rec = {"epoch": 0, "train_loss": None, **evaluate_val()}
    best, best_state = rec, {k: v.clone() for k, v in head.state_dict().items()}
    print(f"目标 {args.target}  α {args.alpha}  (验证集覆盖率按同一目标计算)")
    print(f"epoch   0 (初始 head)  验证集: 平均集合 {rec['val_size']:.3f}  覆盖 {rec['val_coverage']:.3f}  "
          f"top1 {rec['val_top1']:.3f}  hit1 {rec['val_hit1']:.3f}")
    log_f.write(json.dumps(rec) + "\n")
    for epoch in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(n, generator=gen)
        losses, stats = [], []
        for i in range(0, n - args.batch_size + 1, args.batch_size):           # 最后不满一个 batch 的丢弃
            idx = perm[i:i + args.batch_size]
            loss, st = conftr_loss(head(x_train[idx]), tgt_train[idx], args.alpha, args.temperature,
                                   args.dispersion, args.size_weight, args.kappa, args.min_size, args.ce_weight,
                                   b_train[idx], args.hard_quantile, args.cov_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            stats.append(st)
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               **{f"train_{k}": float(np.mean([s[k] for s in stats])) for k in stats[0]}, **evaluate_val()}
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        mark = ""
        if rec["val_size"] < best["val_size"]:
            best, best_state, mark = rec, {k: v.clone() for k, v in head.state_dict().items()}, "  *"
        print(f"epoch {epoch:3d}  loss {rec['train_loss']:.4f}  τ {rec['train_tau']:.4f}  "
              f"软集合 {rec['train_soft_size']:.2f}  验证集: 平均集合 {rec['val_size']:.3f}  "
              f"覆盖 {rec['val_coverage']:.3f}  top1 {rec['val_top1']:.3f}  hit1 {rec['val_hit1']:.3f}{mark}")
    log_f.close()

    head.load_state_dict(best_state)
    torch.save(best_state, out / "head.pt")
    arrays = {}
    for split in ("val", "test"):
        arrays[f"{split}_logits"] = head_logits(head, d[f"{split}_features"]).astype(np.float32)
        for k in ("quality", "b_star", "scenario", "row"):
            arrays[f"{split}_{k}"] = d[f"{split}_{k}"]
    np.savez_compressed(out / "outputs_best.npz", scenarios=np.array(d["scenarios"]), loss_name=np.array("ce"),
                        backbone=np.array(f"{d['backbone']}+conftr_head"), epoch=np.array(int(best["epoch"])),
                        train_ratio=np.array(ratio), quality_kind=np.array(d["quality_kind"]), **arrays)
    print(f"\n最优 epoch {best['epoch']}  验证集平均集合 {best['val_size']:.3f} (初始 head 见 epoch 0)  已保存到 {out}")
    return best


if __name__ == "__main__":
    main()
