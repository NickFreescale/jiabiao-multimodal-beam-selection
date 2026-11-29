"""对 train_conftr_head 做小规模网格搜索, 按验证集上的平均集合大小排序 (测试集不参与任何选择).

用法 (项目根目录; 目录里要有 features_best.npz 和 head_best.pt):
  python -m src.conformal.sweep_conftr_head runs/79398_all-ce --prefix sweep1
  python -m src.conformal.sweep_conftr_head runs/79398_all-ce --prefix sweep_best --target best
默认网格 (3 × 2 × 2 = 12 组):
  --objectives 0:1 1:0.1 1:1   每项为 "覆盖项权重:集合大小权重"; 0:1 即论文式 (3) 的基本版 (只惩罚集合大小)
  --lrs 1e-4 3e-5
  --ce-weights 0 0.1
所有组共用的参数: --target good (best = 集合里有最优波束) --alpha 0.05 --batch-size 1000 --epochs 30 --temperature 0.02 --dispersion 0.01
                  --val-trials 50 --seed 0 (可修改)
输出:
  runs/conftr/<prefix>_c<覆盖权重>_l<λ>_lr<学习率>_ce<交叉熵权重>/   每组一个目录, 内容同 train_conftr_head
                                                                (屏幕输出另存为 stdout.txt)
  runs/conftr/<prefix>_summary.json                              所有组按验证集平均集合大小从小到大排序
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import pathlib
import sys
from datetime import datetime

from src.conformal.posthoc import TARGETS
from src.conformal.train_conftr_head import main as train_main


def _objective(s: str) -> tuple[float, float]:
    cov, size = s.split(":")
    return float(cov), float(size)


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="含 features_best.npz 和 head_best.pt 的目录")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out-dir", default="runs/conftr")
    ap.add_argument("--objectives", nargs="+", type=_objective, default=[(0.0, 1.0), (1.0, 0.1), (1.0, 1.0)])
    ap.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 3e-5])
    ap.add_argument("--ce-weights", nargs="+", type=float, default=[0.0, 0.1])
    ap.add_argument("--target", default="good", choices=TARGETS)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.02)
    ap.add_argument("--dispersion", type=float, default=0.01)
    ap.add_argument("--val-trials", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True, errors="replace")

    out_dir = pathlib.Path(args.out_dir)
    grid = list(itertools.product(args.objectives, args.lrs, args.ce_weights))
    rows, baseline = [], None
    print(f"共 {len(grid)} 组, 每组 {args.epochs} 个 epoch, batch {args.batch_size}, 目标 {args.target}, α = {args.alpha}")
    for i, ((cov, size), lr, ce) in enumerate(grid, 1):
        name = f"{args.prefix}_c{cov:g}_l{size:g}_lr{lr:g}_ce{ce:g}"
        argv_run = [args.run, "--name", name, "--out-dir", str(out_dir), "--target", args.target,
                    "--alpha", str(args.alpha),
                    "--batch-size", str(args.batch_size), "--epochs", str(args.epochs),
                    "--temperature", str(args.temperature), "--dispersion", str(args.dispersion),
                    "--cov-weight", str(cov), "--size-weight", str(size), "--lr", str(lr), "--ce-weight", str(ce),
                    "--val-trials", str(args.val_trials), "--seed", str(args.seed)]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            best = train_main(argv_run)
        (out_dir / name / "stdout.txt").write_text(buf.getvalue(), encoding="utf-8")
        first = json.loads((out_dir / name / "log.jsonl").read_text(encoding="utf-8").splitlines()[0])
        baseline = first["val_size"]
        row = {"name": name, "target": args.target, "cov_weight": cov, "size_weight": size, "lr": lr, "ce_weight": ce,
               "best_epoch": best["epoch"], "val_size": best["val_size"], "val_coverage": best["val_coverage"],
               "val_top1": best["val_top1"], "val_hit1": best["val_hit1"]}
        rows.append(row)
        print(f"[{i:2d}/{len(grid)}] {name:<38} 最优 epoch {row['best_epoch']:2d}  验证集平均集合 {row['val_size']:.3f}  "
              f"覆盖 {row['val_coverage']:.3f}  top1 {row['val_top1']:.3f}")

    rows.sort(key=lambda r: r["val_size"])
    print(f"\n按验证集平均集合大小排序 (初始 head = {baseline:.3f}; 最优 epoch 为 0 表示训练没有带来改进):")
    for r in rows:
        diff = (r["val_size"] - baseline) / baseline
        print(f"  {r['name']:<38} {r['val_size']:.3f} ({diff:+.1%})  epoch {r['best_epoch']:2d}  "
              f"覆盖 {r['val_coverage']:.3f}  top1 {r['val_top1']:.3f}  hit1 {r['val_hit1']:.3f}")
    summary = {"created": datetime.now().isoformat(timespec="seconds"), "args": {**vars(args),
               "objectives": [list(o) for o in args.objectives]}, "baseline_val_size": baseline, "results": rows}
    path = out_dir / f"{args.prefix}_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总已保存到 {path}")
    return rows


if __name__ == "__main__":
    main()
