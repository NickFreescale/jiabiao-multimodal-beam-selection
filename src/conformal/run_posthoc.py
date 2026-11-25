"""在导出的模型输出 (outputs_best.npz) 上跑 post-hoc conformal, 比较不同模型 / 方法 / α 的覆盖率与集合大小.

用法 (项目根目录; 笔记本上即可, 不需要 GPU, 也不训练):
  python -m src.conformal.run_posthoc runs/79398_all-ce runs/79399_all-bce-auto runs/79400_all-bce-nowt
  python -m src.conformal.run_posthoc runs/79398_all-ce --group scenario          # 每个场景各自校准
可选参数:
  --alphas 0.1 0.05 0.02 0.01   允许失败的比例 α, 覆盖率目标为 1−α
  --methods topk topk_rand thr aps   构造集合的方法, 见 src/conformal/posthoc.py
                                (topk_rand 每次用 --seed 派生的随机数, 结果可复现)
  --target good                 good: 集合里至少有一个好波束 (默认); best: 集合里有最优波束
  --ratio 0.9                   好波束的门槛 R_b ≥ ratio · R* (默认取训练时的 train_ratio)
  --min-size 1                  每个样本至少试探的波束数 (默认 1: 分数最高的波束总是试探; 0 = 教科书版本, 可能为空集)
  --group none                  none: 所有场景共用一个阈值, 只保证总体覆盖率 (默认);
                                scenario: 每个场景各自校准 (Mondrian), 每个场景的覆盖率都 ≥ 1−α
  --calib split                 split: 把测试集按场景分层随机对半分, 一半校准、一半评估, 重复 --trials 次 (默认);
                                val:   用验证集校准、整个测试集评估 (验证集曾用来挑 epoch, 只作参照)
  --trials 200  --calib-frac 0.5  --seed 0
  --out runs/conformal/posthoc_split_good_none_min1.json   (默认按 calib / target / group / min-size 命名)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from datetime import datetime

import numpy as np

from src.conformal.posthoc import (METHODS, TARGETS, beam_costs, calibrate, calibrate_by_group, group_thresholds,
                                   prediction_sets, set_metrics, split_trials, target_mask)

SUMMARY_KEYS = ("coverage_good", "coverage_best", "size_mean", "size_median", "size_p90", "size_max", "empty",
                "rate_ratio")
GROUPS = ("none", "scenario")


def load_outputs(run: pathlib.Path) -> dict:
    with np.load(run / "outputs_best.npz") as z:
        d = {k: z[k] for k in z.files}
    d["scenarios"] = [str(s) for s in d["scenarios"]]
    for k in ("loss_name", "backbone", "quality_kind"):
        d[k] = str(d[k])
    d["train_ratio"] = float(d["train_ratio"])
    d["name"] = run.name
    return d


def _subset(d: dict, split: str, idx: np.ndarray | None = None) -> dict:
    keys = ("logits", "quality", "b_star", "scenario")
    if idx is None:
        return {k: d[f"{split}_{k}"] for k in keys}
    return {k: d[f"{split}_{k}"][idx] for k in keys}


def _agg(recs: list[dict], keys) -> dict:
    return {k: {"mean": float(np.mean([r[k] for r in recs])), "std": float(np.std([r[k] for r in recs]))}
            for k in keys}


def evaluate(d: dict, method: str, target: str, alpha: float, ratio: float, calib: str, trials: int,
             calib_frac: float, seed: int, group: str = "none", min_size: int = 1) -> dict:
    """重复校准 / 评估, 返回各指标在所有次数上的均值与标准差, 以及逐场景的均值; q 记录各次的中位数."""
    if calib == "val":
        pairs = [(_subset(d, "val"), _subset(d, "test"))]
    else:
        n = len(d["test_b_star"])
        pairs = [(_subset(d, "test", c), _subset(d, "test", e))
                 for c, e in split_trials(n, trials, calib_frac, seed, groups=d["test_scenario"])]

    records, qs = [], []
    per_scen: dict[str, list[dict]] = {s: [] for s in d["scenarios"]}
    rng = np.random.default_rng([seed, 1])                    # topk_rand 的随机数; 与数据划分的随机数分开
    for cal, ev in pairs:
        costs_cal = beam_costs(cal["logits"], d["loss_name"], method, rng)
        tgt_cal = target_mask(cal["quality"], cal["b_star"], target, ratio)
        costs_ev = beam_costs(ev["logits"], d["loss_name"], method, rng)
        if group == "scenario":
            q_by = calibrate_by_group(costs_cal, tgt_cal, cal["scenario"], alpha, min_size)
            q_ev = group_thresholds(ev["scenario"], q_by)
            qs.append({d["scenarios"][g]: q for g, q in q_by.items()})
        else:
            q_ev = calibrate(costs_cal, tgt_cal, alpha, min_size)
            qs.append({"all": q_ev})
        sets = prediction_sets(costs_ev, q_ev, min_size)
        records.append(set_metrics(sets, ev["quality"], ev["b_star"], ratio))
        for k, s in enumerate(d["scenarios"]):
            m = ev["scenario"] == k
            if m.any():
                per_scen[s].append(set_metrics(sets[m], ev["quality"][m], ev["b_star"][m], ratio))

    q_median = {key: float(np.median([q[key] for q in qs if key in q])) for key in qs[0]}
    return {
        "run": d["name"], "loss": d["loss_name"], "backbone": d["backbone"], "method": method, "target": target,
        "alpha": alpha, "ratio": ratio, "calib": calib, "group": group, "min_size": min_size,
        "n_trials": len(pairs), "n_calib": int(len(pairs[0][0]["b_star"])), "n_eval": int(len(pairs[0][1]["b_star"])),
        "q_median": q_median,
        "overall": _agg(records, SUMMARY_KEYS),
        "per_scenario": {s: _agg(r, SUMMARY_KEYS) for s, r in per_scen.items() if r},
    }


def _fmt(x: dict, key: str, digits: int = 3, std: bool = False) -> str:
    v = x[key]["mean"]
    return f"{v:.{digits}f}±{x[key]['std']:.{digits}f}" if std else f"{v:.{digits}f}"


def print_report(results: list[dict]) -> None:
    by_run: dict[str, list[dict]] = {}
    for r in results:
        by_run.setdefault(r["run"], []).append(r)
    for run, rs in by_run.items():
        r0 = rs[0]
        cov = "coverage_good" if r0["target"] == "good" else "coverage_best"
        target_txt = f"集合里有好波束 (R ≥ {r0['ratio']} R*)" if r0["target"] == "good" else "集合里有最优波束"
        calib_txt = (f"测试集按场景分层对半分 × {r0['n_trials']} 次" if r0["calib"] == "split" else "验证集校准、测试集评估")
        group_txt = "每个场景各自校准" if r0["group"] == "scenario" else "所有场景共用一个阈值"
        print(f"\n== {run}  ({r0['loss'].upper()}, {r0['backbone']})   目标: {target_txt}\n"
              f"   {calib_txt} (校准 {r0['n_calib']} / 评估 {r0['n_eval']})   {group_txt}   至少试探 {r0['min_size']} 个波束")
        print(f"  {'α':>5} {'方法':<7} {'覆盖率':>13} {'目标':>5} {'集合大小':>11} {'中位':>5} {'P90':>5} "
              f"{'最大':>4} {'空集':>6} {'速率比':>6}")
        for r in rs:
            o = r["overall"]
            print(f"  {r['alpha']:>5.2f} {r['method']:<9} {_fmt(o, cov, std=True):>13} {1 - r['alpha']:>5.2f} "
                  f"{_fmt(o, 'size_mean', 2, std=True):>11} {o['size_median']['mean']:>5.1f} "
                  f"{o['size_p90']['mean']:>5.1f} {o['size_max']['mean']:>4.0f} {o['empty']['mean']:>6.3f} "
                  f"{o['rate_ratio']['mean']:>6.3f}")
        scen = list(r0["per_scenario"])
        print(f"  分场景 (覆盖率 / 平均集合大小):  " + "  ".join(f"{s:>16}" for s in scen))
        for r in rs:
            cells = [f"{r['per_scenario'][s][cov]['mean']:.3f} / {r['per_scenario'][s]['size_mean']['mean']:5.2f}"
                     for s in scen]
            print(f"  {r['alpha']:>5.2f} {r['method']:<9}{'':>19}" + "  ".join(f"{c:>16}" for c in cells))


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="含 outputs_best.npz 的训练输出目录")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.05, 0.02, 0.01])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--target", default="good", choices=TARGETS)
    ap.add_argument("--ratio", type=float, default=None, help="默认取训练时的 train_ratio")
    ap.add_argument("--min-size", type=int, default=1, help="每个样本至少试探的波束数 (0 = 允许空集合)")
    ap.add_argument("--group", default="none", choices=GROUPS)
    ap.add_argument("--calib", default="split", choices=["split", "val"])
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--calib-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True, errors="replace")

    results = []
    for run in args.runs:
        d = load_outputs(pathlib.Path(run))
        ratio = d["train_ratio"] if args.ratio is None else args.ratio
        for alpha in args.alphas:
            for method in args.methods:
                results.append(evaluate(d, method, args.target, alpha, ratio, args.calib, args.trials,
                                        args.calib_frac, args.seed, args.group, args.min_size))
    print_report(results)

    name = f"posthoc_{args.calib}_{args.target}_{args.group}_min{args.min_size}.json"
    out = pathlib.Path(args.out or f"runs/conformal/{name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"created": datetime.now().isoformat(timespec="seconds"), "args": vars(args), "results": results}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存到 {out}")
    return results


if __name__ == "__main__":
    main()
