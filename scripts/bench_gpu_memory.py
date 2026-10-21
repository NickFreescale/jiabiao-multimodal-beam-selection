"""GPU 显存基准测试 —— 实测《项目框架.md》§8.1 各配置在本机上的峰值显存与吞吐。

所有输入均为随机张量, 形状与 DeepSense 6G 场景 31–34 预处理后一致, 不需要下载数据集。
模型结构按 §5 搭建: 三路图像类模态编码器 (3D ResNet-18 或 2D ResNet) + GPS MLP
+ Transformer 融合 (merged attention) + 64 维波束分数头; 训练损失可选 conformal training 或交叉熵。

用法 (在项目根目录, 激活 .venv 后):
  python scripts/bench_gpu_memory.py                      # 跑全部预设配置
  python scripts/bench_gpu_memory.py --configs L M C1     # 只跑部分预设
  python scripts/bench_gpu_memory.py --configs M --max-batch
                                                          # 搜索 M 配置能容纳的最大 batch
  python scripts/bench_gpu_memory.py --configs custom --backbone r3d18 --batch 48 --precision fp32
                                                          # 自定义配置

输出: 终端 Markdown 表格 + results/gpu_bench_<时间戳>.json
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import pathlib
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import resnet18, resnet34
from torchvision.models.video import r3d_18

# ----------------------------------------------------------------------------- 常量
N_BEAMS = 64            # 64 波束码本
T = 5                   # 历史帧数 (挑战赛 / JSTSP 设定)
IMG_SHAPE = (3, 224, 224)      # 相机: 960x540 缩放后
BEV_SHAPE = (1, 256, 256)      # LiDAR 鸟瞰直方图
RADAR_SHAPE = (2, 256, 256)    # 雷达 range-angle + range-velocity 图
GPS_DIM = 2                    # 相对基站的米制坐标 (x, y)
TOKEN_GRID = 7                 # 每个图像类模态池化到 7x7 = 49 个 token
D_MODEL = 512


# ----------------------------------------------------------------------------- 配置
@dataclasses.dataclass
class BenchConfig:
    name: str
    backbone: str          # 'r3d18' | 'r2d' | 'cached'
    batch: int
    precision: str         # 'bf16' | 'fp32'
    grad_ckpt: bool = False
    loss: str = "conftr"   # 'conftr' | 'ce'
    note: str = ""


PRESETS: dict[str, BenchConfig] = {
    "L": BenchConfig("L", "r2d", 32, "bf16", note="轻量: 2D ResNet-34/18 逐帧 + 时序 Transformer"),
    "M": BenchConfig("M", "r3d18", 32, "bf16", note="主方案: 3x 3D ResNet-18 + Transformer (JSTSP)"),
    "M-fp32": BenchConfig("M-fp32", "r3d18", 32, "fp32", note="主方案 fp32"),
    "C1": BenchConfig("C1", "cached", 256, "fp32", note="conformal training, 冻结 backbone 用缓存特征"),
    "C2": BenchConfig("C2", "r3d18", 128, "bf16", grad_ckpt=True, note="端到端大 batch + gradient checkpointing"),
    "C2-plain": BenchConfig("C2-plain", "r3d18", 128, "bf16", note="端到端大 batch, 无 checkpointing"),
}


# ----------------------------------------------------------------------------- 模型
class R3DEncoder(nn.Module):
    """3D ResNet-18 (JSTSP 2024 backbone) -> 7x7 空间 token 序列."""

    def __init__(self, in_ch: int, d_model: int, grad_ckpt: bool = False):
        super().__init__()
        m = r3d_18(weights=None)
        if in_ch != 3:  # LiDAR BEV / 雷达图 通道数不是 3, 替换 stem 第一层卷积
            m.stem[0] = nn.Conv3d(in_ch, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        self.stem = m.stem
        self.layers = nn.ModuleList([m.layer1, m.layer2, m.layer3, m.layer4])
        self.pool = nn.AdaptiveAvgPool3d((1, TOKEN_GRID, TOKEN_GRID))
        self.proj = nn.Linear(512, d_model)
        self.grad_ckpt = grad_ckpt

    def _run(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_ckpt and self.training:
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T, H, W)
        x = self._run(self.stem, x)
        for layer in self.layers:
            x = self._run(layer, x)
        x = self.pool(x).flatten(2).transpose(1, 2)       # (B, 49, 512)
        return self.proj(x)


class R2DEncoder(nn.Module):
    """逐帧 2D ResNet -> 每帧一个 token (轻量方案)."""

    def __init__(self, in_ch: int, d_model: int, arch: str = "resnet18", grad_ckpt: bool = False):
        super().__init__()
        m = resnet34(weights=None) if arch == "resnet34" else resnet18(weights=None)
        if in_ch != 3:
            m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Identity()
        self.net = m
        self.proj = nn.Linear(512, d_model)
        self.grad_ckpt = grad_ckpt

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T, H, W)
        b, c, t, h, w = x.shape
        x = x.transpose(1, 2).reshape(b * t, c, h, w)
        if self.grad_ckpt and self.training:
            f = checkpoint(self.net, x, use_reentrant=False)
        else:
            f = self.net(x)
        return self.proj(f.view(b, t, -1))                # (B, T, d)


class BeamNet(nn.Module):
    """多模态编码 + Transformer merged attention 融合 + 64 维波束 logits."""

    def __init__(self, backbone: str, d_model: int = D_MODEL, n_layers: int = 4, n_heads: int = 8,
                 grad_ckpt: bool = False):
        super().__init__()
        self.backbone = backbone
        if backbone == "r3d18":
            self.img = R3DEncoder(IMG_SHAPE[0], d_model, grad_ckpt)
            self.bev = R3DEncoder(BEV_SHAPE[0], d_model, grad_ckpt)
            self.rad = R3DEncoder(RADAR_SHAPE[0], d_model, grad_ckpt)
        elif backbone == "r2d":
            self.img = R2DEncoder(IMG_SHAPE[0], d_model, "resnet34", grad_ckpt)
            self.bev = R2DEncoder(BEV_SHAPE[0], d_model, "resnet18", grad_ckpt)
            self.rad = R2DEncoder(RADAR_SHAPE[0], d_model, "resnet18", grad_ckpt)
        elif backbone == "cached":
            self.img = self.bev = self.rad = None   # 输入已是缓存好的 token 特征
        else:
            raise ValueError(f"unknown backbone {backbone}")
        self.gps = nn.Sequential(nn.Linear(GPS_DIM, 128), nn.GELU(), nn.Linear(128, d_model))
        self.mod_emb = nn.Parameter(torch.zeros(4, 1, d_model))  # 模态嵌入
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, N_BEAMS))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.backbone == "cached":
            t_img, t_bev, t_rad = batch["img"], batch["bev"], batch["rad"]
        else:
            t_img, t_bev, t_rad = self.img(batch["img"]), self.bev(batch["bev"]), self.rad(batch["rad"])
        t_gps = self.gps(batch["gps"])
        tokens = torch.cat([t_img + self.mod_emb[0], t_bev + self.mod_emb[1],
                            t_rad + self.mod_emb[2], t_gps + self.mod_emb[3]], dim=1)
        z = self.fusion(tokens).mean(dim=1)
        return self.head(z)                               # (B, 64)


# ----------------------------------------------------------------------------- 损失
def conformal_training_loss(scores: torch.Tensor, good_mask: torch.Tensor, rate_regret: torch.Tensor,
                            alpha: float = 0.1, temp: float = 0.1, kappa: float = 1.0,
                            lam_cov: float = 1.0, lam_reg: float = 0.1) -> torch.Tensor:
    """§5.4 的 learning-to-probe 损失. scores: (B,64) 非一致性分数(越小越好); good_mask: (B,64) A_delta."""
    b = scores.shape[0]
    perm = torch.randperm(b, device=scores.device)
    cal, pred = perm[: b // 2], perm[b // 2:]
    # 批内校准: 每个校准样本中最容易被包含的 good beam 的分数 u_delta
    u = scores[cal].masked_fill(~good_mask[cal], float("inf")).amin(dim=1)
    q_level = min(1.0, (1 - alpha) * (1 + 1 / len(cal)))
    tau = torch.quantile(u, q_level)                      # 可替换为 diffsort 平滑分位数
    # 批内预测: soft 集合
    c = torch.sigmoid((tau - scores[pred]) / temp)        # (B/2, 64)
    size_loss = (c.sum(dim=1) - kappa).clamp_min(0)
    cov_loss = 1 - (c * good_mask[pred]).amax(dim=1)
    reg_loss = (c * rate_regret[pred]).sum(dim=1)
    return torch.log((size_loss + lam_cov * cov_loss + lam_reg * reg_loss).mean() + 1e-8)


# ----------------------------------------------------------------------------- 数据
def make_batch(cfg: BenchConfig, device: torch.device, delta: float = 0.1) -> dict[str, torch.Tensor]:
    """生成一批随机输入 + 模拟的 64 维接收功率 (用于构造 A_delta 与 regret)."""
    b = cfg.batch
    if cfg.backbone == "cached":
        n_tok = TOKEN_GRID * TOKEN_GRID
        img = torch.randn(b, n_tok, D_MODEL, device=device)
        bev = torch.randn(b, n_tok, D_MODEL, device=device)
        rad = torch.randn(b, n_tok, D_MODEL, device=device)
    else:
        img = torch.randn(b, IMG_SHAPE[0], T, *IMG_SHAPE[1:], device=device)
        bev = torch.rand(b, BEV_SHAPE[0], T, *BEV_SHAPE[1:], device=device)
        rad = torch.randn(b, RADAR_SHAPE[0], T, *RADAR_SHAPE[1:], device=device)
    gps = torch.randn(b, T, GPS_DIM, device=device)
    power = torch.rand(b, N_BEAMS, device=device)          # 模拟线性接收功率
    best = power.amax(dim=1, keepdim=True)
    return {
        "img": img, "bev": bev, "rad": rad, "gps": gps,
        "labels": power.argmax(dim=1),
        "good_mask": power >= (1 - delta) * best,          # A_delta (最优波束必在其中)
        "rate_regret": (best - power) / best,              # (R* - R_b) / R*
    }


# ----------------------------------------------------------------------------- 基准
def run_config(cfg: BenchConfig, device: torch.device, iters: int, warmup: int,
               iter_timeout: float = 90.0) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = opt = batch = None
    result: dict = dataclasses.asdict(cfg)
    try:
        model = BeamNet(cfg.backbone, grad_ckpt=cfg.grad_ckpt).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        result["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
        batch = make_batch(cfg, device)                    # 固定一批数据重复使用, 排除数据加载影响
        amp_dtype = torch.bfloat16 if cfg.precision == "bf16" else None

        def step() -> None:
            with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                logits = model(batch)
            logits = logits.float()
            if cfg.loss == "ce":
                loss = F.cross_entropy(logits, batch["labels"])
            else:
                scores = -F.log_softmax(logits, dim=-1)    # 非一致性分数, 越小越好
                loss = conformal_training_loss(scores, batch["good_mask"], batch["rate_regret"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        t_first = time.perf_counter()
        step()                                             # 首次迭代含 cuDNN 算法搜索
        torch.cuda.synchronize(device)
        t_first = time.perf_counter() - t_first
        if t_first > iter_timeout:                         # 显存逼近上限时分配器反复重试, 慢到没有实用价值
            result.update(status="too_slow", first_iter_s=t_first,
                          peak_alloc_gb=torch.cuda.max_memory_allocated(device) / 2**30,
                          peak_reserved_gb=torch.cuda.max_memory_reserved(device) / 2**30,
                          sec_per_iter=None, samples_per_sec=None)
            return result
        for _ in range(max(warmup - 1, 0)):
            step()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            step()
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) / iters
        result.update(
            status="ok",
            peak_alloc_gb=torch.cuda.max_memory_allocated(device) / 2**30,
            peak_reserved_gb=torch.cuda.max_memory_reserved(device) / 2**30,
            sec_per_iter=dt,
            samples_per_sec=cfg.batch / dt,
        )
    except torch.cuda.OutOfMemoryError:
        result.update(status="OOM", peak_alloc_gb=None, peak_reserved_gb=None,
                      sec_per_iter=None, samples_per_sec=None)
    finally:
        model = opt = batch = None
        gc.collect()
        torch.cuda.empty_cache()
    return result


def find_max_batch(cfg: BenchConfig, device: torch.device, cap: int = 2048,
                   iter_timeout: float = 90.0) -> tuple[int, dict | None]:
    """倍增到首次 OOM, 再二分, 返回可容纳的最大 batch 及其结果."""
    lo, best = 0, None
    b = cfg.batch
    while b <= cap:
        r = run_config(dataclasses.replace(cfg, batch=b), device, iters=2, warmup=1, iter_timeout=iter_timeout)
        print(f"  试 batch={b:<5d} -> {r['status']}"
              + (f"  峰值 {r['peak_alloc_gb']:.1f} GB" if r["status"] == "ok" else ""))
        if r["status"] != "ok":
            break
        lo, best, b = b, r, b * 2
    hi = b
    while hi - lo > 1 and hi <= cap:
        mid = (lo + hi) // 2
        r = run_config(dataclasses.replace(cfg, batch=mid), device, iters=2, warmup=1, iter_timeout=iter_timeout)
        print(f"  试 batch={mid:<5d} -> {r['status']}"
              + (f"  峰值 {r['peak_alloc_gb']:.1f} GB" if r["status"] == "ok" else ""))
        if r["status"] == "ok":
            lo, best = mid, r
        else:
            hi = mid
    return lo, best


def fmt_row(r: dict, n_samples: int) -> str:
    if r["status"] != "ok":
        peak = f" (已占 {r['peak_alloc_gb']:.1f} GB)" if r.get("peak_alloc_gb") else ""
        return (f"| {r['name']} | {r['backbone']} | {r['batch']} | {r['precision']} | "
                f"{'是' if r['grad_ckpt'] else '否'} | **{r['status'].upper()}**{peak} | — | — | — |")
    epoch_min = n_samples / r["samples_per_sec"] / 60
    return (f"| {r['name']} | {r['backbone']} | {r['batch']} | {r['precision']} | "
            f"{'是' if r['grad_ckpt'] else '否'} | {r['peak_alloc_gb']:.1f} / {r['peak_reserved_gb']:.1f} | "
            f"{r['params_M']:.0f} M | {r['samples_per_sec']:.0f} | {epoch_min:.1f} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=list(PRESETS), help=f"预设名: {', '.join(PRESETS)}, 或 custom")
    ap.add_argument("--backbone", choices=["r3d18", "r2d", "cached"], default="r3d18", help="custom 配置用")
    ap.add_argument("--batch", type=int, help="覆盖 batch 大小 (对所选全部配置生效)")
    ap.add_argument("--precision", choices=["bf16", "fp32"], help="覆盖精度")
    ap.add_argument("--grad-ckpt", action="store_true", help="custom 配置启用 gradient checkpointing")
    ap.add_argument("--loss", choices=["conftr", "ce"], default="conftr")
    ap.add_argument("--iters", type=int, default=10, help="计时迭代次数")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-batch", action="store_true", help="搜索每个配置可容纳的最大 batch")
    ap.add_argument("--n-samples", type=int, default=15000, help="用于估算 epoch 时间的训练样本数")
    ap.add_argument("--iter-timeout", type=float, default=90.0,
                    help="首次迭代超过该秒数即判定 too_slow (显存逼近上限) 并跳过")
    ap.add_argument("--mem-fraction", type=float, default=0.95,
                    help="PyTorch 可用显存上限比例; 超过即抛 OOM, 避免 Windows 驱动把显存换页到内存导致假死")
    ap.add_argument("--no-cudnn-benchmark", action="store_true")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)            # 重定向到文件时也能实时看到进度

    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA GPU; 请确认安装的是 cu130 wheel: "
                         "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    torch.backends.cudnn.benchmark = not args.no_cudnn_benchmark
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, device)

    print(f"GPU: {props.name}  显存 {props.total_memory / 2**30:.1f} GB  计算能力 {props.major}.{props.minor}"
          f"  (本次可用上限 {args.mem_fraction * props.total_memory / 2**30:.1f} GB)")
    print(f"torch {torch.__version__}  CUDA {torch.version.cuda}  cuDNN {torch.backends.cudnn.version()}")
    print(f"损失: {args.loss}  计时迭代: {args.iters} (+{args.warmup} 预热)\n")

    configs: list[BenchConfig] = []
    for name in args.configs:
        if name == "custom":
            cfg = BenchConfig("custom", args.backbone, args.batch or 32, args.precision or "bf16", args.grad_ckpt)
        elif name in PRESETS:
            cfg = PRESETS[name]
        else:
            raise SystemExit(f"未知配置 {name!r}; 可选: {', '.join(PRESETS)}, custom")
        if args.batch and name != "custom":
            cfg = dataclasses.replace(cfg, batch=args.batch)
        if args.precision and name != "custom":
            cfg = dataclasses.replace(cfg, precision=args.precision)
        configs.append(dataclasses.replace(cfg, loss=args.loss))

    header = ("| 配置 | backbone | batch | 精度 | ckpt | 峰值显存 GB (alloc / reserved) | 参数 | 样本/s | "
              f"每 epoch 分钟 ({args.n_samples} 样本) |\n|---|---|---|---|---|---|---|---|---|")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"gpu_bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    results: list[dict] = []

    def save() -> str:                                     # 每跑完一个配置就落盘, 中途被杀也不丢结果
        table = "\n".join([header] + [fmt_row(r, args.n_samples) for r in results])
        payload = {
            "gpu": props.name, "total_mem_gb": props.total_memory / 2**30,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "loss": args.loss, "iters": args.iters, "n_samples": args.n_samples,
            "results": results, "markdown": table,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return table

    for cfg in configs:
        print(f"=== {cfg.name}: {cfg.note or cfg.backbone}  batch={cfg.batch} {cfg.precision}"
              f"{' +ckpt' if cfg.grad_ckpt else ''} ===")
        if args.max_batch:
            max_b, best = find_max_batch(cfg, device, iter_timeout=args.iter_timeout)
            if best is None:
                print(f"  起始 batch={cfg.batch} 即失败\n")
                results.append({**dataclasses.asdict(cfg), "status": "OOM", "max_batch": 0})
                save()
                continue
            print(f"  -> 最大 batch = {max_b}, 重新计时 ...")
            r = run_config(dataclasses.replace(cfg, batch=max_b), device, args.iters, args.warmup, args.iter_timeout)
            r["max_batch"] = max_b
        else:
            r = run_config(cfg, device, args.iters, args.warmup, args.iter_timeout)
        if r["status"] == "ok":
            print(f"  峰值显存 {r['peak_alloc_gb']:.2f} GB (allocated) / {r['peak_reserved_gb']:.2f} GB (reserved)"
                  f"  {r['sec_per_iter'] * 1000:.0f} ms/iter  {r['samples_per_sec']:.0f} 样本/s"
                  f"  参数 {r['params_M']:.1f} M\n")
        elif r["status"] == "too_slow":
            print(f"  首次迭代耗时 {r['first_iter_s']:.0f} s (> {args.iter_timeout:.0f} s), 判定显存逼近上限, 跳过\n")
        else:
            print("  OOM\n")
        results.append(r)
        save()

    print(save())
    print(f"\n结果已保存: {out}")


if __name__ == "__main__":
    main()
