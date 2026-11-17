"""阶段一模型: 各模态编码器 -> Transformer 融合 (merged attention) -> 64 维输出.

结构与 scripts/bench_gpu_memory.py 一致, 便于沿用其显存测试结果:
  r3d18: 每个图像类模态一个 3D ResNet-18 (JSTSP 2024), 输出 token_grid x token_grid 个空间 token;
  r2d:   逐帧 2D ResNet (相机 ResNet-34, LiDAR / 雷达 ResNet-18), 每帧一个 token。
GPS (按 JSTSP 只有前 gps_frames 帧, 已在数据集中归一化) 逐帧经 MLP 得到 token。
所有 token 加上模态嵌入与位置嵌入后拼接, 送入 Transformer,
平均池化后由 Linear(d, 64) 输出; 三种损失共用这一结构, 输出含义见 src/train/losses.py。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34
from torchvision.models.video import R3D_18_Weights, r3d_18

N_BEAMS = 64
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)


# ----------------------------------------------------------------------------- 编码器
class R3DEncoder(nn.Module):
    """3D ResNet-18 -> token_grid x token_grid 个空间 token."""

    def __init__(self, in_ch: int, d_model: int, token_grid: int, pretrained: bool = False,
                 grad_ckpt: bool = False):
        super().__init__()
        m = r3d_18(weights=R3D_18_Weights.DEFAULT if pretrained and in_ch == 3 else None)
        if in_ch != 3:  # LiDAR BEV / 雷达图 通道数不是 3, 替换 stem 第一层卷积
            m.stem[0] = nn.Conv3d(in_ch, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        self.stem = m.stem
        self.layers = nn.ModuleList([m.layer1, m.layer2, m.layer3, m.layer4])
        self.pool = nn.AdaptiveAvgPool3d((1, token_grid, token_grid))
        self.proj = nn.Linear(512, d_model)
        self.grad_ckpt = grad_ckpt
        self.n_tokens = token_grid * token_grid

    def _run(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_ckpt and self.training:
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T, H, W)
        x = self._run(self.stem, x)
        for layer in self.layers:
            x = self._run(layer, x)
        x = self.pool(x).flatten(2).transpose(1, 2)       # (B, g*g, 512)
        return self.proj(x)


class R2DEncoder(nn.Module):
    """逐帧 2D ResNet -> 每帧一个 token."""

    def __init__(self, in_ch: int, d_model: int, frames: int, arch: str = "resnet18", pretrained: bool = False,
                 grad_ckpt: bool = False):
        super().__init__()
        use_weights = pretrained and in_ch == 3
        if arch == "resnet34":
            m = resnet34(weights=ResNet34_Weights.DEFAULT if use_weights else None)
        else:
            m = resnet18(weights=ResNet18_Weights.DEFAULT if use_weights else None)
        if in_ch != 3:
            m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Identity()
        self.net = m
        self.proj = nn.Linear(512, d_model)
        self.grad_ckpt = grad_ckpt
        self.n_tokens = frames

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T, H, W)
        b, c, t, h, w = x.shape
        x = x.transpose(1, 2).reshape(b * t, c, h, w)
        if self.grad_ckpt and self.training:
            f = checkpoint(self.net, x, use_reentrant=False)
        else:
            f = self.net(x)
        return self.proj(f.view(b, t, -1))                # (B, T, d)


class GPSEncoder(nn.Module):
    """逐帧 2 维坐标 -> 每帧一个 token."""

    def __init__(self, d_model: int, gps_frames: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, d_model))
        self.n_tokens = gps_frames

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, 2)
        return self.net(x)


# ----------------------------------------------------------------------------- 主模型
class BeamNet(nn.Module):
    def __init__(self, modalities: list[str], in_channels: dict[str, int], frames: int, encoder: str = "r3d18",
                 d_model: int = 512, n_layers: int = 4, n_heads: int = 8, dropout: float = 0.1,
                 token_grid: int = 7, pretrained: bool = False, grad_ckpt: bool = False, gps_frames: int = 2):
        super().__init__()
        self.modalities = list(modalities)
        self.encoder = encoder
        self.camera_norm = "kinetics" if encoder == "r3d18" and pretrained else "imagenet"
        mean, std = (KINETICS_MEAN, KINETICS_STD) if self.camera_norm == "kinetics" else (IMAGENET_MEAN, IMAGENET_STD)
        self.register_buffer("cam_mean", torch.tensor(mean).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("cam_std", torch.tensor(std).view(1, 3, 1, 1, 1), persistent=False)

        self.encoders = nn.ModuleDict()
        for m in self.modalities:
            if m == "gps":
                self.encoders[m] = GPSEncoder(d_model, gps_frames)
            elif encoder == "r3d18":
                self.encoders[m] = R3DEncoder(in_channels[m], d_model, token_grid, pretrained, grad_ckpt)
            elif encoder == "r2d":
                arch = "resnet34" if m == "camera" else "resnet18"
                self.encoders[m] = R2DEncoder(in_channels[m], d_model, frames, arch, pretrained, grad_ckpt)
            else:
                raise ValueError(f"未知 encoder {encoder!r}; 可选: r3d18, r2d")
        self.mod_emb = nn.ParameterDict({m: nn.Parameter(torch.zeros(1, 1, d_model)) for m in self.modalities})
        self.pos_emb = nn.ParameterDict({
            m: nn.Parameter(torch.randn(1, self.encoders[m].n_tokens, d_model) * 0.02) for m in self.modalities
        })
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, N_BEAMS))

    def _prepare(self, m: str, x: torch.Tensor) -> torch.Tensor:
        """数据集给出的 (B, T, C, H, W) / (B, gps_frames, 2) -> 编码器输入, 并做归一化."""
        if m == "gps":
            return x.float()                              # 已由 src.data.gps 归一化
        x = x.transpose(1, 2).float()                     # (B, C, T, H, W)
        if m == "camera":
            x = (x / 255.0 - self.cam_mean) / self.cam_std
        return x

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = [self.encoders[m](self._prepare(m, batch[m])) + self.mod_emb[m] + self.pos_emb[m]
                  for m in self.modalities]
        z = self.fusion(torch.cat(tokens, dim=1)).mean(dim=1)
        return self.head(z)                               # (B, 64)
