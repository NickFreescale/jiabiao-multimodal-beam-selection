"""JSTSP 2024 (Cui et al.) 多模态融合网络的复现 (model.encoder = jstsp).

依据论文 §V-B 至 §V-E、图 6–8 和表 IV。正文 / 图与表 IV 的参数量有出入时以表 IV 为准:
表 IV 的数字来自作者的实际代码, 与下面的实现逐项吻合 (见 tests/test_jstsp_net.py)。

  图像类模态 (相机 3 通道, 雷达 1 通道, LiDAR 1 通道) 各一个 2D ResNet-18, 5 帧逐帧处理, 时间维始终为 5:
    编码          conv 7×7 /2 + max-pool 3×3 /2           256×256 → 64×5×64×64
    特征提取 1     layer1 + layer2                         → 128×5×32×32
    融合 1        merged-attention, C = 128               结果上采样后加回各分支
    特征提取 2     layer3 + layer4                         → 512×5×8×8
    融合 2        merged-attention, C = 512               结果加回各分支
  GPS (2 帧): MLP 2→64→128 参与融合 1; MLP 128→256→512 参与融合 2
  输出: 每种图像模态空间平均得到 5 个 token, 加 2 个 GPS token, 共 17×512, 求和后经 MLP 512→256→128→64

merged-attention 即 TransFuser [46] 的 GPT 模块: 各模态特征自适应池化到 8×8, 与 GPS token 拼成
3×5×8×8 + 2 = 962 个 token, 加可学习的位置嵌入, 经 8 层 Transformer (前馈宽度 4C, ReLU) 和 LayerNorm。

表 IV 参数量: 相机分支 11,176,512, 雷达 / LiDAR 分支各 11,170,240, 融合 1 1,709,568,
融合 2 25,712,640, GPS 173,120, 最后的 MLP 172,480, 合计 61,284,800 (论文写 61,287,936, 差 3,136)。
论文未给出的: 注意力头数 (按 TransFuser 取 4)、dropout (按 TransFuser 取 0.1)。
正文与图 6 写的是拼接 (通道变为 256 / 1024), 与表 IV 不符; fuse="concat" 可切换为这种写法。

3D 版本 (backbone="r3d", 对照实验用; 默认仍是上面的 2D 版本 backbone="r2d"):
  正文写的是 3D ResNet-18, 与表 IV 的参数量不符。为检验 "作者实际用的是 3D" 这一可能, 可把每种图像模态的
  2D ResNet-18 换成 torchvision 的 3D ResNet-18 (r3d_18), 融合模块、GPS 分支和输出 MLP 的结构不变:
    编码          conv 3×7×7 /(1,2,2), 无 max-pool          256×256 → 64×5×128×128
    特征提取 1     layer1 + layer2 (时间、空间步长都为 2)     → 128×3×64×64
    融合 1        token 数 3 × 3 × 8×8 + 2 = 578
    特征提取 2     layer3 + layer4                         → 512×1×16×16
    融合 2        token 数 3 × 1 × 8×8 + 2 = 194
  输出: 每种模态在空间上平均后剩 1 个 token, 加 2 个 GPS token, 共 5×512 求和后经同样的 MLP。
  每个分支 33,166,272 个参数 (1 通道输入为 33,147,456), 全模型约 1.27 亿, 约为 2D 版本的 2 倍。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.video import R3D_18_Weights, r3d_18

from src.models.beam_net import IMAGENET_MEAN, IMAGENET_STD

N_BEAMS = 64
ANCHORS = 8                                        # 融合前把特征图自适应池化到 8×8
FUSE_MODES = ("add", "concat")
BACKBONES = ("r2d", "r3d")                         # r2d: 逐帧 2D ResNet-18 (与表 IV 一致, 默认); r3d: 3D ResNet-18


def _down(t: int) -> int:
    """时间维经过一次 kernel 3 / stride 2 / padding 1 的 3D 卷积 (或 1×1×1 stride 2 的捷径) 后的长度."""
    return (t - 1) // 2 + 1


# ----------------------------------------------------------------------------- merged-attention (TransFuser GPT)
class SelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        if n_embd % n_head:
            raise ValueError(f"n_embd={n_embd} 不能被 n_head={n_head} 整除")
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.resid_drop = nn.Dropout(dropout)
        self.n_head, self.attn_pdrop = n_head, dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, N, C)
        b, n, c = x.shape
        q, k, v = (f(x).view(b, n, self.n_head, c // self.n_head).transpose(1, 2)
                   for f in (self.query, self.key, self.value))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_pdrop if self.training else 0.0)
        return self.resid_drop(self.proj(y.transpose(1, 2).reshape(b, n, c)))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head, dropout)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.ReLU(inplace=True),
                                 nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class MergedAttention(nn.Module):
    """所有模态的 token 一起做自注意力 (论文式 (13)–(15)), 输出形状与输入相同."""

    def __init__(self, n_embd: int, n_tokens: int, n_layer: int, n_head: int, dropout: float):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.zeros(1, n_tokens, n_embd))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:              # 与 TransFuser 相同的初始化
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # (B, N, C)
        return self.ln_f(self.blocks(self.drop(tokens + self.pos_emb)))


# ----------------------------------------------------------------------------- 图像类模态分支
class ResNetBranch(nn.Module):
    """2D ResNet-18 (去掉最后的全连接层), 拆成 编码 / 特征提取 1 / 特征提取 2 三段."""

    def __init__(self, in_ch: int, pretrained: bool = False, fuse: str = "add"):
        super().__init__()
        m = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained and in_ch == 3 else None)
        if in_ch != 3:
            m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if fuse == "concat":                               # 融合 1 后通道变为 256, layer3 的输入随之加宽
            m.layer3[0].conv1 = nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False)
            m.layer3[0].downsample[0] = nn.Conv2d(256, 256, kernel_size=1, stride=2, bias=False)
        self.encode = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.extract1 = nn.Sequential(m.layer1, m.layer2)
        self.extract2 = nn.Sequential(m.layer3, m.layer4)


class ResNet3DBranch(nn.Module):
    """3D ResNet-18 (torchvision r3d_18, 去掉全连接层), 同样拆成 编码 / 特征提取 1 / 特征提取 2 三段.

    输入 (B, C, T, H, W)。与 2D 版本相比: 卷积核为 3×3×3, 同时看相邻帧; 编码层没有 max-pool (torchvision 的定义);
    layer2–4 在时间维也做步长 2 的下采样, 5 帧依次变为 3、2、1。pretrained 时相机分支用 Kinetics-400 权重。
    """

    def __init__(self, in_ch: int, pretrained: bool = False, fuse: str = "add"):
        super().__init__()
        m = r3d_18(weights=R3D_18_Weights.DEFAULT if pretrained and in_ch == 3 else None)
        if in_ch != 3:
            m.stem[0] = nn.Conv3d(in_ch, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        if fuse == "concat":                               # 融合 1 后通道变为 256, layer3 的输入随之加宽
            m.layer3[0].conv1[0] = nn.Conv3d(256, 256, kernel_size=3, stride=2, padding=1, bias=False)
            m.layer3[0].downsample[0] = nn.Conv3d(256, 256, kernel_size=1, stride=2, bias=False)
        self.encode = m.stem
        self.extract1 = nn.Sequential(m.layer1, m.layer2)
        self.extract2 = nn.Sequential(m.layer3, m.layer4)


# ----------------------------------------------------------------------------- 主模型
class JSTSPNet(nn.Module):
    def __init__(self, modalities: list[str], in_channels: dict[str, int], frames: int, gps_frames: int = 2,
                 n_layers: int = 8, n_heads: int = 4, dropout: float = 0.1, pretrained: bool = False,
                 fuse: str = "add", backbone: str = "r2d"):
        super().__init__()
        if fuse not in FUSE_MODES:
            raise ValueError(f"未知 fuse {fuse!r}; 可选: {FUSE_MODES}")
        if backbone not in BACKBONES:
            raise ValueError(f"未知 backbone {backbone!r}; 可选: {BACKBONES}")
        self.image_mods = [m for m in modalities if m != "gps"]
        self.use_gps = "gps" in modalities
        self.frames, self.gps_frames, self.fuse, self.backbone = frames, gps_frames, fuse, backbone
        branch = ResNetBranch if backbone == "r2d" else ResNet3DBranch
        self.branches = nn.ModuleDict({m: branch(in_channels[m], pretrained, fuse) for m in self.image_mods})

        # 两处融合时每种模态的时间长度: 2D 版本始终为 frames; 3D 版本在 layer2 后、layer4 后被压缩
        t1, t2 = (frames, frames) if backbone == "r2d" else (_down(frames), _down(_down(_down(frames))))
        n_img, n_gps = len(self.image_mods), (gps_frames if self.use_gps else 0)
        self.fusion1 = MergedAttention(128, n_img * t1 * ANCHORS * ANCHORS + n_gps, n_layers, n_heads, dropout)
        self.fusion2 = MergedAttention(512, n_img * t2 * ANCHORS * ANCHORS + n_gps, n_layers, n_heads, dropout)
        widen = 2 if fuse == "concat" else 1
        if self.use_gps:
            self.gps_mlp1 = nn.Sequential(nn.Linear(2, 64), nn.ReLU(inplace=True), nn.Linear(64, 128))
            self.gps_mlp2 = nn.Sequential(nn.Linear(128 * widen, 256), nn.ReLU(inplace=True), nn.Linear(256, 512))
        self.head = nn.Sequential(nn.Linear(512 * widen, 256), nn.ReLU(inplace=True),
                                  nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Linear(128, N_BEAMS))
        self.register_buffer("cam_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("cam_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def _prepare(self, m: str, x: torch.Tensor) -> torch.Tensor:
        """2D: (B, T, C, H, W) -> (B·T, C, H, W), 逐帧送入 2D ResNet; 3D: -> (B, C, T, H, W), 当作视频.
        相机做 ImageNet 归一化."""
        if self.backbone == "r3d":
            x = x.float()
            if m == "camera":
                x = (x / 255.0 - self.cam_mean.unsqueeze(0)) / self.cam_std.unsqueeze(0)
            return x.transpose(1, 2).contiguous()
        x = x.flatten(0, 1).float()
        if m == "camera":
            x = (x / 255.0 - self.cam_mean) / self.cam_std
        return x

    def _fuse(self, attn: MergedAttention, feats: dict[str, torch.Tensor], gps: torch.Tensor | None,
              b: int) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        """各模态特征池化到 8×8 → 与 GPS token 一起过 merged-attention → 上采样回原尺寸, 加回 (或拼接到) 各分支.

        2D 的特征为 (B·T, C, H, W), T = frames; 3D 的特征为 (B, C, T', H, W), T' 为压缩后的时间长度。
        """
        a = ANCHORS
        tokens, steps = [], {}
        for m in self.image_mods:
            if self.backbone == "r2d":
                t = self.frames
                f = F.adaptive_avg_pool2d(feats[m], a)                      # (B·T, C, 8, 8)
                c = f.shape[1]
                tokens.append(f.view(b, t, c, a, a).permute(0, 1, 3, 4, 2).reshape(b, t * a * a, c))
            else:
                t = feats[m].shape[2]
                f = F.adaptive_avg_pool3d(feats[m], (t, a, a))              # (B, C, T', 8, 8)
                c = f.shape[1]
                tokens.append(f.permute(0, 2, 3, 4, 1).reshape(b, t * a * a, c))
            steps[m] = t
        if gps is not None:
            tokens.append(gps)
        out = attn(torch.cat(tokens, dim=1))

        new_feats, i = {}, 0
        for m in self.image_mods:
            t, c = steps[m], feats[m].shape[1]
            if self.backbone == "r2d":
                o = out[:, i:i + t * a * a].reshape(b, t, a, a, c).permute(0, 1, 4, 2, 3).reshape(b * t, c, a, a)
                o = F.interpolate(o, size=feats[m].shape[-2:], mode="bilinear", align_corners=False)
            else:
                o = out[:, i:i + t * a * a].reshape(b, t, a, a, c).permute(0, 4, 1, 2, 3)   # (B, C, T', 8, 8)
                o = F.interpolate(o, size=feats[m].shape[-3:], mode="trilinear", align_corners=False)
            new_feats[m] = feats[m] + o if self.fuse == "add" else torch.cat([feats[m], o], dim=1)
            i += t * a * a
        if gps is not None:
            o = out[:, i:]
            gps = gps + o if self.fuse == "add" else torch.cat([gps, o], dim=-1)
        return new_feats, gps

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self.features(batch))

    def features(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """输出 MLP 之前的特征 (B, 512): 各 token 求和后的向量. forward = head(features).
        conformal training 只训练 head 时, 先用它把所有样本的特征导出一次 (src/eval/export_features.py)。"""
        b = batch[self.image_mods[0] if self.image_mods else "gps"].shape[0]
        feats = {m: self.branches[m].extract1(self.branches[m].encode(self._prepare(m, batch[m])))
                 for m in self.image_mods}              # 2D: (B·T, 128, 32, 32); 3D: (B, 128, 3, 64, 64)
        gps = self.gps_mlp1(batch["gps"].float()) if self.use_gps else None  # (B, 2, 128)
        feats, gps = self._fuse(self.fusion1, feats, gps, b)

        feats = {m: self.branches[m].extract2(f) for m, f in feats.items()}  # 2D: (B·T, 512, 8, 8); 3D: (B, 512, 1, 16, 16)
        if gps is not None:
            gps = self.gps_mlp2(gps)                                         # (B, 2, 512)
        feats, gps = self._fuse(self.fusion2, feats, gps, b)

        if self.backbone == "r2d":
            tokens = [f.mean(dim=(2, 3)).view(b, self.frames, -1) for f in feats.values()]   # 每种模态 5 个 token
        else:
            tokens = [f.mean(dim=(3, 4)).transpose(1, 2) for f in feats.values()]           # 每种模态 1 个 token
        if gps is not None:
            tokens.append(gps)                                               # 2 个 GPS token
        return torch.cat(tokens, dim=1).sum(dim=1)                           # 2D: 17 个、3D: 5 个 token 求和 → (B, 512)
