"""JSTSPNet: 参数量与论文表 IV 逐项核对, 以及前向 / 反向的形状检查."""

import pytest
import torch

from src.models.jstsp_net import JSTSPNet
from src.train.losses import stage1_loss

MODS = ["camera", "radar", "lidar", "gps"]
IN_CH = {"camera": 3, "radar": 1, "lidar": 1}           # 通道数 3 / 1 / 1 (§IV-D)


def _count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_parameter_counts_match_table_iv():
    model = JSTSPNet(MODS, IN_CH, frames=5, gps_frames=2)          # 默认: 8 层融合, 加法融合
    assert _count(model.branches["camera"]) == 11_176_512           # 表 IV: Vision
    assert _count(model.branches["radar"]) == 11_170_240            # 表 IV: Radar
    assert _count(model.branches["lidar"]) == 11_170_240            # 表 IV: Lidar
    assert _count(model.branches["camera"].extract1) == 673_536     # 表 IV: Feature extraction 1
    assert _count(model.branches["camera"].extract2) == 10_493_440  # 表 IV: Feature extraction 2
    assert _count(model.fusion1) == 1_709_568                       # 表 IV: Merged-attention 1
    assert _count(model.fusion2) == 25_712_640                      # 表 IV: Merged-attention 2
    assert _count(model.gps_mlp1) + _count(model.gps_mlp2) == 173_120   # 表 IV: Position
    assert _count(model.head) == 172_480                            # 表 IV: Last MLP
    assert _count(model) == 61_284_800                              # 论文合计 61,287,936 (差 3,136)


def _inputs(b: int = 2, hw: int = 64) -> dict[str, torch.Tensor]:
    return {
        "camera": torch.randint(0, 256, (b, 5, 3, hw, hw), dtype=torch.uint8),
        "radar": torch.rand(b, 5, 1, hw, hw).half(),
        "lidar": torch.rand(b, 5, 1, hw, hw).half(),
        "gps": torch.rand(b, 2, 2),
    }


@pytest.mark.parametrize("fuse", ["add", "concat"])
def test_forward_backward(fuse):
    model = JSTSPNet(MODS, IN_CH, frames=5, gps_frames=2, n_layers=1, fuse=fuse)
    batch = _inputs()
    out = model(batch)
    assert out.shape == (2, 64)
    batch["b_star"] = torch.tensor([3, 60])
    stage1_loss("ce", out, batch).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_subset_of_modalities_and_token_count():
    model = JSTSPNet(["camera", "gps"], {"camera": 3}, frames=5, gps_frames=2, n_layers=1)
    assert model.fusion1.pos_emb.shape[1] == 5 * 8 * 8 + 2              # 1 种图像模态 × 5 帧 × 8×8 + 2 个 GPS
    assert model(_inputs()).shape == (2, 64)
    full = JSTSPNet(MODS, IN_CH, frames=5, gps_frames=2, n_layers=1)
    assert full.fusion2.pos_emb.shape[1] == 962                         # 3 × 5 × 8 × 8 + 2


def test_unknown_fuse_mode():
    with pytest.raises(ValueError):
        JSTSPNet(MODS, IN_CH, frames=5, fuse="sum")


# ----------------------------------------------------------------------------- 3D 对照版本 (backbone="r3d")
def test_r2d_is_default_and_unchanged():
    model = JSTSPNet(MODS, IN_CH, frames=5, gps_frames=2)
    assert model.backbone == "r2d"
    explicit = JSTSPNet(MODS, IN_CH, frames=5, gps_frames=2, backbone="r2d")
    assert list(model.state_dict()) == list(explicit.state_dict())   # 旧 checkpoint 的键名不变


def test_r3d_parameter_and_token_counts():
    model = JSTSPNet(MODS, IN_CH, frames=5, gps_frames=2, backbone="r3d")
    assert _count(model.branches["camera"]) == 33_166_272           # torchvision r3d_18 去掉全连接层
    assert _count(model.branches["radar"]) == 33_147_456            # 1 通道输入的编码卷积
    assert _count(model.branches["camera"].extract1) == 2_000_640
    assert _count(model.branches["camera"].extract2) == 31_137_280
    assert model.fusion1.pos_emb.shape[1] == 3 * 3 * 8 * 8 + 2      # 5 帧经 layer2 压到 3 帧
    assert model.fusion2.pos_emb.shape[1] == 3 * 1 * 8 * 8 + 2      # 经 layer3、layer4 压到 1 帧
    assert _count(model) == 126_786_624


@pytest.mark.parametrize("fuse", ["add", "concat"])
def test_r3d_forward_backward(fuse):
    model = JSTSPNet(MODS, IN_CH, frames=5, gps_frames=2, n_layers=1, fuse=fuse, backbone="r3d")
    batch = _inputs(hw=32)
    out = model(batch)
    assert out.shape == (2, 64)
    batch["b_star"] = torch.tensor([3, 60])
    stage1_loss("ce", out, batch).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_unknown_backbone():
    with pytest.raises(ValueError):
        JSTSPNet(MODS, IN_CH, frames=5, backbone="r4d")
