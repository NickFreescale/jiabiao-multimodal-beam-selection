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
