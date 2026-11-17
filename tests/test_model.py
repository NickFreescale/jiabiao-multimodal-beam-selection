import pytest
import torch

from src.models.beam_net import BeamNet
from src.train.losses import stage1_loss

T, GPS_T = 5, 2


def _inputs(b: int = 2) -> dict[str, torch.Tensor]:
    return {
        "camera": torch.randint(0, 256, (b, T, 3, 32, 32), dtype=torch.uint8),
        "lidar": torch.rand(b, T, 1, 32, 32).half(),
        "radar": torch.randn(b, T, 2, 32, 32).half(),
        "gps": torch.rand(b, GPS_T, 2),
    }


@pytest.mark.parametrize("encoder", ["r2d", "r3d18"])
def test_forward_backward(encoder):
    mods = ["camera", "lidar", "radar", "gps"]
    model = BeamNet(mods, {"camera": 3, "lidar": 1, "radar": 2}, T, encoder, d_model=32, n_layers=1, n_heads=4,
                    token_grid=2, gps_frames=GPS_T)
    batch = _inputs()
    out = model(batch)
    assert out.shape == (2, 64)
    batch["b_star"] = torch.tensor([3, 60])
    stage1_loss("ce", out, batch).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert model.pos_emb["gps"].shape[1] == GPS_T


def test_subset_of_modalities():
    model = BeamNet(["gps", "radar"], {"radar": 2}, T, "r2d", d_model=32, n_layers=1, n_heads=4, gps_frames=GPS_T)
    assert model(_inputs()).shape == (2, 64)
