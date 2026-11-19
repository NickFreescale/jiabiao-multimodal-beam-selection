"""用人造的小型预处理缓存端到端检查 build_datasets."""

import json

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from torch.utils.data import ConcatDataset

from src.data.dataset import SPLITS, build_datasets

BS = [33.420306, -111.929108]
BS2 = [33.423866, -111.935173]                                 # 另一个场景的基站
N_SEQ, SEQ_LEN = 12, 30


def _make_processed(path, bs=BS, seed=0, floor=0.125):
    path.mkdir(parents=True, exist_ok=True)
    n = N_SEQ * SEQ_LEN
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame({"row": np.arange(n), "index": np.arange(n) + 100,
                         "seq_index": np.repeat(np.arange(N_SEQ) * 2 + 1, SEQ_LEN)})
    meta.loc[SEQ_LEN:, "index"] += 50                          # 轨迹之间的帧号不连续
    meta.to_csv(path / "meta.csv", index=False)
    power = (floor + rng.random((n, 64)) * 0.5).astype(np.float32)
    power[40, 3] = np.nan
    np.save(path / "power.npy", power)
    np.save(path / "camera.npy", rng.integers(0, 256, (n, 3, 8, 8), dtype=np.uint8))
    np.save(path / "lidar.npy", rng.random((n, 1, 8, 8)).astype(np.float16))
    np.save(path / "radar.npy", rng.standard_normal((n, 2, 8, 8)).astype(np.float16))
    latlon = np.stack([bs[0] + rng.random(n) * 6e-4, bs[1] + rng.random(n) * 6e-4], axis=1)
    np.save(path / "gps_latlon.npy", latlon)
    (path / "info.json").write_text(json.dumps({"bs_latlon": bs}), encoding="utf-8")
    return path


@pytest.fixture()
def processed(tmp_path):
    return _make_processed(tmp_path / "scenario31_jstsp")


def _cfg(path, mode="random", **data):
    return OmegaConf.create({
        "data": {"processed_dir": [str(p) for p in path] if isinstance(path, list) else str(path),
                 "frames": 5, "gps_frames": 2, "gps_mode": "jstsp",
                 "modalities": ["camera", "lidar", "radar", "gps"],
                 "split": {"mode": mode, "seed": 0, "fractions": [0.8, 0.1, 0.1]}, "subset": None, **data},
        "labels": {"quality": "rate", "snr_mode": "p_minus_noise", "noise_floor": "scenario_min",
                   "train_ratio": 0.9, "eval_ratios": [0.9]},
    })


def test_noise_floor_options(processed):
    cfg = _cfg(processed)
    _, info = build_datasets(cfg.data, cfg.labels)
    power = np.load(processed / "power.npy")
    assert info["quality"] == "rate" and info["noise_floor"] == pytest.approx(float(np.nanmin(power)))
    cfg.labels.noise_floor = "auto"
    assert 0.125 < build_datasets(cfg.data, cfg.labels)[1]["noise_floor"] < 0.135   # 0.125 + U(0, 0.5) 的 1% 分位数
    cfg.labels.noise_floor = 0.12
    assert build_datasets(cfg.data, cfg.labels)[1]["noise_floor"] == 0.12
    cfg.labels.quality = "power"
    assert build_datasets(cfg.data, cfg.labels)[1]["noise_floor"] is None


@pytest.mark.parametrize("mode", ["random", "sequence"])
def test_build_datasets_splits_and_item_shapes(processed, mode):
    cfg = _cfg(processed, mode)
    ds, info = build_datasets(cfg.data, cfg.labels)
    n_valid = N_SEQ * (SEQ_LEN - 4) - 1                        # 每段前 4 帧凑不齐窗口, 再去掉 1 个 NaN 样本
    assert sum(info["counts"].values()) == n_valid == info["n_window_rows"] - info["n_dropped_invalid"]
    assert set(ds) == set(SPLITS)
    assert info["counts"]["train"] / n_valid == pytest.approx(0.8, abs=0.1)
    all_rows = np.concatenate([ds[s].rows for s in SPLITS])
    assert len(all_rows) == len(set(all_rows)) and 40 not in set(all_rows)
    if mode == "sequence":
        seq_sets = [set(info["seq_per_split"]["scenario31"][s]) for s in SPLITS]
        assert all(seq_sets[i].isdisjoint(seq_sets[j]) for i in range(3) for j in range(i + 1, 3))
    assert info["scenarios"] == ["scenario31"] and int(ds["test"][0]["scenario"]) == 0

    item = ds["train"][0]
    assert item["camera"].shape == (5, 3, 8, 8) and item["lidar"].shape == (5, 1, 8, 8)
    assert item["radar"].shape == (5, 2, 8, 8) and item["gps"].shape == (2, 2)
    assert info["shapes"]["lidar"] == (1, 8, 8) and "gps" not in info["shapes"]


def test_gps_is_first_two_frames_of_window_and_normalised_on_train(processed):
    cfg = _cfg(processed)
    ds, info = build_datasets(cfg.data, cfg.labels)
    train = ds["train"]
    r = int(train.rows[0])
    np.testing.assert_array_equal(train[0]["gps"].numpy(), train.gps[r - 4: r - 2])   # t-4、t-3
    fit = np.unique((train.rows[:, None] + np.array([-4, -3])).ravel())
    np.testing.assert_allclose(train.gps[fit].min(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(train.gps[fit].max(axis=0), 1, atol=1e-6)


def test_multi_scenario_concat_per_scenario_noise_and_joint_gps(tmp_path):
    a = _make_processed(tmp_path / "scenario31_jstsp", BS, seed=0, floor=0.125)
    b = _make_processed(tmp_path / "scenario32_jstsp", BS2, seed=1, floor=0.115)
    cfg = _cfg([a, b])
    ds, info = build_datasets(cfg.data, cfg.labels)
    assert info["scenarios"] == ["scenario31", "scenario32"] and info["noise_floor"] is None
    for name, path in (("scenario31", a), ("scenario32", b)):           # 每个场景用自己的最小功率作底噪
        assert info["noise_floors"][name] == pytest.approx(float(np.nanmin(np.load(path / "power.npy"))))
        per = info["counts_per_scenario"][name]
        assert per["train"] / sum(per.values()) == pytest.approx(0.8, abs=0.05)   # 场景内部按 8:1:1 划分
    assert all(isinstance(ds[s], ConcatDataset) and len(ds[s]) == info["counts"][s] for s in SPLITS)
    assert {int(ds["test"][i]["scenario"]) for i in range(len(ds["test"]))} == {0, 1}
    parts = ds["train"].datasets                                        # GPS: 两个场景的 train 帧一起归一化
    fit = np.concatenate([p.gps[np.unique((p.rows[:, None] + np.array([-4, -3])).ravel())] for p in parts])
    np.testing.assert_allclose(fit.min(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(fit.max(axis=0), 1, atol=1e-6)


def test_gps_dropped_when_not_a_modality_and_old_cache_rejected(processed):
    cfg = _cfg(processed, modalities=["camera"])
    ds, _ = build_datasets(cfg.data, cfg.labels)
    assert set(ds["val"][0]) >= {"camera", "b_star"} and "gps" not in ds["val"][0]
    (processed / "gps_latlon.npy").unlink()
    with pytest.raises(SystemExit):
        build_datasets(cfg.data, cfg.labels)
