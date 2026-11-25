"""export_outputs: 用人造的预处理数据和小模型走一遍 "保存 checkpoint → 导出 → 核对" 的流程 (只做前向, 不训练)."""

import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.data.dataset import build_datasets
from src.eval.export_outputs import main as export_main
from src.train.train_stage1 import build_model, evaluate
from test_dataset import BS2, _cfg, _make_processed


def _make_run(tmp_path, loss="ce"):
    """模拟一次训练的输出目录: config.yaml / data.json / best.pt / final.json."""
    dirs = [_make_processed(tmp_path / "scenario31_jstsp"),
            _make_processed(tmp_path / "scenario32_jstsp", bs=BS2, seed=1)]
    cfg = OmegaConf.merge(_cfg(dirs), {
        "model": {"encoder": "jstsp", "n_layers": 1, "n_heads": 4, "dropout": 0.1, "pretrained": False,
                  "fuse": "add", "backbone": "r2d"},
        "loss": {"name": loss, "bce_pos_weight": None},
        "train": {"amp": "none", "batch_size": 4},
    })
    datasets, info = build_datasets(cfg.data, cfg.labels)
    torch.manual_seed(0)
    model = build_model(cfg, info)
    run = tmp_path / "runs" / "1_test"
    run.mkdir(parents=True)
    OmegaConf.save(cfg, run / "config.yaml")
    (run / "data.json").write_text(json.dumps(info), encoding="utf-8")
    torch.save({"model": model.state_dict(), "epoch": 3}, run / "best.pt")
    final = {"best_epoch": 3}
    for split in ("val", "test"):
        final[split] = evaluate(model, DataLoader(datasets[split], batch_size=4), cfg, torch.device("cpu"), None,
                                None, info["scenarios"])
    (run / "final.json").write_text(json.dumps(final), encoding="utf-8")
    return run, model, datasets


def _export(run):
    export_main([str(run), "--device", "cpu", "--num-workers", "0"])
    return np.load(run / "outputs_best.npz")


@pytest.mark.parametrize("loss", ["ce", "bce"])
def test_export_matches_model_outputs_and_labels(tmp_path, loss):
    run, model, datasets = _make_run(tmp_path, loss)
    z = _export(run)
    assert list(z["scenarios"]) == ["scenario31", "scenario32"]
    assert str(z["loss_name"]) == loss and str(z["backbone"]) == "r2d" and int(z["epoch"]) == 3
    assert float(z["train_ratio"]) == 0.9 and str(z["quality_kind"]) == "rate"
    for split in ("val", "test"):
        ds = datasets[split]
        n = len(ds)
        assert z[f"{split}_logits"].shape == (n, 64) and z[f"{split}_quality"].shape == (n, 64)
        items = [ds[i] for i in range(n)]
        assert np.array_equal(z[f"{split}_b_star"], [int(it["b_star"]) for it in items])
        assert np.array_equal(z[f"{split}_row"], [int(it["row"]) for it in items])
        assert np.array_equal(z[f"{split}_scenario"], [int(it["scenario"]) for it in items])
        assert set(z[f"{split}_scenario"]) == {0, 1}
        q = np.stack([it["quality"].numpy() for it in items])
        assert np.allclose(z[f"{split}_quality"], q)
        assert np.array_equal(z[f"{split}_b_star"], q.argmax(axis=1))          # 最优波束就是速率最大的波束
        model.eval()
        with torch.no_grad():
            ref = torch.cat([model(b) for b in DataLoader(ds, batch_size=4)]).numpy()
        assert np.allclose(z[f"{split}_logits"], ref, atol=1e-5)


def test_export_rejects_changed_split(tmp_path):
    run, _, _ = _make_run(tmp_path)
    info = json.loads((run / "data.json").read_text(encoding="utf-8"))
    info["split_rows"]["scenario31"]["test"] = info["split_rows"]["scenario31"]["test"][1:]
    (run / "data.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(SystemExit, match="数据划分"):
        _export(run)


def test_export_rejects_results_that_differ_from_final(tmp_path):
    run, _, _ = _make_run(tmp_path)
    final = json.loads((run / "final.json").read_text(encoding="utf-8"))
    final["test"]["top3_acc"] = min(final["test"]["top3_acc"] + 0.2, 1.0) if final["test"]["top3_acc"] < 0.8 \
        else final["test"]["top3_acc"] - 0.2
    (run / "final.json").write_text(json.dumps(final), encoding="utf-8")
    with pytest.raises(SystemExit, match="final.json"):
        _export(run)
    assert not (run / "outputs_best.npz").exists()
