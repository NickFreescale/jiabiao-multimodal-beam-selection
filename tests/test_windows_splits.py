import numpy as np
import pandas as pd
import pytest

from src.data.dataset import SPLITS, split_random, split_sequences, window_rows


def _meta() -> pd.DataFrame:
    # 3 段轨迹: seq 7 (6 帧), seq 9 (3 帧), seq 12 (8 帧, 中间缺 index 105)
    index = list(range(10, 16)) + list(range(40, 43)) + [100, 101, 102, 103, 104, 106, 107, 108]
    seq = [7] * 6 + [9] * 3 + [12] * 8
    return pd.DataFrame({"index": index, "seq_index": seq})


def test_windows_stay_inside_one_sequence_and_are_consecutive():
    meta = _meta()
    rows = window_rows(meta, frames=5)
    # seq 7: 行 4、5; seq 9 太短; seq 12: index 104 处需要 100..104 -> 行 13; 跨过缺失的 105 都不行
    assert rows.tolist() == [4, 5, 13]
    idx, seq = meta["index"].to_numpy(), meta["seq_index"].to_numpy()
    for r in rows:
        win = np.arange(r - 4, r + 1)
        assert len(set(seq[win])) == 1 and (np.diff(idx[win]) == 1).all()


def test_single_frame_window_keeps_every_row():
    assert window_rows(_meta(), frames=1).tolist() == list(range(17))


def test_random_split_is_8_1_1_disjoint_and_deterministic():
    rows = np.arange(4, 1004)
    a = split_random(rows, [0.8, 0.1, 0.1], seed=0)
    b = split_random(rows, [0.8, 0.1, 0.1], seed=0)
    assert set(a) == set(SPLITS)
    assert [len(a[s]) for s in SPLITS] == [800, 100, 100]
    merged = np.concatenate([a[s] for s in SPLITS])
    assert len(set(merged)) == len(rows) and set(merged) == set(rows)
    assert all(np.array_equal(a[s], b[s]) for s in SPLITS)
    assert not np.array_equal(a["test"], split_random(rows, [0.8, 0.1, 0.1], seed=1)["test"])


def _many_sequences(n_seq: int = 40) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.random.default_rng(0).integers(60, 280, n_seq)
    seq = np.repeat(np.arange(n_seq) * 3 + 2, lengths)
    return seq, np.arange(len(seq))


def test_sequence_split_keeps_each_trajectory_in_one_split():
    seq, rows = _many_sequences()
    split = split_sequences(seq, rows, [0.8, 0.1, 0.1], seed=0)
    assert set(split) == set(SPLITS)
    merged = np.concatenate([split[s] for s in SPLITS])
    assert len(merged) == len(set(merged)) == len(rows)
    seq_sets = [set(seq[split[s]]) for s in SPLITS]
    assert all(seq_sets[i].isdisjoint(seq_sets[j]) for i in range(3) for j in range(i + 1, 3))
    assert len(split["train"]) / len(rows) == pytest.approx(0.8, abs=0.08)


def test_splits_raise_when_a_split_would_be_empty():
    with pytest.raises(ValueError):
        split_sequences(np.array([7, 7, 9, 9]), np.arange(4), [0.8, 0.1, 0.1], seed=0)
    with pytest.raises(ValueError):
        split_random(np.arange(3), [0.8, 0.1, 0.1], seed=0)
