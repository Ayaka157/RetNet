"""E12 的守卫：flat 分片里没有 eos 就必须拒绝打开。

分词脚本曾经默认 `--add-eos` 关闭，产出的流是"上一篇末行 + 下一篇开头"。
这个测试造两个目录：一个有 eos、一个没有，断言只有前者能被 `_FlatStage` 打开。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retnet_hf.data import _FlatStage  # noqa: E402

SEQ = 8


def _write_shard(path: Path, n_tokens: int, with_eos: bool) -> None:
    rng = np.random.default_rng(0)
    arr = rng.integers(3, 20000, size=n_tokens, dtype=np.int16)   # 避开 2
    if with_eos:
        arr[::32] = 2                                             # eos id = 2
    np.save(path, arr)


def test_missing_eos_raises(tmp_path: Path):
    _write_shard(tmp_path / "shard_00000.npy", (SEQ + 1) * 200, with_eos=False)
    with pytest.raises(ValueError):
        _FlatStage("noeos", tmp_path, SEQ, require_eos=True)


def test_with_eos_opens(tmp_path: Path):
    _write_shard(tmp_path / "shard_00000.npy", (SEQ + 1) * 200, with_eos=True)
    st = _FlatStage("haseos", tmp_path, SEQ, require_eos=True)
    assert len(st) == 200


def test_can_opt_out_explicitly(tmp_path: Path):
    _write_shard(tmp_path / "shard_00000.npy", (SEQ + 1) * 50, with_eos=False)
    st = _FlatStage("noeos", tmp_path, SEQ, require_eos=False)
    assert len(st) == 50


def test_eos_in_the_tail_of_a_shard_is_found(tmp_path: Path):
    """F13: the old implementation sampled only each shard's **prefix**, so a tail-only eos was misjudged.

    The old fixture had one 45,000-token shard: ``sample // len(shards) =
    2,000,000``, so ``arr[:take]`` read the whole shard and naturally found the
    tail eos - the test was green on the old code, i.e. it tested nothing. This
    version uses two 1.5 M-token shards (both larger than ``2,000,000 / 2``) with
    the only eos at the last token of the first shard: the old
    ``arr[:1,000,000]`` sees no eos in either shard, while the current
    implementation samples 8 evenly spaced windows and finds it.
    """
    per_shard = 1_500_000
    for i, with_eos in ((0, True), (1, False)):
        arr = np.random.default_rng(10 + i).integers(
            3, 20000, size=per_shard, dtype=np.int16)
        if with_eos:
            arr[-1] = 2                              # the only eos: end of shard 0
        np.save(tmp_path / f"late_{i:05d}.npy", arr)

    # The old prefix scan reads 2M/2 = 1M tokens per shard; the eos is at 1.5M.
    assert per_shard > 2_000_000 // 2

    st = _FlatStage("late", tmp_path, SEQ, require_eos=True)
    assert len(st) == 2 * (per_shard // (SEQ + 1))
    st.close()


def test_the_same_boundary_check_still_rejects_a_shard_with_no_eos_anywhere(
        tmp_path: Path):
    p = tmp_path / "none_00000.npy"
    rng = np.random.default_rng(2)
    arr = rng.integers(3, 20000, size=(SEQ + 1) * 5000, dtype=np.int16)
    np.save(p, arr)
    with pytest.raises(ValueError, match="eos"):
        _FlatStage("none", tmp_path, SEQ, require_eos=True)
