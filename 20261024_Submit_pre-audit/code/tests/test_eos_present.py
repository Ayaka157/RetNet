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
    """F13：旧实现每片只抽查**开头**，尾部才有 eos 的片会被误判为无边界。

    旧 fixture 只有一片 45,000 token：``sample // len(shards) = 2,000,000``，
    于是 ``arr[:take]`` 读到的是整片，尾部的 eos 当然能被找到——测试在旧代码
    上也是绿的，等于没测。现在用两片、每片 1.5M token（都大于
    ``2,000,000 / 2``），唯一的 eos 在第一片最后一个 token：旧的
    ``arr[:1,000,000]`` 两片都看不到它，新实现按 8 个等距窗口抽样才能看到。
    """
    per_shard = 1_500_000
    for i, with_eos in ((0, True), (1, False)):
        arr = np.random.default_rng(10 + i).integers(
            3, 20000, size=per_shard, dtype=np.int16)
        if with_eos:
            arr[-1] = 2                              # 唯一一个 eos 在第一片末尾
        np.save(tmp_path / f"late_{i:05d}.npy", arr)

    # 旧前缀采样每片只看 2M/2 = 1M 个 token；eos 在 1.5M 处，必然错过。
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
