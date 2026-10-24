"""E12 的端到端守卫：计划 JSON 里的 `require_eos: false` 必须真的到达数据集。

旧测试只直接构造 ``_FlatStage(require_eos=...)``，绕过了
``parse_plan -> Stage -> stage dict -> StagePackedDataset`` 这条真实链路。
于是 ``Stage`` 没有 ``require_eos`` 字段、``parse_plan`` 把它丢掉、
``_FlatStage`` 的报错文案教人写的键根本不生效 —— 三处缺陷一个都测不出来。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retnet_hf.data import StagePackedDataset  # noqa: E402
from retnet_hf.plan import parse_plan  # noqa: E402
from retnet_hf.train import plan_stage_specs  # noqa: E402

SEQ = 8


def _eos_free_dir(tmp_path: Path) -> Path:
    """一个**没有 eos** 的 flat 分片（模拟--add-eos 未开时产出的流）。"""
    d = tmp_path / "noeos"
    d.mkdir()
    rng = np.random.default_rng(0)
    arr = rng.integers(3, 20000, size=(SEQ + 1) * 40, dtype=np.int16)   # 避开 2
    np.save(d / "shard_00000.npy", arr)
    return d


def _plan_raw(d: Path, **stage):
    s = {"name": "noeos", "data_dir": str(d), "steps": 10, "mode": "flat"}
    s.update(stage)
    return {"stages": [s], "seq_len": SEQ, "lr": {"warmup": 1},
            "save_steps": 10, "eval_steps": 10}


def test_require_eos_defaults_true_through_parse_plan(tmp_path: Path):
    plan = parse_plan(_plan_raw(_eos_free_dir(tmp_path)), Path("<test>"))
    assert plan.stages[0].require_eos is True


def test_require_eos_false_survives_json_to_dataset(tmp_path: Path):
    """报错文案承诺的补救办法必须真的能用。"""
    d = _eos_free_dir(tmp_path)
    plan = parse_plan(_plan_raw(d, require_eos=False), Path("<test>"))
    assert plan.stages[0].require_eos is False
    ds = StagePackedDataset(plan_stage_specs(plan), SEQ)
    ready, why = ds.stage_ready(0)
    assert ready is True, f"写了 require_eos: false 仍然打不开：{why}"
    assert len(ds) == 40


def test_without_the_key_the_guard_still_refuses(tmp_path: Path):
    d = _eos_free_dir(tmp_path)
    plan = parse_plan(_plan_raw(d), Path("<test>"))
    ds = StagePackedDataset(plan_stage_specs(plan), SEQ)
    ready, why = ds.stage_ready(0)
    assert ready is False
    assert "require_eos: false" in why, "拒绝时必须告诉操作者正确的键名"


def test_flat_stage_weight_reaches_wcodes(tmp_path: Path):
    """P2-2：计划里的 weight 以前在 flat 分支被静默丢掉（wcode 恒为 1）。"""
    d = tmp_path / "flat"
    d.mkdir()
    rng = np.random.default_rng(1)
    arr = rng.integers(3, 20000, size=(SEQ + 1) * 10, dtype=np.int16)
    arr[::16] = 2
    np.save(d / "shard_00000.npy", arr)
    plan = parse_plan(_plan_raw(d, weight=3), Path("<test>"))
    ds = StagePackedDataset(plan_stage_specs(plan), SEQ)
    ds.set_stage(0)
    assert set(ds[0]["wcodes"].tolist()) == {3}, "flat 段的 weight 没有生效"


def test_hot_reload_does_not_drop_require_eos(tmp_path: Path):
    """计划热更新也必须带上 require_eos/weight，否则改文件等于没改。"""
    d = _eos_free_dir(tmp_path)
    ds = StagePackedDataset(plan_stage_specs(
        parse_plan(_plan_raw(d, require_eos=True), Path("<test>"))), SEQ)
    assert ds.stage_ready(0)[0] is False
    ds.update_stages([{**plan_stage_specs(parse_plan(
        _plan_raw(d, require_eos=False, weight=2), Path("<test>")))[0]}])
    assert ds.stage_ready(0)[0] is True


def _eos_dir(tmp_path: Path, name: str = "eos") -> Path:
    d = tmp_path / name
    d.mkdir()
    rng = np.random.default_rng(2)
    arr = rng.integers(3, 20000, size=(SEQ + 1) * 20, dtype=np.int16)
    arr[::16] = 2
    np.save(d / "shard_00000.npy", arr)
    return d


def test_hot_reload_reopens_an_already_open_stage_for_weight(tmp_path: Path):
    """P2-2 的核心：open 之后再改 weight，缓存对象必须重建。

    旧实现按 (name, data_dir) 复用，probe 的结果是 weight 仍是 1、wcodes 全 1。
    """
    d = _eos_dir(tmp_path)
    ds = StagePackedDataset(plan_stage_specs(
        parse_plan(_plan_raw(d, require_eos=True, weight=1), Path("<test>"))), SEQ)
    ds.set_stage(0)                                   # 先打开
    assert set(ds[0]["wcodes"].tolist()) == {1}
    before = ds._cache[0]
    ds.update_stages([{**plan_stage_specs(parse_plan(
        _plan_raw(d, require_eos=True, weight=5), Path("<test>")))[0]}])
    assert ds._cache[0] is not before, "open 之后改 weight 仍然复用了旧对象"
    assert set(ds[0]["wcodes"].tolist()) == {5}, \
        "open 之后改 weight，wcodes 没有跟着变（P2-2 回归）"


def test_hot_reload_reopens_an_already_open_stage_for_require_eos(tmp_path: Path):
    """把已打开的无边界流改成 require_eos: true 必须立刻失败，而不是静默沿用旧值。

    `update_stages` 是事务性的：抛错后旧阶段仍然可用，训练不会在下一个 batch
    才崩，也不会出现“计划说 true、实际跑 false”的静默偏差。
    """
    d = _eos_free_dir(tmp_path)
    ds = StagePackedDataset(plan_stage_specs(
        parse_plan(_plan_raw(d, require_eos=False), Path("<test>"))), SEQ)
    ds.set_stage(0)
    before = ds._cache[0]
    assert before.require_eos is False
    with pytest.raises(ValueError, match="require_eos: false"):
        ds.update_stages([{**plan_stage_specs(parse_plan(
            _plan_raw(d, require_eos=True), Path("<test>")))[0]}])
    assert ds._cache[0] is before, "失败的更新不许提交半个新状态"
    assert ds._cache[0].require_eos is False
    assert ds.stage_ready(0)[0] is True


def test_hot_reload_reopens_an_already_open_stage_for_exclude(tmp_path: Path):
    d = _eos_dir(tmp_path)
    extra = d / "skypile_00000.npy"
    rng = np.random.default_rng(3)
    arr = rng.integers(3, 20000, size=(SEQ + 1) * 5, dtype=np.int16)
    arr[::16] = 2
    np.save(extra, arr)
    ds = StagePackedDataset(plan_stage_specs(
        parse_plan(_plan_raw(d), Path("<test>"))), SEQ)
    ds.set_stage(0)
    assert len(ds) == 25
    ds.update_stages([{**plan_stage_specs(parse_plan(
        _plan_raw(d, exclude=["skypile_"]), Path("<test>")))[0]}])
    assert len(ds) == 20, "open 之后改 exclude，分片集合没有跟着变（P2-2 回归）"


def test_unchanged_spec_still_reuses_the_open_stage(tmp_path: Path):
    """只有参数真的变了才重开；计划文件被触碰一次不该无谓地重新 mmap。"""
    d = _eos_dir(tmp_path)
    raw = _plan_raw(d, require_eos=True, weight=2)
    ds = StagePackedDataset(plan_stage_specs(parse_plan(raw, Path("<test>"))), SEQ)
    ds.set_stage(0)
    before = ds._cache[0]
    ds.update_stages(plan_stage_specs(parse_plan(raw, Path("<test>"))))
    assert ds._cache[0] is before
