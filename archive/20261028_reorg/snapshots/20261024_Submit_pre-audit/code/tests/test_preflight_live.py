"""E08 的守卫：活参数比例的判定必须能区分“坏初始化”和“已知剪枝”。

旧实现只有一条 `ratio < 0.95 -> SystemExit`，于是 docs/02 的 rescue 计划
（从 33% 活参数的 `retnet_500m_v21_export` 起步）第一条命令就中止。
这里把判定抽成纯函数 `check_live_ratio`，逐条测边界；再跑真实的 `_preflight`
证明两种情况的行为不同。
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retnet_hf.modeling_retnet import RetNetForCausalLM, RetNetHFConfig  # noqa: E402
from retnet_hf.train import (  # noqa: E402
    _preflight, check_live_ratio, live_baseline_dirs, live_param_ratio,
    read_live_baseline, write_live_baseline,
)


def _model(use_gla: bool = True) -> RetNetForCausalLM:
    cfg = RetNetHFConfig(vocab_size=128, d_model=32, num_layers=2, num_heads=2,
                         value_dim=64, ffn_dim=64, dropout=0.0, use_gla=use_gla)
    return RetNetForCausalLM(cfg)


def _args(**kw):
    base = dict(min_live_ratio=0.95, allow_dead_params=False)
    base.update(kw)
    return SimpleNamespace(**base)


# ---------------------------------------------------------------- 纯函数边界
def test_healthy_model_passes():
    ok, why = check_live_ratio(0.999)
    assert ok and ">=" in why


def test_pruned_checkpoint_is_refused_without_acknowledgement():
    ok, why = check_live_ratio(0.33)
    assert not ok
    assert "--allow_dead_params" in why, "拒绝时必须告诉操作者怎么继续"


def test_pruned_checkpoint_passes_with_explicit_flag():
    ok, why = check_live_ratio(0.33, allow_dead=True)
    assert ok and "allow_dead_params" in why


def test_recorded_baseline_exempts_only_without_regression():
    # 与历史基线一致：放行（续训自己导出的检查点）
    assert check_live_ratio(0.34, baseline=0.33)[0]
    # 比基线更死：拒绝（说明这一轮又把东西弄死了）
    ok, why = check_live_ratio(0.20, baseline=0.33)
    assert not ok
    assert "基线" in why


def test_custom_threshold_is_honoured():
    assert check_live_ratio(0.80, threshold=0.75)[0]
    assert not check_live_ratio(0.70, threshold=0.75)[0]


# ---------------------------------------------------------------- 基线读写
def test_live_baseline_roundtrip(tmp_path: Path):
    assert read_live_baseline(tmp_path) is None
    p = write_live_baseline(tmp_path, 330, 1000, 0.33)
    assert p.name == "live_params.json"
    assert read_live_baseline(tmp_path) == pytest.approx(0.33)
    import json
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["ratio_ref"] == pytest.approx(0.33), "比较基线必须写进 ratio_ref"
    # 坏文件不能把训练带崩
    p.write_text("{not json", encoding="utf-8")
    assert read_live_baseline(tmp_path) is None


def test_baseline_never_ratchets_down_by_the_drop_it_admits(tmp_path: Path):
    """P0-2 的核心：12 轮 × −1.9% 的侵蚀必须被拒绝，而不是一路放行。

    旧实现写 ``ratio_min = min(previous, ratio)``，于是每一轮被放行的 1.9%
    下降都成了下一轮的基线：0.330 → 0.311 → … → 0.102，守卫全程 True。
    """
    write_live_baseline(tmp_path, 330, 1000, 0.330)
    ratio = 0.330
    accepted = []
    for _ in range(12):
        ratio = round(ratio - 0.019, 3)
        base = read_live_baseline(tmp_path)
        ok, _why = check_live_ratio(ratio, baseline=base)
        accepted.append(ok)
        if ok:
            write_live_baseline(tmp_path, int(ratio * 1000), 1000, ratio,
                                previous=base)
    assert accepted[0] is True, "第一次 1.9% 的下降应当被 2% 容差放行"
    assert accepted[1] is False, "第二次 1.9% 的下降必须被拒绝（容差是累积的）"
    assert not any(accepted[2:]), f"侵蚀仍在继续被放行：{accepted}"
    assert read_live_baseline(tmp_path) == pytest.approx(0.330), \
        "比较基线被被放行的那一轮下调了"


def test_baseline_rises_when_the_model_revives(tmp_path: Path):
    """比例变高时抬高基线是更严格的，不会误伤。"""
    write_live_baseline(tmp_path, 330, 1000, 0.33)
    write_live_baseline(tmp_path, 360, 1000, 0.36, previous=read_live_baseline(tmp_path))
    assert read_live_baseline(tmp_path) == pytest.approx(0.36)
    write_live_baseline(tmp_path, 352, 1000, 0.352, previous=read_live_baseline(tmp_path))
    assert read_live_baseline(tmp_path) == pytest.approx(0.36), \
        "退回 0.352 仍在 2% 内，但基线不能被它拉回"


def test_legacy_file_falls_back_to_ratio_not_the_ratcheted_minimum(tmp_path: Path):
    """升级前写下的文件没有 ratio_ref；读 ratio（最近实测），不读 ratio_min。"""
    (tmp_path / "live_params.json").write_text(
        '{"ratio": 0.33, "ratio_min": 0.10}', encoding="utf-8")
    assert read_live_baseline(tmp_path) == pytest.approx(0.33)


def test_output_dir_baseline_is_only_trusted_on_resume(tmp_path: Path):
    """P0-2 的第二个漏洞：旧 output_dir 里的基线会豁免坏掉的新模型。"""
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "out"
    model_dir.mkdir()
    output_dir.mkdir()
    write_live_baseline(output_dir, 930, 1000, 0.93)
    assert live_baseline_dirs(model_dir, output_dir, resume=False) == [model_dir]
    assert live_baseline_dirs(model_dir, output_dir, resume=True) == [model_dir, output_dir]
    assert read_live_baseline(*live_baseline_dirs(model_dir, output_dir, False)) is None, \
        "全新一轮读到了旧 output_dir 的基线"
    assert read_live_baseline(*live_baseline_dirs(model_dir, output_dir, True)) == \
        pytest.approx(0.93)


# ---------------------------------------------------------------- _preflight
def test_preflight_refuses_broken_fresh_model():
    m = _model()
    with torch.no_grad():
        m.embedding.weight.zero_()
    with pytest.raises(SystemExit) as exc:
        _preflight(m, _args())
    assert "有效参数" in str(exc.value) or "活参数比例" in str(exc.value)


def test_preflight_allows_documented_pruned_start():
    """docs/02 §1 的起点：33% 活参数 + --allow_dead_params 必须能开训。"""
    m = _model()
    with torch.no_grad():
        m.embedding.weight.zero_()
    _preflight(m, _args(allow_dead_params=True))       # 不抛异常即通过


def test_preflight_uses_recorded_baseline():
    m = _model()
    with torch.no_grad():
        m.embedding.weight.zero_()
    _live, _total, ratio = live_param_ratio(m)
    _preflight(m, _args(), baseline=ratio)            # 与基线一致 -> 放行


def test_preflight_checks_gamma_even_when_it_is_a_buffer():
    """`use_gla=False` 时 gamma 是 buffer。旧实现只查 named_parameters()，
    这种模型上 gamma<=0 的检查完全不存在（P1-3）。"""
    m = _model(use_gla=False)
    with torch.no_grad():
        m.blocks[0].msr.gamma.zero_()
    with pytest.raises(SystemExit) as exc:
        _preflight(m, _args())
    assert "gamma" in str(exc.value)


def test_preflight_rejects_gamma_above_one():
    """数学审计 F6：γ>1 让衰减项随距离增长，闭式扫描会溢出，必须拒绝。"""
    m = _model()
    with torch.no_grad():
        m.blocks[0].msr.gamma[0] = 1.5
    with pytest.raises(SystemExit) as exc:
        _preflight(m, _args())
    assert "越界" in str(exc.value)


def test_preflight_accepts_gamma_equal_to_one():
    """γ=1 是“完全不衰减”，数值上安全；边界不能误伤。"""
    m = _model()
    with torch.no_grad():
        m.blocks[0].msr.gamma[0] = 1.0
    _preflight(m, _args())
