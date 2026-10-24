"""E07 的守卫：真的做一次梯度覆盖检查，而不是在注释里说做了。

旧实现只有一句注释（“另加一次梯度覆盖检查”），代码里没有任何统计；
`docs/01` 自己也写着“尚未落地”。这个测试证明五件事：

1. 反向时钩子真的收到每个参数的梯度（覆盖统计不是空的）；
2. 故意冻结一个参数 -> 它被识别为死参数；
3. 死参数占比超过阈值 -> ``on_step_end`` 抛 SystemExit（守卫会红）；
4. **按元素**统计：整行/整列的梯度被零掉（但权重非零）必须被看见，
   这是旧实现“只要有一个元素活着就整个参数算活”的漏洞（P0-4）；
5. 权重本身为 0 的已知死质量（E08）不触发停机，且它不能跨参数掩盖
   另一个张量被冻住的事实。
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
    GradCoverageCallback, classify_dead_grad_params,
)


def _model() -> RetNetForCausalLM:
    torch.manual_seed(0)
    cfg = RetNetHFConfig(vocab_size=64, d_model=32, num_layers=2, num_heads=2,
                         value_dim=64, ffn_dim=64, dropout=0.0, use_gla=True)
    return RetNetForCausalLM(cfg)


def _step(model) -> None:
    x = torch.randint(1, 64, (2, 8))
    model(x, labels=x).loss.backward()


def _state(step: int = 1):
    return SimpleNamespace(global_step=step, is_world_process_zero=True)


def test_pure_classification():
    names = ["a", "b", "c"]
    assert classify_dead_grad_params(names, {"a": 1e-3, "b": 0.0}) == ["b", "c"]


def test_all_params_get_gradients_on_a_healthy_model():
    m = _model()
    cb = GradCoverageCallback(m, tol=1.0)
    _step(m)
    dead = cb.check_now()
    assert dead == [], f"健康模型不该有死参数：{dead}"
    unexplained, _total, frac, _dead = cb.dead_stats()
    assert unexplained == 0 and frac == 0.0


def test_frozen_parameter_is_detected_and_turns_red():
    m = _model()
    frozen = "blocks.1.msr.q_proj.weight"
    dict(m.named_parameters())[frozen].requires_grad_(False)
    cb = GradCoverageCallback(m, tol=0.0)
    _step(m)
    dead = cb.check_now()
    assert frozen in dead, f"冻结的参数没有被识别：dead={dead}"
    # 阈值 0 -> 任何一个死参数都必须让训练停下来
    cb2 = GradCoverageCallback(m, tol=0.0)
    _step(m)
    with pytest.raises(SystemExit) as exc:
        cb2.on_step_end(None, _state(), None)
    assert "死梯度" in str(exc.value)


def test_hooks_are_removed_after_the_check():
    m = _model()
    cb = GradCoverageCallback(m, tol=1.0)
    _step(m)
    cb.check_now()
    assert cb._handles == [], "检查后必须摘掉钩子，否则每步都白付一次回调开销"
    # 再跑一步不报错（钩子已摘掉）
    _step(m)


def test_waits_for_the_configured_step():
    m = _model()
    cb = GradCoverageCallback(m, tol=0.0, check_step=3)
    with pytest.raises(SystemExit):
        # 先把一个参数弄死，再在 step 3 触发
        dict(m.named_parameters())["blocks.1.msr.q_proj.weight"].requires_grad_(False)
        _step(m)
        cb.on_step_end(None, _state(1), None)      # 未到 step 3：不检查
        cb.on_step_end(None, _state(3), None)      # 到了：检查并停机


def test_partial_zero_gradient_rows_are_counted():
    """P0-4 的核心：零掉一半梯度行、权重仍非零 -> 必须按元素看见。

    旧实现记录 ``grad.abs().max()``，剩下那一半的任何非零元素都会让整个参数
    被判为“活”，这一半永远不可见。
    """
    m = _model()
    p = dict(m.named_parameters())["blocks.1.msr.q_proj.weight"]
    rows = p.shape[0] // 2
    p.register_hook(lambda g: _zero_rows(g, rows))
    cb = GradCoverageCallback(m, tol=1.0)
    _step(m)
    unexplained, _total, frac, dead = cb.dead_stats()
    assert dead >= rows * p.shape[1], f"只看到 {dead} 个死元素，应 >= {rows * p.shape[1]}"
    assert unexplained == dead, "权重非零时，死元素必须全部算作无法解释"
    assert frac > 0.0
    # 用阈值 0 触发一次，证明守卫真的会红
    cb2 = GradCoverageCallback(m, tol=0.0)
    p.register_hook(lambda g: _zero_rows(g, rows))
    _step(m)
    with pytest.raises(SystemExit):
        cb2.on_step_end(None, _state(), None)


def test_known_zero_weight_mass_is_not_counted_as_unexplained():
    """权重为 0 的元素是 E08 的已知死质量；与本参数死元素重合时不该再报。

    用 GroupNorm 的 bias：它初始化就是精确 0，把它自己的梯度也零掉，
    这个参数就只剩“已知死质量”，不应触发 tol=0 的停机。
    """
    m = _model()
    p = dict(m.named_parameters())["blocks.0.msr.group_norm.bias"]
    assert torch.all(p == 0), "前提：这个参数初始化就是 0"
    p.register_hook(lambda g: torch.zeros_like(g))
    cb = GradCoverageCallback(m, tol=0.0)
    _step(m)
    unexplained, _total, _frac, dead = cb.dead_stats()
    assert dead == p.numel(), f"已知死质量 {p.numel()} 没被统计到：dead={dead}"
    assert unexplained == 0, f"零权重被重复算成无法解释的死梯度：{unexplained}"
    cb.on_step_end(None, _state(), None)          # tol=0 也不该抛


def test_known_zero_mass_cannot_mask_another_frozen_tensor():
    """逐参数扣减，不是全局扣减：已知零质量不能把另一个冻住的张量盖住。"""
    m = _model()
    bias = dict(m.named_parameters())["blocks.0.msr.group_norm.bias"]
    bias.register_hook(lambda g: torch.zeros_like(g))
    dict(m.named_parameters())["blocks.1.msr.q_proj.weight"].requires_grad_(False)
    cb = GradCoverageCallback(m, tol=0.0)
    _step(m)
    _unexplained, _total, _frac, _dead = cb.dead_stats()
    with pytest.raises(SystemExit):
        cb.on_step_end(None, _state(), None)


def _zero_rows(grad, rows):
    grad = grad.clone()
    grad[:rows] = 0.0
    return grad

