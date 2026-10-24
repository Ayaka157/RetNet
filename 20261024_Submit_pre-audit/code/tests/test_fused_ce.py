"""F1 / P2-11: the optional fused CE must have the **same gradient** as the reference.

The old ``_fused_backward`` did ``p.scatter_(1, target, -1.0)``, which *replaces*
``p[target]`` with ``-1`` instead of subtracting one. The correct target entry is
``p[target] - 1``, so every fused training step had a biased gradient while the
loss looked identical (the forward uses ``lse - z_y``, never ``p``). The previous
submission had no test that set ``RETNET_FUSED_CE=1``, so nothing caught it.

These tests compare the fused path against ``F.cross_entropy`` element by element
on the loss *and* on both gradients, and then run one real ``forward``/``backward``
through the model with and without the environment switch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retnet_hf.fused_ce import LOGIT_CHUNK, fused_linear_cross_entropy  # noqa: E402
from retnet_hf.modeling_retnet import RetNetForCausalLM, RetNetHFConfig  # noqa: E402


def _reference(hidden, weight, target, w):
    logits = (hidden @ weight.t()).float()
    ce = F.cross_entropy(logits, target, reduction="none")
    return (ce * w).sum() / w.sum().clamp_min(1.0)


def _grads(fn, hidden, weight, target, w):
    h = hidden.detach().clone().requires_grad_(True)
    wt = weight.detach().clone().requires_grad_(True)
    loss = fn(h, wt, target, w)
    loss.backward()
    return loss.detach(), h.grad.clone(), wt.grad.clone()


def _case(n: int, d: int, vocab: int, seed: int):
    torch.manual_seed(seed)
    hidden = torch.randn(n, d)
    weight = torch.randn(vocab, d)
    target = torch.randint(0, vocab, (n,))
    w = torch.zeros(n, dtype=torch.float32)
    codes = torch.randint(0, 4, (n,))
    w[codes == 1] = 1.0
    w[codes == 2] = 0.1
    w[codes == 3] = 1.0
    return hidden, weight, target, w


def test_fused_matches_the_reference_gradient():
    hidden, weight, target, w = _case(37, 16, 64, seed=0)
    got = _grads(fused_linear_cross_entropy, hidden, weight, target, w)
    want = _grads(_reference, hidden, weight, target, w)
    assert torch.allclose(got[0], want[0]), f"loss {got[0].item()} != {want[0].item()}"
    assert torch.allclose(got[1], want[1], atol=1e-5), \
        f"grad_h differs by {(got[1] - want[1]).abs().max().item():.3e}"
    assert torch.allclose(got[2], want[2], atol=1e-5), \
        f"grad_w differs by {(got[2] - want[2]).abs().max().item():.3e}"


def test_fused_gradient_matches_across_several_logit_chunks():
    """The bug was per chunk; exercise more than one LOGIT_CHUNK."""
    n = LOGIT_CHUNK + 13
    hidden, weight, target, w = _case(n, 8, 32, seed=1)
    got = _grads(fused_linear_cross_entropy, hidden, weight, target, w)
    want = _grads(_reference, hidden, weight, target, w)
    assert torch.allclose(got[0], want[0])
    assert torch.allclose(got[1], want[1], atol=1e-5)
    assert torch.allclose(got[2], want[2], atol=1e-5)


def test_model_fused_path_matches_the_unfused_path(monkeypatch):
    """None of the shipped tests ever set RETNET_FUSED_CE=1 (P2-11 residual)."""
    torch.manual_seed(0)
    cfg = RetNetHFConfig(vocab_size=64, d_model=32, num_layers=2, num_heads=2,
                         value_dim=64, ffn_dim=64, dropout=0.0, use_gla=True)
    model = RetNetForCausalLM(cfg)
    torch.manual_seed(1)
    input_ids = torch.randint(1, 64, (2, 16))
    labels = torch.randint(1, 64, (2, 16))
    wcodes = torch.ones(2, 16, dtype=torch.long)

    def run(fused: bool):
        if fused:
            monkeypatch.setenv("RETNET_FUSED_CE", "1")
        else:
            monkeypatch.delenv("RETNET_FUSED_CE", raising=False)
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=input_ids, labels=labels, wcodes=wcodes).loss
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                 if p.grad is not None}
        return loss.detach(), grads

    loss_ref, grads_ref = run(False)
    loss_fused, grads_fused = run(True)
    assert torch.allclose(loss_fused, loss_ref), f"{loss_fused.item()} != {loss_ref.item()}"
    assert set(grads_fused) == set(grads_ref)
    for name in grads_ref:
        assert torch.allclose(grads_fused[name], grads_ref[name], atol=1e-5), \
            f"{name}: {(grads_fused[name] - grads_ref[name]).abs().max().item():.3e}"
