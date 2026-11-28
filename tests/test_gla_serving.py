"""CPU tests for native GLA-S serving paths (chunkwise prefill + recurrent decode)."""
from __future__ import annotations

import torch

from retnet_hf.modeling_retnet import RetNetForCausalLM, RetNetHFConfig


def _tiny() -> RetNetForCausalLM:
    torch.manual_seed(0)
    cfg = RetNetHFConfig(vocab_size=100, d_model=64, num_layers=2, num_heads=4,
                         value_dim=128, ffn_dim=128, dropout=0.0, use_gla=True,
                         use_growth_ln=False, checkpoint_layers=-1,
                         chunk_size=8, mode="chunkwise", gla_rank=4,
                         gla_groups=1, gla_layers="all")
    return RetNetForCausalLM(cfg).eval()


def test_gla_chunkwise_matches_recurrent():
    m = _tiny()
    ids = torch.randint(3, 100, (1, 13))          # deliberately not a multiple of chunk 8
    with torch.inference_mode():
        lc, sc = m._forward_hidden(ids, mode="chunkwise", return_state=True, chunk_size=8)
        lr, sr = m._forward_hidden(ids, mode="recurrent", return_state=True)
    assert lc.shape == lr.shape
    assert torch.allclose(lc, lr, atol=1e-4, rtol=0)
    assert torch.allclose(sc[0], sr[0], atol=1e-4, rtol=0)


def test_gla_generate_runs_with_chunkwise_prefill():
    m = _tiny()
    ids = torch.randint(3, 100, (1, 13))
    out = m.generate(ids, max_new_tokens=3, temperature=0.0, eos_id=None,
                     device=torch.device("cpu"))
    assert out.shape == (1, 16)
