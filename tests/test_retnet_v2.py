"""Unit, numerical equivalence, O(1)-cache, cross-backend, and gradient tests for RetNet-v2."""
from __future__ import annotations

import pytest
import torch

from retnet_hf.delta_kernel import gated_delta_chunkwise, gated_delta_recurrent, l2_norm
from retnet_hf.modeling_retnet_v2 import HAS_FLA, HAS_FLEX, HAS_LIGER, RetNetV2Config, RetNetV2ForCausalLM


@pytest.mark.parametrize("seq_len,chunk_size", [(64, 32), (77, 32), (128, 64), (19, 8)])
def test_gated_delta_chunkwise_matches_recurrent_forward_and_backward(seq_len, chunk_size):
    torch.manual_seed(42)
    bsz, n_heads, dk, dv = 2, 3, 16, 16
    q = l2_norm(torch.randn(bsz, n_heads, seq_len, dk, requires_grad=True))
    k = l2_norm(torch.randn(bsz, n_heads, seq_len, dk, requires_grad=True))
    v = torch.randn(bsz, n_heads, seq_len, dv, requires_grad=True)
    g = -torch.rand(bsz, n_heads, seq_len) * 0.2
    g.requires_grad_(True)
    beta = torch.rand(bsz, n_heads, seq_len) * 1.6 + 0.1
    beta.requires_grad_(True)
    init_state = torch.randn(bsz, n_heads, dk, dv, requires_grad=True)

    tensors_r = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta, init_state)]
    tensors_c = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta, init_state)]

    out_r, st_r = gated_delta_recurrent(*tensors_r)
    out_c, st_c = gated_delta_chunkwise(*tensors_c[:5], state=tensors_c[5], chunk_size=chunk_size)

    assert torch.allclose(out_c, out_r, atol=1e-4, rtol=1e-4), (out_c - out_r).abs().max().item()
    assert torch.allclose(st_c, st_r, atol=1e-4, rtol=1e-4), (st_c - st_r).abs().max().item()

    grad_out = torch.randn_like(out_r)
    grad_st = torch.randn_like(st_r)
    (out_r * grad_out).sum().add((st_r * grad_st).sum()).backward()
    (out_c * grad_out).sum().add((st_c * grad_st).sum()).backward()

    for idx, (tr, tc) in enumerate(zip(tensors_r, tensors_c)):
        assert tr.grad is not None and tc.grad is not None
        assert torch.allclose(tc.grad, tr.grad, atol=2e-4, rtol=2e-4), (
            f"grad mismatch at arg {idx}: max diff {(tc.grad - tr.grad).abs().max().item()}"
        )


def test_model_chunkwise_matches_incremental_decode_and_o1_cache():
    torch.manual_seed(7)
    cfg = RetNetV2Config(
        vocab_size=256,
        d_model=64,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        value_head_dim=16,
        ffn_dim=128,
        swa_layers=[2, 5],
        swa_window=12,
        conv_kernel=4,
        chunk_size=8,
        dropout=0.0,
    )
    model = RetNetV2ForCausalLM(cfg).eval()
    seq_len = 35
    ids = torch.randint(0, cfg.vocab_size, (2, seq_len))

    with torch.no_grad():
        out_full = model(ids, mode="chunkwise", use_cache=True)

        prefill = model(ids[:, :19], mode="chunkwise", use_cache=True)
        past = prefill.past_key_values
        step_logits = [prefill.logits]
        for t in range(19, seq_len):
            step = model(ids[:, t:t + 1], past_key_values=past, mode="recurrent", use_cache=True)
            past = step.past_key_values
            step_logits.append(step.logits)
        logits_inc = torch.cat(step_logits, dim=1)

    max_diff = (out_full.logits - logits_inc).abs().max().item()
    assert max_diff < 1e-4, f"chunkwise vs incremental mismatch: {max_diff}"

    for idx, cache in enumerate(past):
        assert cache.seen_tokens == seq_len
        if idx in cfg.swa_layers:
            assert cache.swa_k.shape[2] == cfg.swa_window - 1
            assert cache.swa_v.shape[2] == cfg.swa_window - 1
            assert cache.delta_state is None
        else:
            assert cache.delta_state.shape == (2, cfg.num_heads, cfg.head_dim, cfg.value_head_dim)
            assert cache.delta_state.dtype == torch.float32
            assert cache.conv_q.shape[-1] == cfg.conv_kernel - 1
            assert cache.swa_k is None


def test_fp32_master_bf16_autocast_all_params_live_and_move():
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = RetNetV2Config(
        vocab_size=256,
        d_model=64,
        num_layers=5,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        value_head_dim=16,
        ffn_dim=128,
        swa_layers=[4],
        swa_window=16,
        conv_kernel=4,
        chunk_size=8,
        z_loss_weight=1e-4,
    )
    model = RetNetV2ForCausalLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.randint(0, cfg.vocab_size, (2, 24), device=device)

    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        out = model(ids, labels=ids)
    assert torch.isfinite(out.loss)
    out.loss.backward()

    zero_grad = [k for k, p in model.named_parameters() if p.grad is None or p.grad.abs().max().item() == 0.0]
    assert not zero_grad, f"Parameters received zero gradient: {zero_grad}"

    opt.step()
    unchanged = [k for k, p in model.named_parameters() if torch.equal(p.detach(), before[k])]
    assert not unchanged, f"Parameters did not move after step: {unchanged}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_FLA and HAS_LIGER and HAS_FLEX), reason="FLA/Liger/Flex CUDA only")
def test_fused_cloud_backend_matches_portable_pytorch_state_dict():
    torch.manual_seed(99)
    device = torch.device("cuda")
    common = dict(
        vocab_size=512, d_model=256, num_layers=6, num_heads=4, num_kv_heads=2,
        head_dim=64, value_head_dim=64, ffn_dim=640, swa_layers=[2, 5],
        swa_window=64, conv_kernel=4, chunk_size=32, z_loss_weight=1e-4,
    )
    m_ref = RetNetV2ForCausalLM(RetNetV2Config(**common, use_fla=False, use_liger=False, use_flex_swa=False)).to(device)
    m_fast = RetNetV2ForCausalLM(RetNetV2Config(**common, use_fla=True, use_liger=True, use_flex_swa=True)).to(device)
    m_fast.load_state_dict(m_ref.state_dict(), strict=True)

    ids = torch.randint(0, 512, (2, 128), device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_ref = m_ref(ids, labels=ids)
        out_fast = m_fast(ids, labels=ids, return_logits=False)

    assert abs(out_ref.loss.item() - out_fast.loss.item()) < 5e-2, (out_ref.loss.item(), out_fast.loss.item())
    out_ref.loss.backward()
    out_fast.loss.backward()
    for name, p_ref in m_ref.named_parameters():
        p_fast = dict(m_fast.named_parameters())[name]
        assert p_fast.grad is not None and torch.isfinite(p_fast.grad).all(), name


def test_500m_swa_retnet_parameter_count_on_meta():
    cfg = RetNetV2Config(
        vocab_size=32768,
        d_model=1280,
        num_layers=24,
        num_heads=10,
        num_kv_heads=2,
        head_dim=128,
        value_head_dim=128,
        ffn_dim=3200,
        swa_layers=[4, 9, 14, 19, 23],
        swa_window=512,
        conv_kernel=4,
        chunk_size=64,
    )
    with torch.device("meta"):
        model = RetNetV2ForCausalLM(cfg)
    unique_params = sum(p.numel() for p in set(model.parameters()))
    assert 500_000_000 <= unique_params <= 525_000_000, f"Unexpected param count: {unique_params:,}"


def test_save_pretrained_safetensors_and_reload(tmp_path):
    torch.manual_seed(55)
    cfg = RetNetV2Config(
        vocab_size=256,
        d_model=64,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        value_head_dim=16,
        ffn_dim=128,
        swa_layers=[3],
        swa_window=16,
        conv_kernel=4,
        chunk_size=8,
        tie_weights=True,
    )
    m = RetNetV2ForCausalLM(cfg).eval()
    save_dir = tmp_path / "ckpt"
    m.save_pretrained(save_dir, safe_serialization=True)
    m2 = RetNetV2ForCausalLM.from_pretrained(save_dir).eval()
    assert m2.lm_head.weight.data_ptr() == m2.embed.weight.data_ptr()
    ids = torch.randint(0, 256, (2, 20))
    with torch.no_grad():
        diff = (m(ids).logits - m2(ids).logits).abs().max().item()
    assert diff == 0.0, diff


def test_sft_pipeline_encoding_and_ddp_wrapper():
    import random
    import sys
    from pathlib import Path
    from tokenizers import Tokenizer, models, pre_tokenizers

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "retnet_v2"))
    import build_sft_v2
    import train_sft_v2

    # 1. Anti-pollution filter
    assert build_sft_v2.clean_assistant_text("<think>internal</think>你好世界") == "你好世界"
    assert build_sft_v2.clean_assistant_text("<think>unclosed") is None
    assert build_sft_v2.clean_assistant_text("I am DeepSeek AI.") is None
    assert build_sft_v2.clean_assistant_text("我是通义千问助手。") is None

    # 2. Disjoint train/val programmatic entities
    assert set(build_sft_v2.TRAIN_ZH_CITIES).isdisjoint(build_sft_v2.EVAL_ZH_CITIES)
    assert set(build_sft_v2.TRAIN_ZH_PLACES).isdisjoint(build_sft_v2.EVAL_ZH_PLACES)
    assert set(build_sft_v2.TRAIN_ZH_NAMES).isdisjoint(build_sft_v2.EVAL_ZH_NAMES)
    assert set(build_sft_v2.TRAIN_EN_CITIES).isdisjoint(build_sft_v2.EVAL_EN_CITIES)
    assert set(build_sft_v2.TRAIN_EN_NAMES).isdisjoint(build_sft_v2.EVAL_EN_NAMES)

    # 3. Masking mistaken assistant turn during correction recovery
    vocab = {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2, "<|im_start|>": 3, "<|im_end|>": 4,
             "<|system|>": 5, "<|user|>": 6, "<|assistant|>": 7, "\n": 8}
    for i, ch in enumerate("abcde fghij klmno zqx", start=9):
        vocab.setdefault(ch, i)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|pad|>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    msgs = [
        {"role": "user", "content": "abc"},
        {"role": "assistant", "content": "zqx"},
        {"role": "user", "content": "def"},
        {"role": "assistant", "content": "ghi jkl"},
    ]
    enc = build_sft_v2.encode_conversation(tok, msgs, target_code=4, max_len=128, masked_assistant_indices={1})
    assert enc is not None
    arr_ids, arr_codes = enc
    assert int((arr_codes == 4).sum()) > 0
    # Ensure all mistaken "zqx" tokens are masked as code 2 (not 4), while recovery "ghi jkl" are code 4
    wrong_ids = set(tok.encode("zqx").ids) - {0}
    right_ids = set(tok.encode("ghijkl").ids) - {0}
    for tid, code in zip(arr_ids.tolist(), arr_codes.tolist()):
        if tid in wrong_ids:
            assert code == 2, f"Mistaken assistant token {tid} was not masked (code={code})"
        if tid in right_ids:
            assert code == 4, f"Recovery assistant token {tid} was not supervised (code={code})"

    # 4. SFTDDPWrapper forward + backward gradient flow across all parameters
    torch.manual_seed(77)
    cfg = RetNetV2Config(
        vocab_size=128, d_model=64, num_layers=2, num_heads=4, num_kv_heads=2,
        head_dim=16, value_head_dim=16, ffn_dim=128, swa_layers=[1], swa_window=16,
        conv_kernel=4, chunk_size=8, tie_weights=True,
    )
    m = RetNetV2ForCausalLM(cfg)
    wrapper = train_sft_v2.SFTDDPWrapper(m, {"dialogue": 0.5, "memory": 0.3, "lm": 0.2})
    ids = torch.randint(1, 128, (3, 33))
    codes = torch.zeros((3, 33), dtype=torch.long)
    codes[0, 10:25] = 1
    codes[1, 15:28] = 4
    codes[2, 1:33] = 3
    loss, stats_t = wrapper(ids, codes)
    assert torch.isfinite(loss) and loss.item() > 0
    assert (stats_t[3:] > 0).all(), f"Expected all 3 objective counts > 0, got {stats_t}"
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert p.grad.abs().max().item() > 0.0, f"Zero grad on {name}"
