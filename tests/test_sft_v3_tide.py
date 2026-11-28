"""Unit & local end-to-end smoke tests for SFT v3 (「汐 / Tide」) data builder and trainer."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retnet_hf.modeling_retnet_v2 import RetNetV2Config, RetNetV2ForCausalLM
from scripts.retnet_v2 import build_sft_v3 as b3
from scripts.retnet_v2 import train_sft_v3 as t3


def _make_mini_tokenizer(path: Path) -> Tokenizer:
    vocab = {
        "<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2,
        "<|im_start|>": 3, "<|im_end|>": 4,
        "<|system|>": 5, "<|user|>": 6, "<|assistant|>": 7,
        "<|think|>": 8, "<|/think|>": 9, "\n": 10, " ": 11,
    }
    chars = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        ".,!?:;()[]+-*/=<>_'\"\\#$%@"
        "你好我是汐小天今天气不错首都大洲中国美国日本法国北京华盛顿亚洲北美洲"
        "计划改变目的地碰面更新确认思考关闭自动轻中深步算结果总价找回元公里"
        "先举手自首野生脑洞版万有引力牛顿质量加速度扮演搞混抱歉宠物生日"
    )
    for ch in chars:
        vocab.setdefault(ch, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|pad|>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.save(str(path))
    return tok


def test_external_filter_strips_identity_and_paranoia_noise():
    assert b3.clean_external_text("Hello, how can I help?", is_assistant=True) == "Hello, how can I help?"
    assert b3.clean_external_text("I'm 15 and need my parents' permission.", is_assistant=True) is None
    assert b3.clean_external_text("Because it's important to stay safe.", is_assistant=True) is None
    assert b3.clean_external_text("I'm sorry, but I can't talk about anything.", is_assistant=True) is None
    assert b3.clean_external_text("As an AI language model, I cannot do that.", is_assistant=True) is None
    assert b3.clean_external_text("我是通义千问助手。", is_assistant=True) is None
    assert b3.clean_external_text("<think>internal</think>Final answer.", is_assistant=True) == "Final answer."
    assert b3.clean_external_text("<think>unclosed reasoning", is_assistant=True) is None


def test_memory_v3_masks_all_filler_turns_and_uses_unique_fillers(tmp_path):
    tok = _make_mini_tokenizer(tmp_path / "tok.json")
    rng = random.Random(42)
    recs = b3.generate_memory_v3_examples(
        rng, n_examples=36, split="train", max_len=4096,
        zh_filler_pool=b3.ZH_FILLER_BASE, en_filler_pool=b3.EN_FILLER_BASE,
    )
    checked_long = 0
    for msgs, masked, src in recs:
        # Collect all filler turns (those in masked except the intentional mistake turn in correction)
        asst_indices = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if len(asst_indices) > 5:
            checked_long += 1
            # Every intermediate filler turn MUST be masked -> supervised turns must be <= 4!
            supervised_asst = [i for i in asst_indices if i not in masked]
            assert len(supervised_asst) <= 4, f"{src} leaked filler supervision: {len(supervised_asst)} supervised turns"
            # Verify NO duplicate filler user prompts inside the same conversation!
            filler_users = [msgs[i - 1]["content"] for i in masked if i > 0 and msgs[i - 1]["role"] == "user"]
            assert len(filler_users) == len(set(filler_users)), f"{src} had duplicate filler turns!"
    assert checked_long >= 10

    # Verify encoded conversation assigns code=2 (not code=4) to masked filler turns
    long_rec = next(r for r in recs if len(r[1]) >= 4 and r[2] == "memory_zh_fact_update")
    enc = b3.encode_conversation(tok, long_rec[0], target_code=4, max_len=4096, masked_assistant_indices=long_rec[1])
    assert enc is not None
    ids, codes = enc
    assert (codes == 4).sum() > 10
    assert (codes == 2).sum() > (codes == 4).sum()


def test_thinking_pack_encodes_balanced_native_tokens(tmp_path):
    tok = _make_mini_tokenizer(tmp_path / "tok.json")
    recs = b3.generate_thinking_pack(random.Random(7), n_examples=60, split="train")
    encoded_ids, encoded_codes = [], []
    by_mode = {}
    for msgs, masked, src in recs:
        enc = b3.encode_conversation(tok, msgs, target_code=5, max_len=1024, masked_assistant_indices=masked)
        assert enc is not None
        ids, codes = enc
        encoded_ids.append(ids)
        encoded_codes.append(codes)
        n_open = int((ids == b3.THINK_START_ID).sum())
        n_close = int((ids == b3.THINK_END_ID).sum())
        assert n_open == n_close
        by_mode.setdefault(src, []).append(n_open)

    # Verify off & auto_casual NEVER emit <|think|>; auto_reason / low / medium / high ALWAYS emit balanced 1/1
    for src, counts in by_mode.items():
        if "_off_" in src or "_auto_casual_" in src:
            assert all(c == 0 for c in counts), f"{src} emitted <|think|> unexpectedly"
        else:
            assert all(c == 1 for c in counts), f"{src} failed to emit balanced <|think|>"

    audit = b3.verify_encoded_dataset(np.stack(encoded_ids), np.stack(encoded_codes))
    assert audit["think_open_tokens"] == audit["think_close_tokens"] > 0


def test_sft_v3_trainer_4objective_smoke_step(tmp_path):
    tok_path = tmp_path / "tok.json"
    tok = _make_mini_tokenizer(tok_path)

    # Create tiny synthetic LM replay shard
    lm_dir = tmp_path / "lm"
    lm_dir.mkdir()
    np.random.default_rng(1).integers(12, 80, size=20000, dtype=np.uint16).tofile(lm_dir / "tiny.bin")

    # Build tiny SFT v3 dataset via builder helpers
    sft_dir = tmp_path / "sft_v3"
    sft_dir.mkdir()
    rng = random.Random(123)
    tr_ids, tr_codes, tr_meta = [], [], []
    for msgs, msk, src in b3.generate_short_switch_examples(rng, 8, "train"):
        enc = b3.encode_conversation(tok, msgs, 1, 512, msk)
        if enc:
            tr_ids.append(enc[0]); tr_codes.append(enc[1]); tr_meta.append({"source": src, "objective": "dialogue"})
    for msgs, msk, src in b3.generate_thinking_pack(rng, 12, "train"):
        enc = b3.encode_conversation(tok, msgs, 5, 512, msk)
        if enc:
            tr_ids.append(enc[0]); tr_codes.append(enc[1]); tr_meta.append({"source": src, "objective": "tide"})
    for msgs, msk, src in b3.generate_memory_v3_examples(rng, 12, "train", 512, b3.ZH_FILLER_BASE, b3.EN_FILLER_BASE):
        enc = b3.encode_conversation(tok, msgs, 4, 512, msk)
        if enc:
            tr_ids.append(enc[0]); tr_codes.append(enc[1]); tr_meta.append({"source": src, "objective": "memory"})
    lm_i, lm_c = b3.pack_lm_replay_rows(lm_dir, 8, 512, 99)
    for k in range(len(lm_i)):
        tr_ids.append(lm_i[k]); tr_codes.append(lm_c[k]); tr_meta.append({"source": "pretrain_lm_replay", "objective": "lm"})

    arr_i = np.stack(tr_ids)
    arr_c = np.stack(tr_codes)
    for split in ("train", "val"):
        np.save(sft_dir / f"{split}.ids.npy", arr_i)
        np.save(sft_dir / f"{split}.wcode.npy", arr_c)
        (sft_dir / f"{split}.meta.jsonl").write_text(
            "\n".join(f'{{"source": "{m["source"]}", "objective": "{m["objective"]}"}}' for m in tr_meta) + "\n",
            encoding="utf-8",
        )

    cfg = RetNetV2Config(
        vocab_size=256, d_model=64, num_layers=2, num_heads=4, num_kv_heads=2,
        head_dim=16, value_head_dim=16, ffn_dim=128, swa_layers=[1], swa_window=32,
        conv_kernel=4, chunk_size=16, tie_weights=True,
    )
    model = RetNetV2ForCausalLM(cfg)
    t3.configure_fast_paths(model, enable=False)
    obj_w = {"dialogue": 0.42, "tide": 0.25, "memory": 0.18, "lm": 0.15}
    wrapper = t3.SFTV3DDPWrapper(model, obj_weights=obj_w, chunk_tokens=128)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sampler = t3.BalancedSFTV3Sampler(sft_dir, batch_size=4, rank=0, seed=7)

    # Run 2 full forward+backward+step updates + val eval
    losses = []
    for step in (1, 2):
        opt.zero_grad(set_to_none=True)
        ids_b, codes_b = sampler.sample_batch(step, 0, torch.device("cpu"))
        loss, stats = wrapper(ids_b, codes_b)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        # Verify all 4 objective token counts are > 0 in balanced batch!
        cnts = stats[4:].tolist()
        assert all(c > 0 for c in cnts), f"Expected all 4 objectives active in batch, got counts={cnts}"

    val = t3.evaluate_sft_val(model, sft_dir, obj_w, torch.device("cpu"), batch_size=4)
    assert all(np.isfinite(val[k]) for k in ("weighted", "dialogue", "tide", "memory", "lm"))


def test_r1_cot_jsonl_parser_and_slot_rotation(tmp_path):
    tok = _make_mini_tokenizer(tmp_path / "tok.json")
    jsonl = tmp_path / "r1_sample.jsonl"
    rows = [
        # Good score=9 short CoT
        {"instruction": "计算 12+8", "input": "", "output": "<think>\n先算 12 + 8 = 20，结果很明确，验算一下也没问题。\n</think>\n答案是 20。", "score": 9},
        # Low score=5 -> must be skipped!
        {"instruction": "skip me", "input": "", "output": "<think>\nshort reasoning text here for skip check\n</think>\nanswer", "score": 5},
        # Identity leak -> must be skipped!
        {"instruction": "who?", "input": "", "output": "<think>\nI am DeepSeek reasoning here\n</think>\nI am DeepSeek.", "score": 10},
    ]
    import json
    jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    parsed = b3.extract_zh_r1_cot_jsonl(jsonl, tok, random.Random(1), max_rows=10, min_score=8)
    assert len(parsed) == 1
    msgs, src = parsed[0]
    assert src.startswith("cot_zh_r1_")
    enc = b3.encode_conversation(tok, msgs, target_code=5, max_len=512)
    assert enc is not None
    # Verify exact 64-seq step-level slot balance for batch_size=8 across 4 micro-steps (x2 GPUs)
    sft_dir = tmp_path / "s_rot"
    sft_dir.mkdir()
    np.save(sft_dir / "train.ids.npy", np.zeros((4, 65), dtype=np.uint16))
    np.save(sft_dir / "train.wcode.npy", np.zeros((4, 65), dtype=np.uint8))
    (sft_dir / "train.meta.jsonl").write_text(
        '{"source":"zh_everyday","objective":"dialogue"}\n'
        '{"source":"en_magpie_s2","objective":"dialogue"}\n'
        '{"source":"tide_persona_zh","objective":"tide"}\n'
        '{"source":"memory_zh_fact_update","objective":"memory"}\n',
        encoding="utf-8",
    )
    sampler = t3.BalancedSFTV3Sampler(sft_dir, batch_size=8, rank=0, seed=1)
    totals = {}
    for micro in range(4):
        for k, cnt in sampler._slot_counts(micro):
            totals[k] = totals.get(k, 0) + cnt * 2  # 2 GPUs
    assert totals == {"zh_chat": 22, "en_chat": 12, "tide": 14, "memory": 8, "lm": 8}
