"""Tests for RetNet-v2 serving runtime, dual-model routing, token-budget history, and frontend switcher."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "serve"))

from retnet_hf.modeling_retnet_v2 import RetNetV2Config, RetNetV2ForCausalLM
from serve import play_store, retnet_play_server as srv, v2_runtime


def _make_mini_v2_tok(tmp_path: Path) -> v2_runtime.RetNetV2TokenizerAdapter:
    vocab = {
        "<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2,
        "<|im_start|>": 3, "<|im_end|>": 4,
        "<|system|>": 5, "<|user|>": 6, "<|assistant|>": 7,
        "\n": 8,
    }
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.!?你好世界测试历史回答系统"
    for i, ch in enumerate(chars, start=9):
        vocab.setdefault(ch, i)
    t = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|pad|>"))
    t.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    p = tmp_path / "mini_tok.json"
    t.save(str(p))
    return v2_runtime.RetNetV2TokenizerAdapter(p)


def test_v2_encode_token_budget_keeps_more_than_8_turns_and_handles_cross_model(tmp_path):
    tok = _make_mini_v2_tok(tmp_path)
    # 15 turns — legacy 8-turn cap would drop 7 turns; token-budget keeps all 15 within 4096!
    history = [
        {"user": f"u{i}", "assistant": f"a{i}", "reply_ids": tok.encode(f"a{i}"), "model": "v2"}
        for i in range(15)
    ]
    # Add a cross-model turn from v21 with bogus v21 token IDs (e.g. 9999) — must re-encode assistant text!
    history.append({"user": "hi", "assistant": "world", "reply_ids": [9999, 9998], "model": "v21"})

    ids_all, kept_all = v2_runtime.encode_v2_prompt_ids(
        tok, history, "final", system="sys", budget=4096, model_id="v2"
    )
    assert kept_all == 16
    assert ids_all[0] == v2_runtime.BOS_ID
    assert 9999 not in ids_all and 9998 not in ids_all
    assert "world" in tok.decode(ids_all, skip_special_tokens=True).replace(" ", "")

    # Tight budget drops oldest turns first while ALWAYS preserving system + newest turns + prompt
    ids_tight, kept_tight = v2_runtime.encode_v2_prompt_ids(
        tok, history, "final", system="sys", budget=95, model_id="v2"
    )
    assert len(ids_tight) <= 95
    assert 1 <= kept_tight < 16
    decoded = tok.decode(ids_tight, skip_special_tokens=True).replace(" ", "")
    assert "sys" in decoded and "final" in decoded and "world" in decoded


def test_v2_generate_o1_streaming_and_cancel(tmp_path):
    torch.manual_seed(11)
    cfg = RetNetV2Config(
        vocab_size=128, d_model=64, num_layers=2, num_heads=4, num_kv_heads=2,
        head_dim=16, value_head_dim=16, ffn_dim=128, swa_layers=[1], swa_window=16,
        conv_kernel=4, chunk_size=8, tie_weights=True,
    )
    m = RetNetV2ForCausalLM(cfg).eval()
    inp = torch.randint(8, 120, (1, 12))
    seen = []

    def cb(tid: int) -> bool:
        seen.append(tid)
        return len(seen) >= 5

    out, reason = v2_runtime.generate_v2(
        m, inp, max_new_tokens=20, temperature=0.7, top_k=20, top_p=0.9,
        repetition_penalty=1.1, no_repeat_ngram_size=3, device="cpu", on_token=cb,
    )
    assert reason == "callback"
    assert len(out) == 5 and out == seen


def test_play_store_history_turns_exceeds_8_and_preserves_model_id(tmp_path):
    st = play_store.PlayStore(tmp_path / "t.db")
    try:
        u = st.register("tester", "pass123")
        conv = st.create_conversation(u["id"])
        for i in range(14):
            st.append_message(u["id"], conv["id"], "user", f"q{i}")
            st.append_message(
                u["id"], conv["id"], "assistant", f"a{i}",
                reply_ids=[10 + i], meta={"model_id": "v2" if i % 2 == 0 else "v21"},
            )
        turns = st.history_turns(u["id"], conv["id"], max_turns=64)
        assert len(turns) == 14
        assert turns[0]["user"] == "q0" and turns[0]["model"] == "v2"
        assert turns[13]["user"] == "q13" and turns[13]["model"] == "v21"
        # Legacy history_for(max_turns=8) remains 100% backward-compatible
        assert len(st.history_for(u["id"], conv["id"], 8)) == 8
    finally:
        st.close()


def test_dual_model_health_and_parse_body_routing(tmp_path, monkeypatch):
    tok = _make_mini_v2_tok(tmp_path)
    slot_v2 = srv.ModelSlot(
        id="v2", label="SWA-RetNet-v2 (0.5B · 4k)", kind="v2",
        model=object(), tok=tok, model_dir="D:/mock/v2",
        params=513_081_852, context_max=4096, default_system=v2_runtime.V2_DEFAULT_SYSTEM,
    )
    slot_v21 = srv.ModelSlot(
        id="v21", label="v21.3-chat (0.5B · 2k 旧版)", kind="v1",
        model=object(), tok=tok, model_dir="checkpoints/v21",
        params=504_179_896, context_max=2048, default_system=srv.V1_DEFAULT_SYSTEM,
    )
    monkeypatch.setitem(srv.S, "models", {"v2": slot_v2, "v21": slot_v21})
    monkeypatch.setitem(srv.S, "default_model", "v2")

    client = TestClient(srv.api)
    h = client.get("/api/health").json()
    assert h["ok"] is True
    assert h["default_model"] == "v2"
    assert h["context_max"] == 4096
    assert [m["id"] for m in h["models"]] == ["v2", "v21"]

    # Default model -> v2, allows 4096 context & >8 anonymous history turns
    hist12 = [{"user": f"u{i}", "assistant": f"a{i}", "reply_ids": [10], "model": "v2"} for i in range(12)]
    job_v2, err = srv._parse_body({"prompt": "hi", "context": 4096, "history": hist12})
    assert err is None and job_v2 is not None
    assert job_v2.model_id == "v2" and job_v2.context == 4096 and len(job_v2.history) == 12

    # Explicit v21 -> clamps context to 2048
    job_v21, err = srv._parse_body({"prompt": "hi", "model": "v21", "context": 4096})
    assert err is None and job_v21 is not None
    assert job_v21.model_id == "v21" and job_v21.context == 2048

    # Unknown model -> clean 400
    job_bad, err = srv._parse_body({"prompt": "hi", "model": "nonexistent_model"})
    assert job_bad is None and err is not None and err.status_code == 400


def test_frontend_html_has_dual_model_switcher_and_no_8turn_hard_cap():
    html = (ROOT / "serve" / "index.html").read_text(encoding="utf-8")
    assert 'id="modelSelect"' in html
    assert 'id="thinkMode"' in html
    assert "thinking_mode" in html
    assert 'value="4096"' in html
    assert "selectedModelId" in html
    assert ".slice(-8)" not in html
    assert ".slice(-64)" in html


def test_v2_thinking_directive_and_hard_budget_auto_close(tmp_path):
    # Test directive injection & replacement
    s1 = v2_runtime.apply_thinking_directive("你是汐。", "high", enabled=True)
    assert s1.endswith("[思考：深]")
    s2 = v2_runtime.apply_thinking_directive(s1, "off", enabled=True)
    assert "[思考：关闭]" in s2 and "[思考：深]" not in s2

    # Test native <|think|>/<|/think|> decoding + hard auto-close guardrail on a tiny model
    vocab = {
        "<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2,
        "<|im_start|>": 3, "<|im_end|>": 4,
        "<|system|>": 5, "<|user|>": 6, "<|assistant|>": 7,
        "<|think|>": 8, "<|/think|>": 9, "\n": 10, "a": 11, "b": 12,
    }
    t = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|pad|>"))
    t.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    p = tmp_path / "think_tok.json"
    t.save(str(p))
    tok = v2_runtime.RetNetV2TokenizerAdapter(p)
    assert tok.has_native_think_tokens is True
    assert tok.decode([8, 11, 9, 12], skip_special_tokens=True) == "<think>a</think>b"

    # Mock model that ALWAYS tries to emit <|think|> on step 0 and token 11 forever afterward
    class _AlwaysThinkModel:
        def __init__(self):
            self.step = 0

        def __call__(self, x, past_key_values=None, mode="chunkwise", use_cache=True, return_logits=True):
            logits = torch.full((1, x.size(1), 16), -10.0)
            if self.step == 0:
                logits[0, -1, 8] = 20.0  # tries to open <|think|>
            else:
                logits[0, -1, 11] = 20.0  # loops inside thinking forever
            self.step += 1
            return type("Out", (), {"logits": logits, "past_key_values": past_key_values})()

    # Mode "off": token 8 MUST be hard-masked -> zero <|think|> emitted!
    out_off, _ = v2_runtime.generate_v2(
        _AlwaysThinkModel(), torch.tensor([[1, 11]]), max_new_tokens=40, temperature=0.0,
        thinking_mode="off", has_native_think_tokens=True, device="cpu",
    )
    assert 8 not in out_off and 9 not in out_off

    # Mode "low" with cap=4: model opens <|think|> (8), thinks 4 tokens, then guardrail MUST auto-inject <|/think|> (9)!
    out_low, _ = v2_runtime.generate_v2(
        _AlwaysThinkModel(), torch.tensor([[1, 11]]), max_new_tokens=45, temperature=0.0,
        thinking_mode="low", has_native_think_tokens=True, think_max_tokens=4, device="cpu",
    )
    assert out_low[0] == 8
    assert 9 in out_low
    assert out_low.index(9) == 5  # 1 open + 4 think tokens -> forced close at index 5!

    # Model that tries to emit EOS/IM_END inside <|think|>: must auto-close with <|/think|> (9) and continue answering!
    class _PrematureEosInThinkModel:
        def __init__(self):
            self.step = 0

        def __call__(self, x, past_key_values=None, mode="chunkwise", use_cache=True, return_logits=True):
            logits = torch.full((1, x.size(1), 16), -10.0)
            if self.step == 0:
                logits[0, -1, 8] = 20.0   # open <|think|>
            elif self.step == 1:
                logits[0, -1, 11] = 20.0  # 1 think token
            elif self.step == 2:
                logits[0, -1, 4] = 20.0   # premature IM_END inside think!
            elif self.step == 3:
                logits[0, -1, 12] = 20.0  # final answer token after auto-close
            else:
                logits[0, -1, 4] = 20.0   # legitimate IM_END after answer
            self.step += 1
            return type("Out", (), {"logits": logits, "past_key_values": past_key_values})()

    out_prem, reason_prem = v2_runtime.generate_v2(
        _PrematureEosInThinkModel(), torch.tensor([[1, 11]]), max_new_tokens=45, temperature=0.0,
        thinking_mode="auto", has_native_think_tokens=True, device="cpu",
    )
    assert out_prem == [8, 11, 9, 12] and reason_prem == "eos"


def test_parse_body_validates_thinking_mode(tmp_path, monkeypatch):
    tok = _make_mini_v2_tok(tmp_path)
    slot_v2 = srv.ModelSlot(
        id="v2", label="汐 / Tide", kind="v2", model=object(), tok=tok,
        model_dir="D:/mock/tide", params=513_081_852, context_max=4096,
        default_system=v2_runtime.TIDE_DEFAULT_SYSTEM, supports_thinking=True,
    )
    monkeypatch.setitem(srv.S, "models", {"v2": slot_v2})
    monkeypatch.setitem(srv.S, "default_model", "v2")

    job, err = srv._parse_body({"prompt": "hi", "thinking_mode": "high", "max_new_tokens": 2048})
    assert err is None and job is not None
    assert job.gen["thinking_mode"] == "high" and job.gen["max_new_tokens"] == 2048
    assert v2_runtime.THINK_TOKEN_CAPS == {"off": 0, "auto": 384, "low": 160, "medium": 420, "high": 1024}
    job_bad, err_bad = srv._parse_body({"prompt": "hi", "thinking_mode": "ultra_mega"})
    assert job_bad is None and err_bad is not None and err_bad.status_code == 400


def test_cross_turn_assistant_anti_copy_guard_protects_user_facts():
    prev_turns = [[10, 11, 12, 13], [10, 11, 12, 13]]
    # Opening token repeated twice in consecutive assistant turns -> banned at step 0 if not in user prompt
    b0 = v2_runtime._cross_turn_banned_tokens([], prev_turns, protected_user_tokens=set(), cross_ngram=3)
    assert 10 in b0
    # After emitting [10, 11], token 12 would form a verbatim 3-gram copy -> banned!
    b2 = v2_runtime._cross_turn_banned_tokens([10, 11], prev_turns, protected_user_tokens=set(), cross_ngram=3)
    assert 12 in b2
    # If token 12 is explicitly in the user's current prompt (e.g. a city name), it is protected and NOT banned!
    b2_prot = v2_runtime._cross_turn_banned_tokens([10, 11], prev_turns, protected_user_tokens={12}, cross_ngram=3)
    assert 12 not in b2_prot
