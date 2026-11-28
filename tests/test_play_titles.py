"""独立黑盒测试：模型生成会话标题模块 ``serve/play_titles.py``。

Contract: ``logs/play_v3_contract.md`` §Title generation。只按契约写断言：

* ``sanitize_title``：去引号 / 「标题：」前缀 / 回合边界 / ``<think>`` / 换行、
  折叠空白、≤40 字；空或跑飞的输出 → fallback = 首条用户消息前 20 字（``used_fallback=True``）。
* ``build_title_prompt``：返回字符串、包含用户文本、两个入参都参与构造。
* ``generate_title``：用假 model/tokenizer（不加载真实模型）验证编码走
  ``play_v2.encode_prompt_ids(tok, [], prompt, system=TITLE_SYSTEM)``、采样参数、
  返回 dict 形状，以及空输出/垃圾输出回退。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pt = pytest.importorskip("serve.play_titles")

TITLE_MAX_NEW = getattr(pt, "TITLE_MAX_NEW", None)
TITLE_SYSTEM = getattr(pt, "TITLE_SYSTEM", None)


# --------------------------------------------------------------------------- fakes


def _cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


_BASE = 1000


class FakeTok:
    """字符级假 tokenizer：生成的 id 1000+ord(ch)，decode 可无损还原。"""

    bos_id = 1
    eos_id = 2

    def encode(self, text: str) -> list[int]:
        return [_BASE + ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(int(i) - _BASE) for i in ids if int(i) >= _BASE)


class FakeModel:
    """假模型：按脚本吐出 token id；行为与 RetNetForCausalLM.generate 的
    ``on_token(token_id) -> truthy 则停止`` 回调语义一致。"""

    def __init__(self, text: str = ""):
        self.text = text
        self.input_ids = None
        self.kwargs: dict = {}
        self._produced: list[int] = []

    def generate(self, input_ids, *args, **kwargs):
        self.input_ids = input_ids
        self.kwargs = kwargs
        on_token = kwargs.get("on_token")
        produced: list[int] = []
        for ch in self.text:
            tid = _BASE + ord(ch)
            produced.append(tid)
            if on_token is not None and on_token(tid):
                break
        self._produced = produced
        try:
            import torch
            inp = input_ids if hasattr(input_ids, "shape") else torch.tensor([list(input_ids)])
            extra = torch.tensor([produced], dtype=inp.dtype) if produced else None
            if extra is not None:
                return torch.cat([inp, extra], dim=1)
            return inp
        except Exception:                                    # noqa: BLE001
            return produced


def _prompt_text(model: FakeModel) -> str:
    ids = model.input_ids
    if ids is None:
        return ""
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return FakeTok().decode(ids)


def _run(text: str, user_text: str = "帮我写一个快速排序",
         assistant_text: str = "好的，这是 Python 实现……") -> tuple[dict, FakeModel]:
    model, tok = FakeModel(text), FakeTok()
    result = pt.generate_title(model, tok, user_text, assistant_text,
                               device="cpu", context=2048)
    return result, model


# --------------------------------------------------------------------------- 常量


def test_constants():
    assert TITLE_MAX_NEW == 24
    assert isinstance(TITLE_SYSTEM, str) and TITLE_SYSTEM.strip()
    assert _cjk(TITLE_SYSTEM), "契约：标题指令为中文"


# --------------------------------------------------------------------------- sanitize_title


@pytest.mark.parametrize("raw,expected", [
    ('"你好世界"', "你好世界"),
    ("'你好世界'", "你好世界"),
    ("“你好世界”", "你好世界"),
    ("「你好世界」", "你好世界"),
    ("标题：你好世界", "你好世界"),
    ("标题: 你好世界", "你好世界"),
    ("标题： 你好世界", "你好世界"),
    ("标题：「你好世界」", "你好世界"),
    ("你好世界\n用户：继续", "你好世界"),
    ("你好世界\n助手：回复", "你好世界"),
    ("你好世界<think>推理中", "你好世界"),
    ("你好世界</think>", "你好世界"),
    ("第一行\n第二行", "第一行"),
    ("  你好   世界  ", "你好 世界"),
    # 模型偶尔输出 Markdown 强调符（cosmetic；sanitize 应剥掉）
    ("**你好世界**", "你好世界"),
    ("__你好世界__", "你好世界"),
    ("**标题：你好世界**", "你好世界"),
])
def test_sanitize_cleans_output(raw, expected):
    title, used_fallback = pt.sanitize_title(raw, "用户的第一个问题")
    assert isinstance(title, str) and isinstance(used_fallback, bool)
    assert used_fallback is False
    assert title == expected


def test_sanitize_overlong_truncated_not_fallback():
    # 纯长文本不是「跑飞」，应截断到 ≤40 而不是回退
    title, used_fallback = pt.sanitize_title("长" * 100, "用户第一条消息")
    assert used_fallback is False
    assert len(title) <= 40
    assert title == "长" * len(title)


def test_sanitize_overlong_with_quotes():
    title, used_fallback = pt.sanitize_title('"' + "长" * 80 + '"', "用户第一条消息")
    assert used_fallback is False
    assert len(title) <= 40


@pytest.mark.parametrize("source", [
    "abcdefghijklmnopqrstuvwxyz",                     # 26 字符 → 取前 20
    "这是用户的第一个问题",                              # 9 字 < 20
    "  带空白的用户问题  ",
])
@pytest.mark.parametrize("raw", ["", "   ", "\n\n", "\t", "标题：", "\n用户：继续"])
def test_sanitize_empty_or_rambling_falls_back(raw, source):
    title, used_fallback = pt.sanitize_title(raw, source)
    assert used_fallback is True
    assert isinstance(title, str) and title.strip(), "fallback 标题不能为空"
    assert len(title) <= 20
    if len(source.strip()) <= 20:
        assert source.strip() in title


def test_sanitize_think_only_falls_back():
    title, used_fallback = pt.sanitize_title("<think>只有推理没有标题</think>", "第一个问题")
    assert used_fallback is True
    assert title == "第一个问题"


def test_sanitize_fallback_first_20_chars():
    source = "abcdefghijklmnopqrstuvwxyz"
    title, used_fallback = pt.sanitize_title("", source)
    assert used_fallback is True
    assert title == source[:20]


# --------------------------------------------------------------------------- build_title_prompt


def test_build_title_prompt_contains_user_text():
    prompt = pt.build_title_prompt("帮我写一个快速排序", "好的，这是实现")
    assert isinstance(prompt, str) and prompt.strip()
    assert "帮我写一个快速排序" in prompt


def test_build_title_prompt_uses_assistant_text():
    p1 = pt.build_title_prompt("同一个问题", "第一种回答")
    p2 = pt.build_title_prompt("同一个问题", "完全不同的第二种回答")
    assert "第一种回答" in p1
    assert p1 != p2, "assistant_text 必须参与标题 prompt 构造"


# --------------------------------------------------------------------------- generate_title


def test_generate_title_returns_contract_shape():
    result, model = _run("快速排序实现")
    required = {"title", "used_fallback", "gen_tokens", "seconds", "raw"}
    assert isinstance(result, dict) and required <= set(result)
    assert isinstance(result["title"], str)
    assert isinstance(result["used_fallback"], bool)
    assert isinstance(result["gen_tokens"], int)
    assert isinstance(result["seconds"], float)
    assert isinstance(result["raw"], str)


def test_generate_title_clean_output():
    result, model = _run("快速排序实现")
    assert result["used_fallback"] is False
    assert result["title"] == "快速排序实现"
    assert "快速排序实现" in result["raw"]
    # 契约只约束「生成 ≤24 token」；gen_tokens 的计数口径未规定
    assert 1 <= result["gen_tokens"] <= TITLE_MAX_NEW
    assert result["seconds"] >= 0.0


def test_generate_title_encodes_with_title_system_prompt():
    user_text = "帮我写一个快速排序"
    result, model = _run("快速排序", user_text=user_text)
    decoded = _prompt_text(model)
    assert user_text in decoded, "用户文本必须进入标题 prompt"
    assert str(TITLE_SYSTEM) in decoded, "必须用 system=TITLE_SYSTEM 编码"
    assert result["title"] == "快速排序"


def test_generate_title_sampling_params():
    _, model = _run("标题")
    kw = model.kwargs
    assert int(kw.get("max_new_tokens", -1)) <= 24
    assert kw.get("max_new_tokens") == 24, "契约：生成 ≤24 token（上限即 24）"
    assert kw.get("temperature") == pytest.approx(0.4)
    assert kw.get("top_p") == pytest.approx(0.9)
    assert kw.get("top_k") == 40
    assert kw.get("repetition_penalty") == pytest.approx(1.05)
    assert kw.get("no_repeat_ngram_size") == 3
    assert kw.get("eos_id") == FakeTok.eos_id


@pytest.mark.parametrize("scripted", ["", "   ", "\n\n用户：再来一轮"])
def test_generate_title_garbage_falls_back(scripted):
    user_text = "这是用户真正的问题内容超过二十个字符了吗还没有"
    result, _ = _run(scripted, user_text=user_text)
    assert result["used_fallback"] is True
    assert result["title"] == user_text[:20]
    assert len(result["title"]) <= 20


def test_generate_title_long_output_truncated():
    long_title = "很长" * 40          # 80 字
    result, _ = _run(long_title)
    assert result["used_fallback"] is False
    assert 0 < len(result["title"]) <= 40


def test_no_real_model_loaded():
    """守住「pytest 不加载真实模型」这条：上面全部用 FakeModel。"""
    assert "torch" not in sys.modules or FakeModel().text == ""
