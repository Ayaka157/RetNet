"""对话标题生成：用**正在服务的那一个** RetNet 聊天模型给新会话起短标题。

play v3 的硬约束：不引入第二个模型、不调 LLM API，标题必须由同一个
``checkpoints/posttrain/chat_main_v211_replay``（0.5B，rtx 3070 上 bf16）生成。
0.5B 角色扮演对话模型的标题质量有限，所以这里做三件事：

1. **助手回合预填（关键）**：聊天微调过的模型收到「用户要求起标题」时会本能地
   继续扮演助手（输出「好的，请稍等…」）。把 ``标题：`` 拼到**助手回合**开头
   （``ids += tok.encode("标题：")``）再让模型续写，等于强制它从「正在写标题」
   的状态继续 —— 真模型实测把可用率从 0-2/12 提到 9/12 左右。
   预填 token 只进 prompt，不计入 ``gen_tokens``，也不出现在 ``raw`` 里。
2. **提示词**按训练数据的多轮对话形状构造：用户回合=真实用户消息 +
   ``助手：回复摘录`` + ``用户：标题：``，编码后就是
   ``用户：…\n助手：…\n用户：标题：\n助手： 标题：`` —— 模型只需续写标题。
3. **清洗** ``sanitize_title``：把模型可能带出的「标题：」前缀、引号、
   ``<think>`` 推理段、下一轮「用户：」/「助手：」标记、复读的回合前缀、
   残缺方括号全部切掉；不可用时退化为首条用户消息的前 20 字，永不返回空标题。

本模块可以在**不加载权重/分词器**的情况下 import（只有函数定义），
``generate_title`` 之外不做任何重活；服务器与单元测试共用这同一份实现。

真模型提示词对比证据（7 轮 / 40+ 变体）：``logs/serve_title_prompt_eval.txt``
（scratch，gitignored）。
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:                  # 与 serve/retnet_play_server.py 一致
    sys.path.insert(0, str(ROOT))

from play_v2 import encode_prompt_ids  # noqa: E402  （与聊天共用的提示词编码）

# --------------------------------------------------------------------------- 常量

#: 标题生成时喂给模型的系统（设定）块 —— 真模型实测选出的版本。
TITLE_SYSTEM = "根据对话内容起一个不超过 12 字的标题，只输出标题。"

#: 标题最多生成多少个 token（24 足够一个 12 字标题，又不会跑飞）。
TITLE_MAX_NEW = 24

#: 助手回合预填（assistant-turn prefill）。
#:
#: 这是标题质量的关键：聊天微调过的模型收到「用户要求起标题」时会本能地继续
#: 扮演助手（输出「好的，请稍等…」）。把 ``标题：`` 拼在**助手回合**开头再让
#: 模型续写，等于强制它从一个正在写标题的助手状态继续；实测这一下把可用率从
#: 0-2/12 提到大多数样本可用（对比证据见 logs/serve_title_prompt_eval.txt）。
#: 预填 token 只进 prompt，不进 ``gen_tokens``，也不出现在 ``raw`` 里。
_TITLE_PREFILL = "标题："

#: 生成参数（contract 固定值；``gen`` 参数只能覆盖这几个键）。
_TITLE_GEN = {
    "max_new_tokens": TITLE_MAX_NEW,
    "temperature": 0.4,
    "top_p": 0.9,
    "top_k": 40,
    "repetition_penalty": 1.05,
    "no_repeat_ngram_size": 3,
    "penalize_prompt": False,
}

#: 标题里绝不能出现的回合边界（命中即切）。
_TURN_STOPS = ("\n用户：", "\n助手：", "\n用户:", "\n助手:")

#: 模型可能自己写出来的「标题：」之类前缀，逐层剥掉。
_LABEL_RE = re.compile(
    r"^\s*(?:标题|题目|title)\s*(?:是|为)?\s*[:：]?\s*", re.IGNORECASE)

#: 成对包裹的引号 / 称号（生模型最爱给标题加引号；「」『』与 "“”" 同类噪声）。
_QUOTE_PAIRS = {
    '"': '"', "'": "'", "“": "”", "‘": "’", "《": "》", "「": "」", "『": "』",
}

#: 输出开头直接复读回合标记（没有前导换行）同样是跑飞，不是标题。
_TURN_PREFIX_RE = re.compile(r"^(?:用户|助手)\s*[:：]")

#: 残缺/方向不对的括号与引号：标题开头不可能是右括号、结尾不可能是左括号。
#: 字节级 BPE 下模型偶尔会先吐一个「』」「〔」再写正文（实测），剥掉即可。
_STRAY_LEAD = "〕』】〉”’〞"
_STRAY_TAIL = "〔『【〈“‘〝"

#: 回复摘录的字符上限（标题只需要话题，不需要完整回复）。
_REPLY_EXCERPT_CHARS = 160
#: 用户消息进提示词前的字符上限（防止超长消息把 2048 窗口撑爆）。
_USER_PROMPT_CHARS = 1200

_WS_RE = re.compile(r"\s+")
#: Markdown 强调标记（侧栏标题是纯文本，显示 `**` 很难看）
_MD_EMPH_RE = re.compile(r"\*\*([^*\n]+)\*\*")


# --------------------------------------------------------------------------- 提示词

def _one_line(text: str, max_chars: int | None = None) -> str:
    """把多行文本压成一行（换行/制表符→空格），可选截断。"""
    out = _WS_RE.sub(" ", (text or "")).strip()
    if max_chars is not None and len(out) > max_chars:
        out = out[:max_chars].rstrip()
    return out


def _reply_excerpt(assistant_text: str, max_chars: int = _REPLY_EXCERPT_CHARS) -> str:
    """给标题提示词用的助手回复摘录：去掉 ``<think>`` 推理段并压成一行。

    助手回复可能是 ``<think>…</think>正文``（训练数据的形状），推理段对标题
    没有信息量还会把提示词撑长，直接删掉；保留正文开头一小段。
    """
    text = assistant_text or ""
    if "<think>" in text or "</think>" in text:
        # 先删闭合的推理段，再处理未闭合的（从 <think> 一直删到结尾）。
        text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
        cut = text.find("<think>")
        if cut != -1:
            text = text[:cut]
        text = text.replace("</think>", " ")
    return _one_line(text, max_chars)


def build_title_prompt(user_text: str, assistant_text: str) -> str:
    """构造标题生成的用户回合内容（``用户：<本串>\\n助手：`` 由编码器补）。

    真模型实测选出的形状：用户回合里先给出**真实的一轮对话**，再用一个
    「用户：标题：」把话题收到标题上::

        {用户消息}
        助手：{助手回复摘录}
        用户：标题：

    编码 + 预填后模型看到的是::

        设定：根据对话内容起一个不超过 12 字的标题…
        用户：{用户消息}
        助手：{回复摘录}
        用户：标题：
        助手： 标题：

    这正是训练数据里的多轮对话形状；最后一个 ``助手： 标题：`` 是预填的助手
    回合开头，模型只需把标题续完（预填逻辑在 ``generate_title`` 里）。
    前 6 轮对比证明：把指令塞进设定块、few-shot、问答式改写等形状都会退化成
    继续回答用户内容（详见 logs/serve_title_prompt_eval.txt）。
    """
    user = _one_line(user_text, _USER_PROMPT_CHARS)
    reply = _reply_excerpt(assistant_text)
    if reply:
        return f"{user}\n助手：{reply}\n用户：标题："
    return f"{user}\n用户：标题："


# --------------------------------------------------------------------------- 清洗

def _fallback_title(fallback_source: str) -> str:
    """兜底标题：首条用户消息的第一行，去空白后截 20 字（不含换行）。"""
    first_line = (fallback_source or "").split("\n", 1)[0].strip()
    title = first_line[:20].strip()
    return title or "新对话"


def _strip_labels_and_quotes(text: str) -> str:
    """循环剥掉「标题：」前缀、包裹引号和方向不对的残缺括号，并去掉 Markdown 强调符号。"""
    for _ in range(4):
        before = text
        text = _LABEL_RE.sub("", text, count=1).strip()
        if len(text) >= 2 and text[0] in _QUOTE_PAIRS and text[-1] == _QUOTE_PAIRS[text[0]]:
            text = text[1:-1].strip()
        text = text.lstrip(_STRAY_LEAD)
        text = text.rstrip(_STRAY_TAIL)
        # 标题在侧栏是纯文本；模型爱写 **粗体**，显示出来就是星号，直接去掉标记保留文字。
        text = _MD_EMPH_RE.sub(r"\1", text).replace("**", "").replace("__", "").strip()
        if text == before:
            break
    return text


def sanitize_title(raw: str, fallback_source: str) -> tuple[str, bool]:
    """把模型原始输出清洗成可入库标题，返回 ``(title, used_fallback)``。

    步骤（顺序有讲究）：

    1. 切掉第一个回合边界标记（``\\n用户：`` 等）—— 模型续写下一轮时常见的跑飞；
    2. 切掉 ``<think>`` / ``</think>``（推理段不是标题）；
    3. 切掉第一个换行 —— 标题是单行，后面通常是模型的解释；
    4. 去空白、剥「标题：」/``Title:`` 前缀、剥包裹引号，压成一行；
       清洗后若以 ``用户：``/``助手：`` 开头（模型复读回合标记），整段视为
       跑飞，直接回退 —— 标题是 UI 标签，永远不可能是对话回合前缀；
    5. 截 40 字；仍为空则退化为 ``fallback_source`` 首行前 20 字。
    """
    fallback = _fallback_title(fallback_source)
    if not isinstance(raw, str) or not raw.strip():
        return fallback, True

    text = raw
    for marker in _TURN_STOPS:                 # 1) 回合边界
        i = text.find(marker)
        if i != -1:
            text = text[:i]
    for marker in ("<think>", "</think>"):     # 2) 推理段
        i = text.find(marker)
        if i != -1:
            text = text[:i]

    head = text.split("\n", 1)[0]              # 3) 单行标题
    candidate = _strip_labels_and_quotes(_WS_RE.sub(" ", head).strip())
    if not candidate:
        # 模型可能先写「标题：」再换行（首行剥完是空），退而用整段压成一行。
        candidate = _strip_labels_and_quotes(_WS_RE.sub(" ", text).strip())
    if _TURN_PREFIX_RE.match(candidate):       # 4) 复读回合标记 = 跑飞
        return fallback, True
    candidate = candidate.strip()[:40].strip()  # 4) 5) 压行 + 截断
    if not candidate:
        return fallback, True
    return candidate, False


# --------------------------------------------------------------------------- 生成

def _trim_ids_for_context(tok, user_text: str, assistant_text: str, system: str,
                          budget: int) -> list[int]:
    """编码标题提示词；超长时逐步缩短用户/回复摘录，最后才砍头兜底。"""
    user, reply = user_text, assistant_text
    ids = encode_prompt_ids(tok, [], build_title_prompt(user, reply), system=system)
    for _ in range(6):
        if len(ids) <= budget:
            return ids
        # 先砍用户消息（保留开头，标题只看话题），再砍回复摘录。
        if len(user) > 300:
            user = user[: max(300, len(user) // 2)]
        elif len(reply) > 60:
            reply = reply[: max(60, len(reply) // 2)]
        else:
            break
        ids = encode_prompt_ids(tok, [], build_title_prompt(user, reply), system=system)
    return ids[-budget:] if len(ids) > budget else ids


def generate_title(model, tok, user_text: str, assistant_text: str, *,
                   device, context: int = 2048, gen: dict | None = None) -> dict:
    """用服务中的模型生成一条会话标题，返回 dict（永不抛异常）。

    返回 ``{"title", "used_fallback", "gen_tokens", "seconds", "raw"}``：

    * ``title``          —— 清洗后可直接入库的标题（至少 1 个字符）；
    * ``used_fallback``  —— True 表示模型输出不可用，标题退化为首条用户消息前 20 字；
    * ``gen_tokens``     —— 实际生成的 token 数；
    * ``seconds``        —— 本次生成耗时（秒）；
    * ``raw``            —— 模型原始输出（未清洗，排查用）。

    提示词编码后还会追加助手回合预填 ``标题：``（见 ``_TITLE_PREFILL``），模型
    从「正在写标题」的助手状态续写；预填 token 不计入 ``gen_tokens``/``raw``，
    也不占用 24 的生成预算（budget 里已扣除）。

    生成异常（OOM、显存被占、模型内部报错）不向上抛，直接返回兜底结果，
    由服务器决定 ``title_status`` 记 ``fallback`` 还是 ``failed``。
    """
    t0 = time.time()
    fallback = _fallback_title(user_text)
    try:
        params = dict(_TITLE_GEN)
        for key in params:                       # gen 只允许覆盖既定采样键
            if isinstance(gen, dict) and key in gen and gen[key] is not None:
                params[key] = gen[key]
        max_new = int(params["max_new_tokens"])
        max_new = max(1, min(max_new, 128))      # 标题再长没有意义
        params["max_new_tokens"] = max_new

        # 助手回合预填：ids += tok.encode("标题：")，模型从「正在写标题」续写。
        prefill = list(tok.encode(_TITLE_PREFILL)) if _TITLE_PREFILL else []
        budget = max(int(context) - max_new - len(prefill), 64)
        ids = _trim_ids_for_context(tok, user_text, assistant_text,
                                    TITLE_SYSTEM, budget)
        ids = ids + prefill

        produced: list[int] = []

        def on_token(token_id: int) -> bool:    # collector：只收集，不流式打印
            produced.append(int(token_id))
            return False

        model.generate(
            torch.tensor([ids], device=device, dtype=torch.long),
            max_new_tokens=max_new,
            temperature=float(params["temperature"]),
            top_p=float(params["top_p"]),
            top_k=int(params["top_k"]),
            repetition_penalty=float(params["repetition_penalty"]),
            no_repeat_ngram_size=int(params["no_repeat_ngram_size"]),
            penalize_prompt=bool(params["penalize_prompt"]),
            eos_id=tok.eos_id,
            device=device,
            on_token=on_token,
        )
        raw = tok.decode(produced, skip_special_tokens=False) if produced else ""
        title, used_fallback = sanitize_title(raw, user_text)
        return {
            "title": title,
            "used_fallback": used_fallback,
            "gen_tokens": len(produced),
            "seconds": round(time.time() - t0, 3),
            "raw": raw,
        }
    except Exception as exc:                                    # noqa: BLE001
        # 标题是锦上添花：任何失败都不该让聊天/入库流程挂掉。
        return {
            "title": fallback,
            "used_fallback": True,
            "gen_tokens": 0,
            "seconds": round(time.time() - t0, 3),
            "raw": f"{type(exc).__name__}: {exc}",
        }
