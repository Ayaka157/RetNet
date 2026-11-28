"""Serving runtime adapter for RetNet-v2 / Tide (513M SWA-RetNet, 32k bilingual tokenizer, 4k O(1) cache).

Provides:
- Exact SFT-v2 / SFT-v3 chat prompt encoding (<|bos|><|im_start|><|role|>\\n...<|im_end|>\\n)
- Native 5-mode adjustable thinking support using reserved tokens 8:<|think|> & 9:<|/think|>:
    off / auto / low / medium / high
  with UI-compatible <think>...</think> decoding and hard thinking-budget auto-close safety net
- Dynamic token-budget history trimming (drops oldest turns cleanly, never drops system or current prompt)
- Strict O(1) incremental streaming generation (chunkwise prefill + recurrent decode) with
  temperature, top-k, top-p, repetition penalty, no-repeat n-gram blocking, cross-turn anti-copy guard,
  and cancellation hook
- Title generation compatible with serve/play_titles.py sanitize_title()
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import torch
from tokenizers import Tokenizer

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
IM_START = 3
IM_END = 4
SYS_ID = 5
USR_ID = 6
AST_ID = 7
THINK_START_ID = 8
THINK_END_ID = 9

V2_DEFAULT_SYSTEM = "你是一个自然、友善、简洁的中文对话助手。"
TIDE_DEFAULT_SYSTEM = (
    "你是汐（小汐 / Tide），一个轻松幽默、温暖自然、有朋友感的双语对话伙伴，底层是 513M 参数的 SWA-RetNet-v2 本地模型。"
    "基础常识认真答准；遇到超纲或记不清的问题，大方承认不会，再笑着给一个明确标明整活的「汐式野生脑洞版」供大家图一乐。"
)
V2_STOP_TEXTS = ("\n用户：", "\n助手：", "\n用户:", "\n助手:", "<|im_end|>", "<|im_start|>")

THINK_MODES = ("off", "auto", "low", "medium", "high")
THINK_DIRECTIVE_ZH = {
    "off": "[思考：关闭]",
    "auto": "[思考：自动]",
    "low": "[思考：轻]",
    "medium": "[思考：中]",
    "high": "[思考：深]",
}
THINK_TOKEN_CAPS = {
    "off": 0,
    "auto": 384,
    "low": 160,
    "medium": 420,
    "high": 1024,
}
_EXISTING_THINK_TAG_RE = re.compile(r"\s*\[(思考：(?:关闭|自动|轻|中|深)|Thinking:\s*(?:off|auto|low|medium|high))\]\s*", re.IGNORECASE)


def normalize_thinking_mode(mode: Optional[str]) -> str:
    m = str(mode or "auto").strip().lower()
    return m if m in THINK_MODES else "auto"


def apply_thinking_directive(system: Optional[str], thinking_mode: str, *, enabled: bool = True) -> Optional[str]:
    """Append or replace the [思考：...] control directive in the system prompt when enabled."""
    mode = normalize_thinking_mode(thinking_mode)
    base = _EXISTING_THINK_TAG_RE.sub(" ", (system or "").strip()).strip()
    if not enabled:
        return base or None
    tag = THINK_DIRECTIVE_ZH[mode]
    return f"{base}\n{tag}" if base else tag


class RetNetV2TokenizerAdapter:
    """Thin adapter exposing the minimal tokenizer interface expected by serve/."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._tok = Tokenizer.from_file(self.path)
        self.pad_id = PAD_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID
        self.im_start_id = IM_START
        self.im_end_id = IM_END
        self.sys_id = SYS_ID
        self.usr_id = USR_ID
        self.ast_id = AST_ID
        self.think_start_id = THINK_START_ID
        self.think_end_id = THINK_END_ID
        # Detect whether vocab actually has dedicated <|think|>/<|/think|> IDs (real 32k tokenizer has 8 & 9)
        self.has_native_think_tokens = (
            self._tok.token_to_id("<|think|>") == THINK_START_ID
            and self._tok.token_to_id("<|/think|>") == THINK_END_ID
        )
        self._nl_ids = list(self._tok.encode("\n").ids)

    def encode(self, text: str) -> List[int]:
        return list(self._tok.encode(text or "").ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if not skip_special_tokens:
            return self._tok.decode([int(i) for i in ids], skip_special_tokens=False)
        special_skip = {PAD_ID, BOS_ID, EOS_ID, IM_START, IM_END, SYS_ID, USR_ID, AST_ID}
        if not self.has_native_think_tokens:
            clean = [int(i) for i in ids if int(i) not in special_skip]
            return self._tok.decode(clean, skip_special_tokens=True)

        # Render native 8:<|think|> and 9:<|/think|> as UI-compatible <think> / </think> tags
        parts: List[str] = []
        buf: List[int] = []
        for raw_id in ids:
            tid = int(raw_id)
            if tid in special_skip:
                continue
            if tid == THINK_START_ID:
                if buf:
                    parts.append(self._tok.decode(buf, skip_special_tokens=True))
                    buf.clear()
                parts.append("<think>")
            elif tid == THINK_END_ID:
                if buf:
                    parts.append(self._tok.decode(buf, skip_special_tokens=True))
                    buf.clear()
                parts.append("</think>")
            else:
                buf.append(tid)
        if buf:
            parts.append(self._tok.decode(buf, skip_special_tokens=True))
        return "".join(parts)


def _encode_turn(tok: RetNetV2TokenizerAdapter, role_id: int, body_ids: Sequence[int]) -> List[int]:
    return [IM_START, role_id] + tok._nl_ids + list(body_ids) + [IM_END] + tok._nl_ids


def encode_v2_prompt_ids(
    tok: RetNetV2TokenizerAdapter,
    history: Sequence[dict],
    prompt: str,
    *,
    system: Optional[str] = None,
    budget: Optional[int] = None,
    model_id: str = "v2",
    thinking_mode: Optional[str] = None,
    append_think_directive: bool = False,
) -> Tuple[List[int], int]:
    """Encode a RetNet-v2 / Tide chat prompt with dynamic token-budget history trimming."""
    eff_system = (
        apply_thinking_directive(system, thinking_mode, enabled=True)
        if (append_think_directive and thinking_mode is not None)
        else (system or "").strip() or None
    )
    prefix: List[int] = [BOS_ID]
    if eff_system:
        prefix.extend(_encode_turn(tok, SYS_ID, tok.encode(eff_system)))

    suffix: List[int] = _encode_turn(tok, USR_ID, tok.encode((prompt or "").strip())) + [IM_START, AST_ID] + tok._nl_ids

    turn_chunks: List[List[int]] = []
    for item in history:
        if isinstance(item, dict):
            u_text = str(item.get("user") or "").strip()
            a_text = item.get("assistant")
            r_ids = item.get("reply_ids")
            src_model = item.get("model")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            u_text = str(item[0] or "").strip()
            a_text = item[2] if len(item) >= 3 else None
            r_ids = item[1]
            src_model = None
        else:
            continue
        if not u_text:
            continue
        if r_ids and (src_model == model_id or (src_model is None and a_text is None)):
            a_ids = [int(i) for i in r_ids if int(i) not in (IM_END, EOS_ID, PAD_ID)]
        elif isinstance(a_text, str) and a_text.strip():
            a_ids = tok.encode(a_text.strip())
        else:
            continue
        if not a_ids:
            continue
        chunk = _encode_turn(tok, USR_ID, tok.encode(u_text)) + _encode_turn(tok, AST_ID, a_ids)
        turn_chunks.append(chunk)

    if budget is None:
        ids = list(prefix)
        for ch in turn_chunks:
            ids.extend(ch)
        ids.extend(suffix)
        return ids, len(turn_chunks)

    budget = max(64, int(budget))
    used = len(prefix) + len(suffix)
    kept_rev: List[List[int]] = []
    for ch in reversed(turn_chunks):
        if used + len(ch) <= budget:
            kept_rev.append(ch)
            used += len(ch)
        else:
            break
    kept_rev.reverse()

    ids = list(prefix)
    for ch in kept_rev:
        ids.extend(ch)
    ids.extend(suffix)
    if len(ids) > budget:
        ids = [BOS_ID] + ids[-(budget - 1):]
    return ids, len(kept_rev)


def extract_prev_assistant_ids(
    tok: RetNetV2TokenizerAdapter,
    history: Sequence[dict],
    *,
    model_id: str = "v2",
    max_recent: int = 4,
) -> List[List[int]]:
    """Extract token IDs of the most recent assistant replies for cross-turn anti-copy guards."""
    out: List[List[int]] = []
    for item in history:
        if isinstance(item, dict):
            a_text = item.get("assistant")
            r_ids = item.get("reply_ids")
            src_model = item.get("model")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            a_text = item[2] if len(item) >= 3 else None
            r_ids = item[1]
            src_model = None
        else:
            continue
        if r_ids and (src_model == model_id or (src_model is None and a_text is None)):
            a_ids = [int(i) for i in r_ids if int(i) not in (IM_END, EOS_ID, PAD_ID)]
        elif isinstance(a_text, str) and a_text.strip():
            a_ids = tok.encode(a_text.strip())
        else:
            continue
        if a_ids:
            out.append(a_ids)
    return out[-max_recent:]


def _banned_ngram_tokens(seq: Sequence[int], ngram_size: int) -> set[int]:
    if ngram_size <= 1 or len(seq) < ngram_size - 1:
        return set()
    prefix = tuple(seq[-(ngram_size - 1):])
    banned = set()
    n = len(seq)
    for i in range(n - ngram_size + 1):
        if tuple(seq[i : i + ngram_size - 1]) == prefix:
            banned.add(seq[i + ngram_size - 1])
    return banned


def _cross_turn_banned_tokens(
    produced: Sequence[int],
    prev_assistant_turns: Sequence[Sequence[int]],
    protected_user_tokens: set[int],
    cross_ngram: int = 3,
) -> set[int]:
    """Block verbatim multi-token copying from recent assistant turns without harming user-supplied facts."""
    banned: set[int] = set()
    if not prev_assistant_turns or cross_ngram <= 1:
        return banned
    k = cross_ngram - 1
    if len(produced) >= k:
        tail = tuple(produced[-k:])
        for turn in prev_assistant_turns:
            m = len(turn)
            for i in range(m - cross_ngram + 1):
                if tuple(turn[i : i + k]) == tail:
                    nxt = int(turn[i + k])
                    if nxt not in protected_user_tokens:
                        banned.add(nxt)
    if len(produced) == 0 and len(prev_assistant_turns) >= 2:
        firsts = [int(t[0]) for t in prev_assistant_turns[-2:] if t]
        if len(firsts) == 2 and firsts[0] == firsts[1] and firsts[0] not in protected_user_tokens:
            banned.add(firsts[0])
    return banned


@torch.no_grad()
def generate_v2(
    model,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.08,
    no_repeat_ngram_size: int = 4,
    penalize_prompt: bool = False,
    prev_assistant_turns: Optional[Sequence[Sequence[int]]] = None,
    current_user_ids: Optional[Sequence[int]] = None,
    thinking_mode: str = "auto",
    has_native_think_tokens: bool = False,
    think_max_tokens: Optional[int] = None,
    eos_ids: Iterable[int] = (IM_END, EOS_ID),
    device: str | torch.device = "cuda",
    on_token: Optional[Callable[[int], bool]] = None,
) -> Tuple[List[int], str]:
    """Strict O(1) incremental generation for RetNetV2ForCausalLM with thinking-budget auto-close guard."""
    mode = normalize_thinking_mode(thinking_mode)
    eos_set = {int(x) for x in eos_ids}
    inp = input_ids.to(device=device, dtype=torch.long)
    res = model(inp, mode="chunkwise", use_cache=True, return_logits=True)
    past = res.past_key_values
    logits = res.logits[0, -1, :].float()

    prompt_list = inp[0].tolist()
    prev_turns = [list(t) for t in (prev_assistant_turns or []) if t]
    user_tok_set = {int(x) for x in (current_user_ids or [])}
    think_specials = {THINK_START_ID, THINK_END_ID} if has_native_think_tokens else set()
    prev_asst_tok_set = {int(x) for t in prev_turns[-2:] for x in t} - user_tok_set - eos_set - think_specials
    cross_pen = max(1.0, min(1.22, float(repetition_penalty) + 0.05)) if (prev_turns and repetition_penalty > 1.0) else 1.0

    # Reserve generous answer headroom (25% of max_new_tokens, clamped to [16, 256]) before force-closing <|think|>
    default_cap = THINK_TOKEN_CAPS.get(mode, 384)
    raw_cap = default_cap if think_max_tokens is None else int(think_max_tokens)
    answer_reserve = min(256, max(16, int(max_new_tokens) // 4))
    think_cap = max(0, min(raw_cap, max(0, int(max_new_tokens) - answer_reserve)))

    produced: List[int] = []
    stop_reason = "max_tokens"
    in_think = False
    think_closed = False
    think_tok_count = 0

    for _ in range(int(max_new_tokens)):
        # Hard safety net: if model is inside <|think|> and hits the budget cap, cleanly inject <|/think|>
        if has_native_think_tokens and in_think and think_tok_count >= think_cap:
            nxt = THINK_END_ID
            in_think = False
            think_closed = True
        else:
            scores = logits.clone()
            scores[PAD_ID] = -float("inf")
            scores[BOS_ID] = -float("inf")
            if has_native_think_tokens:
                if mode == "off" or think_closed or in_think or think_cap <= 0:
                    scores[THINK_START_ID] = -float("inf")
                if not in_think:
                    scores[THINK_END_ID] = -float("inf")

            if repetition_penalty > 1.0:
                history_ids = (prompt_list + produced) if penalize_prompt else produced
                if history_ids:
                    uniq = list(set(history_ids[-256:]) - think_specials)
                    if uniq:
                        idx_t = torch.tensor(uniq, device=scores.device, dtype=torch.long)
                        vals = scores[idx_t]
                        scores[idx_t] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
                if prev_asst_tok_set and cross_pen > 1.0:
                    idx_a = torch.tensor(list(prev_asst_tok_set), device=scores.device, dtype=torch.long)
                    vals_a = scores[idx_a]
                    scores[idx_a] = torch.where(vals_a > 0, vals_a / cross_pen, vals_a * cross_pen)

            if no_repeat_ngram_size > 1 and len(produced) >= no_repeat_ngram_size - 1:
                banned = _banned_ngram_tokens(produced, no_repeat_ngram_size) - think_specials
                if banned:
                    scores[list(banned)] = -float("inf")

            if prev_turns and no_repeat_ngram_size > 1 and not in_think:
                cross_banned = _cross_turn_banned_tokens(
                    produced, prev_turns, user_tok_set | think_specials, cross_ngram=min(3, no_repeat_ngram_size)
                )
                if cross_banned:
                    scores[list(cross_banned)] = -float("inf")

            if temperature <= 1e-5:
                nxt = int(scores.argmax().item())
            else:
                scores = scores / float(temperature)
                if top_k > 0 and top_k < scores.numel():
                    kth = torch.topk(scores, int(top_k)).values[-1]
                    scores = scores.masked_fill(scores < kth, -float("inf"))
                probs = torch.softmax(scores, dim=-1)
                if 0.0 < top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sp, dim=-1)
                    mask = cum <= float(top_p)
                    mask[0] = True
                    fp = sp * mask.float()
                    fp = fp / fp.sum().clamp_min(1e-12)
                    nxt = int(si[torch.multinomial(fp, 1)].item())
                else:
                    nxt = int(torch.multinomial(probs, 1).item())

            if has_native_think_tokens:
                if nxt in eos_set and in_think:
                    # Never terminate with an unclosed <think>: convert premature EOS inside thinking into <|/think|>
                    nxt = THINK_END_ID
                    in_think = False
                    think_closed = True
                elif nxt == THINK_START_ID:
                    in_think = True
                    think_tok_count = 0
                elif nxt == THINK_END_ID:
                    in_think = False
                    think_closed = True
                elif in_think:
                    think_tok_count += 1

        if nxt in eos_set:
            stop_reason = "eos"
            break

        produced.append(nxt)
        if on_token is not None and on_token(nxt):
            stop_reason = "callback"
            break

        nxt_t = torch.tensor([[nxt]], device=device, dtype=torch.long)
        res = model(nxt_t, past_key_values=past, mode="recurrent", use_cache=True, return_logits=True)
        past = res.past_key_values
        logits = res.logits[0, -1, :].float()

    return produced, stop_reason


def load_v2_model(model_dir: str | Path, *, dtype: str = "bf16", device: str = "cuda"):
    """Load portable RetNetV2ForCausalLM with pure-PyTorch Windows/RTX-3070 safe flags."""
    from retnet_hf.modeling_retnet_v2 import RetNetV2ForCausalLM

    m = RetNetV2ForCausalLM.from_pretrained(str(model_dir)).eval()
    m.config.use_fla = False
    m.config.use_liger = False
    m.config.use_flex_swa = False
    for blk in m.blocks:
        blk.norm1.use_liger = False
        blk.norm2.use_liger = False
        blk.ffn.use_liger = False
        if blk.is_swa:
            blk.mixer.use_flex_swa = False
            blk.mixer.q_norm.use_liger = False
            blk.mixer.k_norm.use_liger = False
        else:
            blk.mixer.use_fla = False
    m.final_norm.use_liger = False
    if dtype == "bf16" and str(device).startswith("cuda"):
        m = m.to(device=device, dtype=torch.bfloat16)
    else:
        m = m.to(device=device)
    return m


def generate_v2_title(
    model,
    tok: RetNetV2TokenizerAdapter,
    user_text: str,
    assistant_text: str,
    *,
    device: str | torch.device,
    context: int = 4096,
    max_new_tokens: int = 20,
) -> dict:
    """Generate a concise conversation title using RetNet-v2 (thinking forced off; never raises)."""
    from play_titles import _fallback_title, _one_line, _reply_excerpt, sanitize_title

    t0 = time.time()
    fallback = _fallback_title(user_text)
    try:
        u = _one_line(user_text, 600)
        a = _reply_excerpt(assistant_text, 160)
        prompt = f"请为下面这段对话起一个不超过12字的简短标题，只输出标题本身：\n用户：{u}\n助手：{a}"
        ids, _ = encode_v2_prompt_ids(
            tok,
            [],
            prompt,
            system="你是一个简洁的标题助手，只输出一个简短的对话标题，不加引号或解释。",
            budget=max(256, int(context) - max_new_tokens),
            thinking_mode="off",
            append_think_directive=False,
        )
        produced, _ = generate_v2(
            model,
            torch.tensor([ids], dtype=torch.long),
            max_new_tokens=max_new_tokens,
            temperature=0.35,
            top_p=0.9,
            top_k=30,
            repetition_penalty=1.05,
            no_repeat_ngram_size=3,
            thinking_mode="off",
            has_native_think_tokens=tok.has_native_think_tokens,
            device=device,
        )
        raw = tok.decode(produced, skip_special_tokens=True) if produced else ""
        title, used_fallback = sanitize_title(raw, user_text)
        return {
            "title": title,
            "used_fallback": used_fallback,
            "gen_tokens": len(produced),
            "seconds": round(time.time() - t0, 3),
            "raw": raw,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "title": fallback,
            "used_fallback": True,
            "gen_tokens": 0,
            "seconds": round(time.time() - t0, 3),
            "raw": f"{type(exc).__name__}: {exc}",
        }
