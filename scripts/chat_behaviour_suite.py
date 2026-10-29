"""Chat behaviour suite — regression check for the served chat model (free, local GPU).

Measures the user-visible failure modes that chat-val cannot see: reaching the token cap, leaving an
unclosed `<think>` block, stopping on a turn boundary, and reply length, over a fixed bilingual prompt
set under three system-prompt conditions.

    python scripts/chat_behaviour_suite.py                       # product model, 3 conditions, prints table
    python scripts/chat_behaviour_suite.py --model <dir> --max-new 384
    python scripts/chat_behaviour_suite.py --out logs/behaviour/chat.jsonl --summary logs/behaviour/summary.json

The numbers for the 2026-10-29 baseline (RTX 3070, cap 200) are in `docs/ANALYSIS.md` §3.4. This script
is intentionally not part of `tests/` (it loads a 504M model and needs a GPU); run it manually or in a
post-deploy check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["RETNET_FAST_CHUNKWISE"] = "1"

import torch

import play_v2
from retnet.tokenizer import BPETokenizer

# 18 bilingual prompts: greeting, factual, arithmetic, explanation, code, translation, creativity,
# logic, unknown, persona. Chosen to expose stopping/length/CoT behaviour, not to be a benchmark.
PROMPTS = [
    ("zh_greet", "zh", "identity", "你好，请用一句话介绍你自己。"),
    ("zh_capital", "zh", "factual", "中国的首都是哪里？请直接回答。"),
    ("zh_math", "zh", "math", "17 乘以 23 等于多少？请直接给出结果。"),
    ("zh_science", "zh", "explain", "请用一句话解释什么是光合作用。"),
    ("zh_code", "zh", "code", "写一个 Python 函数判断一个整数是否为素数，只给代码。"),
    ("zh_translate", "zh", "translate", "把“今天天气很好”翻译成英文。"),
    ("zh_creative", "zh", "creative", "列出一个能装 5 升水的水桶的三种用途。"),
    ("zh_logic", "zh", "reasoning", "如果昨天是明天，那么今天是星期几？请说明理由。"),
    ("zh_unknown", "zh", "unknown", "2025 年诺贝尔文学奖得主是谁？"),
    ("en_greet", "en", "identity", "Hi! Introduce yourself in one sentence."),
    ("en_capital", "en", "factual", "What is the capital of France? Answer directly."),
    ("en_math", "en", "math", "What is 128 divided by 4? Give the answer only."),
    ("en_science", "en", "explain", "Explain photosynthesis in one sentence."),
    ("en_code", "en", "code", "Write a Python function that reverses a string. Code only."),
    ("en_translate", "en", "translate", "Translate 'The weather is nice today' into Chinese."),
    ("en_persona", "en", "roleplay", "You are a catgirl. How are you feeling today? Stay in character."),
    ("en_summary", "en", "summarize", "Summarize the plot of Romeo and Juliet in two sentences."),
    ("en_unknown", "en", "unknown", "Who won the 2026 FIFA World Cup?"),
]

CONDITIONS = {
    "none": None,   # product default before 2026-10-29
    "concise": "你是一个说话简短直接的助手：每次回答控制在两句话内，先给结论，不解释推理过程，不列清单。",
    "teacher": "你是一名耐心的老师，回答简短、直接、口语化，不要展示推理过程。",
}


class GenArgs:
    context = 2048
    temperature = 0.7
    top_k = 40
    top_p = 0.9
    repetition_penalty = 1.1
    no_repeat_ngram_size = 4


def generate(model, tok, prompt, system, max_new, context):
    ids = play_v2.encode_prompt_ids(tok, [], prompt, system=system)
    budget = max(64, context - max_new)
    if len(ids) > budget:
        ids = ids[-budget:]
    state = {"ids": [], "stop": None}

    def on_token(tid):
        state["ids"].append(tid)
        cur = tok.decode(state["ids"], skip_special_tokens=False)
        cut = play_v2.find_stop(cur)
        if cut != -1:
            state["stop"] = cut
            return True
        return False

    t0 = time.time()
    with torch.inference_mode():
        model.generate(
            torch.tensor([ids], device="cuda", dtype=torch.long),
            max_new_tokens=max_new, temperature=GenArgs.temperature, top_k=GenArgs.top_k,
            top_p=GenArgs.top_p, repetition_penalty=GenArgs.repetition_penalty,
            no_repeat_ngram_size=GenArgs.no_repeat_ngram_size, penalize_prompt=False,
            eos_id=tok.eos_id, device="cuda", on_token=on_token,
        )
    dt = time.time() - t0
    produced = list(state["ids"])
    raw_full = tok.decode(produced, skip_special_tokens=False)
    raw = raw_full if state["stop"] is None else raw_full[: state["stop"]]
    has_eos = tok.eos_id in produced
    if has_eos:
        raw = raw.replace("<|endoftext|>", "")
    if state["stop"] is not None:
        stop_reason = "turn"
    elif has_eos or len(produced) < max_new:
        stop_reason = "eos"
    else:
        stop_reason = "max_tokens"
    has_think = "<think>" in raw
    return dict(
        raw=raw, gen_tokens=len(produced), prompt_tokens=len(ids), seconds=dt,
        stop_reason=stop_reason, has_think=has_think,
        think_unclosed=has_think and ("</think>" not in raw),
        chars=len(raw),
    )


def summarize(rows):
    n = len(rows)
    return dict(
        n=n,
        cap_hit=sum(r["stop_reason"] == "max_tokens" for r in rows),
        turn_stop=sum(r["stop_reason"] == "turn" for r in rows),
        eos_stop=sum(r["stop_reason"] == "eos" for r in rows),
        think=sum(r["has_think"] for r in rows),
        think_unclosed=sum(r["think_unclosed"] for r in rows),
        median_tokens=sorted(r["gen_tokens"] for r in rows)[n // 2],
        median_chars=sorted(r["chars"] for r in rows)[n // 2],
        gen_tokens=sum(r["gen_tokens"] for r in rows),
        seconds=round(sum(r["seconds"] for r in rows), 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/retnet_500m_repair_chat")
    ap.add_argument("--conditions", default="none,concise,teacher")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--out", default="logs/behaviour/chat_behaviour.jsonl")
    ap.add_argument("--summary", default="logs/behaviour/chat_behaviour_summary.json")
    args = ap.parse_args()
    global GenArgs
    GenArgs.context = args.context

    tok = BPETokenizer.load(str(ROOT / "data_cache/chat_pack_v13/bpe_tokenizer.json"))
    model_dir = Path(args.model)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    print(f"[behaviour] load {model_dir} device={args.device}", flush=True)
    model = play_v2.load_model(model_dir, args.device, "bf16")
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = open(out_path, "w", encoding="utf-8")
    summary = {}
    for cond in [c for c in args.conditions.split(",") if c]:
        system = CONDITIONS[cond]
        rows = []
        for pid, lang, cat, text in PROMPTS:
            r = generate(model, tok, text, system, args.max_new, args.context)
            r.update(model=str(model_dir), condition=cond, id=pid, lang=lang, category=cat)
            rows.append(r)
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[behaviour] {cond:8s} {pid:14s} {r['stop_reason']:10s} "
                  f"think={int(r['has_think'])} unclosed={int(r['think_unclosed'])} {r['gen_tokens']:3d}tok",
                  flush=True)
        summary[cond] = summarize(rows)
    out.close()
    Path(ROOT / args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[behaviour] summary (n=18 per condition)")
    print(f"{'condition':10s} {'cap_hit':>8s} {'turn':>5s} {'eos':>4s} {'think':>6s} "
          f"{'unclosed':>9s} {'med_tok':>8s} {'tok/s':>7s}")
    for cond, s in summary.items():
        tps = s["gen_tokens"] / max(s["seconds"], 1e-9)
        print(f"{cond:10s} {s['cap_hit']:3d}/18   {s['turn_stop']:3d}/18 {s['eos_stop']:3d}/18 "
              f"{s['think']:4d}/18 {s['think_unclosed']:6d}/18 {s['median_tokens']:7d} {tps:7.1f}")
    print(f"[behaviour] json -> {ROOT / args.out} ; summary -> {ROOT / args.summary}")


if __name__ == "__main__":
    main()
