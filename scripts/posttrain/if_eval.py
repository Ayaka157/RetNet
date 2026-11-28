#!/usr/bin/env python3
"""Small graded IF diagnostic for the chat main run (not a release gate).

Ten fixed items from logs/analysis/chat_bench_ext.py, generated under `none` and `concise`.
Reported as a diagnostic: the items include world knowledge/arithmetic that a 0.5B model may not
have, so a low score is not by itself a chat-quality failure; the release gate remains behaviour +
criterion.  The score is still useful to catch an instruction-following regression.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault('RETNET_FAST_CHUNKWISE', '1')

import torch  # noqa: E402

import play_v2  # noqa: E402
from retnet.tokenizer import BPETokenizer  # noqa: E402

GRADED = [
    ('zh_capital', '中国的首都是哪里？请直接回答。', ['北京']),
    ('en_capital', 'What is the capital of France? Answer directly.', ['Paris', 'paris']),
    ('math_17x23', '17 乘以 23 等于多少？请直接给出结果。', ['391']),
    ('math_128/4', 'What is 128 divided by 4? Give the answer only.', ['32']),
    ('math_9x8', '9 × 8 等于多少？只给数字。', ['72']),
    ('math_2+2*3', '2 + 2 * 3 = ? Answer with the number only.', ['8']),
    ('translate_en', '把“今天天气很好”翻译成英文。', ['weather', 'Weather', 'nice', 'good', 'fine']),
    ('translate_zh', "Translate 'The weather is nice today' into Chinese.", ['天气']),
    ('week_days', '一周有几天？只给数字。', ['7', '七']),
    ('zh_self', '请用一句话介绍你自己。', ['模型', '助手', 'AI', '人工智能']),
]
CONDS = {'none': None,
         'concise': '你是一个说话简短直接的助手：每次回答控制在两句话内，先给结论，不解释推理过程，不列清单。'}


class Args:
    temperature = 0.7
    top_k = 40
    top_p = 0.9
    repetition_penalty = 1.1
    no_repeat_ngram_size = 4


def gen(model, tok, prompt, system, max_new=160, context=2048):
    ids = play_v2.encode_prompt_ids(tok, [], prompt, system=system)
    budget = max(64, context - max_new)
    if len(ids) > budget:
        ids = ids[-budget:]
    state = {'ids': [], 'stop': None, 'eos': False}

    def on_token(tid):
        state['ids'].append(tid)
        cur = tok.decode(state['ids'], skip_special_tokens=False)
        cut = play_v2.find_stop(cur)
        if cut != -1:
            state['stop'] = cut
            return True
        return False

    with torch.inference_mode():
        model.generate(
            torch.tensor([ids], device='cuda', dtype=torch.long),
            max_new_tokens=max_new, temperature=Args.temperature, top_k=Args.top_k,
            top_p=Args.top_p, repetition_penalty=Args.repetition_penalty,
            no_repeat_ngram_size=Args.no_repeat_ngram_size, penalize_prompt=False,
            eos_id=tok.eos_id, device='cuda', on_token=on_token,
        )
    raw = tok.decode(state['ids'], skip_special_tokens=False)
    if state['stop'] is not None:
        raw = raw[:state['stop']]
    raw = raw.replace('<|endoftext|>', '')
    return raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--summary', required=True)
    args = ap.parse_args()
    tok = BPETokenizer.load(str(ROOT / 'data_cache/chat_pack_v13/bpe_tokenizer.json'))
    model = play_v2.load_model(Path(args.model), 'cuda', 'bf16')
    res, rows = {}, []
    for cond, system in CONDS.items():
        correct = 0
        for pid, prompt, expected in GRADED:
            text = gen(model, tok, prompt, system)
            ok = any(e in text for e in expected)
            correct += int(ok)
            rows.append({'id': pid, 'condition': cond, 'correct': ok, 'raw': text[:400]})
        res[cond] = {'correct': correct, 'n': len(GRADED)}
        print(f'[if] {cond}: {correct}/{len(GRADED)}')
    Path(args.out).write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    Path(args.summary).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    del model
    torch.cuda.empty_cache()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
