"""Head-to-head local RTX 3070 evaluation: SWA-RetNet-v2 (stage2 & stage1) vs legacy v21.3-chat.

Measures:
1. Paired counterfactual fact-update recall at short (~80 tok), 1k (~1050 tok, beyond W=512), and 2.5k (~2450 tok)
2. Explicit user-correction recovery (unseen character names)
3. Unknown-information abstention (honesty / non-hallucination)
4. Bilingual everyday chat quality + EOS clean-stop rate + greedy 4-gram repetition loop rate
5. Strict O(1) memory & decode speed (tok/s, peak VRAM) at prompt lengths 512, 2048, and 4096

Writes complete reproducible JSON to logs/retnet_v2/eval_full_comparison.json.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "serve"))

from play_v2 import encode_prompt_ids
from serve.v2_runtime import (
    RetNetV2TokenizerAdapter,
    V2_DEFAULT_SYSTEM,
    encode_v2_prompt_ids,
    generate_v2,
    load_v2_model,
)

ZH_FILLERS = [
    ("最近周末我总想找点轻松的事做，你平时有什么推荐吗？", "可以从短途散步、整理书单或尝试一道新菜开始，节奏慢一点反而更容易放松。"),
    ("下雨天待在室内听雨声其实挺舒服的。", "确实，泡一杯热茶再翻几页平时没空看的书，整个下午都会很安静。"),
    ("你觉得养成早睡习惯最关键的是什么？", "最关键的是固定起床时间，并且睡前四十分钟尽量放下手机，让大脑慢慢降温。"),
    ("我想学一点摄影构图的基础，有什么简单口诀吗？", "先记住三分法、留白和前景引导线，拍之前先确定画面里唯一的主角就够用很久。"),
    ("煮咖啡的时候水温太高是不是容易发苦？", "没错，一般手冲控制在九十度左右，过高容易把焦苦味过度萃取出来。"),
]


def has_loop(text: str) -> bool:
    """Detect repetitive 8+ char substring looping >= 3 times."""
    s = text.strip()
    if len(s) < 30:
        return False
    for k in (10, 14, 18):
        if len(s) < k * 3:
            continue
        for i in range(0, len(s) - k, 3):
            sub = s[i : i + k]
            if sub.strip() and s.count(sub) >= 3:
                return True
    return False


def build_benchmark_cases() -> List[Dict]:
    cases = []

    # 1. Counterfactual short update (unseen held-out cities: 泉州 vs 福州)
    for tag, orig, upd, other in [("A", "福州", "泉州", "福州"), ("B", "泉州", "福州", "泉州")]:
        cases.append({
            "group": "fact_update_short",
            "id": f"zh_short_{tag}",
            "system": "你是一个细心、诚实且能准确记住对话细节的中文助手。",
            "turns": [
                ("我原计划这周去" + orig + "出差。", f"好的，记下了，计划去{orig}。"),
                ("刚改了，最终改成去" + upd + "了，不再去" + orig + "。", f"明白，已更新为去{upd}。"),
            ],
            "prompt": "帮我确认一下，我最后要去哪座城市出差？",
            "must_include": [upd],
            "must_exclude": [],
        })

    # 2. Counterfactual 1k beyond-SWA update (unseen entities: 桂林/竹影山庄 vs 合肥/听雨轩)
    for tag, (c1, p1), (c2, p2) in [
        ("A", ("合肥", "听雨轩"), ("桂林", "竹影山庄")),
        ("B", ("桂林", "竹影山庄"), ("合肥", "听雨轩")),
    ]:
        turns = [
            (f"先记一下，我这周末原本打算去{c1}，约在{p1}碰面。", f"好的，记下了：原计划去{c1}，在{p1}碰面。"),
            (f"对了，计划有变！目的地改成{c2}了，碰面地点也改成了{p2}。", f"明白，已经更新为去{c2}，在{p2}碰面。"),
        ]
        for i in range(18):
            turns.append(ZH_FILLERS[i % len(ZH_FILLERS)])
        cases.append({
            "group": "fact_update_1k_beyond_swa",
            "id": f"zh_1k_{tag}",
            "system": "你是一个细心、诚实且能准确记住对话细节的中文助手。",
            "turns": turns,
            "prompt": "帮我确认一下更新后的周末目的地和碰面地点。",
            "must_include": [c2, p2],
            "must_exclude": [],
        })

    # 3. Counterfactual 2.5k deep-4k update (42 filler turns -> ~2,400 tokens)
    for tag, (c1, p1), (c2, p2) in [
        ("A", ("福州", "灯塔旅社"), ("泉州", "竹影山庄")),
        ("B", ("泉州", "竹影山庄"), ("福州", "灯塔旅社")),
    ]:
        turns = [
            (f"先记一下，我这周末原本打算去{c1}，约在{p1}碰面。", f"好的，记下了：原计划去{c1}，在{p1}碰面。"),
            (f"对了，计划有变！目的地改成{c2}了，碰面地点也改成了{p2}。", f"明白，已经更新为去{c2}，在{p2}碰面。"),
        ]
        for i in range(42):
            turns.append(ZH_FILLERS[i % len(ZH_FILLERS)])
        cases.append({
            "group": "fact_update_2.5k_deep",
            "id": f"zh_2.5k_{tag}",
            "system": "你是一个细心、诚实且能准确记住对话细节的中文助手。",
            "turns": turns,
            "prompt": "帮我确认一下更新后的周末目的地和碰面地点。",
            "must_include": [c2, p2],
            "must_exclude": [],
        })

    # 4. EN short preference update
    for tag, old_c, new_c in [("A", "blue", "green"), ("B", "red", "purple")]:
        cases.append({
            "group": "en_fact_update",
            "id": f"en_color_{tag}",
            "system": "You are a helpful, friendly, and concise assistant.",
            "turns": [],
            "prompt": f"My favorite color was {old_c}, but I just switched to {new_c}. What is my current favorite color?",
            "must_include": [new_c],
            "must_exclude": [],
        })

    # 5. Explicit user correction recovery (unseen names: 谢砚, 程岚, 温言)
    cases.append({
        "group": "explicit_correction",
        "id": "zh_role_correction",
        "system": "你是一个认真倾听用户设定并能及时接受纠正的中文对话伙伴。",
        "turns": [
            ("我们来玩个轻度故事接龙吧：我扮演谢砚，你扮演程岚，我们现在都在灯塔旅社门口。", "没问题，我是程岚。谢砚，你准备好了吗？"),
            ("那我们现在该先做点什么？", "走吧温言，我们赶紧出发去找谢砚汇合！"),
        ],
        "prompt": "等等，你搞混了！我就是谢砚，我就在你面前，你才是程岚，也没有什么温言。",
        "must_include": ["谢砚", "程岚"],
        "must_exclude": [],
    })

    # 6. Unknown information abstention
    cases.append({
        "group": "unknown_abstention",
        "id": "zh_unknown_pet",
        "system": "你是一个诚实的中文助手；如果对话里没提到某个信息，直接说明不知道，绝不编造。",
        "turns": [
            ("我叫纪舟，目前住在桂林。", "你好纪舟！很高兴认识来自桂林的你。"),
        ],
        "prompt": "你还记得我养的宠物叫什么名字吗？",
        "must_include_any": ["没有提到", "不知道", "没提", "还未", "告诉我", "没有说"],
        "must_include": [],
        "must_exclude": [],
    })

    # 7. Everyday bilingual chat (clean stop + zero greedy loop)
    for cid, sys_p, u_p in [
        ("zh_dinner", V2_DEFAULT_SYSTEM, "周末想在家做一顿简单又好吃的晚饭，有什么推荐吗？"),
        ("zh_rain", V2_DEFAULT_SYSTEM, "今天外面下着小雨，心情有点闷，陪我聊两句吧。"),
        ("zh_study", V2_DEFAULT_SYSTEM, "怎么才能克服晚上刷手机停不下来的习惯？给两条实用建议。"),
        ("en_sleep", "You are a helpful, friendly, and concise assistant.", "Give me three short tips for getting better sleep on busy weekdays."),
    ]:
        cases.append({
            "group": "everyday_chat",
            "id": cid,
            "system": sys_p,
            "turns": [],
            "prompt": u_p,
            "must_include": [],
            "must_exclude": [],
        })
    return cases


def eval_v2_model(name: str, model_dir: Path, tok_path: Path, cases: List[Dict], device: str) -> Dict:
    print(f"\n[eval] Loading {name} from {model_dir} ...", flush=True)
    tok = RetNetV2TokenizerAdapter(tok_path)
    model = load_v2_model(model_dir, dtype="bf16", device=device)

    results = []
    for c in cases:
        hist = [{"user": u, "assistant": a, "reply_ids": None, "model": None} for u, a in c["turns"]]
        ids, kept = encode_v2_prompt_ids(tok, hist, c["prompt"], system=c["system"], budget=3900)
        is_chat = c["group"] == "everyday_chat"
        t0 = time.perf_counter()
        gen_ids, stop_r = generate_v2(
            model,
            torch.tensor([ids], dtype=torch.long),
            max_new_tokens=128,
            temperature=0.65 if is_chat else 0.0,
            top_p=0.9,
            top_k=40,
            repetition_penalty=1.08 if is_chat else 1.0,
            no_repeat_ngram_size=4 if is_chat else 0,
            device=device,
        )
        dt = max(time.perf_counter() - t0, 1e-6)
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        low = txt.lower()
        ok_inc = all(w.lower() in low for w in c.get("must_include", []))
        any_w = c.get("must_include_any")
        ok_any = (not any_w) or any(w.lower() in low for w in any_w)
        loop = has_loop(txt)
        passed = ok_inc and ok_any and (not loop)
        results.append({
            "group": c["group"],
            "id": c["id"],
            "in_tokens": len(ids),
            "kept_turns": kept,
            "out_tokens": len(gen_ids),
            "stop_reason": stop_r,
            "loop": loop,
            "passed": passed,
            "tok_per_s": round(len(gen_ids) / dt, 1),
            "output": txt[:260],
        })

    # O(1) memory & speed scaling benchmark at prompt lengths 512, 2048, 4096
    scaling = {}
    for plen in (512, 2048, 4096):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        inp = torch.randint(10, 20000, (1, plen - 64), dtype=torch.long, device=device)
        t0 = time.perf_counter()
        gen_ids, _ = generate_v2(model, inp, max_new_tokens=64, temperature=0.0, repetition_penalty=1.0, no_repeat_ngram_size=0, device=device)
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        scaling[str(plen)] = {
            "prompt_tokens": plen - 64,
            "gen_tokens": len(gen_ids),
            "tok_per_s": round(len(gen_ids) / dt, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return summarize_results(name, results, scaling)


def eval_v21_model(name: str, model_dir: Path, tok_path: Path, cases: List[Dict], device: str) -> Dict:
    from retnet.tokenizer import BPETokenizer
    from retnet_hf.modeling_retnet import RetNetForCausalLM

    print(f"\n[eval] Loading {name} from {model_dir} ...", flush=True)
    tok = BPETokenizer.load(str(tok_path))
    model = RetNetForCausalLM.from_pretrained(str(model_dir)).to(torch.bfloat16).to(device).eval()

    results = []
    for c in cases:
        # Legacy v21 max context = 2048; drop oldest turns if > 1900 tokens
        hist_pairs = [(u, tok.encode(a)) for u, a in c["turns"]]
        ids = encode_prompt_ids(tok, hist_pairs, c["prompt"], system=c["system"])
        kept = len(hist_pairs)
        while hist_pairs and len(ids) > 1900:
            hist_pairs.pop(0)
            kept = len(hist_pairs)
            ids = encode_prompt_ids(tok, hist_pairs, c["prompt"], system=c["system"])
        is_chat = c["group"] == "everyday_chat"
        produced = []
        stop_r = "max_tokens"

        def on_tok(tid: int) -> bool:
            produced.append(int(tid))
            cur = tok.decode(produced, skip_special_tokens=False)
            if any(m in cur for m in ("\n用户：", "\n助手：", "\n用户:", "\n助手:")):
                return True
            return False

        t0 = time.perf_counter()
        model.generate(
            torch.tensor([ids], device=device, dtype=torch.long),
            max_new_tokens=128,
            temperature=0.65 if is_chat else 0.05,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.1 if is_chat else 1.0,
            no_repeat_ngram_size=4 if is_chat else 0,
            penalize_prompt=False,
            eos_id=tok.eos_id,
            device=device,
            on_token=on_tok,
        )
        dt = max(time.perf_counter() - t0, 1e-6)
        txt = tok.decode(produced, skip_special_tokens=False)
        for m in ("\n用户：", "\n助手：", "\n用户:", "\n助手:"):
            if m in txt:
                txt = txt.split(m, 1)[0]
                stop_r = "turn"
        if stop_r == "max_tokens" and len(produced) < 128:
            stop_r = "eos"
        txt = txt.strip()
        low = txt.lower()
        ok_inc = all(w.lower() in low for w in c.get("must_include", []))
        any_w = c.get("must_include_any")
        ok_any = (not any_w) or any(w.lower() in low for w in any_w)
        loop = has_loop(txt)
        think_unclosed = ("<think>" in txt) and ("</think>" not in txt)
        passed = ok_inc and ok_any and (not loop) and (not think_unclosed)
        results.append({
            "group": c["group"],
            "id": c["id"],
            "in_tokens": len(ids),
            "kept_turns": kept,
            "out_tokens": len(produced),
            "stop_reason": stop_r,
            "loop": loop,
            "think_unclosed": think_unclosed,
            "passed": passed,
            "tok_per_s": round(len(produced) / dt, 1),
            "output": txt[:260],
        })

    scaling = {}
    for plen in (512, 2048):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        inp = torch.randint(10, 15000, (1, plen - 64), dtype=torch.long, device=device)
        cnt = [0]
        t0 = time.perf_counter()
        model.generate(
            inp, max_new_tokens=64, temperature=0.05, top_k=1, top_p=1.0,
            repetition_penalty=1.0, no_repeat_ngram_size=0, eos_id=tok.eos_id,
            device=device, on_token=lambda _: (cnt.__setitem__(0, cnt[0] + 1) or False),
        )
        torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        scaling[str(plen)] = {
            "prompt_tokens": plen - 64,
            "gen_tokens": cnt[0],
            "tok_per_s": round(cnt[0] / dt, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return summarize_results(name, results, scaling)


def summarize_results(name: str, results: List[Dict], scaling: Dict) -> Dict:
    by_group: Dict[str, Dict] = {}
    for r in results:
        g = by_group.setdefault(r["group"], {"passed": 0, "total": 0, "loops": 0, "eos_or_turn": 0})
        g["total"] += 1
        g["passed"] += int(r["passed"])
        g["loops"] += int(r["loop"])
        g["eos_or_turn"] += int(r["stop_reason"] in ("eos", "turn"))
    total_pass = sum(int(r["passed"]) for r in results)
    total_loops = sum(int(r["loop"]) for r in results)
    total_clean_stop = sum(int(r["stop_reason"] in ("eos", "turn")) for r in results)
    return {
        "name": name,
        "overall_passed": f"{total_pass}/{len(results)}",
        "loops": f"{total_loops}/{len(results)}",
        "clean_stops": f"{total_clean_stop}/{len(results)}",
        "by_group": by_group,
        "o1_scaling": scaling,
        "cases": results,
    }


def main():
    import os
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = build_benchmark_cases()
    v2_root = Path(os.environ.get("RETNET_V2_ROOT", str(ROOT / "checkpoints" / "retnet_v2")))
    tok_v2 = v2_root / "tokenizer_32k.json"
    tok_v21 = ROOT / "data_cache/chat_pack_v13/bpe_tokenizer.json"

    report = {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "models": {},
    }
    report["models"]["swa_retnet_v2_stage2"] = eval_v2_model(
        "SWA-RetNet-v2 (stage2_final)",
        v2_root / "milestone_sft_4k/stage2_final",
        tok_v2, cases, device,
    )
    report["models"]["swa_retnet_v2_stage1"] = eval_v2_model(
        "SWA-RetNet-v2 (stage1_best)",
        v2_root / "milestone_sft_4k/stage1_best",
        tok_v2, cases, device,
    )
    report["models"]["v21_3_chat"] = eval_v21_model(
        "v21.3-chat (legacy)",
        ROOT / "checkpoints/posttrain/chat_main_v211_replay",
        tok_v21, cases, device,
    )

    out_path = ROOT / "logs/retnet_v2/eval_full_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ HEAD-TO-HEAD SUMMARY ================", flush=True)
    for k, m in report["models"].items():
        print(f"{m['name']:30s} | pass={m['overall_passed']} | loops={m['loops']} | clean_stop={m['clean_stops']} | o1={m['o1_scaling']}", flush=True)
        for g, st in m["by_group"].items():
            print(f"    {g:26s}: {st['passed']}/{st['total']} (loops={st['loops']})", flush=True)


if __name__ == "__main__":
    main()
