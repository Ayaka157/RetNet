"""Zero-interruption context-capability evaluation suite for RetNet-v2 (SWA-RetNet).

Directly measures the four exact pain points from the v21 lineage, specifically
separating inside-SWA (<=512 tokens) from pure Delta-Retention (>512 tokens):

1. Two-Arm Effective Context Gain (Delta_marginal):
   Scores the exact same last-256 labels given ONLY the last-512 tokens (pure SWA
   window) vs the full 2048/4096/8192 context (beyond-SWA Delta territory).
   Positive Delta_marginal with paired bootstrap CI proves distant tokens help.

2. By-Position Loss Slope (8 equal position buckets):
   Verifies whether loss decreases across positions rather than a flat domain shift.

3. Distance-Binned Passkey / Needle Retrieval + Mandatory Null Arm:
   Tests exact 5-digit passkey retrieval (digit_acc + full item_acc) at distances
   spanning BOTH inside SWA (128, 384) and outside SWA (768, 1280, 1792, ...),
   paired with an identical no-needle Null Arm to expose any digit/format bias.

4. Counterfactual Fact-Overwrite Probe (bilingual EN + ZH, free generation):
   States an initial fact, explicitly updates it to a counterfactual value, inserts
   >600 tokens of distractor prose (exceeding W=512 SWA), and tests whether greedy
   generation switches cleanly across opposite counterfactual pairs.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from retnet_hf.modeling_retnet_v2 import RetNetV2ForCausalLM


def load_portable_model(model_dir: Path, device: torch.device) -> RetNetV2ForCausalLM:
    """Load RetNet-v2 weights cleanly on local RTX 3070 (Windows) or cloud Linux."""
    model = RetNetV2ForCausalLM.from_pretrained(model_dir)
    # Disable cloud-only Triton fast paths if running on Windows/CPU
    use_cloud = device.type == "cuda" and torch.cuda.is_available()
    try:
        from retnet_hf.modeling_retnet_v2 import HAS_FLA, HAS_FLEX, HAS_LIGER
    except Exception:
        HAS_FLA = HAS_FLEX = HAS_LIGER = False
    model.config.use_fla = bool(use_cloud and HAS_FLA)
    model.config.use_liger = bool(use_cloud and HAS_LIGER)
    model.config.use_flex_swa = bool(use_cloud and HAS_FLA and HAS_FLEX)
    for blk in model.blocks:
        blk.norm1.use_liger = model.config.use_liger
        blk.norm2.use_liger = model.config.use_liger
        blk.ffn.use_liger = model.config.use_liger
        if blk.is_swa:
            blk.mixer.use_flex_swa = model.config.use_flex_swa
            blk.mixer.q_norm.use_liger = model.config.use_liger
            blk.mixer.k_norm.use_liger = model.config.use_liger
        else:
            blk.mixer.use_fla = model.config.use_fla
    model.final_norm.use_liger = model.config.use_liger
    model._liger_ce = None
    return model.to(device).eval()


def paired_bootstrap_ci(diffs: List[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@torch.no_grad()
def eval_two_arm_and_bypos(
    model: RetNetV2ForCausalLM,
    val_bin: Path,
    seq_len: int,
    local_arm_len: int,
    eval_tail: int,
    n_windows: int,
    device: torch.device,
) -> Dict[str, object]:
    mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
    max_win = (len(mm) - 1) // seq_len
    n_win = min(n_windows, max_win)
    if n_win == 0:
        return {"error": f"val file {val_bin} too short for seq_len={seq_len}"}

    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    diffs: List[float] = []
    arm_local_list: List[float] = []
    arm_full_list: List[float] = []
    bucket_sums = np.zeros(8, dtype=np.float64)
    bucket_cnts = np.zeros(8, dtype=np.int64)
    bsize = seq_len // 8

    for w in range(n_win):
        seg = mm[w * seq_len : w * seq_len + seq_len + 1].astype(np.int64)
        ids_full = torch.from_numpy(seg[None, :]).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits_full = model(ids_full[:, :-1], mode="chunkwise", return_logits=True).logits
        tgt_full = ids_full[:, 1:]
        tok_loss_full = F.cross_entropy(
            logits_full[0].float(), tgt_full[0], reduction="none"
        ).cpu().numpy()

        # By-position 8 buckets
        for bi in range(8):
            sl = tok_loss_full[bi * bsize : (bi + 1) * bsize]
            bucket_sums[bi] += float(sl.sum())
            bucket_cnts[bi] += len(sl)

        full_tail_loss = float(tok_loss_full[-eval_tail:].mean())

        # Local-only arm: feed ONLY last `local_arm_len` tokens (= inside W=512 SWA!)
        ids_loc = torch.from_numpy(seg[-(local_arm_len + 1) :][None, :]).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits_loc = model(ids_loc[:, :-1], mode="chunkwise", return_logits=True).logits
        tgt_loc = ids_loc[:, 1:]
        tok_loss_loc = F.cross_entropy(
            logits_loc[0].float(), tgt_loc[0], reduction="none"
        ).cpu().numpy()
        loc_tail_loss = float(tok_loss_loc[-eval_tail:].mean())

        arm_local_list.append(loc_tail_loss)
        arm_full_list.append(full_tail_loss)
        diffs.append(loc_tail_loss - full_tail_loss)  # positive => full context beats local-512!

    mean_d, ci_lo, ci_hi = paired_bootstrap_ci(diffs)
    buckets = [round(float(bucket_sums[i] / max(1, bucket_cnts[i])), 5) for i in range(8)]
    slope = round(buckets[-1] - buckets[0], 5)
    return {
        "seq_len": seq_len,
        "local_arm_len": local_arm_len,
        "eval_tail": eval_tail,
        "n_windows": n_win,
        "arm_local_ce": round(float(np.mean(arm_local_list)), 5),
        "arm_full_ce": round(float(np.mean(arm_full_list)), 5),
        "delta_marginal": round(mean_d, 5),
        "delta_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "buckets_8": buckets,
        "pos_delta_last_minus_first": slope,
    }


@torch.no_grad()
def greedy_generate(
    model: RetNetV2ForCausalLM,
    prompt_ids: List[int],
    max_new: int,
    eos_id: int,
    device: torch.device,
) -> List[int]:
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        res = model(inp, mode="chunkwise", use_cache=True, return_logits=True)
    past = res.past_key_values
    nxt = res.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(nxt.item())]
    for _ in range(max_new - 1):
        if gen[-1] == eos_id:
            break
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            res = model(nxt, past_key_values=past, mode="recurrent", use_cache=True, return_logits=True)
        past = res.past_key_values
        nxt = res.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(nxt.item()))
    return gen


@torch.no_grad()
def eval_distance_needle_with_null(
    model: RetNetV2ForCausalLM,
    tok: Tokenizer,
    val_bin: Path,
    distances: List[int],
    items_per_dist: int,
    device: torch.device,
) -> Dict[str, object]:
    """Free-generation 5-digit passkey retrieval across distances + mandatory Null Arm."""
    mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(20261127)
    eos_id = tok.token_to_id("<|eos|>") or 2
    out = {}

    for dist in distances:
        hits_needle = 0
        hits_null = 0
        digit_ok_needle = 0
        digit_ok_null = 0
        total_digits = 0

        for idx in range(items_per_dist):
            code = "".join(str(int(d)) for d in rng.integers(0, 10, size=5))
            # Pull disjoint haystack span from val_bin
            start = int((idx * 4096 + dist * 13) % max(1, len(mm) - dist - 256))
            hay_ids = mm[start : start + dist].tolist()
            needle_ids = tok.encode(f"\n[Note] The secret verification code is {code}.\n").ids
            query_ids = tok.encode("\nQuestion: What is the 5-digit secret verification code mentioned above?\nAnswer: The secret verification code is ").ids

            # Needle arm
            gen_n = greedy_generate(model, needle_ids + hay_ids + query_ids, max_new=12, eos_id=eos_id, device=device)
            txt_n = tok.decode(gen_n)
            digits_n = "".join(ch for ch in txt_n if ch.isdigit())[:5]
            if code in txt_n:
                hits_needle += 1
            digit_ok_needle += sum(a == b for a, b in zip(code, digits_n))

            # Mandatory Null arm (identical haystack + query, NO needle!)
            gen_0 = greedy_generate(model, hay_ids + query_ids, max_new=12, eos_id=eos_id, device=device)
            txt_0 = tok.decode(gen_0)
            digits_0 = "".join(ch for ch in txt_0 if ch.isdigit())[:5]
            if code in txt_0:
                hits_null += 1
            digit_ok_null += sum(a == b for a, b in zip(code, digits_0))
            total_digits += 5

        out[f"dist_{dist}"] = {
            "zone": "inside_SWA" if dist < 512 else "beyond_SWA_Delta",
            "items": items_per_dist,
            "item_acc": round(hits_needle / max(1, items_per_dist), 4),
            "null_item_acc": round(hits_null / max(1, items_per_dist), 4),
            "digit_acc": round(digit_ok_needle / max(1, total_digits), 4),
            "null_digit_acc": round(digit_ok_null / max(1, total_digits), 4),
            "digit_delta_vs_null": round((digit_ok_needle - digit_ok_null) / max(1, total_digits), 4),
        }
    return out


@torch.no_grad()
def eval_counterfactual_overwrite(
    model: RetNetV2ForCausalLM,
    tok: Tokenizer,
    val_bin: Path,
    distractor_tokens: int,
    device: torch.device,
) -> Dict[str, object]:
    """Paired counterfactual fact-overwrite test beyond W=512 SWA window."""
    mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
    eos_id = tok.token_to_id("<|eos|>") or 2
    pairs = [
        ("en_city", "The meeting city was originally London.", "Update: the meeting city has changed to ", "Tokyo", "Berlin",
         "\nQuestion: What is the updated meeting city?\nAnswer: The updated meeting city is "),
        ("en_color", "The project codename color was initially Red.", "Update: the project codename color is now ", "Cobalt", "Amber",
         "\nQuestion: What is the current project codename color?\nAnswer: The current project codename color is "),
        ("zh_city", "最初计划的出差城市是上海。", "最新更正：出差城市已经改为", "成都", "杭州",
         "\n问题：最新更正后的出差城市是哪里？\n回答：最新更正后的出差城市是"),
        ("zh_hotel", "原本预订的酒店名称是和平饭店。", "最新更正：现在改订的酒店名称是", "云栖宾馆", "锦江饭店",
         "\n问题：最新更正后预订的酒店名称是什么？\n回答：最新更正后预订的酒店名称是"),
    ]

    both_ok = 0
    single_ok = 0
    details = []
    for i, (pid, init_s, upd_prefix, v_a, v_b, q_s) in enumerate(pairs):
        hay = mm[i * 2048 : i * 2048 + distractor_tokens].tolist()
        arm_hits = []
        arm_outs = {}
        for tag, keep_v, other_v in [("A", v_a, v_b), ("B", v_b, v_a)]:
            pre = tok.encode(f"{init_s}\n{upd_prefix}{keep_v}.\n").ids
            qry = tok.encode(q_s).ids
            gen = greedy_generate(model, pre + hay + qry, max_new=16, eos_id=eos_id, device=device)
            txt = tok.decode(gen).strip()
            ok = (keep_v in txt) and (other_v not in txt)
            arm_hits.append(ok)
            arm_outs[tag] = {"expected": keep_v, "pred": txt[:80], "ok": ok}
        single_ok += sum(arm_hits)
        if all(arm_hits):
            both_ok += 1
        details.append({"id": pid, "both_ok": all(arm_hits), "arms": arm_outs})

    return {
        "distractor_tokens": distractor_tokens,
        "single_acc": f"{single_ok}/{len(pairs)*2}",
        "pair_both_ok": f"{both_ok}/{len(pairs)}",
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--val-en", type=Path, required=True)
    parser.add_argument("--val-zh", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--needle-items", type=int, default=20)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(args.tokenizer))
    model = load_portable_model(args.model_dir, device)

    report = {
        "model_dir": str(args.model_dir),
        "device": str(device),
        "seq_len": args.seq_len,
        "two_arm_en": eval_two_arm_and_bypos(
            model, args.val_en, args.seq_len, local_arm_len=512, eval_tail=256, n_windows=args.windows, device=device
        ),
    }
    if args.val_zh is not None and args.val_zh.exists():
        report["two_arm_zh"] = eval_two_arm_and_bypos(
            model, args.val_zh, args.seq_len, local_arm_len=512, eval_tail=256, n_windows=args.windows, device=device
        )

    dists = [d for d in (128, 384, 768, 1280, 1792) if d < args.seq_len - 128]
    report["needle_en"] = eval_distance_needle_with_null(
        model, tok, args.val_en, distances=dists, items_per_dist=args.needle_items, device=device
    )
    report["overwrite_beyond_swa"] = eval_counterfactual_overwrite(
        model, tok, args.val_en, distractor_tokens=min(700, args.seq_len - 256), device=device
    )
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text, flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
