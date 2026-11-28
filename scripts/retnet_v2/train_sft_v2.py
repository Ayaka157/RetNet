"""Gate 4 DDP SFT Trainer for RetNet-v2 (500M SWA-RetNet) with objective-normalized loss.

Key safeguards (directly addressing every lesson from v21 / longdialog):
- Balanced per-batch objective slots: every micro-batch guarantees dialogue (ZH+EN),
  memory/update/correction/roleplay, and dense LM pretrain replay.
- Objective-normalized cross-entropy: each objective computes its own token mean so
  long LM replay rows NEVER dilute short conversational / fact-update targets.
- DDP-safe SFTDDPWrapper: runs forward_hidden + chunked FP32 objective CE inside
  DDP.forward() so NCCL gradient reduction hooks fire on every step.
- Rank-synchronized discrete length bucketing ({1024, 2048, 4096}): keeps FlexAttention
  compiled shapes <= 3 with zero rank skew while accelerating shorter dialogue batches.
- Periodic held-out SFT val loss by objective + live bilingual chat, correction,
  short update, and beyond-SWA (~1,100 tok) long-distance update generation probes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from tokenizers import Tokenizer

from retnet_hf.modeling_retnet_v2 import RetNetV2ForCausalLM

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
IM_START = 3
IM_END = 4
SYS_ID = 5
USR_ID = 6
AST_ID = 7

OBJ_ORDER = ("dialogue", "memory", "lm")
OBJ_CODE = {"dialogue": 1, "memory": 4, "lm": 3}


def setup_ddp() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world_size, local_rank = 0, 1, 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return rank, world_size, local_rank, device


def objective_normalized_ce_chunked(
    hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    target_codes: torch.Tensor,
    weights: Dict[str, float],
    chunk_tokens: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunked objective-normalized CE on already-shifted (hidden, targets, target_codes).

    Returns:
        loss: scalar FP32 tensor with grad_fn connected to hidden & lm_weight.
        stats_t: detached FP32 tensor of shape [6]:
            [sum_dialogue, sum_memory, sum_lm, cnt_dialogue, cnt_memory, cnt_lm]
    """
    sh_h = hidden.reshape(-1, hidden.size(-1))
    sh_y = targets.reshape(-1)
    sh_c = target_codes.reshape(-1)

    sums = {k: torch.zeros((), device=hidden.device, dtype=torch.float32) for k in OBJ_ORDER}
    cnts = {k: torch.zeros((), device=hidden.device, dtype=torch.float32) for k in OBJ_ORDER}

    n_tok = sh_h.size(0)
    w_mat = lm_weight if lm_weight.dtype == sh_h.dtype else lm_weight.to(sh_h.dtype)
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        c_chunk = sh_c[start:end]
        active = (c_chunk == 1) | (c_chunk == 3) | (c_chunk == 4)
        if not active.any():
            continue
        h_act = sh_h[start:end][active]
        y_act = sh_y[start:end][active]
        c_act = c_chunk[active]
        logits = F.linear(h_act, w_mat).float()
        losses = F.cross_entropy(logits, y_act, reduction="none")
        for name in OBJ_ORDER:
            code = OBJ_CODE[name]
            m = c_act == code
            if m.any():
                sums[name] = sums[name] + losses[m].sum()
                cnts[name] = cnts[name] + m.sum().float()

    total = hidden.sum() * 0.0  # guarantees valid grad_fn even if edge batch has 0 active tokens
    total = total.float()
    for name in OBJ_ORDER:
        w = float(weights.get(name, 0.0))
        if w > 0.0 and cnts[name].item() > 0:
            total = total + w * (sums[name] / cnts[name])

    stats_t = torch.stack(
        [sums[k].detach() for k in OBJ_ORDER] + [cnts[k].detach() for k in OBJ_ORDER]
    )
    return total, stats_t


class SFTDDPWrapper(nn.Module):
    """DDP-safe wrapper computing forward_hidden + objective-normalized CE inside forward()."""

    def __init__(self, model: RetNetV2ForCausalLM, obj_weights: Dict[str, float], chunk_tokens: int = 2048):
        super().__init__()
        self.model = model
        self.obj_weights = dict(obj_weights)
        self.chunk_tokens = int(chunk_tokens)

    def forward(self, ids: torch.Tensor, codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = ids[:, :-1]
        y = ids[:, 1:]
        c = codes[:, 1:]
        hidden, _ = self.model.forward_hidden(x, mode="chunkwise")
        return objective_normalized_ce_chunked(
            hidden,
            self.model.lm_head.weight,
            y,
            c,
            self.obj_weights,
            chunk_tokens=self.chunk_tokens,
        )


class BalancedSFTSampler:
    """Guarantees balanced ZH-chat, EN-chat, memory/update/correction, and LM replay every micro-batch."""

    def __init__(self, data_dir: Path, batch_size: int, rank: int, seed: int = 20261128):
        self.ids = np.load(data_dir / "train.ids.npy", mmap_mode="r")
        self.codes = np.load(data_dir / "train.wcode.npy", mmap_mode="r")
        meta = [json.loads(line) for line in (data_dir / "train.meta.jsonl").open(encoding="utf-8")]
        assert len(meta) == len(self.ids)

        self.max_seq_len = int(self.ids.shape[1] - 1)
        self.buckets = tuple(b for b in (1024, 2048, self.max_seq_len) if b <= self.max_seq_len)
        if not self.buckets or self.buckets[-1] != self.max_seq_len:
            self.buckets = self.buckets + (self.max_seq_len,)

        self.pools: Dict[str, List[int]] = {"zh_chat": [], "en_chat": [], "memory": [], "lm": []}
        for i, m in enumerate(meta):
            obj = m["objective"]
            src = m["source"]
            if obj == "memory":
                self.pools["memory"].append(i)
            elif obj == "lm":
                self.pools["lm"].append(i)
            elif "zh" in src:
                self.pools["zh_chat"].append(i)
            else:
                self.pools["en_chat"].append(i)

        self.batch_size = batch_size
        self.rank = rank
        self.seed = seed
        if batch_size < 4:
            raise ValueError("batch_size must be >= 4")

    def sample_batch(
        self,
        step: int,
        micro: int,
        device: torch.device,
        world_size: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + step * 1009 + micro * 37 + self.rank * 7919)
        n_zh = max(1, round(self.batch_size * 0.375))
        n_en = max(1, round(self.batch_size * 0.25))
        n_mem = max(1, round(self.batch_size * 0.25))
        n_lm = max(1, self.batch_size - n_zh - n_en - n_mem)

        picks = []
        for key, cnt in [("zh_chat", n_zh), ("en_chat", n_en), ("memory", n_mem), ("lm", n_lm)]:
            pool = self.pools[key] if self.pools[key] else (self.pools["en_chat"] or self.pools["memory"])
            idx = rng.integers(0, len(pool), size=cnt)
            picks.extend(pool[int(j)] for j in idx)

        b_ids = np.stack([self.ids[i] for i in picks]).astype(np.int64)
        b_codes = np.stack([self.codes[i] for i in picks]).astype(np.int64)

        non_pad = np.where((b_ids != PAD_ID).any(axis=0))[0]
        max_pos = int(non_pad[-1]) + 1 if len(non_pad) else 65
        bucket_l = next((b for b in self.buckets if b + 1 >= max_pos), self.max_seq_len)

        if world_size > 1 and dist.is_initialized():
            t_l = torch.tensor([bucket_l], device=device, dtype=torch.long)
            dist.all_reduce(t_l, op=dist.ReduceOp.MAX)
            bucket_l = int(t_l.item())

        trimmed = bucket_l + 1
        return (
            torch.from_numpy(b_ids[:, :trimmed]).to(device, non_blocking=True),
            torch.from_numpy(b_codes[:, :trimmed]).to(device, non_blocking=True),
        )


@torch.no_grad()
def evaluate_sft_val(
    model: RetNetV2ForCausalLM,
    sft_dir: Path,
    obj_weights: Dict[str, float],
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, float]:
    model.eval()
    val_ids = np.load(sft_dir / "val.ids.npy", mmap_mode="r")
    val_codes = np.load(sft_dir / "val.wcode.npy", mmap_mode="r")
    n = len(val_ids)
    max_seq_len = int(val_ids.shape[1] - 1)
    buckets = tuple(b for b in (1024, 2048, max_seq_len) if b <= max_seq_len)

    agg_sums = np.zeros(3, dtype=np.float64)
    agg_cnts = np.zeros(3, dtype=np.float64)
    use_cuda = device.type == "cuda"

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_ids = np.asarray(val_ids[start:end], dtype=np.int64)
        b_codes = np.asarray(val_codes[start:end], dtype=np.int64)
        non_pad = np.where((b_ids != PAD_ID).any(axis=0))[0]
        max_pos = int(non_pad[-1]) + 1 if len(non_pad) else 65
        bucket_l = next((b for b in buckets if b + 1 >= max_pos), max_seq_len)
        ids_t = torch.from_numpy(b_ids[:, : bucket_l + 1]).to(device, non_blocking=True)
        codes_t = torch.from_numpy(b_codes[:, : bucket_l + 1]).to(device, non_blocking=True)

        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else torch.no_grad()
        with ctx:
            hidden, _ = model.forward_hidden(ids_t[:, :-1], mode="chunkwise")
            _, stats_t = objective_normalized_ce_chunked(
                hidden, model.lm_head.weight, ids_t[:, 1:], codes_t[:, 1:], obj_weights
            )
        st = stats_t.cpu().numpy()
        agg_sums += st[:3]
        agg_cnts += st[3:]

    res: Dict[str, float] = {}
    weighted = 0.0
    for i, name in enumerate(OBJ_ORDER):
        val = float(agg_sums[i] / agg_cnts[i]) if agg_cnts[i] > 0 else float("nan")
        res[name] = val
        if not math.isnan(val):
            weighted += float(obj_weights[name]) * val
    res["weighted"] = weighted
    model.train()
    return res


@torch.no_grad()
def chat_probe(model: RetNetV2ForCausalLM, tok: Tokenizer, device: torch.device) -> Dict[str, str]:
    model.eval()
    nl = tok.encode("\n").ids
    use_cuda = device.type == "cuda"

    # Build a ~1,100-token beyond-SWA (W=512) fact-update conversation
    long_update_msgs = [
        {"role": "system", "content": "你是一个细心、诚实且能准确记住对话细节的中文助手。"},
        {"role": "user", "content": "先记一下，我这周末原本打算去合肥，约在听雨轩碰面。"},
        {"role": "assistant", "content": "好的，记下了：原计划去合肥，在听雨轩碰面。"},
        {"role": "user", "content": "计划有变！目的地改成桂林了，碰面地点也改成了竹影山庄。"},
        {"role": "assistant", "content": "明白，已更新为去桂林、在竹影山庄碰面。"},
    ]
    filler_pairs = [
        ("秋天傍晚散步感觉真不错，风凉凉的。", "是的，趁天黑前走上二三十分钟，既能活动筋骨也能顺便放松一下。"),
        ("手冲咖啡水温太高是不是容易发苦？", "没错，一般控制在九十度左右，过高容易把焦苦味过度萃取出来。"),
        ("平时整理读书笔记，你更推荐纸笔还是电子文档？", "理思路时用纸笔更专注，归档和搜索则用电子文档更省事，两者配合最顺手。"),
        ("下雨天待在室内听雨声其实挺治愈的。", "泡一杯热茶再翻几页平时没空看的书，整个下午都会特别安静。"),
    ]
    for i in range(18):  # ~1,000+ tokens of filler after the update -> strictly beyond W=512!
        u, a = filler_pairs[i % len(filler_pairs)]
        long_update_msgs.append({"role": "user", "content": u})
        long_update_msgs.append({"role": "assistant", "content": a})
    long_update_msgs.append({"role": "user", "content": "帮我确认一下更新后的周末目的地和碰面地点。"})

    cases = {
        "zh_greet_sys": [
            {"role": "system", "content": "你是一个自然、友善、简洁的中文对话助手。"},
            {"role": "user", "content": "中午好呀！今天天气真不错。"},
        ],
        "zh_greet_nosys": [
            {"role": "user", "content": "中午好呀！今天天气真不错。"},
        ],
        "zh_correct": [
            {"role": "system", "content": "你是一个认真倾听用户设定并能及时接受纠正的中文对话伙伴。"},
            {"role": "user", "content": "我扮演谢砚，你扮演程岚，我们在灯塔旅社门口。"},
            {"role": "assistant", "content": "走吧温言，我们赶紧出发去找谢砚汇合！"},
            {"role": "user", "content": "等等，你搞混了！我就是谢砚，就在你面前，你才是程岚。"},
        ],
        "zh_update_short": [
            {"role": "system", "content": "你是一个细心的中文助手。"},
            {"role": "user", "content": "我原计划去福州出差。"},
            {"role": "assistant", "content": "好的，记下了，计划去福州。"},
            {"role": "user", "content": "刚改了，改成去泉州了。我最后要去哪？"},
        ],
        "zh_update_1k_beyond_swa": long_update_msgs,
        "en_update": [
            {"role": "system", "content": "You are a helpful and concise assistant."},
            {"role": "user", "content": "My favorite color was blue, but I just switched to green. What is my current favorite color?"},
        ],
    }

    outs = {}
    for k, msgs in cases.items():
        ids = [BOS_ID]
        for m in msgs:
            rid = SYS_ID if m["role"] == "system" else (USR_ID if m["role"] == "user" else AST_ID)
            ids.extend([IM_START, rid] + nl + tok.encode(m["content"]).ids + [IM_END] + nl)
        ids.extend([IM_START, AST_ID] + nl)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else torch.no_grad()
        with ctx:
            res = model(inp, mode="chunkwise", use_cache=True, return_logits=True)
        past = res.past_key_values
        nxt = res.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = [int(nxt.item())]
        for _ in range(95):
            if gen[-1] in (IM_END, EOS_ID):
                break
            with ctx:
                res = model(nxt, past_key_values=past, mode="recurrent", use_cache=True, return_logits=True)
            past = res.past_key_values
            nxt = res.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen.append(int(nxt.item()))
        clean = [t for t in gen if t not in (IM_END, EOS_ID, PAD_ID)]
        stop_str = "eos" if gen[-1] in (IM_END, EOS_ID) else "cap"
        outs[k] = f"(in={len(ids)}, stop={stop_str}, out={len(clean)}) " + tok.decode(clean).replace("\n", "\\n")
    model.train()
    return outs


def enable_cloud_fast_paths(model: RetNetV2ForCausalLM) -> None:
    model.config.use_fla = True
    model.config.use_liger = True
    model.config.use_flex_swa = True
    for blk in model.blocks:
        blk.norm1.use_liger = True
        blk.norm2.use_liger = True
        blk.ffn.use_liger = True
        if blk.is_swa:
            blk.mixer.use_flex_swa = True
            blk.mixer.q_norm.use_liger = True
            blk.mixer.k_norm.use_liger = True
        else:
            blk.mixer.use_fla = True
    model.final_norm.use_liger = True


def save_sft_checkpoint(
    raw_model: RetNetV2ForCausalLM,
    ckpt_dir: Path,
    meta: Dict,
    keep_dirs: Optional[List[Path]] = None,
    save_total_limit: int = 2,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_model.save_pretrained(ckpt_dir, safe_serialization=True)
    (ckpt_dir / "sft_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if keep_dirs is not None:
        keep_dirs.append(ckpt_dir)
        while len(keep_dirs) > save_total_limit:
            old = keep_dirs.pop(0)
            if old.exists() and old != ckpt_dir:
                shutil.rmtree(old, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--peak-lr", type=float, default=3e-5)
    parser.add_argument("--min-lr", type=float, default=3e-6)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--w-dialogue", type=float, default=0.50)
    parser.add_argument("--w-memory", type=float, default=0.30)
    parser.add_argument("--w-lm", type=float, default=0.20)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_ddp()
    use_cuda = device.type == "cuda"
    torch.manual_seed(args.seed + rank)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tokenizer))

    raw_model = RetNetV2ForCausalLM.from_pretrained(args.base_model)
    if use_cuda:
        enable_cloud_fast_paths(raw_model)
    raw_model.gradient_checkpointing = bool(args.grad_ckpt)
    raw_model = raw_model.to(device)

    obj_weights = {"dialogue": args.w_dialogue, "memory": args.w_memory, "lm": args.w_lm}
    wrapper = SFTDDPWrapper(raw_model, obj_weights=obj_weights).to(device)
    ddp_wrapper = (
        DDP(wrapper, device_ids=[local_rank], broadcast_buffers=False)
        if world_size > 1
        else wrapper
    )

    decay_p, no_decay_p, seen = [], [], set()
    for name, p in raw_model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "embed" in name or "conv_" in name or "ab_proj" in name or "norm" in name:
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.05}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=args.peak_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=use_cuda,
    )

    sampler = BalancedSFTSampler(args.sft_dir, batch_size=args.batch_size, rank=rank, seed=args.seed)
    metrics_path = args.out_dir / "sft_metrics.jsonl"
    saved_steps: List[Path] = []
    best_val = float("inf")

    if rank == 0:
        pool_sizes = {k: len(v) for k, v in sampler.pools.items()}
        print(
            f"[sft-init] base={args.base_model} world={world_size} bs={args.batch_size}x{args.grad_accum} "
            f"max_steps={args.max_steps} lr={args.peak_lr}->{args.min_lr} pools={pool_sizes}",
            flush=True,
        )
        # Baseline step-0 eval before any SFT update
        val0 = evaluate_sft_val(raw_model, args.sft_dir, obj_weights, device, batch_size=args.batch_size)
        print(
            f"[sft-val] step=0 weighted={val0['weighted']:.4f} "
            f"dialogue={val0['dialogue']:.4f} memory={val0['memory']:.4f} lm={val0['lm']:.4f}",
            flush=True,
        )
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "val", "step": 0, **val0}, ensure_ascii=False) + "\n")
    if world_size > 1:
        dist.barrier()

    ddp_wrapper.train()
    t_start = time.perf_counter()
    t_log = t_start
    tok_since_log = 0

    for step in range(1, args.max_steps + 1):
        if step <= args.warmup_steps:
            lr = args.peak_lr * step / max(1, args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
            lr = args.min_lr + 0.5 * (args.peak_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        step_sums = np.zeros(3, dtype=np.float64)
        step_cnts = np.zeros(3, dtype=np.float64)
        step_tokens = 0

        for micro in range(args.grad_accum):
            ids, codes = sampler.sample_batch(step, micro, device, world_size=world_size)
            step_tokens += int(ids.shape[0] * (ids.shape[1] - 1)) * world_size
            sync_ctx = (
                ddp_wrapper.no_sync()
                if (world_size > 1 and micro < args.grad_accum - 1)
                else torch.enable_grad()
            )
            with sync_ctx:
                amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else torch.enable_grad()
                with amp_ctx:
                    loss, stats_t = ddp_wrapper(ids, codes)
                (loss / args.grad_accum).backward()
            loss_accum += float(loss.detach().item()) / args.grad_accum
            st = stats_t.cpu().numpy()
            step_sums += st[:3]
            step_cnts += st[3:]

        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
        optimizer.step()
        tok_since_log += step_tokens

        if rank == 0 and (step % args.log_every == 0 or step == 1):
            now = time.perf_counter()
            dt = max(1e-6, now - t_log)
            tok_s = tok_since_log / dt
            t_log = now
            tok_since_log = 0
            obj_tr = {
                name: (float(step_sums[i] / step_cnts[i]) if step_cnts[i] > 0 else float("nan"))
                for i, name in enumerate(OBJ_ORDER)
            }
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if use_cuda else 0.0
            rec = {
                "event": "train",
                "step": step,
                "lr": lr,
                "loss": loss_accum,
                "dialogue": obj_tr["dialogue"],
                "memory": obj_tr["memory"],
                "lm": obj_tr["lm"],
                "gnorm": gnorm,
                "tok_s": tok_s,
                "vram_gb": vram_gb,
                "elapsed_s": now - t_start,
            }
            print(
                f"[sft] step={step:04d}/{args.max_steps} lr={lr:.2e} loss={loss_accum:.4f} "
                f"(dlg={obj_tr['dialogue']:.3f} mem={obj_tr['memory']:.3f} lm={obj_tr['lm']:.3f}) "
                f"gnorm={gnorm:.3f} tok/s={tok_s:,.0f} vram={vram_gb:.1f}G",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if step % args.eval_every == 0 or step == args.max_steps:
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                val = evaluate_sft_val(raw_model, args.sft_dir, obj_weights, device, batch_size=args.batch_size)
                probes = chat_probe(raw_model, tok, device)
                print(
                    f"[sft-val] step={step:04d} weighted={val['weighted']:.4f} "
                    f"dialogue={val['dialogue']:.4f} memory={val['memory']:.4f} lm={val['lm']:.4f}",
                    flush=True,
                )
                for pk, pv in probes.items():
                    print(f"  [probe {pk}] {pv}", flush=True)
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"event": "val", "step": step, **val, "probes": probes}, ensure_ascii=False) + "\n")
                if val["weighted"] < best_val:
                    best_val = val["weighted"]
                    save_sft_checkpoint(
                        raw_model,
                        args.out_dir / "best",
                        {"step": step, "val": val, "base_model": str(args.base_model)},
                    )
                    print(f"[sft-save] updated best/ at step={step} (weighted={best_val:.4f})", flush=True)
            if world_size > 1:
                dist.barrier()

        if step % args.save_every == 0 and step < args.max_steps:
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                ckpt_dir = args.out_dir / f"step_{step:06d}"
                save_sft_checkpoint(
                    raw_model,
                    ckpt_dir,
                    {"step": step, "lr": lr, "loss": loss_accum, "base_model": str(args.base_model)},
                    keep_dirs=saved_steps,
                    save_total_limit=args.save_total_limit,
                )
                print(f"[sft-save] saved {ckpt_dir.name}", flush=True)
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        save_sft_checkpoint(
            raw_model,
            args.out_dir / "final",
            {"step": args.max_steps, "best_val": best_val, "base_model": str(args.base_model)},
        )
        print(f"[sft-done] saved final/ (best_val={best_val:.4f}, elapsed={time.perf_counter() - t_start:.1f}s)", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
