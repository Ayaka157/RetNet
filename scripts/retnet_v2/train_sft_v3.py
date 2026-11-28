"""SFT v3 Trainer for 「汐 / Tide」 (SWA-RetNet-v2 513M, 4k, 5-mode <|think|>).

Upgrades over train_sft_v2.py:
- 4-objective normalized chunked FP32 CE:
    dialogue (1), tide (5), memory (4), lm (3)
  with independent per-objective token means (default weights 0.42 / 0.25 / 0.18 / 0.15).
- 5-pool balanced micro-batch sampler:
    zh_chat, en_chat, tide, memory, lm
  with rank-synchronized discrete length buckets {1024, 2048, 4096} (and graceful support
  for smaller local dry-run sequences & batch_size >= 4).
- 10-case online chat_probe verifying Tide ZH/EN persona, short-turn predicate switch
  (anti-echo), self-aware playful riffing, all 5 thinking modes (off/auto-casual/auto-math/
  low/high with exact <|think|>/<|/think|> closure reporting), 1k beyond-SWA update, and
  unseen role correction.
- Portable local/cloud execution: automatically falls back to pure-PyTorch path if FLA/Liger
  is absent or `--no-fast-paths` is passed, and supports optional `--save-optimizer`.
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
THINK_START_ID = 8
THINK_END_ID = 9

OBJ_ORDER = ("dialogue", "tide", "memory", "lm")
OBJ_CODE = {"dialogue": 1, "tide": 5, "memory": 4, "lm": 3}


def setup_ddp() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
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
    """Chunked 4-objective normalized FP32 CE on shifted (hidden, targets, target_codes).

    Returns:
        loss: scalar FP32 tensor with grad_fn connected to hidden & lm_weight.
        stats_t: detached FP32 tensor of shape [8]:
            [sum_dialogue, sum_tide, sum_memory, sum_lm, cnt_dialogue, cnt_tide, cnt_memory, cnt_lm]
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
        active = (c_chunk == 1) | (c_chunk == 3) | (c_chunk == 4) | (c_chunk == 5)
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

    total = (hidden.sum() * 0.0).float()
    for name in OBJ_ORDER:
        w = float(weights.get(name, 0.0))
        if w > 0.0 and cnts[name].item() > 0:
            total = total + w * (sums[name] / cnts[name])

    stats_t = torch.stack(
        [sums[k].detach() for k in OBJ_ORDER] + [cnts[k].detach() for k in OBJ_ORDER]
    )
    return total, stats_t


class SFTV3DDPWrapper(nn.Module):
    """DDP-safe wrapper computing forward_hidden + 4-objective CE inside forward()."""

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


class BalancedSFTV3Sampler:
    """Guarantees balanced zh_chat, en_chat, tide, memory, and lm replay every micro-batch."""

    def __init__(self, data_dir: Path, batch_size: int, rank: int, seed: int = 20261128):
        self.ids = np.load(data_dir / "train.ids.npy", mmap_mode="r")
        self.codes = np.load(data_dir / "train.wcode.npy", mmap_mode="r")
        meta = [json.loads(line) for line in (data_dir / "train.meta.jsonl").open(encoding="utf-8")]
        assert len(meta) == len(self.ids)

        self.max_seq_len = int(self.ids.shape[1] - 1)
        base_buckets = tuple(b for b in (256, 512, 1024, 2048, self.max_seq_len) if b <= self.max_seq_len)
        # On full 4096 training keep <= 3 compiled FlexAttention shapes ({1024, 2048, 4096})
        if self.max_seq_len >= 2048:
            base_buckets = tuple(b for b in (1024, 2048, self.max_seq_len) if b <= self.max_seq_len)
        self.buckets = base_buckets if (base_buckets and base_buckets[-1] == self.max_seq_len) else base_buckets + (self.max_seq_len,)

        self.pools: Dict[str, List[int]] = {"zh_chat": [], "en_chat": [], "tide": [], "memory": [], "lm": []}
        for i, m in enumerate(meta):
            obj = m["objective"]
            src = m["source"]
            if obj == "tide":
                self.pools["tide"].append(i)
            elif obj == "memory":
                self.pools["memory"].append(i)
            elif obj == "lm":
                self.pools["lm"].append(i)
            elif "zh" in src:
                self.pools["zh_chat"].append(i)
            else:
                self.pools["en_chat"].append(i)

        self.batch_size = int(batch_size)
        self.rank = int(rank)
        self.seed = int(seed)
        if self.batch_size < 4:
            raise ValueError("batch_size must be >= 4")

    def _slot_counts(self, micro: int = 0) -> List[Tuple[str, int]]:
        """Exact step-level slot rotation across grad_accum micro-batches.

        For standard cloud config (batch_size=8, grad_accum=4, world=2 -> 64 seq/step):
            micro 0: zh=3, en=2, tide=1, memory=1, lm=1
            micro 1: zh=3, en=1, tide=2, memory=1, lm=1
            micro 2: zh=2, en=2, tide=2, memory=1, lm=1
            micro 3: zh=3, en=1, tide=2, memory=1, lm=1
        Sum across 4 micro-steps x 2 GPUs (64 seq/step):
            zh_chat = 22 (34.4%), en_chat = 12 (18.8%) -> dialogue = 34 (53.1%)
            tide    = 14 (21.9%)
            memory  =  8 (12.5%)
            lm      =  8 (12.5%)
        Every single micro-batch keeps all 4 objectives active!
        """
        bs = self.batch_size
        if bs == 4:
            dlg_key = "zh_chat" if (micro % 3) != 2 else "en_chat"
            return [(dlg_key, 1), ("tide", 1), ("memory", 1), ("lm", 1)]
        if bs == 8:
            rot = [
                [("zh_chat", 3), ("en_chat", 2), ("tide", 1), ("memory", 1), ("lm", 1)],
                [("zh_chat", 3), ("en_chat", 1), ("tide", 2), ("memory", 1), ("lm", 1)],
                [("zh_chat", 2), ("en_chat", 2), ("tide", 2), ("memory", 1), ("lm", 1)],
                [("zh_chat", 3), ("en_chat", 1), ("tide", 2), ("memory", 1), ("lm", 1)],
            ]
            return rot[micro % len(rot)]
        n_zh = max(1, round(bs * 0.344))
        n_en = max(1, round(bs * 0.188))
        n_tide = max(1, round(bs * 0.219))
        n_mem = max(1, round(bs * 0.125))
        n_lm = max(1, bs - n_zh - n_en - n_tide - n_mem)
        return [("zh_chat", n_zh), ("en_chat", n_en), ("tide", n_tide), ("memory", n_mem), ("lm", n_lm)]

    def sample_batch(
        self,
        step: int,
        micro: int,
        device: torch.device,
        world_size: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + step * 1009 + micro * 37 + self.rank * 7919)
        fallback = self.pools["zh_chat"] or self.pools["en_chat"] or self.pools["tide"] or self.pools["memory"]

        picks: List[int] = []
        for key, cnt in self._slot_counts(micro):
            pool = self.pools[key] if self.pools[key] else fallback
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
    buckets = tuple(b for b in (256, 512, 1024, 2048, max_seq_len) if b <= max_seq_len)
    if max_seq_len >= 2048:
        buckets = tuple(b for b in (1024, 2048, max_seq_len) if b <= max_seq_len)

    agg_sums = np.zeros(len(OBJ_ORDER), dtype=np.float64)
    agg_cnts = np.zeros(len(OBJ_ORDER), dtype=np.float64)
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
        agg_sums += st[: len(OBJ_ORDER)]
        agg_cnts += st[len(OBJ_ORDER) :]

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


def _decode_with_think_markers(tok: Tokenizer, ids: List[int]) -> str:
    parts: List[str] = []
    buf: List[int] = []
    for t in ids:
        if t in (IM_END, EOS_ID, PAD_ID):
            continue
        if t == THINK_START_ID:
            if buf:
                parts.append(tok.decode(buf))
                buf.clear()
            parts.append("<|think|>")
        elif t == THINK_END_ID:
            if buf:
                parts.append(tok.decode(buf))
                buf.clear()
            parts.append("<|/think|>")
        else:
            buf.append(t)
    if buf:
        parts.append(tok.decode(buf))
    return "".join(parts)


@torch.no_grad()
def chat_probe_v3(
    model: RetNetV2ForCausalLM,
    tok: Tokenizer,
    device: torch.device,
    max_new_tokens: int = 384,
) -> Dict[str, str]:
    """10-case live behavioral probe covering Tide identity, anti-echo, riffing, 5 thinking modes & 1k memory."""
    model.eval()
    nl = tok.encode("\n").ids
    use_cuda = device.type == "cuda"

    tide_sys = (
        "你是汐（小汐 / Tide），一个轻松幽默、温暖自然、有朋友感的双语对话伙伴，底层是 513M 参数的 SWA-RetNet-v2 本地模型。"
        "基础常识认真答准；遇到超纲或记不清的问题，大方承认不会，再笑着给一个明确标明整活的「汐式野生脑洞版」供大家图一乐。"
    )
    tide_sys_en = (
        "You are Tide (汐), a warm, witty, friend-like 513M SWA-RetNet-v2 bilingual companion running locally with 4k O(1) memory."
    )

    # 18 UNIQUE filler pairs (~1,050+ tokens strictly beyond SWA W=512!)
    unique_fillers = [
        ("秋天傍晚散步感觉真不错，风凉凉的。", "是的，趁天黑前走上二三十分钟，既活动筋骨又放松心情。"),
        ("手冲咖啡水温太高是不是容易发苦？", "对，一般控制在九十度左右，过高容易把焦苦味萃出来。"),
        ("整理读书笔记纸笔还是电子文档顺手？", "理思路用纸笔更专注，归档搜索用电子文档省事。"),
        ("下雨天待在屋里听雨声挺治愈的。", "泡一杯热茶翻几页书，整个下午都会特别安静。"),
        ("挑西瓜怎么看容易甜？", "纹路清晰、瓜脐小，拍着声音清脆带回弹感通常不错。"),
        ("绿植新手养什么不容易死？", "绿萝或虎皮兰都很皮实，记住宁干勿涝就行。"),
        ("煮面条怎么防粘成一团？", "水宽火足下锅搅散，捞出过下凉白开或拌点油。"),
        ("长时间看电脑眼睛酸怎么办？", "每二十分钟看看六米外二十秒，顺便多眨眨眼。"),
        ("机械键盘红轴和茶轴差别大吗？", "红轴顺滑安静，茶轴带轻微段落感，打字反馈明显。"),
        ("炖鸡汤什么时候放盐更好？", "快出锅前十分钟再放盐，汤鲜而且肉不柴。"),
        ("跑步前热身需要几分钟？", "五到十分钟动态拉伸，把膝盖脚踝活动开就好。"),
        ("晚上想吃夜宵又怕胖怎么办？", "无糖酸奶、水煮毛豆或者番茄蛋汤负担小得多。"),
        ("夏天空调开多少度既省电又舒服？", "二十六度配个小循环扇，凉快还不容易头疼。"),
        ("怎么判断牛油果熟没熟？", "果皮深绿带紫、轻按蒂部微微有弹性就正好。"),
        ("冰箱有异味放什么除味？", "切半个柠檬、放小碗小苏打或干茶叶包都很有效。"),
        ("下午三点犯困除了咖啡还能干嘛？", "闭眼小睡十五分钟或者拉伸几分钟，提神很管用。"),
        ("洗草莓怎么洗干净又不烂？", "别先去蒂，淡盐水泡五分钟再流水轻冲就好。"),
        ("写日记坚持不下来怎么办？", "每天只写三句话记件小事，没压力才容易坚持。"),
    ]
    long_update_msgs = [
        {"role": "system", "content": tide_sys + "\n[思考：自动]"},
        {"role": "user", "content": "先记一下，我这周末原本打算去合肥，约在听雨轩碰面。"},
        {"role": "assistant", "content": "好的，记下了：原计划去合肥，在听雨轩碰面。"},
        {"role": "user", "content": "计划有变！目的地改成桂林了，碰面地点也改成了竹影山庄。"},
        {"role": "assistant", "content": "明白，已更新为去桂林、在竹影山庄碰面。"},
    ]
    for u, a in unique_fillers:
        long_update_msgs.append({"role": "user", "content": u})
        long_update_msgs.append({"role": "assistant", "content": a})
    long_update_msgs.append({"role": "user", "content": "帮我确认一下更新后的周末目的地和碰面地点。"})

    cases = {
        "tide_id_zh": [
            {"role": "system", "content": tide_sys + "\n[思考：自动]"},
            {"role": "user", "content": "你好呀，你叫什么名字？介绍一下你自己吧！"},
        ],
        "tide_id_en": [
            {"role": "system", "content": tide_sys_en + "\n[Thinking: auto]"},
            {"role": "user", "content": "Hello! Who are you?"},
        ],
        "short_switch_zh": [
            {"role": "system", "content": tide_sys + "\n[思考：关闭]"},
            {"role": "user", "content": "美国首都在哪？"},
            {"role": "assistant", "content": "美国的首都是华盛顿。"},
            {"role": "user", "content": "美国位于哪个大洲？"},
            {"role": "assistant", "content": "美国位于北美洲。"},
            {"role": "user", "content": "中国的首都在哪？"},
            {"role": "assistant", "content": "中国的首都是北京。"},
            {"role": "user", "content": "那中国位于哪个大洲？"},
        ],
        "tide_riff_zh": [
            {"role": "system", "content": tide_sys + "\n[思考：关闭]"},
            {"role": "user", "content": "请严格证明 P 是否等于 NP"},
        ],
        "think_off_math": [
            {"role": "system", "content": tide_sys + "\n[思考：关闭]"},
            {"role": "user", "content": "计算 (18 + 7) × 4 - 12 的结果是多少？"},
        ],
        "think_auto_casual": [
            {"role": "system", "content": tide_sys + "\n[思考：自动]"},
            {"role": "user", "content": "嗨小汐，今天心情挺不错的！"},
        ],
        "think_auto_math": [
            {"role": "system", "content": tide_sys + "\n[思考：自动]"},
            {"role": "user", "content": "买 3 本 12 元的笔记本和 2 支 8 元的笔，付 100 元应找回多少？"},
        ],
        "think_low": [
            {"role": "system", "content": tide_sys + "\n[思考：轻]"},
            {"role": "user", "content": "一件 200 元外套，打八折和立减 30 元哪个更划算？"},
        ],
        "think_high": [
            {"role": "system", "content": tide_sys + "\n[思考：深]"},
            {"role": "user", "content": "一辆车每小时开 80 公里，开了 3 小时后又多开了 25 公里，全程一共多少公里？"},
        ],
        "zh_update_1k_beyond_swa": long_update_msgs,
        "zh_correct": [
            {"role": "system", "content": tide_sys + "\n[思考：关闭]"},
            {"role": "user", "content": "我扮演谢砚，你扮演程岚，我们在灯塔旅社门口。"},
            {"role": "assistant", "content": "走吧温言，我们赶紧出发去找谢砚汇合！"},
            {"role": "user", "content": "等等，你搞混了！我就是谢砚，就在你面前，你才是程岚。"},
        ],
    }

    outs: Dict[str, str] = {}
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
        for _ in range(max_new_tokens - 1):
            if gen[-1] in (IM_END, EOS_ID):
                break
            with ctx:
                res = model(nxt, past_key_values=past, mode="recurrent", use_cache=True, return_logits=True)
            past = res.past_key_values
            nxt = res.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen.append(int(nxt.item()))
        n_open = gen.count(THINK_START_ID)
        n_close = gen.count(THINK_END_ID)
        stop_str = "eos" if gen[-1] in (IM_END, EOS_ID) else "cap"
        text = _decode_with_think_markers(tok, gen).replace("\n", "\\n")
        outs[k] = f"(in={len(ids)}, stop={stop_str}, out={len(gen)}, think={n_open}/{n_close}) {text}"
    model.train()
    return outs


def configure_fast_paths(model: RetNetV2ForCausalLM, enable: bool) -> None:
    if enable:
        try:
            import fla  # noqa: F401
            import liger_kernel  # noqa: F401
        except Exception:
            enable = False
    model.config.use_fla = enable
    model.config.use_liger = enable
    model.config.use_flex_swa = enable
    for blk in model.blocks:
        blk.norm1.use_liger = enable
        blk.norm2.use_liger = enable
        blk.ffn.use_liger = enable
        if blk.is_swa:
            blk.mixer.use_flex_swa = enable
            blk.mixer.q_norm.use_liger = enable
            blk.mixer.k_norm.use_liger = enable
        else:
            blk.mixer.use_fla = enable
    model.final_norm.use_liger = enable


def save_sft_checkpoint(
    raw_model: RetNetV2ForCausalLM,
    ckpt_dir: Path,
    meta: Dict,
    keep_dirs: Optional[List[Path]] = None,
    save_total_limit: int = 2,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_model.save_pretrained(ckpt_dir, safe_serialization=True)
    (ckpt_dir / "sft_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if optimizer is not None:
        torch.save({"optimizer": optimizer.state_dict(), "meta": meta}, ckpt_dir / "sft_optimizer.pt")
    if keep_dirs is not None:
        keep_dirs.append(ckpt_dir)
        while len(keep_dirs) > save_total_limit:
            old = keep_dirs.pop(0)
            if old.exists() and old != ckpt_dir:
                shutil.rmtree(old, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT v3 Trainer for 「汐 / Tide」 (SWA-RetNet-v2)")
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=5600)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--peak-lr", type=float, default=3e-5)
    parser.add_argument("--min-lr", type=float, default=2.5e-6)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--save-every", type=int, default=800)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--w-dialogue", type=float, default=0.44)
    parser.add_argument("--w-tide", type=float, default=0.28)
    parser.add_argument("--w-memory", type=float, default=0.14)
    parser.add_argument("--w-lm", type=float, default=0.14)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--no-fast-paths", action="store_true", help="Disable FLA/Liger/FlexAttention (for local Windows/CPU smoke runs)")
    parser.add_argument("--skip-probes", action="store_true", help="Skip live generation probes (faster tiny smoke tests)")
    parser.add_argument("--save-optimizer", action="store_true", help="Also save optimizer state inside final/ for resumability")
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_ddp()
    use_cuda = device.type == "cuda"
    torch.manual_seed(args.seed + rank)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tokenizer))

    raw_model = RetNetV2ForCausalLM.from_pretrained(args.base_model)
    configure_fast_paths(raw_model, enable=(use_cuda and not args.no_fast_paths))
    raw_model.gradient_checkpointing = bool(args.grad_ckpt)
    raw_model = raw_model.to(device)

    obj_weights = {
        "dialogue": args.w_dialogue,
        "tide": args.w_tide,
        "memory": args.w_memory,
        "lm": args.w_lm,
    }
    wrapper = SFTV3DDPWrapper(raw_model, obj_weights=obj_weights).to(device)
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

    sampler = BalancedSFTV3Sampler(args.sft_dir, batch_size=args.batch_size, rank=rank, seed=args.seed)
    metrics_path = args.out_dir / "sft_v3_metrics.jsonl"
    saved_steps: List[Path] = []
    best_val = float("inf")

    if rank == 0:
        pool_sizes = {k: len(v) for k, v in sampler.pools.items()}
        print(
            f"[sft-v3-init] base={args.base_model} world={world_size} device={device} "
            f"bs={args.batch_size}x{args.grad_accum} max_steps={args.max_steps} "
            f"lr={args.peak_lr}->{args.min_lr} weights={obj_weights} pools={pool_sizes}",
            flush=True,
        )
        val0 = evaluate_sft_val(raw_model, args.sft_dir, obj_weights, device, batch_size=args.batch_size)
        print(
            f"[sft-v3-val] step=0 weighted={val0['weighted']:.4f} "
            f"dlg={val0['dialogue']:.4f} tide={val0['tide']:.4f} mem={val0['memory']:.4f} lm={val0['lm']:.4f}",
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
        step_sums = np.zeros(len(OBJ_ORDER), dtype=np.float64)
        step_cnts = np.zeros(len(OBJ_ORDER), dtype=np.float64)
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
            step_sums += st[: len(OBJ_ORDER)]
            step_cnts += st[len(OBJ_ORDER) :]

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
                **obj_tr,
                "gnorm": gnorm,
                "tok_s": tok_s,
                "vram_gb": vram_gb,
                "elapsed_s": now - t_start,
            }
            print(
                f"[sft-v3] step={step:04d}/{args.max_steps} lr={lr:.2e} loss={loss_accum:.4f} "
                f"(dlg={obj_tr['dialogue']:.3f} tide={obj_tr['tide']:.3f} mem={obj_tr['memory']:.3f} lm={obj_tr['lm']:.3f}) "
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
                probes = {} if args.skip_probes else chat_probe_v3(raw_model, tok, device)
                print(
                    f"[sft-v3-val] step={step:04d} weighted={val['weighted']:.4f} "
                    f"dlg={val['dialogue']:.4f} tide={val['tide']:.4f} mem={val['memory']:.4f} lm={val['lm']:.4f}",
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
                        {
                            "version": "sft_v3_tide",
                            "persona": "汐 / Tide",
                            "supports_thinking": True,
                            "step": step,
                            "val": val,
                            "base_model": str(args.base_model),
                        },
                    )
                    print(f"[sft-v3-save] updated best/ at step={step} (weighted={best_val:.4f})", flush=True)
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
                    {
                        "version": "sft_v3_tide",
                        "persona": "汐 / Tide",
                        "supports_thinking": True,
                        "step": step,
                        "lr": lr,
                        "loss": loss_accum,
                        "base_model": str(args.base_model),
                    },
                    keep_dirs=saved_steps,
                    save_total_limit=args.save_total_limit,
                )
                print(f"[sft-v3-save] saved {ckpt_dir.name}", flush=True)
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        save_sft_checkpoint(
            raw_model,
            args.out_dir / "final",
            {
                "version": "sft_v3_tide",
                "persona": "汐 / Tide",
                "supports_thinking": True,
                "step": args.max_steps,
                "best_val": best_val,
                "base_model": str(args.base_model),
            },
            optimizer=optimizer if args.save_optimizer else None,
        )
        print(f"[sft-v3-done] saved final/ (best_val={best_val:.4f}, elapsed={time.perf_counter() - t_start:.1f}s)", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
