"""Gate 0 local RTX 3070 architecture ablation:
Compare Vanilla RetNet vs GLA-S vs RetNet-Delta vs SWA-RetNet under identical
parameter count (~7M), training steps, optimizer, and data on two surgical tasks
mirroring the exact failure modes measured on v21:

1. Overwrite-MQAR (Multi-Query Associative Recall with Fact Updates):
   Keys are bound to values, some keys are LATER OVERWRITTEN with new values,
   followed by distractors exceeding the local SWA window, then queried.
   Tests erase-and-overwrite memory beyond the local window.

2. Condition-to-Choice Selection (mirroring the Chinese CrossWOZ catalog failure):
   An early user condition (later updated) is followed by distractors exceeding
   the SWA window, then two candidate entries with attributes at the end. The
   model must recall the latest condition AND compare it against both candidates
   to emit the matching option name.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from retnet_hf.modeling_retnet import RetNetForCausalLM, RetNetHFConfig
from retnet_hf.modeling_retnet_v2 import RetNetV2Config, RetNetV2ForCausalLM


# Token layout (vocab = 256):
# 0: PAD, 1: BOS, 2: SEP, 3: QUERY, 4: UPDATE, 5: CAND_START, 6: CHOICE_QUERY
# 16..47:  32 keys / attributes
# 48..111: 64 values / item names
# 112..255: 144 distractor noise tokens
PAD_ID = 0
BOS_ID = 1
SEP_ID = 2
QUERY_ID = 3
UPDATE_ID = 4
CAND_ID = 5
CHOICE_Q_ID = 6
KEY_START, NUM_KEYS = 16, 24
VAL_START, NUM_VALS = 48, 48
NOISE_START, NUM_NOISE = 112, 128
VOCAB_SIZE = 256


def generate_overwrite_mqar_batch(
    batch_size: int,
    seq_len: int,
    n_pairs: int,
    n_updates: int,
    n_queries: int,
    device: torch.device,
    rng: torch.Generator,
):
    """Build Overwrite-MQAR sequences where updated facts sit far before queries."""
    ids = torch.full((batch_size, seq_len), PAD_ID, dtype=torch.long)
    labels = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    update_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)

    for b in range(batch_size):
        keys = torch.randperm(NUM_KEYS, generator=rng)[:n_pairs] + KEY_START
        vals_init = torch.randperm(NUM_VALS, generator=rng)[:n_pairs] + VAL_START
        # Sample distinct updated values for the first n_updates keys
        vals_new = (vals_init[:n_updates] - VAL_START + torch.randint(1, NUM_VALS, (n_updates,), generator=rng)) % NUM_VALS + VAL_START

        seq = [BOS_ID]
        truth = {}
        for i in range(n_pairs):
            k = int(keys[i])
            v = int(vals_init[i])
            seq.extend([k, v])
            truth[k] = v
            # Interleave short noise
            n_pad = int(torch.randint(2, 6, (1,), generator=rng))
            seq.extend((torch.randint(0, NUM_NOISE, (n_pad,), generator=rng) + NOISE_START).tolist())

        # Overwrite n_updates keys
        updated_keys = set()
        for i in range(n_updates):
            k = int(keys[i])
            v = int(vals_new[i])
            seq.extend([UPDATE_ID, k, v])
            truth[k] = v
            updated_keys.add(k)
            n_pad = int(torch.randint(2, 5, (1,), generator=rng))
            seq.extend((torch.randint(0, NUM_NOISE, (n_pad,), generator=rng) + NOISE_START).tolist())

        # Fill middle with long distractors so evidence sits > SWA window before queries
        query_block_len = 1 + n_queries * 3
        distractor_len = max(0, seq_len - len(seq) - query_block_len)
        seq.extend((torch.randint(0, NUM_NOISE, (distractor_len,), generator=rng) + NOISE_START).tolist())
        seq.append(SEP_ID)

        # Query n_queries keys (include all updated keys + some non-updated keys)
        q_order = list(range(n_updates)) + torch.randperm(n_pairs - n_updates, generator=rng)[: max(0, n_queries - n_updates)].add(n_updates).tolist()
        perm = torch.randperm(len(q_order), generator=rng).tolist()
        q_indices = [q_order[p] for p in perm[:n_queries]]

        row_lbl = [-100] * len(seq)
        row_upd = [False] * len(seq)
        for qi in q_indices:
            k = int(keys[qi])
            v = truth[k]
            seq.extend([QUERY_ID, k, v])
            row_lbl.extend([-100, -100, v])
            row_upd.extend([False, False, k in updated_keys])

        seq = seq[:seq_len]
        row_lbl = row_lbl[:seq_len]
        row_upd = row_upd[:seq_len]
        ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        labels[b, : len(row_lbl)] = torch.tensor(row_lbl, dtype=torch.long)
        update_mask[b, : len(row_upd)] = torch.tensor(row_upd, dtype=torch.bool)

    return ids.to(device), labels.to(device), update_mask.to(device)


def generate_condition_choice_batch(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    rng: torch.Generator,
):
    """Build counterfactual paired Condition-to-Choice sequences.

    Each pair shares the same distractors and same 2 candidate entries at the end,
    but switches the updated condition far earlier in the sequence (distance > SWA window),
    so the correct candidate name flips cleanly between the two items.
    """
    assert batch_size % 2 == 0
    ids = torch.full((batch_size, seq_len), PAD_ID, dtype=torch.long)
    labels = torch.full((batch_size, seq_len), -100, dtype=torch.long)

    for p in range(batch_size // 2):
        # Two attributes (c1, c2) and two candidate names (n1, n2)
        attrs = (torch.randperm(NUM_KEYS, generator=rng)[:3] + KEY_START).tolist()
        names = (torch.randperm(NUM_VALS, generator=rng)[:2] + VAL_START).tolist()
        init_attr, attr_a, attr_b = attrs[0], attrs[1], attrs[2]
        name_a, name_b = names[0], names[1]

        # Shared distractor blocks
        d1 = (torch.randint(0, NUM_NOISE, (16,), generator=rng) + NOISE_START).tolist()
        # Tail: [CAND_ID, name_1, attr_1, CAND_ID, name_2, attr_2, CHOICE_Q_ID, answer_name]
        flip_order = bool(torch.randint(0, 2, (1,), generator=rng).item())
        if flip_order:
            cand_tail = [CAND_ID, name_b, attr_b, CAND_ID, name_a, attr_a, CHOICE_Q_ID]
        else:
            cand_tail = [CAND_ID, name_a, attr_a, CAND_ID, name_b, attr_b, CHOICE_Q_ID]

        d2_len = seq_len - (1 + 2 + len(d1) + 2 + len(cand_tail) + 1)
        d2 = (torch.randint(0, NUM_NOISE, (d2_len,), generator=rng) + NOISE_START).tolist()

        for arm, (cond_final, ans_name) in enumerate([(attr_a, name_a), (attr_b, name_b)]):
            b = 2 * p + arm
            seq = [BOS_ID, QUERY_ID, init_attr] + d1 + [UPDATE_ID, cond_final] + d2 + cand_tail + [ans_name]
            ids[b] = torch.tensor(seq[:seq_len], dtype=torch.long)
            labels[b, seq_len - 1] = ans_name

    return ids.to(device), labels.to(device)


def build_model(arch: str, device: torch.device) -> nn.Module:
    if arch == "retnet_vanilla":
        cfg = RetNetHFConfig(
            vocab_size=VOCAB_SIZE,
            d_model=256,
            num_layers=8,
            num_heads=4,
            value_dim=256,
            ffn_dim=640,
            dropout=0.0,
            use_gla=False,
            use_swiglu=False,
        )
        m = RetNetForCausalLM(cfg)
    elif arch == "gla_s":
        cfg = RetNetHFConfig(
            vocab_size=VOCAB_SIZE,
            d_model=256,
            num_layers=8,
            num_heads=4,
            value_dim=256,
            ffn_dim=640,
            dropout=0.0,
            use_gla=True,
            gla_rank=8,
            gla_groups=1,
            gla_layers=list(range(8)),
            use_swiglu=False,
        )
        m = RetNetForCausalLM(cfg)
    elif arch == "retnet_delta":
        cfg = RetNetV2Config(
            vocab_size=VOCAB_SIZE,
            d_model=256,
            num_layers=8,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
            value_head_dim=64,
            ffn_dim=640,
            swa_layers=[],
            swa_window=64,
            conv_kernel=4,
            chunk_size=32,
            dropout=0.0,
        )
        m = RetNetV2ForCausalLM(cfg)
    elif arch == "swa_retnet":
        cfg = RetNetV2Config(
            vocab_size=VOCAB_SIZE,
            d_model=256,
            num_layers=8,
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
            value_head_dim=64,
            ffn_dim=640,
            swa_layers=[3, 7],  # 25% SWA (W=64 << 256 seq_len), 75% Delta-Retention
            swa_window=64,
            conv_kernel=4,
            chunk_size=32,
            dropout=0.0,
        )
        m = RetNetV2ForCausalLM(cfg)
    else:
        raise ValueError(arch)
    return m.to(device)


def forward_logits(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    if isinstance(model, RetNetV2ForCausalLM):
        return model(ids, mode="chunkwise").logits
    return model(ids, mode="chunkwise").logits


def eval_model(model: nn.Module, device: torch.device, seq_len: int):
    model.eval()
    rng = torch.Generator().manual_seed(99999)
    mqar_all_ok = mqar_all_tot = 0
    mqar_upd_ok = mqar_upd_tot = 0
    cc_ok = cc_tot = cc_pair_ok = cc_pair_tot = 0

    with torch.no_grad():
        for _ in range(16):
            ids, labels, upd_mask = generate_overwrite_mqar_batch(32, seq_len, 8, 4, 6, device, rng)
            logits = forward_logits(model, ids)
            preds = logits[:, :-1, :].argmax(dim=-1)
            tgt = labels[:, 1:]
            valid = tgt != -100
            upd = upd_mask[:, 1:] & valid
            mqar_all_ok += int((preds[valid] == tgt[valid]).sum().item())
            mqar_all_tot += int(valid.sum().item())
            mqar_upd_ok += int((preds[upd] == tgt[upd]).sum().item())
            mqar_upd_tot += int(upd.sum().item())

        for _ in range(16):
            ids, labels = generate_condition_choice_batch(32, seq_len, device, rng)
            logits = forward_logits(model, ids)
            preds = logits[:, -2, :].argmax(dim=-1)
            tgt = labels[:, -1]
            hit = (preds == tgt).view(-1, 2)
            cc_ok += int(hit.sum().item())
            cc_tot += int(hit.numel())
            cc_pair_ok += int(hit.all(dim=-1).sum().item())
            cc_pair_tot += int(hit.shape[0])

    model.train()
    return {
        "mqar_acc": mqar_all_ok / max(1, mqar_all_tot),
        "mqar_overwrite_acc": mqar_upd_ok / max(1, mqar_upd_tot),
        "cond_choice_acc": cc_ok / max(1, cc_tot),
        "cond_choice_pair_acc": cc_pair_ok / max(1, cc_pair_tot),
    }


def run_ablation(steps: int, batch_size: int, seq_len: int, lr: float, out_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archs = ["retnet_vanilla", "gla_s", "retnet_delta", "swa_retnet"]
    results = {}

    for arch in archs:
        torch.manual_seed(20261127)
        model = build_model(arch, device)
        n_params = sum(p.numel() for p in set(model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        rng = torch.Generator().manual_seed(20261127)

        t0 = time.perf_counter()
        model.train()
        losses = []
        for step in range(1, steps + 1):
            # Cosine LR with 10% warmup
            warmup = max(1, steps // 10)
            if step <= warmup:
                cur_lr = lr * step / warmup
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            # Alternate / mix both tasks every step (half batch each)
            b_half = batch_size // 2
            ids1, lbl1, _ = generate_overwrite_mqar_batch(b_half, seq_len, 8, 4, 6, device, rng)
            ids2, lbl2 = generate_condition_choice_batch(b_half, seq_len, device, rng)
            ids = torch.cat([ids1, ids2], dim=0)
            lbl = torch.cat([lbl1, lbl2], dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = forward_logits(model, ids)
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, VOCAB_SIZE).float(),
                    lbl[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))

        elapsed = time.perf_counter() - t0
        metrics = eval_model(model, device, seq_len)
        results[arch] = {
            "params": n_params,
            "train_seconds": round(elapsed, 2),
            "final_loss_avg20": round(sum(losses[-20:]) / len(losses[-20:]), 4),
            **{k: round(v, 4) for k, v in metrics.items()},
        }
        print(
            f"[{arch:14s}] params={n_params/1e6:.2f}M time={elapsed:.1f}s "
            f"loss={results[arch]['final_loss_avg20']:.4f} "
            f"MQAR={metrics['mqar_acc']:.3f} Overwrite={metrics['mqar_overwrite_acc']:.3f} "
            f"CondChoice={metrics['cond_choice_acc']:.3f} Pair={metrics['cond_choice_pair_acc']:.3f}",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--out", type=Path, default=Path("logs/retnet_v2/gate0_ablation.json"))
    args = parser.parse_args()
    run_ablation(args.steps, args.batch_size, args.seq_len, args.lr, args.out)
