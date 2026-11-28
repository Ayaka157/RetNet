"""Bounded, single-device rehearsal against real RetNet checkpoints.

Parity is measured with dropout disabled. BF16 differences are reported, not
silently accepted as equivalent to FP32. This does not certify another Torch
version, distributed execution, a dataset, or a model's conversational ability.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from retnet_hf import RetNetForCausalLM


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def compare(actual, reference):
    a, r = actual.float(), reference.float()
    delta = a - r
    return {
        "max_abs": delta.abs().max().item(),
        "rms": delta.square().mean().sqrt().item(),
        "relative_l2": (delta.norm() / r.norm().clamp_min(1e-20)).item(),
        "top1_agreement": (a.argmax(-1) == r.argmax(-1)).float().mean().item(),
        "fp32_allclose_atol1e_minus3_rtol1e_minus4": torch.allclose(a, r, atol=1e-3, rtol=1e-4),
    }


def compare_states(actual, reference):
    return {
        "dtypes": sorted({str(x.dtype) for x in actual}),
        "max_abs": max((a.float() - r.float()).abs().max().item()
                       for a, r in zip(actual, reference)),
        "max_relative_l2": max(((a.float() - r.float()).norm() /
                                r.float().norm().clamp_min(1e-20)).item()
                               for a, r in zip(actual, reference)),
    }


def parity(model, ids, chunk_size):
    result = {"sequence_length": ids.shape[1], "chunk_size": chunk_size}
    with torch.inference_mode():
        chunk, cs = model._forward_hidden(ids, mode="chunkwise", return_state=True,
                                         chunk_size=chunk_size)
        recurrent, rs = model._forward_hidden(ids, mode="recurrent", return_state=True)
        result["chunkwise_vs_recurrent_fp32"] = compare(chunk, recurrent)
        result["chunkwise_vs_recurrent_states_fp32"] = compare_states(cs, rs)
        # Real serving shape: unaligned prefill, then one-token calls with a
        # carried state and the original absolute offsets. Teacher-forced tokens
        # keep both paths on exactly the same input sequence.
        split = ids.shape[1] - min(8, ids.shape[1] - 1)
        _, states = model._forward_hidden(ids[:, :split], mode="chunkwise",
                                          return_state=True, chunk_size=chunk_size)
        tail = []
        for offset in range(split, ids.shape[1]):
            logits, states = model._forward_hidden(ids[:, offset:offset + 1],
                                                   mode="recurrent", states=states,
                                                   offset=offset, return_state=True)
            tail.append(logits)
        result["prefill_recurrent_tail_vs_full_fp32"] = compare(
            torch.cat(tail, dim=1), chunk[:, split:])
        result["prefill_recurrent_states_fp32"] = compare_states(states, cs)
        with torch.autocast(ids.device.type, dtype=torch.bfloat16):
            amp, amp_states = model._forward_hidden(ids, mode="chunkwise",
                                                    return_state=True,
                                                    chunk_size=chunk_size)
        result["bf16_chunkwise_vs_fp32"] = compare(amp, chunk)
        result["bf16_states_vs_fp32"] = compare_states(amp_states, cs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", required=True, choices=["cuda", "cpu"])
    parser.add_argument("--memory-fraction", type=float, default=0.70)
    parser.add_argument("--row", type=int, default=193)
    parser.add_argument("--length", type=int, default=259)
    parser.add_argument("--chunk-size", type=int, default=128)
    args = parser.parse_args()
    if any(os.environ.get(x) for x in ("RETNET_FUSED_CE", "RETNET_ALLOW_FUSED_CE")):
        parser.error("both fused CE switches must be unset")
    if not 0 < args.memory_fraction < 1:
        parser.error("memory fraction must leave room for other applications")
    output = Path(args.output)
    if output.exists():
        parser.error("output exists; choose a new evidence filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(20261115)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        torch.cuda.reset_peak_memory_stats()
    data = np.load(Path(args.data) / "train.ids.npy", mmap_mode="r")
    if not 1 < args.length < data.shape[1]:
        parser.error("length must fit an existing row and exceed one token")
    ids = torch.tensor(np.asarray(data[args.row, :args.length], dtype=np.int64),
                       device=args.device).unsqueeze(0)
    started = time.monotonic()
    report = {
        "scope": "real-model single-device numerical rehearsal; no ability claim",
        "torch": torch.__version__, "python": sys.version,
        "transformers": importlib.metadata.version("transformers"),
        "model": str(Path(args.model).resolve()),
        "model_sha256": sha256(Path(args.model) / "model.safetensors"),
        "data_row": args.row, "input_ids": ids.cpu().tolist(),
        "device": args.device, "memory_fraction": args.memory_fraction,
        "dropout_enabled": False, "tf32": False,
        "fp32_tolerances": {"atol": 1e-3, "rtol": 1e-4},
        "bf16_tolerance": None,
    }
    model = RetNetForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model = model.to(args.device).eval()
    print(json.dumps({"stage": "loaded", "parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    report["parity"] = parity(model, ids, args.chunk_size)
    if args.device == "cuda":
        torch.cuda.synchronize()
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    report["elapsed_seconds"] = time.monotonic() - started
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["parity"]), flush=True)
    print(json.dumps({"output": str(output), "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
