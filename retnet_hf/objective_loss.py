"""Opt-in, independently token-normalized dialogue/memory/LM cross entropy.

Labels and codes are already aligned with logits (no internal causal shift).
The default process group is used when distributed is initialized. All ranks
must call this function in the same order, including ranks with zero targets.
Normalization is per forward/microbatch, not across gradient accumulation.
"""
from collections.abc import Mapping
import math
from numbers import Real

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


_OBJECTIVES = (("dialogue", 1), ("memory", 4), ("lm", 3))
_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def validate_objective_weights(objective_weights):
    """Return a JSON-safe copy; require all three explicit, finite coefficients."""
    if not isinstance(objective_weights, Mapping):
        raise TypeError("objective_weights must be a mapping with dialogue, memory, lm")
    if set(objective_weights) != {name for name, _ in _OBJECTIVES}:
        raise ValueError("objective_weights must contain exactly dialogue, memory, lm")
    result = {}
    for name, _ in _OBJECTIVES:
        value = objective_weights[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"objective weight {name} must be a real number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"objective weight {name} must be finite and nonnegative")
        result[name] = float(value)
    return result


def _chunk_sums(logits, labels, masks):
    # Checkpointed during training: do not retain every chunk's full-vocabulary
    # fp32 log-softmax activation until backward. The existing logits remain.
    ce = F.cross_entropy(logits.float(), labels, reduction="none")
    return (ce.unsqueeze(-1) * masks).sum(dim=0)


@torch.compiler.disable
def objective_normalized_ce(logits, labels, wcodes, objective_weights, *, chunk_tokens=1024):
    """Sum explicit coefficients times each objective's global token mean.

    Codes 1/4/3 select dialogue/memory/LM; 0/2 are ignored. Labels -100
    are excluded from both counts and sums. Globally absent objectives contribute
    zero, without redistributing coefficients. fp16/bf16 inputs accumulate in
    fp32 and gradients flow back in the input dtype.

    DDP averages gradients, so the differentiable local sum is multiplied by
    world size; detached global sums make the returned value identical on all
    ranks. This assumes ordinary DDP gradient averaging on the default group;
    custom reduction hooks, subgroups and uneven-input DDP join are unsupported.

    This eager island intentionally breaks torch.compile graphs: validation and
    distributed collectives stay outside Dynamo. Use fullgraph=False. GPU/NCCL
    and compiled-model performance must be measured in the real P0 probe.
    """
    weights = validate_objective_weights(objective_weights)
    if isinstance(chunk_tokens, bool) or not isinstance(chunk_tokens, int) or chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be a positive integer")
    if not isinstance(logits, torch.Tensor) or logits.ndim < 2 or logits.shape[-1] == 0 or not logits.is_floating_point():
        raise ValueError("logits must be floating point with a nonempty vocabulary dimension")
    for name, tensor in (("labels", labels), ("wcodes", wcodes)):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype not in _INTEGER_DTYPES:
            raise TypeError(f"{name} must be an integer tensor")
        if tensor.shape != logits.shape[:-1] or tensor.device != logits.device:
            raise ValueError(f"{name} must match logits token shape and device")
    if ((wcodes < 0) | (wcodes > 4)).any().item():
        raise ValueError("unexpected wcode: allowed codes are 0, 1, 2, 3, 4")

    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_labels = labels.reshape(-1).long()
    flat_codes = wcodes.reshape(-1)
    masks = torch.stack([(flat_codes == code) & (flat_labels != -100)
                         for _, code in _OBJECTIVES], dim=-1)
    supervised = masks.any(dim=-1)
    if (supervised & ((flat_labels < 0) | (flat_labels >= logits.shape[-1]))).any().item():
        raise ValueError("supervised labels must be valid vocabulary ids or -100")
    safe_labels = flat_labels.masked_fill(~supervised, -100)
    counts = masks.sum(dim=0)
    # Empty and all-ignored batches still have a differentiable zero.
    sums = flat_logits[:0].float().sum().expand(3)
    for start in range(0, flat_labels.numel(), chunk_tokens):
        end = start + chunk_tokens
        args = (flat_logits[start:end], safe_labels[start:end], masks[start:end])
        if torch.is_grad_enabled() and logits.requires_grad:
            chunk_sum = checkpoint(_chunk_sums, *args, use_reentrant=False)
        else:
            chunk_sum = _chunk_sums(*args)
        sums = sums + chunk_sum

    coefficients = sums.new_tensor([weights[name] for name, _ in _OBJECTIVES])
    if dist.is_available() and dist.is_initialized():
        global_counts = counts.clone()
        global_sums = sums.detach().clone()
        dist.all_reduce(global_counts)
        dist.all_reduce(global_sums)
        scale = coefficients / global_counts.clamp_min(1)
        local_loss = (sums * scale).sum() * dist.get_world_size()
        global_loss = (global_sums * scale).sum()
        return global_loss + (local_loss - local_loss.detach())
    return (sums * coefficients / counts.clamp_min(1)).sum()
