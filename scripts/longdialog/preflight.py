"""Two bounded CUDA numerical gates, not a training/benchmark launcher.

Run only after the external budget/hard-stop guard is active:
  RETNET_FAST_CHUNKWISE=1 torchrun --standalone --nproc_per_node=2 \
    -m scripts.longdialog.preflight --device cuda --model LOCAL_CHECKPOINT \
    --output NEW_REPORT.json

Both fused-CE switches must be absent. Rank 0 owns NEW_REPORT.json; rank 1
owns NEW_REPORT.rank1.json. Reports are exclusively created, never overwritten.
The target checkpoint is hashed for identity, not loaded into either tiny gate.
There is no CPU fallback and no claim of full-checkpoint or 8k qualification.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
import traceback

import torch
import torch.distributed as dist
import torch.nn.functional as F


WEIGHTS = {"dialogue": .5, "memory": .3, "lm": .2}
OBJECTIVES = (("dialogue", 1), ("memory", 4), ("lm", 3))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--model", type=Path, required=True, help="local real checkpoint; identity only, no full-model forward")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=["both", "on", "off"], default="both")
    parser.add_argument("--timeout-seconds", type=int, default=300, help="process-group timeout; external wall-clock hard stop still required")
    args = parser.parse_args(argv)
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    return args


def validate_launch(environ):
    try:
        rank, local_rank, world, local_world = [int(environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")]
    except (KeyError, ValueError) as error:
        raise ValueError("launch with single-node torchrun --nproc_per_node=2") from error
    if world != 2 or local_world != 2 or rank not in (0, 1) or local_rank != rank:
        raise ValueError("exactly two local CUDA ranks are required")
    if environ.get("RETNET_FAST_CHUNKWISE") != "1":
        raise ValueError("RETNET_FAST_CHUNKWISE=1 is required for this training-path probe")
    if "RETNET_FUSED_CE" in environ or "RETNET_ALLOW_FUSED_CE" in environ:
        raise ValueError("both fused-CE switches must be unset")
    return rank, local_rank


def validate_cuda(available, device_count, bf16_supported):
    if not available or device_count < 2 or not bf16_supported:
        raise RuntimeError("two visible CUDA GPUs with bf16 support are required; no CPU fallback")


def validate_schedules(schedules):
    if len(schedules) != 2 or not schedules[0] or schedules[0] != schedules[1]:
        raise ValueError(f"rank schedules disagree before collective execution: {schedules}")


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def checkpoint_manifest(path):
    path = Path(path).resolve(strict=True)
    config = path / "config.json"
    metadata = json.loads(config.read_text(encoding="utf-8"))
    if metadata.get("model_type") != "retnet_hf":
        raise ValueError("--model must identify a local retnet_hf checkpoint")
    weights = sorted(set(path.glob("*.safetensors")) | set(path.glob("pytorch_model*.bin")))
    if not weights or any(p.stat().st_size == 0 for p in weights):
        raise ValueError("checkpoint requires nonempty safetensors or pytorch_model weights")
    indexes = sorted(path.glob("*.index.json"))
    for index in indexes:
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid checkpoint weight index: {index.name}")
        for shard in weight_map.values():
            if not isinstance(shard, str):
                raise ValueError(f"invalid shard name in {index.name}")
            target = (path / shard).resolve()
            if not target.is_relative_to(path) or not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f"missing, empty or external checkpoint shard: {shard}")
            if target not in weights:
                weights.append(target)
    files = [config, *weights, *indexes]
    return {"path": str(path), "loaded_for_forward": False,
            "verification": "file identity only; tensor contents are not deserialized",
            "files": {p.relative_to(path).as_posix(): _hash_file(p) for p in files}}


def objective_cases():
    definitions = [
        ("unequal", ([1, 2, 3], [1, 1, 4, 4, 4, 3, 0])),
        ("empty_local", ([0, 2, 0], [1, 4, 3, 3])),
        ("global_absent", ([1, 2], [1, 4, 4])),
        ("globally_empty", ([0, 2], [2, 0, 0])),
    ]
    cases = []
    for name, ranks in definitions:
        rows = []
        for rank, codes in enumerate(ranks):
            rows.append({"codes": codes, "labels": [(t + rank) % 3 for t in range(len(codes))],
                         # Exactly representable fp32/bf16 logits, independent of rank reductions.
                         "offsets": [[.25 * ((t + rank) % 3), -.25, .5] for t in range(len(codes))]})
        cases.append({"name": name, "ranks": rows})
    return cases


def reference_objective(logits, labels, codes):
    """Independent single-process fp64 math; no production loss or collectives.

    Returns the global loss and gradient of a shared additive vocabulary bias.
    """
    values = logits.detach().cpu().double().requires_grad_()
    labels = torch.tensor(labels, dtype=torch.long)
    codes = torch.tensor(codes, dtype=torch.long)
    losses = -F.log_softmax(values, dim=-1)[torch.arange(len(labels)), labels]
    total = values.sum() * 0
    for name, code in OBJECTIVES:
        selected = losses[codes == code]
        if selected.numel():
            total = total + WEIGHTS[name] * selected.mean()
    gradient = torch.autograd.grad(total, values)[0].sum(dim=0)
    return total.item(), gradient


def assert_numerics(actual, expected, *, atol, rtol):
    actual, expected = torch.as_tensor(actual).double(), torch.as_tensor(expected).double()
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise AssertionError("nonfinite numerical result")
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def _gather(value):
    values = [None, None]
    dist.all_gather_object(values, value)
    return values


def run_objective_gate(rank, device, progress):
    from retnet_hf.objective_loss import objective_normalized_ce

    class SharedBias(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(3, device=device))

        def forward(self, offsets, dtype):
            return (offsets + self.bias).to(dtype)

    cases = objective_cases()
    schedule = [f"{dtype}/{case['name']}" for dtype in ("float32", "bfloat16") for case in cases]
    validate_schedules(_gather(schedule))
    model = torch.nn.parallel.DistributedDataParallel(SharedBias(), device_ids=[device.index])
    records = []
    step = 0
    for dtype in (torch.float32, torch.bfloat16):
        for case in cases:
            # Same plan length and current index are checked before each loss's
            # two collectives. Empty-local ranks still execute every backward.
            validate_schedules(_gather([step, len(schedule), str(dtype), case["name"]]))
            row = case["ranks"][rank]
            model.zero_grad(set_to_none=True)
            offsets = torch.tensor(row["offsets"], device=device)
            logits = model(offsets, dtype)
            loss = objective_normalized_ce(logits, torch.tensor(row["labels"], device=device),
                                           torch.tensor(row["codes"], device=device), WEIGHTS, chunk_tokens=2)
            loss.backward()
            results = _gather({"rank": rank, "loss": loss.item(), "gradient": model.module.bias.grad.detach().cpu().tolist()})
            all_rows = case["ranks"]
            ref_loss, ref_gradient = reference_objective(
                torch.tensor([x for r in all_rows for x in r["offsets"]]).to(dtype),
                [x for r in all_rows for x in r["labels"]], [x for r in all_rows for x in r["codes"]])
            grad_atol, grad_rtol = ((2e-6, 2e-5) if dtype == torch.float32 else (2e-3, 1e-2))
            for result in results:
                assert_numerics(result["loss"], ref_loss, atol=2e-6, rtol=2e-6)
                assert_numerics(result["gradient"], ref_gradient, atol=grad_atol, rtol=grad_rtol)
            records.append({"case": case["name"], "dtype": str(dtype), "ranks": results,
                            "reference_loss": ref_loss, "reference_gradient": ref_gradient.tolist(),
                            "gradient_atol": grad_atol, "gradient_rtol": grad_rtol,
                            "loss_atol": 2e-6, "loss_rtol": 2e-6,
                            "global_counts": {name: sum(r["codes"].count(code) for r in all_rows) for name, code in OBJECTIVES}})
            progress(records)
            step += 1
    validate_schedules(_gather([step, len(schedule)]))
    return {"status": "passed", "steps_per_rank": step, "cases": records,
            "reference": "independent fp64 CPU log-softmax and global bias gradient; no production helper"}


def _gate_amp_probe(gate, device):
    x = torch.randn(2, 7, gate.d_model, device=device, dtype=torch.bfloat16)
    parameters = tuple(gate.parameters())
    with torch.autocast("cuda", enabled=False):
        expected = F.linear(F.linear(x.float(), gate.w1.weight), gate.w2.weight, gate.w2.bias).clamp(max=0)
    expected_gradients = torch.autograd.grad(expected.square().mean(), parameters)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = gate(x)
    if actual.dtype != torch.float32 or any(p.dtype != torch.float32 for p in parameters):
        raise AssertionError("HeadGate parameters and outputs must remain fp32 under CUDA autocast")
    gradients = torch.autograd.grad(actual.square().mean(), parameters)
    assert_numerics(actual, expected, atol=1e-6, rtol=1e-5)
    for actual_gradient, reference_gradient in zip(gradients, expected_gradients):
        assert_numerics(actual_gradient, reference_gradient, atol=1e-6, rtol=1e-5)
    return {"output_dtype": str(actual.dtype), "parameter_dtypes": [str(p.dtype) for p in parameters],
            "max_value_error": (actual - expected).abs().max().item(),
            "max_gradient_error": max((a-b).abs().max().item() for a,b in zip(gradients, expected_gradients)),
            "reference": "explicit fp32 F.linear outside autocast"}


def run_compile_gate(device, checkpoint_mode, progress):
    from retnet_hf.modeling_retnet import RetNetHFConfig, RetNetForCausalLM, FAST_CHUNKWISE
    from torch._dynamo.backends.registry import lookup_backend
    if not FAST_CHUNKWISE or dist.is_initialized():
        raise RuntimeError("compile gate requires FAST_CHUNKWISE and a destroyed distributed group")
    records = []
    checkpoint_modes = [False, True] if checkpoint_mode == "both" else [checkpoint_mode == "on"]
    for checkpointing in checkpoint_modes:
        torch.manual_seed(721)
        config = RetNetHFConfig(vocab_size=64, d_model=32, num_heads=2, num_layers=1,
                               dropout=0., gla_rank=4, gla_groups=1, mode="chunkwise", chunk_size=8,
                               objective_loss_weights=WEIGHTS)
        eager = RetNetForCausalLM(config).to(device).train()
        with torch.no_grad():
            for block in eager.blocks:
                block.msr.gate.w2.weight.normal_(std=.01)
                block.msr.gate.w2.bias.fill_(-.1)
        if checkpointing:
            eager.gradient_checkpointing_enable()
        candidate = copy.deepcopy(eager)
        gate_probe = _gate_amp_probe(eager.blocks[0].msr.gate, device)
        ids = torch.arange(64, device=device).reshape(2, 32) % config.vocab_size
        labels = (ids + 1) % config.vocab_size
        codes = torch.tensor(([0, 2, 1, 4, 3] * 13)[:64], device=device).reshape_as(ids)
        compiled_graphs = []
        inductor = lookup_backend("inductor")

        def counted_inductor(graph, example_inputs):
            compiled_graphs.append(len(list(graph.graph.nodes)))
            return inductor(graph, example_inputs)

        def execute(callable_model, source):
            source.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = callable_model(ids, labels=labels, wcodes=codes)
            out.loss.backward()
            torch.cuda.synchronize(device)
            gradients = {name: p.grad.detach().cpu().float().clone() for name, p in source.named_parameters() if p.grad is not None}
            if len(gradients) != sum(1 for p in source.parameters() if p.requires_grad):
                raise AssertionError("missing trainable parameter gradients")
            if any(not torch.isfinite(g).all() for g in gradients.values()):
                raise AssertionError("nonfinite model gradients")
            gate_gradients = {n: g.norm().item() for n,g in gradients.items() if ".gate." in n}
            if not gate_gradients or any(norm == 0 for norm in gate_gradients.values()):
                raise AssertionError("GLA gate gradients must be finite and nonzero")
            return out.loss.detach().cpu(), out.logits.detach().cpu(), gradients, gate_gradients, time.perf_counter()-start

        reference = execute(eager, eager)
        torch._dynamo.reset()
        with torch._dynamo.config.patch(suppress_errors=False):
            compiled = torch.compile(candidate, backend=counted_inductor, fullgraph=False)
            actual = execute(compiled, candidate)
        if not compiled_graphs:
            raise AssertionError("no Inductor graph was compiled; eager fallback is not acceptance")
        assert_numerics(actual[0], reference[0], atol=5e-3, rtol=5e-3)
        assert_numerics(actual[1], reference[1], atol=2e-2, rtol=3e-2)
        max_relative_gradient_error = 0.
        for name, expected in reference[2].items():
            got = actual[2][name]
            assert_numerics(got, expected, atol=2e-3, rtol=5e-2)
            relative_error = (got-expected).norm().item() / max(expected.norm().item(), 1e-12)
            if relative_error > .05:
                raise AssertionError(f"gradient relative L2 error exceeds .05 for {name}: {relative_error}")
            max_relative_gradient_error = max(max_relative_gradient_error, relative_error)
        records.append({"checkpointing": checkpointing, "status": "passed", "backend": "inductor",
                        "compiled_graph_node_counts": compiled_graphs, "fullgraph": False,
                        "gate_autocast": gate_probe, "eager_loss": reference[0].item(), "compiled_loss": actual[0].item(),
                        "gate_gradient_norms": actual[3], "max_gradient_relative_l2_error": max_relative_gradient_error,
                        "loss_tolerance": {"atol": .005, "rtol": .005}, "logit_tolerance": {"atol": .02, "rtol": .03},
                        "gradient_tolerance": {"atol": .002, "rtol": .05, "relative_l2": .05},
                        "eager_seconds": reference[4], "compile_and_step_seconds": actual[4]})
        progress(records)
    return {"status": "passed", "cases": records, "batch_size": 2, "sequence_length": 32,
            "parameter_dtype": "float32", "autocast_dtype": "bfloat16", "optimizer_steps": 0,
            "scope": "tiny one-layer model only; not full checkpoint, 8k or bf16 serving acceptance"}


def _environment():
    keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES",
            "RETNET_FAST_CHUNKWISE", "RETNET_FUSED_CE", "RETNET_ALLOW_FUSED_CE", "TORCH_COMPILE_DISABLE",
            "TORCHINDUCTOR_CACHE_DIR", "TORCH_NCCL_ASYNC_ERROR_HANDLING")
    versions = {}
    for package in ("transformers", "triton", "numpy", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "hostname": socket.gethostname(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "packages": versions,
            "environment": {k: os.environ.get(k) for k in keys}}


def main(argv=None):
    args = parse_args(argv)
    rank_text = os.environ.get("RANK", "0")
    rank = int(rank_text) if rank_text.isdigit() else 0
    output = args.output if rank == 0 else args.output.with_name(f"{args.output.stem}.rank{rank}{args.output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "rank": rank, "started_utc": datetime.now(timezone.utc).isoformat(),
              "environment": _environment(), "arguments": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              "stages": {"objective_ddp": {"status": "not_run"}, "tiny_gla_inductor": {"status": "not_run"}},
              "scope": "two numerical gates only; external budget/hard stop required"}
    # Reserve before any CUDA/model work. A killed process leaves running, never passed.
    with output.open("x", encoding="utf-8") as handle:
        def persist():
            text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            handle.seek(0)
            handle.write(text + "\n")
            handle.truncate()
            handle.flush()

        persist()
        try:
            rank, local_rank = validate_launch(os.environ)
            available = torch.cuda.is_available()
            count = torch.cuda.device_count()
            validate_cuda(available, count, available and torch.cuda.is_bf16_supported())
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
            validate_cuda(True, count, torch.cuda.is_bf16_supported())
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            report["environment"].update({"gpu_name": torch.cuda.get_device_name(device),
                                           "gpu_capability": torch.cuda.get_device_capability(device),
                                           "gpu_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
                                           "cudnn": torch.backends.cudnn.version(), "nccl": torch.cuda.nccl.version(),
                                           "tf32": False})
            try:
                driver = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version", "--format=csv,noheader"],
                                        capture_output=True, text=True, timeout=10, check=True)
                report["environment"]["nvidia_smi"] = driver.stdout.strip()
            except (OSError, subprocess.SubprocessError) as error:
                report["environment"]["nvidia_smi"] = f"unavailable: {error}"
            report["checkpoint"] = checkpoint_manifest(args.model)
            root = Path(__file__).resolve().parents[2]
            report["source_hashes"] = {name: _hash_file(root / name) for name in
                ("scripts/longdialog/preflight.py", "retnet_hf/objective_loss.py", "retnet_hf/modeling_retnet.py", "retnet_hf/gla_kernel.py")}
            persist()
            dist.init_process_group("nccl", timeout=timedelta(seconds=args.timeout_seconds))
            report["stages"]["objective_ddp"] = {"status": "running"}
            persist()
            print(f"[rank {rank}] objective DDP gate starting", flush=True)

            def progress(stage):
                def save(cases):
                    report["stages"][stage] = {"status": "running", "cases": cases}
                    persist()
                return save

            report["stages"]["objective_ddp"] = run_objective_gate(rank, device, progress("objective_ddp"))
            persist()
            print(f"[rank {rank}] objective DDP gate passed", flush=True)
            # Compilation has no cross-rank communication. Only rank 0 compiles;
            # this avoids collective waits during potentially long initial codegen.
            dist.destroy_process_group()
            if rank == 0:
                report["stages"]["tiny_gla_inductor"] = {"status": "running"}
                persist()
                print("[rank 0] tiny GLA Inductor gate starting", flush=True)
                report["stages"]["tiny_gla_inductor"] = run_compile_gate(device, args.checkpoint, progress("tiny_gla_inductor"))
                report["status"] = "passed"
                print("[rank 0] both numerical gates passed", flush=True)
            else:
                report["stages"]["tiny_gla_inductor"] = {"status": "not_assigned", "owner_rank": 0}
                report["status"] = "rank_worker_complete"
            return 0
        except Exception as error:
            report["status"] = "failed"
            report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
            print(f"[rank {rank}] P0 failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            for stage in report["stages"].values():
                if stage["status"] == "running":
                    stage["status"] = "failed"
            return 1
        finally:
            report["finished_utc"] = datetime.now(timezone.utc).isoformat()
            persist()
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
