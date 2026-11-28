"""Opt-in GLA FP32 core storage with BF16 autocast and representable updates."""
from __future__ import annotations

import torch
import pytest

from retnet_hf import RetNetForCausalLM, RetNetHFConfig
from retnet_hf.gla_train_patch import gates_of, load_model_for_gla


def _tiny_gla():
    cfg = RetNetHFConfig(vocab_size=64, d_model=16, num_layers=1, num_heads=2,
                         value_dim=32, ffn_dim=32, dropout=0.0, tie_weights=False,
                         use_growth_ln=True, growth_old_dim=8,
                         gla_rank=2, gla_groups=1, gla_layers="all")
    cfg.mode, cfg.chunk_size = "chunkwise", 8
    return RetNetForCausalLM(cfg).eval()


def test_gla_fp32_storage_save_load_autocast_and_optimizer_step(tmp_path):
    source = _tiny_gla()
    # Simulate the released checkpoint representation: BF16 core, exact FP32 gates.
    for name, parameter in source.named_parameters():
        if ".gate." not in name:
            parameter.data = parameter.data.to(torch.bfloat16)
    source.save_pretrained(tmp_path, safe_serialization=True)

    model = load_model_for_gla(str(tmp_path), dtype=torch.float32, device="cpu")
    core = [(name, p) for name, p in model.named_parameters() if ".gate." not in name]
    gates = gates_of(model)
    assert core and gates
    assert all(p.dtype == torch.float32 for _, p in core)
    assert all(p.dtype == torch.float32 for gate in gates for p in gate.parameters())

    # A real tiny GLA forward works with FP32 parameter storage and BF16 autocast.
    ids = torch.randint(0, 64, (1, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(input_ids=ids, labels=ids, mode="chunkwise", chunk_size=8)
    logits = output.logits
    assert torch.isfinite(logits).all()
    assert torch.isfinite(output.loss)
    output.loss.backward()
    real_core_grad = next(p.grad for _, p in core if p.grad is not None)
    assert torch.isfinite(real_core_grad).all() and torch.count_nonzero(real_core_grad) > 0
    model.zero_grad(set_to_none=True)

    # One identical AdamW step: BF16 rounds away this sub-ULP update at |p|=0.25;
    # the loaded FP32 core parameter retains it.
    fp32_param = core[0][1]
    fp32_param.data.fill_(0.25)
    bf16_param = torch.nn.Parameter(torch.full_like(fp32_param.detach(), 0.25,
                                                    dtype=torch.bfloat16))
    fp32_opt = torch.optim.AdamW([fp32_param], lr=1e-5, weight_decay=0.0)
    bf16_opt = torch.optim.AdamW([bf16_param], lr=1e-5, weight_decay=0.0)
    fp32_param.grad = torch.full_like(fp32_param, 0.125)
    bf16_param.grad = torch.full_like(bf16_param, 0.125)
    fp32_opt.step()
    bf16_opt.step()
    assert bf16_param.view(-1)[0] == 0.25
    assert fp32_param.view(-1)[0] < 0.25
    assert float(fp32_param.view(-1)[0].detach()) == pytest.approx(0.24999, abs=1e-7)


def test_run_task_forwards_core_dtype_in_plan_and_single_data_commands():
    import run_task

    common = {**run_task.DEFAULTS, "model_dir": "base", "output_dir": "out",
              "gla_core_dtype": "fp32"}
    single = {**common, "data_dir": "data", "max_steps": 8}
    plan = {**common, "plan": "plan.json"}
    for cfg in (single, plan):
        command = run_task.build_cmd(cfg)
        index = command.index("--gla_core_dtype")
        assert command[index + 1] == "fp32"

