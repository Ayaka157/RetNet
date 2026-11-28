"""Scalar and gated recurrence preserve slow decay with bf16 activations."""
import pytest
import torch

from retnet_hf.modeling_retnet import MultiScaleRetention, RetNetHFConfig, RetNetForCausalLM


def _retention():
    retention = MultiScaleRetention(RetNetHFConfig(d_model=4, num_heads=2, value_dim=4, dropout=0))
    retention.gamma.copy_(torch.tensor([.99995, .99975]))
    return retention


@pytest.mark.parametrize("step_size", [1, 128])
def test_slow_gamma_decay_matches_float64_oracle_over_repeated_steps(step_size):
    retention = _retention()
    state = torch.ones(1, 2, 2, 2, dtype=torch.float32)
    q = torch.ones(1, 2, step_size, 2, dtype=torch.bfloat16)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    for _ in range(4096 // step_size):
        output, state = retention._recurrent_retention(q, k, v, state)
    # Use the actual fp32 gamma values as the fp64 reference's inputs.
    oracle = retention.gamma.double().pow(4096).view(1, 2, 1, 1).expand_as(state)
    torch.testing.assert_close(state.double(), oracle, rtol=2e-5, atol=2e-6)
    assert output.dtype == torch.bfloat16
    assert state.dtype == torch.float32
    torch.testing.assert_close(output[:, :, -1], (2 * oracle[:, :, 0]).bfloat16(), rtol=0, atol=0)


def test_recurrent_state_initialization_and_updates_accumulate_in_float32():
    retention = _retention()
    q = torch.ones(1, 2, 2048, 2, dtype=torch.bfloat16)
    k = torch.full_like(q, .01)
    v = torch.full_like(q, .01)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output, state = retention._recurrent_retention(q, k, v, None)
    # Independent geometric sum for a constant outer-product contribution.
    gamma = retention.gamma.double()
    contribution = k[0, :, 0, 0].double() * v[0, :, 0, 0].double()
    oracle = (contribution * (1 - gamma.pow(2048)) / (1 - gamma)).view(1, 2, 1, 1).expand_as(state)
    assert output.dtype == torch.bfloat16
    assert state.dtype == torch.float32
    torch.testing.assert_close(state.double(), oracle, rtol=4e-5, atol=1e-6)


@pytest.mark.parametrize("autocast", [False, True])
def test_parallel_prefill_state_and_continuation_match_fp64_oracle(autocast):
    retention = _retention()
    torch.manual_seed(91)
    q = torch.randn(1, 2, 65, 2).bfloat16()
    k = (torch.randn_like(q.float()) * .1).bfloat16()
    v = (torch.randn_like(q.float()) * .1).bfloat16()
    initial = torch.ones(1, 2, 2, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        prefill = retention._parallel_final_state(k[:, :, :-1], v[:, :, :-1], initial)
        output, state = retention._recurrent_retention(q[:, :, -1:], k[:, :, -1:], v[:, :, -1:], prefill)
    reference = initial.double()
    for t in range(65):
        reference = retention.gamma.double().view(1, 2, 1, 1) * reference + k[:, :, t].double().unsqueeze(-1) * v[:, :, t].double().unsqueeze(-2)
    reference_output = (q[:, :, -1].double().unsqueeze(-1) * reference).sum(-2).unsqueeze(2)
    assert prefill.dtype == state.dtype == torch.float32
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(state.double(), reference, rtol=2e-6, atol=1e-6)
    torch.testing.assert_close(output, reference_output.bfloat16(), rtol=0, atol=0)


def test_float32_recurrent_single_and_multi_step_keep_legacy_arithmetic():
    retention = _retention()
    torch.manual_seed(32)
    q, k, v = [torch.randn(1, 2, 7, 2) for _ in range(3)]
    initial = torch.randn(1, 2, 2, 2)
    expected_state, expected_outputs = initial, []
    for t in range(7):
        expected_state = retention.gamma.view(1, 2, 1, 1) * expected_state + k[:, :, t].unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
        expected_outputs.append((q[:, :, t].unsqueeze(-1) * expected_state).sum(-2))
    output, state = retention._recurrent_retention(q, k, v, initial)
    torch.testing.assert_close(output, torch.stack(expected_outputs, 2), rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
    step_state = initial
    for t in range(7):
        step_output, step_state = retention._recurrent_retention(q[:, :, t:t+1], k[:, :, t:t+1], v[:, :, t:t+1], step_state)
        torch.testing.assert_close(step_output[:, :, 0], expected_outputs[t], rtol=0, atol=0)


def test_native_bf16_prefill_to_decode_returns_fp32_states_and_bf16_logits():
    model = RetNetForCausalLM(RetNetHFConfig(vocab_size=16, d_model=8, num_heads=2, num_layers=1, dropout=0)).eval().bfloat16()
    # The caller must preserve fp32 gamma when casting the model.
    model.blocks[0].msr.gamma = torch.tensor([.99995, .99975])
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        _, states = model._forward_hidden(ids[:, :3], mode="parallel", return_state=True)
        logits, states = model._forward_hidden(ids[:, 3:], mode="recurrent", states=states, offset=3, return_state=True)
    assert logits.dtype == torch.bfloat16
    assert states[0].dtype == torch.float32
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("step_size,group_axis", [(1, False), (128, True)])
def test_gla_static_slow_gate_decay_matches_float64_oracle(step_size, group_axis):
    from retnet_hf.gla_kernel import gla_recurrent
    q = torch.ones(1, 2, step_size, 2, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    log_gamma = torch.tensor([.99995, .99975]).log()
    gates = log_gamma.view(1, 1, 2).expand(1, step_size, 2)
    if group_axis:
        gates = gates.unsqueeze(-1)
    state = torch.ones(1, 2, 2, 2)
    for _ in range(4096 // step_size):
        output, state = gla_recurrent(q, k, k, gates, state)
    reference = torch.exp(log_gamma.double() * 4096).view(1, 2, 1, 1).expand_as(state)
    torch.testing.assert_close(state.double(), reference, rtol=2e-5, atol=2e-6)
    assert state.dtype == torch.float32
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output[:, :, -1], (2 * reference[:, :, 0]).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("initial_state", [False, True])
def test_gla_token_varying_gates_and_updates_match_float64_oracle(initial_state):
    from retnet_hf.gla_kernel import gla_recurrent
    torch.manual_seed(72)
    q = torch.randn(1, 2, 128, 2).bfloat16()
    k = (torch.randn(1, 2, 128, 2) * .02).bfloat16()
    v = (torch.randn(1, 2, 128, 3) * .02).bfloat16()
    # Each token/head has its own log decay, with many below bf16 resolution.
    gates = -torch.tensor([.00001, .00008, .0002, .001]).repeat(64).reshape(1, 128, 2)
    incoming = torch.ones(1, 2, 2, 3, dtype=torch.bfloat16) if initial_state else None
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output, state = gla_recurrent(q, k, v, gates, incoming)
    reference = torch.ones(1, 2, 2, 3, dtype=torch.float64) if initial_state else torch.zeros(1, 2, 2, 3, dtype=torch.float64)
    reference_outputs = []
    for t in range(128):
        reference = torch.exp(gates[:, t].double()).view(1, 2, 1, 1) * reference + k[:, :, t].double().unsqueeze(-1) * v[:, :, t].double().unsqueeze(-2)
        reference_outputs.append((q[:, :, t].double().unsqueeze(-1) * reference).sum(-2))
    torch.testing.assert_close(state.double(), reference, rtol=2e-5, atol=1e-6)
    assert state.dtype == torch.float32
    assert output.dtype == torch.bfloat16
    # fp32 exp and accumulation can cross a bf16 rounding boundary near zero.
    torch.testing.assert_close(output.float(), torch.stack(reference_outputs, 2).float(), rtol=.004, atol=1e-5)


def test_gla_float32_keeps_legacy_arithmetic():
    from retnet_hf.gla_kernel import gla_recurrent
    torch.manual_seed(83)
    q, k, v = [torch.randn(1, 2, 9, 2) for _ in range(3)]
    gates = -.1 * torch.rand(1, 9, 2)
    incoming = torch.randn(1, 2, 2, 2)
    expected_state, expected_outputs = incoming, []
    for t in range(9):
        expected_state = torch.exp(gates[:, t]).view(1, 2, 1, 1) * expected_state + k[:, :, t].unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
        expected_outputs.append((q[:, :, t].unsqueeze(-1) * expected_state).sum(-2))
    output, state = gla_recurrent(q, k, v, gates, incoming)
    torch.testing.assert_close(output, torch.stack(expected_outputs, 2), rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


def test_native_bf16_gla_chunkwise_prefill_to_recurrent_decode():
    model = RetNetForCausalLM(RetNetHFConfig(vocab_size=16, d_model=8, num_heads=2, num_layers=1,
                                           dropout=0, gla_rank=2, gla_groups=1, mode="chunkwise", chunk_size=2)).eval()
    gamma = torch.tensor([.99995, .99975])
    gate = model.blocks[0].msr.gate
    with torch.no_grad():
        gate.w2.bias.copy_(gamma.log())
    gate_state = {name: tensor.detach().clone() for name, tensor in gate.state_dict().items()}
    model.bfloat16()
    gate.float().load_state_dict(gate_state)
    model.blocks[0].msr.gamma = gamma
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        _, states = model._forward_hidden(ids[:, :3], mode="chunkwise", chunk_size=2, return_state=True)
        logits, states = model._forward_hidden(ids[:, 3:], mode="recurrent", states=states, offset=3, return_state=True)
        generated = model.generate(ids[:, :3], max_new_tokens=2, temperature=0)
    assert logits.dtype == torch.bfloat16 and torch.isfinite(logits).all()
    assert states[0].dtype == torch.float32
    assert generated.shape == (1, 5)


@pytest.mark.parametrize("autocast", [False, True])
def test_head_gate_values_and_parameter_gradients_match_independent_fp32_reference(autocast):
    from retnet_hf.gla_kernel import HeadGate
    torch.manual_seed(811)
    gate = HeadGate(4, 2, rank=3)
    with torch.no_grad():
        gate.w2.weight.normal_(0, .2)
        gate.w2.bias.fill_(-.3)
    x = torch.randn(2, 5, 4).bfloat16().requires_grad_()
    reference_x = x.detach().float().requires_grad_()
    w1, w2, bias = [p.detach().clone().requires_grad_() for p in gate.parameters()]
    # The oracle runs outside autocast and does not invoke HeadGate.forward.
    reference = torch.nn.functional.linear(torch.nn.functional.linear(reference_x, w1), w2, bias).clamp(max=0)
    coefficients = torch.linspace(.1, 1., reference.numel()).reshape_as(reference)
    (reference * coefficients).sum().backward()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        actual = gate(x)
        loss = (actual * coefficients).sum()
    loss.backward()
    torch.testing.assert_close(actual.float(), reference.detach(), rtol=0, atol=0)
    assert actual.dtype == torch.float32
    for parameter, expected in zip(gate.parameters(), (w1, w2, bias)):
        torch.testing.assert_close(parameter.grad, expected.grad, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, reference_x.grad.bfloat16(), rtol=0, atol=0)
