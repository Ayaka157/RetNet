"""Independent numerical contracts for the opt-in long-dialogue objective."""
import importlib
import math
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


WEIGHTS = {"dialogue": 0.5, "memory": 0.3, "lm": 0.2}


def objective(*args, **kwargs):
    # An explicit assertion makes the initial TDD failure describe the feature.
    assert importlib.util.find_spec("retnet_hf.objective_loss") is not None, "objective loss is not implemented"
    from retnet_hf.objective_loss import objective_normalized_ce
    return objective_normalized_ce(*args, **kwargs)


def test_hand_derived_means_and_gradients_ignore_context_and_padding():
    # Gold probabilities: dialogue 1/2 and 1/4, memory 1/4, LM 1/2.
    logits = torch.tensor([[0., 0.], [0., math.log(3)], [0., math.log(3)],
                           [0., 0.], [9., -9.], [-9., 9.]], requires_grad=True)
    labels = torch.zeros(6, dtype=torch.long)
    codes = torch.tensor([1, 1, 4, 3, 2, 0], dtype=torch.uint8)
    loss = objective(logits, labels, codes, WEIGHTS, chunk_tokens=2)
    assert loss.item() == pytest.approx(1.0743781298679152, abs=2e-7)
    loss.backward()
    expected = torch.tensor([[-.125, .125], [-.1875, .1875], [-.225, .225],
                             [-.1, .1], [0., 0.], [0., 0.]])
    torch.testing.assert_close(logits.grad, expected, atol=1e-7, rtol=1e-6)
    short = objective(logits[:4], labels[:4], codes[:4], WEIGHTS)
    torch.testing.assert_close(loss, short)


def test_lm_duplication_does_not_dilute_dialogue_or_memory():
    logits = torch.tensor([[0., 1.], [1., 0.], [0., 0.]], requires_grad=True)
    loss = objective(logits, torch.zeros(3, dtype=torch.long), torch.tensor([1, 4, 3]), WEIGHTS)
    grad = torch.autograd.grad(loss, logits)[0]
    more = torch.cat([logits.detach()[:2], logits.detach()[2:].repeat(13, 1)]).requires_grad_()
    other = objective(more, torch.zeros(15, dtype=torch.long), torch.tensor([1, 4] + [3] * 13), WEIGHTS)
    other.backward()
    torch.testing.assert_close(loss, other)
    torch.testing.assert_close(grad[:2], more.grad[:2])


@pytest.mark.parametrize("codes", [[1, 1], [0, 2], []])
def test_missing_components_are_zero_without_weight_redistribution(codes):
    logits = torch.zeros(len(codes), 2, requires_grad=True)
    loss = objective(logits, torch.zeros(len(codes), dtype=torch.long), torch.tensor(codes, dtype=torch.long), WEIGHTS)
    assert loss.item() == pytest.approx(.5 * math.log(2) if codes == [1, 1] else 0)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_ignore_index_is_excluded_from_objective_count():
    loss = objective(torch.zeros(2, 2), torch.tensor([0, -100]), torch.tensor([1, 1]), WEIGHTS)
    assert loss.item() == pytest.approx(.5 * math.log(2))


def test_no_grad_path_and_zero_weights_are_finite():
    logits = torch.zeros(3, 2, requires_grad=True)
    labels, codes = torch.zeros(3, dtype=torch.long), torch.tensor([1, 4, 3])
    with torch.no_grad():
        loss = objective(logits, labels, codes, WEIGHTS, chunk_tokens=1)
    assert not loss.requires_grad
    assert loss.item() == pytest.approx(math.log(2))
    zero = objective(logits, labels, codes, dict.fromkeys(WEIGHTS, 0), chunk_tokens=1)
    zero.backward()
    assert zero.item() == 0
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_value_and_backward_match_independent_full_precision_reference(dtype):
    torch.manual_seed(7)
    logits = torch.randn(2, 11, 17, dtype=dtype, requires_grad=True)
    labels = torch.arange(22).reshape(2, 11) % 17
    codes = (torch.arange(22).reshape(2, 11) % 5).to(torch.uint8)
    actual = objective(logits, labels, codes, WEIGHTS, chunk_tokens=3)
    ce = F.cross_entropy(logits.float().reshape(-1, 17), labels.flatten(), reduction="none")
    expected = .5 * ce[codes.flatten() == 1].mean() + .3 * ce[codes.flatten() == 4].mean() + .2 * ce[codes.flatten() == 3].mean()
    grad = torch.autograd.grad(actual, logits)[0]
    ref_grad = torch.autograd.grad(expected, logits)[0]
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(grad, ref_grad, rtol=0, atol=0)


@pytest.mark.parametrize("weights", [None, {}, {"dialogue": 1}, {**WEIGHTS, "typo": 1},
                                      {**WEIGHTS, "lm": -1}, {**WEIGHTS, "lm": math.inf},
                                      {**WEIGHTS, "lm": math.nan}, {**WEIGHTS, "lm": "1"}])
def test_rejects_invalid_or_incomplete_explicit_weights(weights):
    with pytest.raises((TypeError, ValueError)):
        objective(torch.zeros(1, 2), torch.tensor([0]), torch.tensor([1]), weights)


@pytest.mark.parametrize("codes", [torch.tensor([5]), torch.tensor([-1]), torch.tensor([1.5]), None])
def test_rejects_missing_malformed_or_unknown_codes(codes):
    with pytest.raises((TypeError, ValueError)):
        objective(torch.zeros(1, 2), torch.tensor([0]), codes, WEIGHTS)


@pytest.mark.parametrize("chunk", [0, -1, 1.5, True])
def test_rejects_invalid_chunk_size(chunk):
    with pytest.raises((TypeError, ValueError)):
        objective(torch.zeros(1, 2), torch.tensor([0]), torch.tensor([1]), WEIGHTS, chunk_tokens=chunk)


def test_rejects_misaligned_shapes_and_invalid_supervised_labels():
    with pytest.raises(ValueError):
        objective(torch.zeros(2, 2), torch.tensor([0]), torch.tensor([1, 1]), WEIGHTS)
    with pytest.raises(ValueError):
        objective(torch.zeros(1, 2), torch.tensor([2]), torch.tensor([1]), WEIGHTS)


def test_config_round_trip_and_real_model_dispatch_preserve_legacy_default(tmp_path):
    from retnet_hf.modeling_retnet import RetNetHFConfig, RetNetForCausalLM, _chunked_weighted_ce
    cfg = RetNetHFConfig(vocab_size=13, d_model=8, num_heads=2, num_layers=1, dropout=0)
    assert getattr(cfg, "objective_loss_weights", "missing") is None
    model = RetNetForCausalLM(cfg).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[2, 3, 4, 5]])
    codes = torch.tensor([[1, 4, 3, 2]])
    legacy = model(ids, labels=labels, wcodes=codes)
    torch.testing.assert_close(legacy.loss, _chunked_weighted_ce(legacy.logits, labels, codes), rtol=0, atol=0)
    cfg.objective_loss_weights = WEIGHTS.copy()
    cfg.save_pretrained(tmp_path)
    model.config = RetNetHFConfig.from_pretrained(tmp_path)
    result = model(ids, labels=labels, wcodes=codes)
    ce = F.cross_entropy(result.logits.reshape(-1, 13), labels.flatten(), reduction="none")
    torch.testing.assert_close(result.loss, .5 * ce[0] + .3 * ce[1] + .2 * ce[2])
    assert model(ids).loss is None
    with pytest.raises((TypeError, ValueError)):
        model(ids, labels=labels)


def _distributed_worker(rank, rendezvous, output_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(1, 2, bias=False))
        with torch.no_grad():
            model.module.weight.zero_()
        # Unequal dialogue counts, memory absent on rank 0, LM globally absent.
        xs = torch.tensor([[1.], [2.]]) if rank == 0 else torch.tensor([[3.], [4.], [5.]])
        codes = torch.tensor([1, 2]) if rank == 0 else torch.tensor([1, 1, 4])
        loss = objective(model(xs), torch.zeros(len(xs), dtype=torch.long), codes, WEIGHTS, chunk_tokens=2)
        loss.backward()
        torch.save({"loss": loss.detach(), "grad": model.module.weight.grad}, output_dir + f"/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="CPU gloo unavailable")
def test_two_rank_ddp_matches_hand_derived_global_loss_and_parameter_gradient(tmp_path):
    # Expected: .5*log(2) + .3*log(2); gradient class 0:
    # -.5*.5*(1+3+4)/3 - .3*.5*5 = -17/12; opposite for class 1.
    try:
        mp.spawn(_distributed_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)), nprocs=2, join=True)
    except mp.ProcessRaisedException as error:
        if "makeDeviceForHostname(): unsupported gloo device" in str(error):
            pytest.skip("installed torch cannot initialize a gloo transport; real DDP still needs P0 validation")
        raise
    for rank in range(2):
        result = torch.load(tmp_path / f"rank{rank}.pt", weights_only=True)
        assert result["loss"].item() == pytest.approx(.8 * math.log(2), abs=1e-7)
        torch.testing.assert_close(result["grad"], torch.tensor([[-17/12], [17/12]]), atol=2e-7, rtol=0)


@pytest.mark.parametrize("case", ["unequal", "empty_rank", "globally_empty"])
def test_distributed_branch_with_independent_rank_sufficient_statistics(monkeypatch, case):
    """Test production normalization math despite unavailable Windows transport.

    Only collectives are replaced. Their input sums/counts and the resulting
    parameter gradients are checked against hand calculations. This is not a
    claim that actual DDP communication has been validated.
    """
    if case == "unequal":
        xs = [[1., 2.], [3., 4., 5.]]
        codes = [[1, 2], [1, 1, 4]]
        counts = [[1, 0, 0], [2, 1, 0]]
        expected_loss, expected_grad = .8 * math.log(2), -17/12
    elif case == "empty_rank":
        xs, codes = [[2.], [3., 5.]], [[2], [1, 4]]
        counts = [[0, 0, 0], [1, 1, 0]]
        expected_loss, expected_grad = .8 * math.log(2), -1.5
    else:
        xs, codes = [[2.], [3.]], [[0], [2]]
        counts = [[0, 0, 0], [0, 0, 0]]
        expected_loss, expected_grad = 0, 0
    total_counts = torch.tensor(counts).sum(0)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    gradients = []
    for rank in range(2):
        reductions = []

        def hand_checked_all_reduce(tensor):
            # The first collective is int64 counts, then detached fp32 sums.
            expected_local = torch.tensor(counts[rank])
            if tensor.dtype == torch.int64:
                torch.testing.assert_close(tensor, expected_local)
                tensor.copy_(total_counts)
                reductions.append("counts")
            else:
                assert not tensor.requires_grad
                torch.testing.assert_close(tensor, expected_local.float() * math.log(2))
                tensor.copy_(total_counts.float() * math.log(2))
                reductions.append("sums")

        monkeypatch.setattr(dist, "all_reduce", hand_checked_all_reduce)
        parameter = torch.zeros(1, 2, requires_grad=True)
        logits = torch.tensor(xs[rank]).unsqueeze(-1) @ parameter
        loss = objective(logits, torch.zeros(len(xs[rank]), dtype=torch.long), torch.tensor(codes[rank]), WEIGHTS, chunk_tokens=1)
        loss.backward()
        assert reductions == ["counts", "sums"]
        assert loss.item() == pytest.approx(expected_loss, abs=1e-7)
        gradients.append(parameter.grad)
    # Ordinary DDP averages both rank gradients after their backward passes.
    mean_gradient = (gradients[0] + gradients[1]) / 2
    torch.testing.assert_close(mean_gradient, torch.tensor([[expected_grad, -expected_grad]], dtype=torch.float32), atol=2e-7, rtol=0)


def test_compile_with_graph_breaks_keeps_loss_and_gradient():
    from retnet_hf.objective_loss import objective_normalized_ce
    # Arithmetic on both sides ensures Dynamo resumes around the eager island.
    compiled = torch.compile(lambda x, y, c: 2 * objective_normalized_ce(1.25 * x, y, c, WEIGHTS), backend="eager")
    logits = torch.zeros(3, 2, requires_grad=True)
    loss = compiled(logits, torch.zeros(3, dtype=torch.long), torch.tensor([1, 4, 3]))
    loss.backward()
    assert loss.item() == pytest.approx(2 * math.log(2))
    torch.testing.assert_close(logits.grad, torch.tensor([[-.625, .625], [-.375, .375], [-.25, .25]]))
