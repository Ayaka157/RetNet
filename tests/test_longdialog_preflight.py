"""CPU-only validation of the P0 launcher and independent math; no GPU claim."""
import importlib
import json
import math

import pytest
import torch


def module():
    assert importlib.util.find_spec("scripts.longdialog.preflight") is not None, "P0 tool is not implemented"
    return importlib.import_module("scripts.longdialog.preflight")


def launch_env():
    return {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "RETNET_FAST_CHUNKWISE": "1"}


def test_cli_requires_explicit_cuda_model_and_output():
    p = module()
    for argv in ([], ["--device", "cpu", "--model", "m", "--output", "o"], ["--device", "cuda", "--output", "o"]):
        with pytest.raises(SystemExit):
            p.parse_args(argv)
    args = p.parse_args(["--device", "cuda", "--model", "m", "--output", "o"])
    assert args.checkpoint == "both"
    assert args.timeout_seconds > 0


@pytest.mark.parametrize("change", [{"WORLD_SIZE": "1"}, {"LOCAL_RANK": "2"}, {"RANK": "-1"},
                                    {"RETNET_FAST_CHUNKWISE": "0"}, {"RETNET_FUSED_CE": "1"},
                                    {"RETNET_ALLOW_FUSED_CE": "1"}, {"WORLD_SIZE": "oops"}])
def test_launch_contract_refuses_wrong_topology_or_unsafe_flags(change):
    with pytest.raises(ValueError):
        module().validate_launch({**launch_env(), **change})


def test_cuda_contract_cannot_fall_back_to_cpu():
    with pytest.raises(RuntimeError):
        module().validate_cuda(False, 0, False)
    with pytest.raises(RuntimeError):
        module().validate_cuda(True, 1, True)
    with pytest.raises(RuntimeError):
        module().validate_cuda(True, 2, False)


def test_rank_schedule_mismatch_is_detected_before_objective_collectives():
    p = module()
    plan = ["fp32/unequal", "bf16/empty_local", "bf16/global_absent"]
    p.validate_schedules([plan, plan.copy()])
    for other in (plan[:-1], list(reversed(plan)), ["wrong"]):
        with pytest.raises(ValueError):
            p.validate_schedules([plan, other])


def test_fixtures_cover_all_objectives_unequal_counts_and_empty_groups():
    cases = {c["name"]: c for c in module().objective_cases()}
    assert set(cases) == {"unequal", "empty_local", "global_absent", "globally_empty"}
    counts = lambda row: [row["codes"].count(c) for c in (1, 4, 3)]
    assert [counts(r) for r in cases["unequal"]["ranks"]] == [[1, 0, 1], [2, 3, 1]]
    assert [counts(r) for r in cases["empty_local"]["ranks"]] == [[0, 0, 0], [1, 1, 2]]
    assert [counts(r) for r in cases["global_absent"]["ranks"]] == [[1, 0, 0], [1, 2, 0]]
    assert [counts(r) for r in cases["globally_empty"]["ranks"]] == [[0, 0, 0], [0, 0, 0]]


def test_independent_reference_has_hand_checked_loss_and_shared_bias_gradient():
    logits = torch.tensor([[0., 0.], [0., math.log(3)], [0., math.log(3)], [0., 0.], [99., -99.]])
    loss, gradient = module().reference_objective(logits, [0]*5, [1, 1, 4, 3, 2])
    assert loss == pytest.approx(1.0743781298679152, abs=1e-7)
    torch.testing.assert_close(gradient, torch.tensor([-.6375, .6375], dtype=torch.float64), atol=1e-8, rtol=0)
    zero_loss, zero_gradient = module().reference_objective(logits[:2], [0, 0], [0, 2])
    assert zero_loss == 0
    assert torch.equal(zero_gradient, torch.zeros(2, dtype=torch.float64))


def test_numerical_gate_rejects_wrong_ddp_scaling_and_nonfinite_results():
    p = module()
    p.assert_numerics(torch.tensor([.5, -.5]), torch.tensor([.5, -.5]), atol=1e-6, rtol=1e-6)
    for actual in (torch.tensor([1., -1.]), torch.tensor([float("nan"), 0.])):
        with pytest.raises(AssertionError):
            p.assert_numerics(actual, torch.tensor([.5, -.5]), atol=1e-6, rtol=1e-6)


def test_checkpoint_manifest_requires_weights_and_records_hashes(tmp_path):
    p = module()
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "retnet_hf", "vocab_size": 16}))
    with pytest.raises(ValueError):
        p.checkpoint_manifest(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"identity fixture only; never loaded")
    manifest = p.checkpoint_manifest(tmp_path)
    assert manifest["loaded_for_forward"] is False
    assert manifest["files"]["model.safetensors"]["bytes"] == 35
    assert len(manifest["files"]["model.safetensors"]["sha256"]) == 64
    (tmp_path / "model.safetensors").write_bytes(b"changed fixture")
    assert p.checkpoint_manifest(tmp_path)["files"]["model.safetensors"]["sha256"] != manifest["files"]["model.safetensors"]["sha256"]


def test_checkpoint_manifest_rejects_incomplete_index_or_external_shards(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "retnet_hf"}))
    (tmp_path / "model-00001.safetensors").write_bytes(b"identity fixture")
    index = tmp_path / "model.safetensors.index.json"
    for shard in ("model-00002.safetensors", "../outside.safetensors"):
        index.write_text(json.dumps({"weight_map": {"parameter": shard}}))
        with pytest.raises(ValueError):
            module().checkpoint_manifest(tmp_path)


def test_cpu_validation_failure_writes_nonpassing_json_exclusively(tmp_path, monkeypatch):
    p = module()
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    output = tmp_path / "p0.json"
    argv = ["--device", "cuda", "--model", str(tmp_path), "--output", str(output)]
    assert p.main(argv) != 0
    report = json.loads(output.read_text())
    assert report["status"] == "failed"
    assert report["stages"]["objective_ddp"]["status"] == "not_run"
    assert report["stages"]["tiny_gla_inductor"]["status"] == "not_run"
    assert report["error"] and report["environment"]["python"]
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        p.main(argv)
    assert output.read_bytes() == original
