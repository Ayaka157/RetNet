import json

import numpy as np
import pytest
from retnet_hf.data import ObjectiveBalancedBatchSampler, PackedChatDataset
from scripts.longdialog.build_pilot import build_pilot
from accelerate.data_loader import BatchSamplerShard, DataLoaderShard


def _source(path, code, rows=4, seq_len=4, split="train"):
    path.mkdir(parents=True)
    ids = np.tile(np.arange(seq_len + 1, dtype=np.int16), (rows, 1))
    codes = np.zeros_like(ids, dtype=np.uint8)
    codes[:, 1:-1] = code
    np.save(path / f"{split}.ids.npy", ids)
    np.save(path / f"{split}.wcode.npy", codes)
    with (path / f"{split}.rows.jsonl").open("w", encoding="utf-8") as stream:
        for i in range(rows):
            stream.write(json.dumps({"id": f"{path.name}-{i}", "group_id": f"{path.name}-{i}"}) + "\n")
    (path / "manifest.json").write_text(json.dumps({"tokenizer_sha256": "a" * 64}), encoding="utf-8")


def _dataset(tmp_path, n=6):
    ids_path, codes_path = tmp_path / "ids.npy", tmp_path / "codes.npy"
    ids = np.tile(np.arange(5, dtype=np.int16), (n * 3, 1))
    ids[:, 0] = np.arange(n * 3, dtype=np.int16)
    codes = np.zeros_like(ids, dtype=np.uint8)
    for group, code in enumerate((1, 4, 3)):
        codes[group * n:(group + 1) * n, 1:4] = code
    np.save(ids_path, ids)
    np.save(codes_path, codes)
    return PackedChatDataset(ids_path, codes_path, 4)


def test_balanced_sampler_keeps_all_objectives_on_each_rank_and_update(tmp_path):
    dataset = _dataset(tmp_path)
    sampler = ObjectiveBalancedBatchSampler(dataset, 3, world_size=2, seed=91)
    batches = list(sampler)
    assert len(batches) == 6
    for batch in batches:
        assert len(batch) == 3
        codes = [set(int(c) for c in np.unique(dataset.codes[i, 1:]) if c in (1, 3, 4))
                 for i in batch]
        assert codes == [{1}, {4}, {3}]


def test_accelerate_two_process_batch_shards_keep_mixed_batches_and_equal_lengths(tmp_path):
    dataset = _dataset(tmp_path)
    global_batches = ObjectiveBalancedBatchSampler(dataset, 3, world_size=2, seed=91)
    loaders = [DataLoaderShard(
        dataset,
        batch_sampler=BatchSamplerShard(global_batches, num_processes=2, process_index=rank,
                                        split_batches=False, even_batches=True),
        device="cpu",
    ) for rank in range(2)]
    rank_indices = []
    for loader in loaders:
        batches = list(loader)
        assert len(batches) == 3
        seen = set()
        for batch in batches:
            batch_codes = batch["wcodes"]
            objectives = {code for code in (1, 4, 3) if bool((batch_codes == code).any())}
            assert objectives == {1, 4, 3}
            # Recover row identity from the unique input row index.
            seen.update(int(x) for x in batch["input_ids"][:, 0])
        rank_indices.append(seen)
    assert rank_indices[0].isdisjoint(rank_indices[1])


def test_accelerate_epoch_updates_sampler_without_iteration_side_effects(tmp_path):
    dataset = _dataset(tmp_path)
    sampler = ObjectiveBalancedBatchSampler(dataset, 3, world_size=2, seed=91)
    raw_first = list(sampler)
    raw_repeat = list(sampler)
    assert raw_repeat == raw_first
    assert sampler.epoch == 0
    shard = BatchSamplerShard(sampler, num_processes=2, process_index=0,
                              split_batches=False, even_batches=True)
    loader = DataLoaderShard(dataset, batch_sampler=shard, device="cpu")
    first = [batch["input_ids"][:, 0].tolist() for batch in loader]
    repeated = [batch["input_ids"][:, 0].tolist() for batch in loader]
    assert repeated != first
    assert sampler.epoch == 1
    loader.set_epoch(7)
    assert loader.iteration == sampler.epoch == 7
    second = [batch["input_ids"][:, 0].tolist() for batch in loader]
    assert second != repeated


def test_balanced_sampler_rejects_incomplete_or_mixed_rows(tmp_path):
    dataset = _dataset(tmp_path, n=2)
    with pytest.raises(ValueError, match="too few per-rank"):
        ObjectiveBalancedBatchSampler(dataset, 6, world_size=2)
    codes = np.load(tmp_path / "codes.npy").copy()
    codes[0, 1] = 4
    np.save(tmp_path / "mixed.npy", codes)
    mixed = PackedChatDataset(tmp_path / "ids.npy", tmp_path / "mixed.npy", 4)
    with pytest.raises(ValueError, match="multiple supervised objectives"):
        ObjectiveBalancedBatchSampler(mixed, 3)


def test_pilot_builder_keeps_source_identity_and_disjoint_validation(tmp_path):
    dialogue, memory, lm, validation = (tmp_path / name for name in ("dialogue", "memory", "lm", "heldout"))
    _source(dialogue, 1)
    _source(memory, 4)
    _source(lm, 3)
    _source(validation, 1, rows=2, split="val")
    output = tmp_path / "pilot"
    manifest = build_pilot(dialogue, memory, lm, output, val_dir=validation, expected_seq_len=4)
    assert manifest["objective_rows"] == {"dialogue": 4, "memory": 4, "lm": 4}
    assert np.load(output / "train.ids.npy").shape == (12, 5)
    assert np.load(output / "val.ids.npy").shape == (2, 5)
    rows = [json.loads(line) for line in (output / "train.rows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["objective"] for row in rows] == ["dialogue"] * 4 + ["memory"] * 4 + ["lm"] * 4
    assert rows[0]["group_id"] == "dialogue-0"
    assert manifest["validation"]["provenance"] == "separate caller-supplied held-out pack"


def test_pilot_builder_requires_validation_and_refuses_nonempty_output(tmp_path):
    dialogue, memory, lm = (tmp_path / name for name in ("dialogue", "memory", "lm"))
    _source(dialogue, 1)
    _source(memory, 4)
    _source(lm, 3)
    with pytest.raises(ValueError, match="held-out --val-dir"):
        build_pilot(dialogue, memory, lm, tmp_path / "out")
    output = tmp_path / "not-empty"
    output.mkdir()
    (output / "marker").write_text("preserve")
    with pytest.raises(FileExistsError):
        build_pilot(dialogue, memory, lm, output, val_dir=tmp_path, expected_seq_len=4)


def test_pilot_builder_rejects_actual_train_validation_group_overlap(tmp_path):
    dialogue, memory, lm, validation = (tmp_path / name for name in ("dialogue", "memory", "lm", "heldout"))
    _source(dialogue, 1)
    _source(memory, 4)
    _source(lm, 3)
    _source(validation, 1, rows=2, split="val")
    (validation / "val.rows.jsonl").write_text(
        json.dumps({"id": "leak", "group_id": "dialogue-0"}) + "\n" +
        json.dumps({"id": "heldout-1", "group_id": "heldout-1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="train/validation group leakage"):
        build_pilot(dialogue, memory, lm, tmp_path / "out", val_dir=validation, expected_seq_len=4)


def test_pilot_builder_rejects_tokenizer_mismatch_and_shared_output_path(tmp_path):
    dialogue, memory, lm, validation = (tmp_path / name for name in ("dialogue", "memory", "lm", "heldout"))
    _source(dialogue, 1)
    _source(memory, 4)
    _source(lm, 3)
    _source(validation, 1, rows=2, split="val")
    (validation / "manifest.json").write_text(json.dumps({"tokenizer_sha256": "b" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="different tokenizer SHA256"):
        build_pilot(dialogue, memory, lm, tmp_path / "out", val_dir=validation, expected_seq_len=4)
    with pytest.raises(ValueError, match="paths must be distinct"):
        build_pilot(dialogue, memory, lm, dialogue, val_dir=validation, expected_seq_len=4)


def test_pilot_task_config_builds_opt_in_command_and_explicit_lrs():
    from run_task import build_cmd_full, load_config

    cfg = load_config("tasks/longdialog_pilot_512.json")
    cmd = build_cmd_full(cfg)
    assert "--objective_balanced_batch" in cmd
    assert cmd[cmd.index("--grad_accum") + 1] == "1"
    weights = json.loads(cmd[cmd.index("--objective_loss_weights") + 1])
    assert weights == {"dialogue": 0.5, "memory": 0.3, "lm": 0.2}
    assert cfg["core_lr"] == 2e-6 and cfg["gate_lr"] == 1e-4
