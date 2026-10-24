"""E13 的守卫必须由**真实的产线产物**满足，而不是测试手写的 meta.json。

旧 `test_plan_gc.py` 的 4b 直接写了一个 `{"rebuild_cmd": ...}` 的 meta，
但 `build_flat_corpus.py` 从来不写这个键 —— 于是“能证明可重建”这件事，
在真实数据上永远不成立，plan 里 6 个 `gc:true` 的阶段全部释放 0 字节。

这个测试跑真实的 `build_flat_corpus.py`（用临时训练出来的小 tokenizer），
再拿它产出的 meta 去调 `gc_stage`。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from retnet_hf.data import (StagePackedDataset, _manifest_shard_partition,
                            _proves_rebuildable)  # noqa: E402

SEQ = 8

#: The six sources of the real ``data_cache/pretrain_v2/manifest.json``. Shards are
#: named ``<source>_00000.npy``; ``poetry_zh.npy`` has no entry (the real directory
#: contains this unattributable shard).
_REAL_MANIFEST = {
    name: {"runs": [{"tokens": tokens, "docs": 1, "skip_docs": 0, "config": None,
                     "sec": 1.0}],
           "next_skip_docs": 1}
    for name, tokens in (
        ("chinese_fineweb_edu_v2", 1013826215), ("skypile", 504097083),
        ("fineweb_edu", 504765133), ("cosmopedia", 403355751),
        ("wikipedia_zh", 202958320), ("open_web_math", 151922835),
    )
}


def _save_shard(d: Path, name: str, rows: int, seed: int = 0) -> None:
    import numpy as np
    arr = np.random.default_rng(seed).integers(3, 20000, size=(SEQ + 1) * rows,
                                               dtype=np.int16)
    arr[::16] = 2                       # eos every 16 tokens: require_eos default
    np.save(d / name, arr)


def _tiny_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=64, special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"])
    corpus = ["alpha beta gamma delta epsilon zeta eta theta " * 8 for _ in range(50)]
    tok.train_from_iterator(corpus, trainer)
    tok.save(str(path))


def _produce(tmp_path: Path, tokens_per_shard: int = 200) -> Path:
    import build_flat_corpus

    tok = tmp_path / "tok.json"
    _tiny_tokenizer(tok)
    src = tmp_path / "src.jsonl"
    with src.open("w", encoding="utf-8") as f:
        for i in range(20):
            f.write(json.dumps({"text": f"hello world number {i} alpha beta gamma"},
                               ensure_ascii=False) + "\n")
    out = tmp_path / "pack"
    rc = build_flat_corpus.main([
        "--tokenizer", str(tok), "--out", str(out), "--jsonl", str(src),
        "--text-field", "text", "--tokens-per-shard", str(tokens_per_shard),
    ])
    assert rc == 0
    return out


def test_producer_writes_a_rebuild_proof(tmp_path: Path):
    out = _produce(tmp_path)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["rebuild_cmd"].startswith("python scripts/build_flat_corpus.py ")
    assert meta["source_ids"], "source_ids 必须写进 meta（E14 的声明层要用）"
    assert meta["sources"] and meta["text_fields"]
    assert _proves_rebuildable(meta)


def test_gc_accepts_real_producer_meta(tmp_path: Path):
    out = _produce(tmp_path)
    before = sorted(p.name for p in out.glob("*.npy"))
    assert before, "产线应该产出至少一个分片"
    ds = StagePackedDataset([{"name": "p", "data_dir": str(out), "mode": "flat"}], SEQ)
    ds.set_stage(0)
    freed = ds.gc_stage(0)
    assert freed > 0, "真实的产线 meta 仍然被 GC 拒绝 —— E13 的修复没有闭环"
    assert not list(out.glob("*.npy")), "数据分片应当被删除"


def test_gc_accepts_legacy_meta_without_the_new_keys(tmp_path: Path):
    """旧产线的 meta 只有 sources+text_fields，也必须认。"""
    out = _produce(tmp_path)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    meta.pop("rebuild_cmd", None)
    meta.pop("source_ids", None)
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    ds = StagePackedDataset([{"name": "p", "data_dir": str(out), "mode": "flat"}], SEQ)
    ds.set_stage(0)
    assert ds.gc_stage(0) > 0


def test_gc_still_refuses_when_nothing_proves_rebuildability(tmp_path: Path):
    out = _produce(tmp_path)
    (out / "meta.json").write_text(json.dumps({"total_tokens": 1}), encoding="utf-8")
    ds = StagePackedDataset([{"name": "p", "data_dir": str(out), "mode": "flat"}], SEQ)
    ds.set_stage(0)
    assert ds.gc_stage(0) == 0
    assert list(out.glob("*.npy")), "证明不足时不许删"


def test_gc_refuses_a_protected_val_dir(tmp_path: Path):
    """旧 docstring 写了“验证集目录跳过”，代码里没有这条检查（P1-9.5）。"""
    out = _produce(tmp_path)
    (out / "val.ids.npy").write_bytes(b"")          # 名字含 val 也不该被 hash
    ds = StagePackedDataset([{"name": "p", "data_dir": str(out), "mode": "flat"}], SEQ)
    ds.protect(out)
    ds.set_stage(0)
    assert ds.gc_stage(0) == 0
    assert list(out.glob("shard_*.npy"))


# ------------------------------------------------- legacy prepare_pretrain_v2
def _legacy_manifest_dir(tmp_path: Path, extra_shard: bool = False) -> Path:
    """按 ``prepare_pretrain_v2.py`` 的真实布局造目录：shards + manifest.json。

    那个产线不写 meta.json；manifest 里每个来源带 runs（tokens/docs/skip_docs）
    与 next_skip_docs。
    """
    import numpy as np
    d = tmp_path / "pretrain_v2"
    d.mkdir()
    rng = np.random.default_rng(0)
    for name, n in (("chinese_fineweb_edu_v2_00000.npy", 64),
                    ("chinese_fineweb_edu_v2_00001.npy", 48),
                    ("fineweb_edu_00000.npy", 32)):
        arr = rng.integers(3, 20000, size=(SEQ + 1) * n, dtype=np.int16)
        arr[::16] = 2
        np.save(d / name, arr)
    val = rng.integers(3, 20000, size=(SEQ + 1) * 4, dtype=np.int16)
    np.save(d / "fineweb_edu_val.npy", val)
    if extra_shard:
        arr = rng.integers(3, 20000, size=(SEQ + 1) * 8, dtype=np.int16)
        arr[::16] = 2
        np.save(d / "unregistered_source_00000.npy", arr)
    (d / "manifest.json").write_text(json.dumps({
        "chinese_fineweb_edu_v2": {"runs": [{"tokens": 112, "docs": 4,
                                            "skip_docs": 0, "config": None,
                                            "sec": 1.0}],
                                   "next_skip_docs": 4},
        "fineweb_edu": {"runs": [{"tokens": 32, "docs": 2, "skip_docs": 0,
                                  "config": "sample-100BT", "sec": 1.0}],
                        "next_skip_docs": 2},
    }), encoding="utf-8")
    return d


def test_gc_accepts_the_legacy_pretrain_manifest(tmp_path: Path):
    """P0-6 残留：真实 pretrain_v2 只有 manifest.json，GC 必须能释放磁盘。"""
    d = _legacy_manifest_dir(tmp_path)
    ds = StagePackedDataset([{"name": "pretrain", "data_dir": str(d), "mode": "flat"}], SEQ)
    ds.set_stage(0)
    freed = ds.gc_stage(0)
    assert freed > 0, "真实旧产线（manifest.json）仍然删不掉 —— P0-6 没有闭环"
    remaining = sorted(p.name for p in d.glob("*.npy"))
    assert remaining == ["fineweb_edu_val.npy"], f"val 分片必须保留，实际剩 {remaining}"
    assert (d / "manifest.json").exists(), "证明文件本身不该被删"


def test_gc_deletes_only_the_shards_the_manifest_covers(tmp_path: Path):
    """A stray shard must survive — but it must not block the provable shards.

    P0-6 residual: the old rule was all-or-nothing, so one unregistered file in
    the real ``pretrain_v2`` kept all 45 attributable shards (4.55 GB) on disk.
    """
    d = _legacy_manifest_dir(tmp_path, extra_shard=True)
    ds = StagePackedDataset([{"name": "pretrain", "data_dir": str(d), "mode": "flat"}], SEQ)
    ds.set_stage(0)
    freed = ds.gc_stage(0)
    assert freed > 0, "an unattributable shard still blocked reclamation of the provable ones"
    remaining = sorted(p.name for p in d.glob("*.npy"))
    assert remaining == ["fineweb_edu_val.npy", "unregistered_source_00000.npy"], \
        f"only the val shard and the unattributable shard should remain, got {remaining}"
    assert (d / "manifest.json").exists(), "the proof file itself must not be deleted"


def test_gc_refuses_when_no_shard_is_attributable(tmp_path: Path):
    """No attributable shard at all -> refuse as before (unattributable data is not garbage)."""
    d = tmp_path / "orphans"
    d.mkdir()
    _save_shard(d, "poetry_zh.npy", 8)
    (d / "manifest.json").write_text(json.dumps(_REAL_MANIFEST), encoding="utf-8")
    ds = StagePackedDataset([{"name": "p", "data_dir": str(d), "mode": "flat"}], SEQ)
    ds.set_stage(0)
    assert ds.gc_stage(0) == 0
    assert (d / "poetry_zh.npy").exists()
    assert (d / "manifest.json").exists()


def test_gc_on_the_real_pretrain_v2_layout_keeps_poetry_zh(tmp_path: Path):
    """Run the real pretrain_v2 names + real manifest + the plan's exclude.

    The 45 attributable shards must be reclaimed; ``poetry_zh.npy`` (no manifest
    source), the ``*_val.npy`` shards, the excluded ``skypile_*`` shards and
    ``manifest.json`` must all remain.
    """
    import numpy as np
    d = tmp_path / "pretrain_v2"
    d.mkdir()
    for name, seed in (("chinese_fineweb_edu_v2_00000.npy", 1),
                       ("cosmopedia_00000.npy", 2),
                       ("skypile_00000.npy", 3),
                       ("poetry_zh.npy", 4)):
        _save_shard(d, name, 8, seed=seed)
    np.save(d / "fineweb_edu_val.npy",
            np.random.default_rng(5).integers(3, 20000, size=(SEQ + 1) * 4,
                                              dtype=np.int16))
    (d / "manifest.json").write_text(json.dumps(_REAL_MANIFEST), encoding="utf-8")

    ds = StagePackedDataset([{"name": "pretrain", "data_dir": str(d), "mode": "flat",
                              "exclude": ["skypile_"]}], SEQ)
    ds.set_stage(0)
    names = [p.name for p in ds.files()]
    attributable, unattributable = _manifest_shard_partition(_REAL_MANIFEST, names)
    assert unattributable == ["poetry_zh.npy"]
    assert len(attributable) == 2
    # the pure predicate stays strict: it is not silently weakened for gc_stage
    assert not _proves_rebuildable(_REAL_MANIFEST, names)

    freed = ds.gc_stage(0)
    assert freed > 0
    remaining = sorted(p.name for p in d.glob("*.npy"))
    assert remaining == ["fineweb_edu_val.npy", "poetry_zh.npy", "skypile_00000.npy"], \
        f"actual remainder: {remaining}"
    assert (d / "manifest.json").exists()


def test_proves_rebuildable_stays_strict_for_unattributable_shards():
    assert not _proves_rebuildable(_REAL_MANIFEST,
                                   ["chinese_fineweb_edu_v2_00000.npy",
                                    "poetry_zh.npy"])
    assert _proves_rebuildable(_REAL_MANIFEST, ["chinese_fineweb_edu_v2_00000.npy"])
    assert _manifest_shard_partition(_REAL_MANIFEST, ["poetry_zh.npy"]) == \
        ([], ["poetry_zh.npy"])
    assert _manifest_shard_partition({"x": {"runs": []}}, ["x_0.npy"]) is None


def test_proves_rebuildable_rejects_incomplete_manifests():
    """形状不对的 manifest 不是证明；不能因为叫 manifest.json 就放行。"""
    assert not _proves_rebuildable({"chinese": {"runs": []}})
    assert not _proves_rebuildable({"chinese": {"runs": [{"tokens": 0,
                                                          "skip_docs": 0}]}})
    assert not _proves_rebuildable({"chinese": {"runs": [{"tokens": 5}]}})
    assert not _proves_rebuildable({"chinese": "not a dict"})
    assert _proves_rebuildable({"chinese": {"runs": [{"tokens": 5,
                                                      "skip_docs": 0}]}})
