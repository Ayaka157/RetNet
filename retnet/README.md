# retnet/ — core runtime (runtime v2, live)

The handwritten RetNet core shared by serving and tooling: tokenizer, chat encoding, packing, datasets
and the model math. This is a **source** package (tracked in git); the only generated content is
`__pycache__/`, which is regenerable.

| File | Role |
| --- | --- |
| `model.py` | retention / multi-scale decay γ / `GrowthLayerNorm` / `RetNetLM`, three forward forms, `generate` |
| `tokenizer.py` | ByteLevel BPE wrapper (vocab 20,000) |
| `chat.py` | the single dialogue encoder used by both training and inference (persona + turn format) |
| `packing.py` | text cleaning, SFT parsing, packing helpers |
| `data.py`, `flatdata.py` | dataset helpers and the int16 flat-shard mmap dataset |

Canonical status: **live**, part 1 of 10. Version: runtime v2 ([`../VERSIONS.md`](../VERSIONS.md)).
Architecture details: [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md). No duplicate copy exists —
the old `legacy/` snapshot is archived under `../archive/20261028_reorg/legacy_dir/`.
