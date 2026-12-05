# retnet/ — legacy v21 core runtime (runtime v2)

Handwritten scalar RetNet core retained for legacy `v21` compatibility and side-by-side comparison serving (`v21.3-chat` slot in `serve/` via `play_v2.py`).
For the current **SWA-RetNet-v2 (513M)** mainline model, see [`../retnet_hf/modeling_retnet_v2.py`](../retnet_hf/modeling_retnet_v2.py).

| File | Role |
| --- | --- |
| `model.py` | Handwritten scalar RetNet: multi-scale decay γ, `GrowthLayerNorm`, `RetNetLM`, parallel/chunkwise/recurrent forms, `generate` |
| `tokenizer.py` | ByteLevel BPE wrapper (legacy 20,000-token vocab) |
| `chat.py` | Single v21 dialogue encoder shared by training and legacy serving |
| `packing.py` | Text cleaning, SFT parsing, and packing helpers |
| `data.py`, `flatdata.py` | Dataset helpers and `int16` flat-shard mmap dataset |

Versions: [`../VERSIONS.md`](../VERSIONS.md) · Architecture: [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) §4.
