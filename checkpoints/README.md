# checkpoints/ — local model weights (gitignored)

Model weight binaries are gitignored and hosted publicly on Hugging Face ([collection](https://huggingface.co/collections/Ayaka157/retnet-05b-from-scratch-training-line-6afc5fe4007c9acacd1cb52f)).

## Released checkpoints

| Checkpoint | Hugging Face repo | Role | Key result |
| --- | --- | --- | --- |
| **SWA-RetNet-v2-0.5B-Tide** | `Ayaka157/SWA-RetNet-v2-0.5B-Tide` | **Current served default** (SFT v3, 513M, 4k, 5-mode `<|think|>`) | SFT v3 val `dialogue 1.7677`, `lm 2.6420`; 4k `Δ_marginal` EN `+0.0565`; 6/6 anti-echo |
| **SWA-RetNet-v2-0.5B-Base** | `Ayaka157/SWA-RetNet-v2-0.5B-Base` | Clean 4k pre-SFT base (`5.45B` tokens) | 4k val CE mean `2.6035`; 4k `Δ_marginal` EN `+0.0480`, ZH `+0.0332` |
| `v21.3-chat` (legacy) | `Ayaka157/RetNet-0.5B-v21.3-chat` | Comparison slot (`v21`) in `serve/` | 0/18 cap-hit, 0/18 unclosed `<think>`; 4/14 on local comparison suite |
| `v21.1` (legacy) | `Ayaka157/RetNet-0.5B-v21.1` | Legacy repaired scalar RetNet base (504M) | 5-file criterion `2.4885`; 100% live params |
| `v21.2` (legacy) | `Ayaka157/RetNet-0.5B-v21.2` | Legacy 16k research export | 16k LM `−0.69` nat; needle@16k `0.0978 ≈ chance` |

Details: [`../VERSIONS.md`](../VERSIONS.md) §2 and [`../docs/RESULTS.md`](../docs/RESULTS.md). Do not move a checkpoint directory while `serve/` is serving from it.
