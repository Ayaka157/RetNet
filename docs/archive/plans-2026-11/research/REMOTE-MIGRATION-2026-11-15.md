# Remote migration verification

Verified 2026-11-15, 08:27–08:28 Asia/Shanghai. Scope: read-only SSH,
filesystem, selected SHA256s and runtime inspection. No training, model forward,
tests, tokenization, package installation or instance lifecycle operation ran.

The user reports that the complete original instance data was copied to this
instance and that the original instance has been released. These are user-reported
facts; this check did not compare the complete disks or inspect provider state.

| Item | Current observation |
| --- | --- |
| SSH | `autodl2`, `root@connect.westd.seetacloud.com:31895`; noninteractive key login passed |
| Container | `autodl-container-3fy7tclquf-3a54649b` |
| Project | `/root/autodl-tmp/RetNet` |
| GPU | 2 × RTX PRO 6000 Blackwell Server Edition; 97,887 MiB each, 0 MiB used at inspection |
| Driver | 580.95.05 |
| Python | `/root/miniconda3/bin/python`, 3.12.3 |
| Runtime | torch 2.8.0+cu128, CUDA 12.8 available, 2 devices; transformers 4.57.6; Triton 3.4.0; bitsandbytes 0.50.2; accelerate 1.15.0; safetensors 0.8.0 |
| Project data disk | 83 GiB reported by `df -h`; 7,246,610,432 bytes free (about 6.75 GiB) |
| Processes | TensorBoard/Jupyter services observed; no training or budget-watchdog process observed |

`checkpoints/posttrain/lm8k_gla_chat/model.safetensors` is 1,009,319,056 bytes,
SHA256 `90b655b2c063d1bb314d9598d22b192582ede8cb41fca3c43c871ef89f086236`.
Its config SHA256 is `f609e4ea88ab59417e19d1b3f2e0b37721328250d7f079fa4018f4d1e820ddee`.
Both match the locally retained recovery manifest.

Fresh remote/local hashes also match for these six files:
`retnet_hf/{modeling_retnet,gla_kernel,objective_loss}.py` and
`scripts/longdialog/{__init__,preflight,budget_guard}.py`.
The expected data-pack directories are present. This is a selected-file check,
not proof that every file or training pack is complete.

The initial inspection above is migration evidence. Current execution has resumed
with an armed financial guard, corrected explicit-bash shutdown invocation,
short-stage training and development evaluation. The compiler cache was moved to
the system volume through a symlink to recover data-disk space; FP32 trial output
also uses system-volume storage through its canonical checkpoint path. Actual
provider billing start and fees remain unverified. See the [current status](LONG-DIALOGUE-STATUS-2026-11-14.md)
for gates, results and backup state; migration alone does not establish model ability.
