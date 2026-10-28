# legacy_root/ — old root entry points (archive)

`train.py` (handwritten training entry) and `play.py` (interactive inference for old `model.pt` checkpoints)
are the old root-level entry points. They are superseded by the mainline: `run_task.py` (training launcher,
with `retnet_hf/`) and `play_v2.py` (chat prompt encoder used by `serve/`).

They are kept as history because they document the local-training era and the first handwritten checkpoints.
No current command imports them. Current entry points: [`../../../RUNBOOK.md`](../../../RUNBOOK.md),
[`../../../CANONICAL.md`](../../../CANONICAL.md).
