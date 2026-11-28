# RetNet 2k/8k training handoff

**Date:** 2026-11-22 Asia/Shanghai  
**Objective:** Recover grounded conversation at 2k and 8k. Resume with direct 8k training on the evidence-backed branch. Keep short-dialogue and general 2k checks in the evaluation. Direct 8k conversational acceptance remains open. The approved plan gates 16k on 8k acceptance.

## Checkpoints and measured results

All references below are relative to `E:\Workspaces\RetNet\checkpoints\run_artifacts\longdialog_grounded_action_20261122`. The workspace entry points to `D:\RetNet-backups`. Checkpoint numbers are local to each run.

| Role | Checkpoint | Verified evidence |
| --- | --- | --- |
| Direct 8k continuation | `remote_dialogue_breadth_stage/checkpoint-528` | English 8k topic lookup 29/30 and 14/15 complete pairs. Chinese 8k direct choice 13/32 and 3/16 complete pairs. Chinese 8k condition and choice together 12/32. |
| General 2k comparison | `remote_native_recovery_stage/checkpoint-880` | General 2k 16/34, English 8k topic lookup 28/30, Chinese 8k direct choice 11/32. Also the starting weights of the sixth run. |
| Additional specialist comparison | `remote_broader_followup_stage/checkpoint-528` | Taskmaster 8k exact recall 11/32, with 2/16 complete pairs and 0/32 with only recent history. |

The sixth run completes 528 optimizer updates on two RTX PRO 6000 cards in 1,731 seconds, scheduling 54.64M non-padding inputs. Six runs total 3,552 updates and 343.86M scheduled non-padding inputs. The sixth run's 4.45M-token language loss is 2.5574 nat, from 2.5601 at the input. General 2k is 15/34 at step 176, 12/34 at step 352, and 11/34 at step 528. Open dialogue and independent follow-ups produce 0/20 and 0/6 clear passes at all three sixth-run checkpoints. Sixth-run Taskmaster 8k is 10/32 with 2/16 complete pairs, and LongMemEval confirms 0/36 full-history answers and 0/4 open preferences. Structured 8k lookup and choice are the verified gains. The general conversational gate remains unmet.

## Resume

1. Check the recorded shutdown receipt, remaining phase allowance and the current instance from AutoDL. The restored alias is `autodl-gpu`. Verify the SSH endpoint after restart, then use `nvidia-smi` and check free space. The remote repository is `/root/autodl-tmp/RetNet`. The last data-disk check found only 133 MiB free. Use `/dev/shm` for temporary inputs and restore them from local backups after each restart.
2. Start the direct 8k continuation from sixth-run step 528, with the third-run step 880 and fifth-run specialist as frozen comparisons. The standing training mix includes 2k/4k/8k paired memory and LM replay. Prioritize broadening evidence-dependent 8k answers and the 8k independent Taskmaster and LongMemEval controls. Measure fixed 2k scores, natural responses and full five-file language loss to catch regressions. The user prefers proceeding directly at 8k where the evidence supports it.
3. The sixth-run directory has `train.json`, `run_mixed.sh`, training scripts, `pack/` with the full local arrays, `choice_labels.npy`, frozen `*.jsonl` cases, and `planned_exposure.json`. `stage_inputs.tar.gz` is a delta bundle. Its `compose_pack.py` needs the exact fifth-run base pack, locally `oasst_broader_replay_inputs/pack`. With an empty remote RAM filesystem, stage the full sixth-run local pack or stage the base before composing. Verify every SHA256 before launch. `remote_artifacts.tar.gz` and `selection_artifacts.tar.gz` contain raw generations and logs. Checkpoint folders have `verified.sha256`. The step-176 analysis folder contains weights, configuration and training-state metadata. Steps 352 and 528 include optimizer and RNG state.
4. Use local `C:\Tools\Miniconda3\envs\AI\python.exe`, remote `/root/miniconda3/bin/python`, and `RETNET_FAST_CHUNKWISE=1` for training. Leave `RETNET_FUSED_CE` and `RETNET_ALLOW_FUSED_CE` unset. Check finite losses on both ranks and a real parameter update at startup. Do not interrupt the local demo at `127.0.0.1:8077`. Keep logs and checkpoint transfers off `C:`. Record results in the [progress log](LONG-DIALOGUE-PROGRESS.md).

## Data preparation and storage

`checkpoints/run_artifacts/source_input/coedit_e9a255c` holds a pinned editing source and guarded candidate pairs for applying the final request to a prior assistant draft. The broad candidate pool has 4,200 training pairs and 144 source-validation pairs. Reference review of 18 stratified examples yields seven clear accepts, five borderline and six rejects. Applying structural guards to the full source yields 2,395 English training candidates and 32 source-validation candidates. These are untrained candidates and still need semantic review, especially before using them for open dialogue. [Pinned CoEdIT release](https://huggingface.co/datasets/grammarly/coedit/tree/e9a255c33ef910bc33a9d2b522653fa87521583e)

The old `C:\Users\Ayaka157\RetNet-backups` path is a junction to `D:\RetNet-backups\local_runs`. The model, data and backup paths are accessible through the workspace's `checkpoints/run_artifacts`. C had about 62 GiB free after the verified move. E has about 10.2 GiB free after deduplicating five byte-identical exports. The migration and deduplication receipts are in `checkpoints/run_artifacts/storage-migration-20261122`.

## Session close

The shutdown command succeeds at 12:56:15 Asia/Shanghai after the local checkpoint files and both evaluation archives pass SHA256 validation. Two subsequent SSH probes close without connecting. The instance is retained for restart. The conservative phase estimate is **¥217.76 of ¥220**, using the supplied rate of ¥16.72/hour and the 08:06:14 start anchor. The provider's billed amount remains unverified. The close record is `remote_dialogue_breadth_stage/session_close.json`. The user requests pausing the goal at this point.
