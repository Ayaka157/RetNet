# REVIEW-B — systems/architecture review of `docs/plans/long_context/PLAN_v1.md`

Reviewer B, 2026-10-27 20:40–21:35. Read: `PLAN_v1.md` (§0, §2–§4, §7–§8, §10, B), `CODE_BASE.md`,
`RUN_STATE.md`, `retnet_hf/{modeling_retnet,retention_fast,plan,train,data}.py`, `run_task.py`,
`scripts/repair/{plan_eval,plan_build_data,plan_surgery}.py`, v22 references. No GPU, no training, no
writes outside this file. **Verdict: APPROVE-WITH-FINDINGS** — the route and budget are sound, but two
blockers must be fixed in v2 before the P0 GPU gate: (B1) the long-doc training data as specified is a
concatenated flat stream, so most 16 k training windows straddle documents and the central mechanism
("train on 16 k documents") is not actually implemented; (B2) the γ-candidate measurement evaluates a
different model than training (bf16 vs fp32 γ), which makes C2/C3 indistinguishable and the step-0 cost
gate invalid.

## BLOCKERS

**B1 — long-doc training windows are not within-document (`§3.2 L434-436`, `§3.4 L480-484`;
`retnet_hf/data.py:89-160`).** The spec writes each document as `text+eos` into one continuous flat
int16 stream and relies on `_FlatStage`, which slices the stream every `seq_len+1` tokens
(`data.py:92` "行数 = 每个分片 len//(seq_len+1)"), with window boundaries wherever they fall. With
16,385-token windows and documents of 4 k–8 M tokens, a large fraction of A1/A2 windows are
multi-document (replay-like), so the model is not trained on genuine 16 k dependencies — exactly the
failure mode this phase exists to remove. The plan's own by-position eval is within-document
(`§8.1b`), which makes the train/eval distribution mismatch worse. Required in v2: (i) make the
long-doc pack **window-aligned** — emit per-document 2-D rows `(n_docs, k·16,385)` or pad each long
document with eos to a multiple of 16,385 and start every window at a document start; (ii) define the
train pack as packed rows (`mode:"packed"` with `train.ids.npy` + `train.wcode.npy`) instead of a flat
stream, or add a pre-GPU check computing **% of A1 windows fully inside one document** with a gate
(e.g. ≥90 % A1, ≥60 % A2); (iii) the long-doc shard build and `audit` must print this fraction.
Also note the `_FlatStage` consequence for replay: replay packs can stay flat (multi-doc is correct
there), but they must not share the pack builder with A1.

**B2 — γ calibration is measured in bf16 while training uses fp32 γ (§2.2 L224-243, §4.2 L561-564,
§8.1a; `retnet_hf/train.py:486-498`, `scripts/repair/plan_eval.py:54-71`).** The base checkpoint is
fp32 (`v21_export`: 365 tensors all fp32, 20 `blocks.*.msr.gamma` keys — I verified), and the non-GLA
training path loads `from_pretrained(model_dir)` **without** a dtype argument (`train.py:498`), so γ
stays fp32 and is genuinely learnable. But every evaluator loads `dtype=bf16` (`plan_eval._load`;
`longctx_eval` spec §8.3 reuses it): bf16 has ulp 2⁻⁸ ≈ 0.0039 in [0.5,1), so
`0.9999` and `0.99995` both round to **1.0**, the C1/C2/C3 candidates become the same function in the
measurement (C2 and C3 differ only by target), and `GammaGuard`'s `1−1e-6` clamp also rounds to 1.0.
The step-0 2 k-criterion cost and the by-position "does calibration help" gate would therefore be
measured on a *different* function than the one trained. Required: (i) evaluators reload
`blocks.*.msr.gamma` from the safetensors file as fp32 and pin it before `.to(device)` (same pattern as
the GLA `reload_gates_fp32`, script-side; assert γ == manifest values); or run the candidate matrix
with `--dtype float32`; (ii) `calibrate_gamma.py` must assert the source config has `use_gla=true`
(γ is an `nn.Parameter`, `modeling_retnet.py:109-111`; if false it is a buffer and the edit/optimiser
path differs); (iii) G0/G1 must record the training model's γ dtype (fp32 expected) and the evaluator
must match it.

## MAJOR

**M1 — calibration key-count assert is wrong (`§4.2 L561-562`).** "assert `torch.equal` on the other
364 keys" cannot be right: the export has **365 keys of which 20 are `blocks.*.msr.gamma`** → 345
non-γ keys. Appendix B.2 must say "365 keys total, exactly 20 γ keys replaced, the other 345
torch.equal"; otherwise the calibration test either fires spuriously or compares fewer keys than
intended (a silent corruption path).

**M2 — `val_16k_flat` / `chat16k` file contract missing (`§3.2 L429-431`, `§3.3 L461`, `§4.3 L586`).**
`train.py:686` hardcodes `PackedChatDataset(val_path/"val.ids.npy", val_path/"val.wcode.npy",
seq_len)` which asserts `rows == seq_len+1` (`data.py:24-25`) — this is exactly v22 attempt #2's
`rows are 2049 wide, expected 16385`. The plan says "270 × 16,385 int16 + ones wcode" but never names
the files/dtypes. Required in v2: exact filenames (`val.ids.npy` `(270,16385)` int16,
`val.wcode.npy` same shape uint8/int8), and the same for `chat16k`
(`train.ids.npy`+`train.wcode.npy`, `(32724,16385)`), plus `audit` checks on both; add the analogous
contract for probe/8k-fallback val dirs.

**M3 — eval-token accounting is off by ×2 (`§2.3 L269`, `§2.4/§6`, `run_task.py:123`).**
`run_task.py` hardcodes `--eval_batches 40`; with 2 ranks × 40 batches × batch 2 the run evaluates
~160 rows = 2.6 M tokens per eval, not "40×2 = 80 rows = 1.31 M". Verify the actual loop, then either
set `eval_batches=20` (80 rows total) or update the 8 % in-run-eval overhead and the expected eval
seconds in §6; at 16 k an eval is 2.6 M tokens ≈ 28 s of the 65,536-token-equivalent budget, so the
error is small in ¥ but real in the gate cadence (evals every 1,000 steps).

**M4 — probe-plan `save_steps=0` is risky (`§4.3 L589-591`).** `TrainingArguments(save_strategy="steps",
save_steps=0)` is accepted by transformers 4.57 (I checked), but `plan.py` then sets
`state.save_steps=0` (`plan.py:347`) and HF's default flow may divide by it / save every step. Use a
large sentinel (`save_steps=10**6`, `save_total_limit=1`) for the probe plans instead of 0, and add
`--dry` + one-step smoke to G0.3.

**M5 — the 16 k ctx-ablation data source is a proxy, not the metric the plan describes
(`§8.1d`, `§8.3`).** `plan_eval --seq-len 16384 --ctx-ablation` slices the 2 k val streams
(I verified: `*_val.npy` are 1-D int16 streams, so it runs) — but those windows are taken across
document boundaries (flat stream), unlike the within-document by-position metric, and the 2 k val
stream is only ~1.9 M tokens for CFE (≈116 windows at 16 k) — enough statistically but it is a
different distribution. The gate should be explicitly labelled "flat-window 16 k marginal proxy";
the primary long-context gate remains the within-doc by-position loss. (Also confirm the repaired
B-A1 geometry at 16 k: `ctx512_arm_start(cut)=cut-256`, plan §8.1(d)'s "offset S−512" is consistent.)

**M6 — budget basis needs reconciling (`§6.1/6.2 vs RUN_STATE.md`).** The plan tiers against a
"¥144.50 balance"; `RUN_STATE.md` (20:07) projects a ¥267.76 balance with repair spend still running
and R2/export/gates pending. Tier 0 (¥59.2 + ¥10 reserve) fits either way, but §6.1 must state the
*actual* balance at execution minus repair's final spend, and the ¥60 cap must not be reachable
before repair's G3/G4 are billed — otherwise the LC phase could silently overrun the project cap.
Also state that the 8 % overhead already inside ¥38.53/1B is reused (it is).

**M7 — chat16k re-slicing loses per-row semantics (`§3.3 L460`, `§3.4 L491-493`,
`data.py:51-64`).** Re-cutting 2,049-wide packed chat rows into 16,385-wide rows crosses many original
rows; wcodes `{0 pad,1 reply,2 prompt,3 plain}` are per-token, so crossing prompt/reply boundaries is
legal but changes the prompt/reply weighting for the A3 stage. The spec says "only pad removed before
re-cutting" and audit checks "wcode∈{1,2,3} and no pad", but does not define what happens at the
junction (keep per-token codes is fine; but then a window can start mid-prompt). Required: state the
rule, compute the achieved reply-token share after re-cutting and gate it (e.g. ≥55 % reply), and add
it to the `audit` output.

## MINOR

- m1 (§2.2 L227-229): candidate targets `0.9999/0.99995` are only representable in fp32 γ — after the
  B2 fix they are fine; note C1's "20 heads" and C3's "40 heads" use the same target, so C2 vs C3
  differ only by target — the step-0 cost gate may pick C2 over C3 on noise; report both deltas and a
  tolerance (±0.01) before ranking.
- m2 (§2.2 L231-243): "top-k heads by current γ" is simple but not obviously optimal (γ-largest heads
  may be the least data-driven), and the plan's fallback is C0; acceptable, but record per-head
  γ-before/after and the *effective* inter-chunk decay in the manifest.
- m3 (§2.4 L285-299): the memory fit is derived from 2 k runs and the 16 k row is backed by the v22
  attempt (81 GiB, old trainer). At 16 k × batch 2 = 32,768 tokens/GPU the activation tensors are
  indeed token-linear for this kernel (`inner = B·H·L·C`, `T` only `H·(nc+1)·nc` — I read
  `retention_fast.py:95-180`), so the envelope is credible, but P0 must record
  `torch.cuda.max_memory_allocated` and the OOM fallback order (batch 1 + grad_accum 2, then
  `--grad_checkpoint`) must be measured, not assumed.
- m4 (§2.6 L320-340): persistent cache + eager-first + 200 compiled steps is the right v22
  post-mortem; add a check that the *real* run reuses the same `TORCHINDUCTOR_CACHE_DIR` (compare
  cache mtime/size before launch) — otherwise first 200 steps pay compile again.
- m5 (§8.1c): the 10 digit token ids (1907/378/…) and the needle insertion "position round(d·(S−len(
  needle)−len(query)−4))" must be defined w.r.t. truncation to `S+1` tokens; B.5 covers ids and
  determinism; add an explicit "needle arm forward uses exactly S+1 tokens" test.
- m6 (§8.1e): chat-val recipe is versioned in `scripts/longctx/chat_val.py`; anchor 2.4741 ±0.002 ✓
  (matches the executor's v21 measurement).
- m7 (§4.2 L549-556): `calibrate_gamma.py` should also write a sha256 of the source checkpoint and
  refuse a source whose `model.safetensors` hash differs from the G3/G4 export record (chain of
  custody), and `--audit-only` should fail if the C-end export is absent (the plan assumes
  `checkpoints/retnet_500m_repair_heldout`; not present on this machine, expected on the instance).
- m8 (§4.4/§8.2): export `verify_export` = 365 keys is correct for this architecture (I verified
  365 keys / 20 γ), but the runbook's inline `struct` check should also assert
  `not any(k.startswith("_orig_mod."))` and `len(ks)==365` — it currently only prints.
- m9 (§4.5 S7): "calibrated-head median <0.999" monitoring is measured by `GammaGuard` on the
  **training** model (fp32) — good; state explicitly that the gate reads the in-run `[gamma]` line and
  not an offline bf16 read, to avoid the B2 class of mistake.

## Required changes for v2 (blocking set)

1. B1: within-document 16 k training windows (packed per-doc rows or padded/aligned packing) +
   `audit` prints the within-doc window fraction + gate; keep replay flat.
2. B2: fp32 γ in every evaluator (reload+pin, like `reload_gates_fp32`) or float32 candidate matrix;
   assert source `use_gla=true`; record training/eval γ dtype at G0/G1.
3. M1: fix calibration manifest/assert arithmetic (365 keys total / 20 γ / 345 others).
4. M2: exact `val.ids.npy`/`val.wcode.npy` (+ `train.*` for chat16k) filenames, shapes and dtypes in
   §3.2/B.1 and the data `audit`.
5. M3: eval-batch accounting (or set `eval_batches=20`); M4: probe `save_steps` sentinel.
6. M6: budget/balance reconciliation with `RUN_STATE.md` before the ¥60 cap is armed.

The "no `retnet_hf` change" claim is **plausible and I found no hard blocker**, on the condition that
the data/evaluator contracts above are implemented: the kernel is length-agnostic
(`retention_fast.py:103-104` only requires `L % 128 == 0`), the rotation is generated on the fly
(`modeling_retnet.py:166-169`), the trainer reads `seq_len` from the plan, and the only new code is
script-side. The two class of risks the plan underestimates are (i) data *alignment* (B1) and
(ii) evaluation dtype (B2) — both are cheap to fix before the GPU is switched on.
