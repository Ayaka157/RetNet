# AUDIT_V2 — Independent audit of `Kaggle/202610011026.ipynb` (+ fix review of `202610011026_fix.ipynb`)

Auditor: `notebook-auditor` (T2). Scope: read-only inspection of the notebook, extracted cells, the
reference implementation, the archived init checkpoint and the saved Kaggle run output.
All writes confined to `Kaggle/_audit/`.

Line references are into the extracted cells (`Kaggle/_extract/202610011026.ipynb.cellN.py`); the
same lines exist in `.ipynb` cell 4 unless stated otherwise. Reference files:
`E:\Workspaces\RetNet\train.py`, `E:\Workspaces\RetNet\retnet_hf\modeling_retnet.py`,
`Kaggle/archived/retnet_272m_init_weights/retnet_272m_rp/{config.json,model.safetensors}`
(the exact contents of `MODEL_DIR`), `Kaggle/_extract/cell6_output_dump.txt` (the real Kaggle run).

Reproduction scripts written by this audit: `Kaggle/_audit/checks/` (`harness.py`, `chk_core.py`,
`chk_numerics.py`, `chk_resume.py`, `chk_load_save.py`, `chk_fix_rotary.py`, `chk_gamma_overflow.py`,
`chk_fix_review2.py`). Every number below comes from one of them unless marked *reasoned*.

---

## Verdict

**The notebook is not runnable as-is for a useful training run.** There are three independent
run-killers and one silent catastrophic one, and the fatal failure you see first depends on the
run order:

1. **Fresh Kaggle run (empty `/kaggle/working`)** — the setup path is clean and the run reaches the
   *end of training step 1's logging block*; it then dies as a **native (non-Python) abort in one
   worker during the first step's compile/execute**, which surfaces to the notebook as
   `BrokenProcessPool`. Evidence: `_extract/cell6_output_dump.txt` lines 2–19 (all 8 ranks printed the
   `xm.mark_step()` DeprecationWarning at cell-4 **line 935**, i.e. the step-1 reporting block) and
   line 21 (PID 169 was already inside Abseil's failure handler when the SIGTERM cascade began).
   The first worker's own crash text is **not** in the saved output ⇒ root cause **UNDETERMINED**
   (see Residual risk). This is the first fatal failure of a fresh run.
2. **Any run with an existing `checkpoint-*` directory (i.e. every resume / second run)** —
   `NameError: name 're' is not defined` at cell 4 **line 657** (`_latest_checkpoint`, `re.fullmatch`).
   `re` is imported nowhere in the notebook (all 7 cells); proven by executing the real cell-4
   function. `_latest_checkpoint` is called unconditionally at cell 4 line 874 inside every spawned
   worker, immediately after model/optimizer construction and **before the first forward**, so no
   step ever runs. Note the loop body only executes when a matching directory exists, which is why
   the recorded run (fresh output dir) got past it.
3. **Even if (1) is fixed, the run cannot learn anything**: the shipped checkpoint contains a
   *learned* decay gate above 1.0 (`blocks.12.msr.gamma[10] = 1.0117193`), and the notebook trains in
   `chunkwise` mode, whose state recurrence multiplies by `gamma**64 = 2.108` per chunk over 128
   chunks. `gamma**8192 = 2.83e41` exceeds bf16 max `3.39e38` at chunk ≈113–119 of 128; the notebook's
   own `_chunkwise_retention` then produces `inf`/`nan`, GroupNorm spreads it over the head, and the
   **step-1 loss is `nan`** (measured, scale-robust). Nothing in the notebook guards against this
   (Finding B0).
4. Also latent-but-real: a stray non-numeric `checkpoint-*` directory crashes checkpoint pruning at
   step 500 with `ValueError: invalid literal for int() with base 10` (Finding A3, proven).

What is *correct* in the notebook (do not "fix" it): the chunkwise algebra, the wcode-weighted loss,
the `_xla_checkpoint` usage, the distributed loss mean, the save/load round trip, the dataset row
layout, and the launcher (8 forked workers on 8 chips, confirmed by the run log).

---

## Findings

| # | Sev | Location | Mechanism | Trigger condition | Confidence |
|---|-----|----------|-----------|-------------------|------------|
| **B0** | **B (catastrophic)** | cell 4 `_chunkwise_retention` L216–255 + checkpoint `gamma` | learned `gamma > 1` ⇒ `chunk_decay**128 = gamma**8192 = 2.83e41` overflows bf16 (`3.39e38`); state→inf, output→nan | every run, first forward, at 8K only (4K survives: measured `max|out| = 1.1e20`, analytic `gamma**4096 = 5.3e20`) | **proven** (real checkpoint tensors + real cell-4 method, 3 input scales) |
| **A1** | **A (crash)** | cell 4 L654–660 (`_latest_checkpoint` L657) | `re.fullmatch` with `re` never imported | any run with ≥1 `checkpoint-*` dir = every resume | **proven** (`NameError`, real function) |
| **A2** | **A (crash)** | first step compile/execute | native abort in one worker ⇒ pool teardown ⇒ `BrokenProcessPool` | fresh run, after step 1 graph build | **forensics proven**, root cause undetermined |
| **B2** | **B** | cell 4 L118–123 `_rotations` (+ L97 `inv_freq` bf16) | rotary *phase* computed in bf16: positions are quantised (`torch.arange(..., dtype=q.dtype)` = bf16) and `inv_freq` is a bf16 buffer | every training step (chunkwise too) | **proven** (`max|sin−sin_exact| = 2.0`; 41 % of (t,dim) with err > 0.05) |
| **B3** | **B** | cell 4 L834 (`model.to(dtype=bfloat16)`) + L855–863 (optimizer) | all 271.7 M params and their AdamW moments are bf16; only `gamma` is fp32 ⇒ update resolution = bf16 ulp = 35–71× the LR | every optimizer step | **proven** mechanism (`AdamW` step at `|w|=0.05, lr=1.1e-4` moves 0.0 ulp); end-to-end impact *reasoned* |
| **A3** | **A (crash, conditional)** | cell 4 L680–688 pruning sort | `key=lambda p: int(p.name.split("-")[-1])` over every `checkpoint-*` **directory** | ≥1 stray/non-numeric dir (partial copy, rename, `checkpoint-foo`) present at a save step | **proven** (`ValueError`) |
| **B4** | **C (latent; B for generation)** | cell 4 L159–164 vs L193–261 | `parallel` normalises by `mask/sqrt(sum)` and `scores/|scores|.sum`; `chunkwise` does neither ⇒ the two modes compute different functions (rel. diff 0.997) | `generate()` prefills with `parallel` then continues with the un-normalised state; also makes val-loss incomparable with the reference's parallel eval | **proven** (0.997 rel. diff, run on real code) |
| **B5** | **C** | cell 4 L369–372 + L436–445 | with `return_state=True` (forced for `chunkwise`) the checkpointed block returns `(y, new_state)`; `new_state` is dead, so backward recomputes and back-propagates the whole state path with a zero grad | every step | **proven** (engine passes a zero grad_output, not `None`) |
| **B6** | **C** | cell 4 L919–920 vs `xm.optimizer_step` L923 | `clip_grad_norm_` runs **before** the cross-replica all-reduce ⇒ 8 independent per-rank clips, not one global clip (effective global norm ≫ 1.0) | every step, 8 ranks | **proven** (source order; `reduce_gradients` averages inside `optimizer_step`) |
| **B7** | **C** | cell 4 L726–753 `evaluate` | val loss = mean of per-batch means (each rank-normalised by `w.sum()`), while `train.py` `evaluate` uses one token-weighted mean over the split (`total_loss/total_weight`) | every eval | **proven** (code comparison) |
| **B8** | **C** | cell 4 L554–573 `PackedChatDataset` | layout is correct, but validation is bare `assert` (stripped under `python -O`; the shape-equality assert has no message) | packaging change only | **proven** (dataset headers read directly: `(54015, 8193)`/`(166, 8193)`, `<i2` ids, `|u1` wcodes ∈ {1,2,3}) |

Nothing else in the notebook was found defective; see "Refuted claims" for the claims I explicitly
could not substantiate.

### B0 — the shipped checkpoint's gate > 1 makes chunkwise overflow at 8K (top finding)

* Facts read from `MODEL_DIR` (the real file the notebook loads, `model.safetensors`, 365 tensors,
  all fp32; the notebook's `from_pretrained` loads it with only `lm_head.weight` absent, i.e. tied):
  * `blocks.12.msr.gamma[10] = 1.0117193460464478`; 1 of 320 gates > 1.0; 26 > 0.99; min 0.668011.
  * Config `use_gla=true` ⇒ `gamma` is an `nn.Parameter` and is loaded (cell 4 L90–92).
* Mechanism (cell 4 L226, L252–255): `chunk_decay = gamma**64 = 2.1083` and
  `cur_state = chunk_decay*cur_state + kᵀ(v · value_decay)` for `n_chunks = 128`. Overflow of the bf16 state
  needs `2.1083**n > 3.39e38` ⇒ `n ≳ 113–119`, i.e. positions ≈ 7200–7600 of 8192.
* Measured with the notebook's own `_chunkwise_retention` (bf16, C=64, T=8192, real gamma vector):
  * input scale 1.00 → state `inf`=8192, output `nan`=109 465, `inf`=8 329
  * input scale 0.10 → state `inf`=8 079, output `nan`=48 977
  * input scale 0.01 → state `inf`=674, output `nan`=0, `inf`=128
  * control T=4096 → `max|out| = 1.1e20`, finite (matches `2.1**64 = 5.3e20`); T=1024 → `2.5e4`.
* Why the nan reaches the loss: `_head_group_norm` (L137–145) applies GroupNorm over the whole head
  group, so one inf element turns the head's 128 channels into nan for that row; the residual stream
  carries it to `lm_head`, and `F.cross_entropy` over the flattened batch returns nan.
* Why this is a *checkpoint* problem and not a notebook typo: the gate values are learned, not the
  RetNet initialisation (`1-2^-5-h` = 0.96875 … 0.999999). Under the **parallel** path the two
  normalisations make the decay scale-invariant, so a gate drifting above 1 is harmless there —
  which is exactly the path `train.py` uses by default (`--mode parallel`, and its `evaluate`
  hard-codes `mode="parallel"`). The chunkwise path has no such protection.
* Also note the parallel path is *also* unsafe at 8K with this gate, for a different reason:
  `mask = gamma**delta` overflows **fp32** at `delta > 7628` (fp32 max 3.4e38), the row sum becomes
  `inf` and `inf/inf` = nan (measured: T=8192 parallel `nan`=73 856; T=4096 clean). So "switch to
  parallel" is not a fix either — the gate itself has to be bounded (e.g. `clamp(max=1-1e-4)`,
  or re-parameterise as `1 - softplus(·)`) or the chunkwise state has to be kept in a scale-bounded
  form. **This finding is out of the fix's scope and remains fully present in `202610011026_fix.ipynb`.**

### A1 — missing `import re` (resume-only)

* cell 4 L3–5 and L588–596 import `json, os, typing, numpy, torch, torch.nn, F, Dataset, transformers,
  torch_xla, dataclasses, pathlib, math, random, time, AdamW, DataLoader, DistributedSampler` —
  no `re`. Cells 1/2/5/6 add `json, os, pathlib, inspect, accelerate` and `%pip`. The whole
  `.ipynb` JSON contains `re.fullmatch` once and `import re` zero times.
* Proof: executing the real cell 4 (with the `/kaggle/working` JSON write redirected) and calling
  `_latest_checkpoint(<dir with checkpoint-500, checkpoint-1500>)` raises
  `NameError: name 're' is not defined`. `'re' in globals()` is `False`; `__builtins__` has no `re`.
* When: every worker, cell 4 line 874, *after* `from_pretrained` + `model.to(bf16)` + optimizer
  construction, *before* the first batch. Trigger: **at least one `checkpoint-*` directory** in
  `OUTPUT_DIR`. A fresh `/kaggle/working` has none, which is why the recorded TPU run passed this point.

### A2 — the recorded TPU crash (forensics; root cause undetermined)

Reading `_extract/cell6_output_dump.txt` line by line:

| line(s) | content | reading |
|---|---|---|
| 2 | `[XLA] world_size=8 device=xla:0 model_mode=chunkwise batch/device=4` | launcher worked: 8 forked workers, PJRT ordinals correct (`torch_xla.device()` → `xla:0` per process) |
| 4–19 | 8 × `DeprecationWarning: Use torch_xla.sync instead` at `cell4:935` | all 8 ranks reached **step 1's** `xm.mark_step()` (cell 4 L935, inside `if step == 1 or step % 20 == 0 …`) |
| (absent) | no `[train] step=1 loss=…` | the print is after `float(reduced_loss.cpu())`, which blocks on compile+execute ⇒ all ranks were inside first-step execution |
| 21 | PID 169 `RAW: Signal 15 raised … while already in FailureSignalHandler!` at 05:38:28.534899 | **one worker had already taken a fatal native signal** (its handler was running); its trace URL (`…aa360e7…`) differs from the SIGTERM traces (`…aa8d9ee…`) |
| 25–34 | 7 × `*** SIGTERM received by PID 17x … from PID 14` | PID 14 = the ipykernel; this is `ProcessPoolExecutor` teardown |
| 72–181 | cell-level `BrokenProcessPool` traceback | the *parent* re-raised it, i.e. the parent survived; the worker's own crash text was never captured |

Conclusions: the launch/relaunch hypothesis ("world_size"/"import torch_xla" in the worker) is
**refuted** — the workers ran and printed `world_size=8`, and the note in cell 6 about
`notebook_launcher`/`xmp.spawn` is accurate (verified in `accelerate/launchers.py:138–153` and
`torch_xla/_internal/pjrt.py::spawn/run_multiprocess`: `ProcessPoolExecutor(mp_context=fork)`,
`PJRT_LOCAL_PROCESS_COUNT=8`, user function called with no index). The rendezvous-mismatch hypothesis
is **refuted** too: `xm.rendezvous` is only reached in `_save_checkpoint` (step 500) and resume, and
all 8 ranks were together at line 935. What remains is a native abort whose text is missing; the next
run must capture each worker's stderr to a file (see Verification recipe).

### B2 — rotary phase destroyed in bf16 (cell 4 L118–123, L95–97)

* Code: `position = torch.arange(offset, offset+length, device=device, dtype=dtype)` where
  `dtype = q.dtype` = bf16 (`_project_and_rotate` L132), and `inv_freq` is registered bf16 (L97).
  `theta_shift` then rotates q and k with those phase values.
* Quantities (head_dim = 64, seq 8192, measured against an exact fp32 phase):
  * bf16 positions: first inexact index **257**, 7296/8192 inexact, max error **31.0** (index 4127 →
    4096), `arange(bf16)[8191] = 8192`.
  * `max|sin_nb − sin_exact| = 2.000e+00`, `max|cos_nb − cos_exact| = 2.0`; 41.3 % of all (t, dim)
    entries have error > 0.05 (6.5 % for t < 256, 42.4 % for t ≥ 256); at t = 8191 the phase error per
    dim reaches 9.9 rad.
  * Attention-level effect (same random q/k, both rotated the notebook way vs the fp32 way):
    `q₁₀₀·k₁₀₀` rel. err. mean 0.006; `q₃₀₀·k₀` 0.504; `q₁₀₀₀·k₀` 1.859; `q₈₁₉₁·k₀` 1.438;
    `q₈₁₉₁·k₈₀₀₀` 1.125 (per-head max up to 20.8).
* Trigger: **the training path itself** — `_rotations` is called by every block in every mode,
  chunkwise included (unlike the two arange claims below). The checkpoint's weights were produced by
  the reference implementation, which computes this in fp32
  (`retnet_hf/modeling_retnet.py:106–109`). So this is a genuine train/inference-semantics break, not
  cosmetic: `rel` = the phase error destroys the relative rotation between distant positions for the
  components with `inv_freq ≳ 0.01`, i.e. exactly the long-range attention that the high-gamma heads
  use.

### B3 — bf16 master weights + bf16 Adam moments (271.7 M of 272.3 M params)

* Cell 4 L834 casts the whole model to bf16; L839–842 restores **only** `gamma` to fp32; L853–863 then
  builds AdamW over bf16 params ⇒ `exp_avg`/`exp_avg_sq` are `zeros_like(param)` = bf16, and the
  update `param.addcdiv_(…)` rounds to bf16.
* Measured (CPU AdamW, same hyper-parameters as L855–862, `grad=0.05`):
  * fp32: `w0=0.05, lr=1.1e-4` → `dw = -1.102e-04` (exact).
  * bf16: `w0=0.05, lr=1.1e-4` → **`dw = 0`** (the update is smaller than half an ulp of 0.05;
    the printed `+4.883e-05` is only the bf16 representation error of 0.05 itself).
  * warmup step 1 (`lr = 1.1e-4/300 = 3.67e-7`): bf16 update 0 ulp for all tested magnitudes; the
    first ~100–150 warmup steps cannot move typical weights at all.
  * 200 warmup steps at `lr` ramping to 1.1e-4: bf16 `w = 0.0155640` vs fp32 `w = 0.0126300`
    (bf16 trajectory 40 % away from fp32 on the same data).
  * ulp/lr ratio at the checkpoint's gate values: 35.5×–71×.
* Why this matters beyond the gate: the reference recipe is `torch.autocast(bf16)` with fp32 master
  weights (`train.py --amp` default `bf16`, L80/L363/L391; no `model.to(bf16)` anywhere in
  `train.py`), so the checkpoint was optimised in an fp32-parameter regime. This is the same argument
  the project already made for `gamma` (`archived/FixThis/RetNet_TPU_修复分析报告.md` §2.4/§2.5) —
  it simply was never applied to the other 271.7 M parameters. Confidence: mechanism proven,
  end-to-end trajectory effect reasoned (a full-model A/B is a TPU/CPU-harness job).

### A3 — checkpoint pruning crashes on any non-numeric `checkpoint-*` directory

* Cell 4 L680–688: `key=lambda p: int(p.name.split("-")[-1])` over
  `Path(output_dir).glob("checkpoint-*") if p.is_dir()`. Proven: with a `checkpoint-foo` directory
  present, the real `_save_checkpoint` raises `ValueError: invalid literal for int() with base 10: 'foo'`.
* Trigger: only on a save step (`step % 500 == 0` or an eval step), i.e. after ≥500 steps of work, and
  only if such a directory exists (Kaggle output persistence, a manual rename, an interrupted copy).
  `_latest_checkpoint` tolerates the same directory (it `re.fullmatch`-filters) — so the load path and
  the prune path disagree about what a checkpoint is.

### B5/B6/B7/B8 — smaller items (details above in the table)

* B5: `RetNetBlock.forward` (L369–372) always passes `return_state=True` in chunkwise mode
  (`_forward_hidden` L438–441, `forward` L456–459), so `_block_forward` returns `(y, new_state)`;
  `new_states` is then dropped by `RetNetForCausalLM.forward` (L479). I verified with a custom
  `autograd.Function` that the engine hands the unused output a **zero** tensor (not `None`), so the
  reentrant checkpoint does not crash — but the backward recomputes and back-propagates the full
  128-chunk state path for nothing.
* B6: `clip_grad_norm_(model.parameters(), 1.0)` at L919–920 runs before `xm.optimizer_step` L923,
  and `xm.optimizer_step` performs the reduce *inside* (`xla_model.py::optimizer_step` →
  `reduce_gradients` → `all_reduce(REDUCE_SUM, …, scale=1/count)`). Each rank therefore clips its own
  local norm to 1.0 and the average of 8 clipped gradients can have norm up to 1.0 per rank, i.e. the
  global gradient norm is not clipped to 1.0.
* B7: `evaluate` returns `mean_batch(loss)` where each batch loss is `Σ w·CE / Σ w`; `train.py`
  accumulates `Σ w·CE` and divides by `Σ w` over the whole split. Both are "weighted means", but over
  different denominators; the notebook's val numbers are not comparable with `train.py`'s history
  (and its `mode="chunkwise"` val is not comparable with `train.py`'s parallel val either, see B4).
* B8: `PackedChatDataset` assumes rows are exactly `seq_len+1`. Verified against the archived v11
  dataset (`chat_pack_v11`): `train.ids.npy` `<i2` = int16 `(54015, 8193)`, `train.wcode.npy` `|u1 (54015, 8193)`,
  `val.*` `(166, 8193)`, ids max 19998 < vocab 20000, sampled wcode values ∈ {1,2} (meta.json:
  reply/prompt/plain = 265 219 864 / 144 474 173 / 32 850 858 = all 442 544 895 tokens, i.e. no pad
  code 0 in this pack). So the assertions pass and the layout claim is right; the only defect is the
  bare-`assert` style (`self.ids.shape == self.codes.shape` has no message; `python -O` strips both).

---

## Refuted claims

Claims circulating in the project notes / the lead's analysis that I checked and could not
substantiate. Each carries its own evidence.

1. **"`_decay_mask`'s `torch.arange(length, device=device)` and `_parallel_final_state`'s
   `torch.arange(tgt_len, …)` inherit bf16 and quantise the decay exponents"** (2026-09-09 memory
   items 4 and 5; also the associated "fix" to `dtype=torch.float32`). **REFUTED.**
   `torch.set_default_dtype` only affects *floating-point* factories: under the real cell-4
   environment (`default dtype = bfloat16`) `torch.arange(8192).dtype == torch.int64`, `delta.dtype ==
   torch.int64`, and the full 8192×8192 delta matrix equals the fp32-computed one exactly. The
   reference file uses the same dtype-less arange, so it is not a regression either. These two
   "fixes" are no-ops (harmless, but not bug fixes).
2. **"`evaluate`'s `torch.tensor(float("nan"), device=device)` is a defect because it inherits
   bf16"** (2026-09-09 memory item 6). **REFUTED as a defect.** NaN is NaN in bf16,
   `xm.all_reduce(REDUCE_SUM, nan)` stays NaN, and `float(nan.cpu())` is NaN — identical observable
   behaviour. It is a type-consistency nit, and the branch is unreachable for this dataset anyway
   (val has 166 rows ⇒ 5 batches per rank). (The lead's replacement — raising on a 0-batch loader —
   is a legitimate hardening, not a bug fix.)
3. **"`world_size` is referenced inside a non-master-only path / NameError on non-master ranks"**.
   **REFUTED.** `world_size = xr.world_size()` is bound at cell 4 L764 in function scope; its use at
   L934 (`xm.all_reduce(...)/world_size`) is inside the step-logging `if`, which all ranks enter
   identically (only the `print` is master-gated), and L794/L801 (samplers) also run on all ranks.
   There is no code path where it is undefined.
4. **"`train_worker` must re-import `torch_xla` or `torch_xla.device()` will NameError"** (2026-09-09
   memory item 2). **REFUTED for this launcher.** Kaggle + `PJRT_DEVICE=TPU` takes
   `accelerate/launchers.py:153 → xmp.spawn(launcher, args=(), start_method="fork")` →
   `torch_xla/_internal/pjrt.py::spawn` → `run_multiprocess` → `ProcessPoolExecutor(mp_context=fork)`,
   so each worker inherits the kernel's `__main__` globals, including the module-level
   `import torch_xla` (cell 4 L14) and every class/function defined in the notebook. The recorded run
   proves it: the worker printed `device=xla:0` and executed cell-4 line 935. (The fix's edit 9 is
   still fine as defensive hygiene.)
5. **"`_chunkwise_retention` is not RetNet eq. (7) / diverges from the reference / the GLA gate is
   dead in chunkwise"**. **REFUTED.** In fp64 the reference `_chunkwise_retention` matches the explicit
   causal recurrence `o_t = q_t·Σ_{j≤t} γ^{t−j} k_j v_jᵀ` to `7.1e-14` (state `1.8e-14`) — i.e.
   `cross_decay=γ^(i+1)`, `value_decay=γ^(C−1−i)`, `chunk_decay=γ^C` and the update ordering are
   algebraically exact; the notebook's version is the same algebra (fp32 mask construction, explicit
   bf16 cast, `stack`+`reshape` instead of `cat`+slice) and matches the fp64 oracle to `6.2e-3`
   relative, which is bf16 round-off. The "GLA is dead" claim
   (`previous_analysis/retnet_root_cause.md` §6.1) confuses `g = g_proj(x)` — the *output* gate applied
   as `F.silu(g)*output` for every mode (cell 4 L264–280) — with `gamma`, the *decay* gate, which
   chunkwise uses at L216–226. `previous_analysis` §6.2 ("confirm `GrowthLayerNorm` is really wired")
   is likewise unfounded: `RetNetBlock._norm` (L321–325) and `final_norm` (L394–397) both select it
   when `config.use_growth_ln` is true, as it is in this checkpoint.
6. **"`_xla_checkpoint` may crash on non-tensor args, tuple returns or RNG"**. **REFUTED** against
   `torch_xla/utils/checkpoint.py@r2.7`: non-tensor args are kept in `ctx.inputs`, a tuple return is
   returned and unwrapped normally, `preserve_rng_state=True` stashes `xm.get_rng_state()` and
   restores it through `xm.fork_rng()`, and `xm.optimization_barrier_` is applied on recompute. I also
   verified the one non-obvious case (a second output that no one consumes): the autograd engine
   passes a **zero tensor**, so `torch.autograd.backward(outputs_with_grad, args_with_grad) does not
   raise `grad can be implicitly created only for scalar outputs`. (Manually passing `None` *does*
   raise — which is what a naive reading of the XLA source suggests; the engine does not do that.)
7. **"the reported loss is not a correct mean / grad-accum normalisation is wrong"**. **REFUTED.**
   `loss = outputs.loss / GRAD_ACCUM` then `backward()` and `step_loss += outputs.loss.detach()`, then
   `all_reduce(step_loss / GRAD_ACCUM) / world_size` reproduces exactly `mean over ranks and
   micro-batches`; `GRAD_ACCUM=1` makes the divisions no-ops. The wcode mapping
   (`0→0, 1→1, 2→prompt_loss_weight, 3→1`) and `Σ w·CE / w.sum().clamp_min(1.0)` are **character-for-character
   identical** to the reference (`train.py::code_to_weight` L181–187 and L396–399).
8. **"`save_pretrained` at the end can fail with tied weights"**. **REFUTED** (transformers 4.57.6,
   the version the checkpoint itself records). `save_pretrained(dir, state_dict={k: v.detach().cpu()…},
   safe_serialization=True)` succeeds with tied weights: 24 state-dict keys → 23 tensors in
   `model.safetensors` (transformers drops the tied duplicate), `from_pretrained` re-ties
   (`lm_head.weight is embedding.weight`) and reloads bit-identically (`max|Δw| = 0.0`). Likewise
   `from_pretrained(MODEL_DIR)` works with the checkpoint's own layout: 272 304 448 params, only
   `lm_head.weight` absent from the file (tied), `gamma` still fp32.
9. **"optimizer param groups change on resume"**. **REFUTED as stated; real only across versions.**
   The two groups are rebuilt from `model.parameters()` with a deterministic `ndim` partition
   (`[15, 26]`, `wd=[0.1, 0.0]` on a 2-layer probe; on the real model the same rule applies), the
   real `_save_checkpoint`/`_load_checkpoint` round trip returns the exact `step`/`best_eval_loss`,
   and `gamma` stays fp32 through the reload. A `ValueError: loaded state dict has a different number
   of parameter groups` appears only if the checkpoint was written by a *different* construction
   (proven with 1-group and 3-group loaders against a 2-group checkpoint).
10. **"bf16 γ collapses 12/16 heads to 1.0"** (archived report §2.3). **REFUTED for this checkpoint,
    kept in spirit.** The rounding table is correct *for the RetNet initialisation* (I reproduce
    `1-2^-9 → 1.0`, `1-2^-11 → 1.0`, `1-2^-20 → 1.0`; `1-2^-8 → 0.99609375`; `1-2^-5 → 0.96875`), but the
    checkpoint's gates are *learned*: min 0.668011, max 1.0117193, only 1 of 320 rounds to exactly 1.0,
    26 of 320 are > 0.99. The real damage from leaving them in bf16 is update quantisation
    (ulp/LR ≈ 35–71×), not "no decay at all" — and, ironically, the actual catastrophic behaviour of
    these learned gates is the opposite of decay (B0).
11. **"the mem_budget shows HBM is not the problem (≈7.1 GB of 16 GB)"** — the lead's own claim, which
    I **partly dispute** (not a refutation of a defect but of a conclusion): the budget omits the
    backward terms (grad-of-logits bf16 1.22 GB, the fp32 cross-entropy intermediates),
    the per-block recompute peak ([B,H,T,Vh] bf16 output 134 MB + fp32 GroupNorm input 268 MB + the
    `torch.stack` of 128 chunk outputs), and the 20 checkpointed residual-stream tensors (1.34 GB).
    My own rough forward+backward peak is 8–12 GB of 16 GB, i.e. HBM OOM cannot be excluded as the
    cause of A2. Both numbers are estimates; see Residual risk.
12. **"bf16 `arange` max error is 31.0"** — the lead's number, **CONFIRMED** (my independent
    measurement: argmax at index 4127 → 4096, 7296/8192 inexact, first inexact 257). The fix's comment
    calling 31.0 a "spacing" is mislabelled (spacing is 32 at the top end); minor wording only.

---

## Verification recipe

All commands are PowerShell from `E:\Workspaces\RetNet`; `PY` is
`C:\Tools\Miniconda3\envs\AI\python.exe` (torch 2.10 CPU, transformers 4.57.6, no torch_xla — the
scripts stub it).

```powershell
# 0. static facts (no execution)
Select-String -Path Kaggle\_extract\202610011026.ipynb.cell4.py -Pattern "^import re|re\.fullmatch"
$PY -c "import json;nb=json.load(open(r'Kaggle\202610011026.ipynb',encoding='utf-8'));print(sum(''.join(c['source']).count('import re') for c in nb['cells']))"   # -> 0

# 1. A1  NameError, using the real cell-4 function
cd Kaggle\_audit\checks; $PY chk_core.py          # [S1] RAISED: NameError -> name 're' is not defined
cd E:\Workspaces\RetNet

# 2. B0  checkpoint gate > 1 => chunkwise inf/nan at 8K
cd Kaggle\_audit\checks; $PY chk_gamma_overflow.py
#   -> layer 12 head 10 gamma = 1.0117193460 ; gamma**8192 = 2.83e+41
#   -> seq=8192: state inf=8086, out nan=48897 (scale 0.1); nan=109465 at scale 1.0
cd E:\Workspaces\RetNet

# 3. B2  rotary phase (and the fix's residual gap)
cd Kaggle\_audit\checks; $PY chk_numerics.py      # sections A + B + C + D
cd Kaggle\_audit\checks; $PY chk_fix_rotary.py    # ORIGINAL 2.0e0 / FIXED 2.0e0 after .to(bf16)
cd E:\Workspaces\RetNet

# 4. B3  bf16 AdamW update resolution
cd Kaggle\_audit\checks; $PY chk_core.py          # [S4] bf16 w0=0.05 lr=1.1e-4 -> dw = 0
cd E:\Workspaces\RetNet

# 5. A3  pruning ValueError + resume round trip + cross-grouping resume
cd Kaggle\_audit\checks; $PY chk_resume.py
cd E:\Workspaces\RetNet

# 6. checkpoint load / tied-weight export (reads the real 1.09 GB fp32 safetensors)
cd Kaggle\_audit\checks; $PY chk_load_save.py
cd E:\Workspaces\RetNet

# 7. fix equivalence checks
cd Kaggle\_audit\checks; $PY chk_fix_review2.py   # build_optimizer identical; overflow sweep
cd E:\Workspaces\RetNet

# 8. dataset layout (headers only, no extraction)
$PY -c "import zipfile,re,ast;z=zipfile.ZipFile(r'Kaggle\archived\retnet_v11_8k_dataset.zip');[print(n, ast.literal_eval(re.search(rb'\{[^{}]*\}', z.open(n).read(256)).group(0).decode())) for n in z.namelist() if n.endswith('.npy')]"

# 9. notebook/fix structure
$PY -c "import json,hashlib;a=json.load(open(r'Kaggle\202610011026.ipynb',encoding='utf-8'));b=json.load(open(r'Kaggle\202610011026_fix.ipynb',encoding='utf-8'));print(a['metadata']==b['metadata'], [i for i,(x,y) in enumerate(zip(a['cells'],b['cells'])) if ''.join(x['source'])!=''.join(y['source'])])"   # -> True [0, 4]
```

On-TPU checks that would settle the open items (see Residual risk):

```python
# (a) capture the first worker's native crash instead of losing it:
#     run cell 6 with stderr teed to a file, e.g. inside train_worker at entry:
#     sys.stderr = open(f"/kaggle/working/worker-{xr.global_ordinal()}.log", "a", buffering=1)
#     or start with a 3-step probe: MAX_STEPS = 3 (one compile, one save-free run).
# (b) confirm the nan before the crash: after the first forward, print
#     torch.isnan(outputs.loss).item() and torch.isinf(model.blocks[12].msr.gamma).item()
# (c) confirm the buffer downcast: print(model.blocks[0].msr.inv_freq.dtype) right after
#     model.to(device, dtype=torch.bfloat16)  -> expect torch.bfloat16 on the ORIGINAL and the FIX
# (d) confirm the effective gate: after the first step print
#     model.blocks[12].msr.gamma.max().item()  -> expect 1.0117
```

---

## Residual risk (cannot be validated without a TPU)

1. **The A2 root cause.** The saved output loses the first worker's crash text. Candidates, in my
   order of likelihood: (i) device HBM OOM during first-step execution (see the disputed budget: the
   `logits.float()` fp32 2.44 GB + bf16 logits 1.22 GB + gradient + per-block chunkwise recompute peak
   are the dominant terms, and my estimate is 8–12 GB of 16 GB); (ii) a native XLA/TPU runtime abort
   compiling the 128-chunk × 20-layer unrolled graph (2560 chunk bodies, plus the recompute in
   backward); (iii) a libtpu-level failure. Nothing in the Python layer can distinguish these; only a
   re-run with per-worker stderr capture can.
2. **`XLA_USE_BF16=1` (cell 1 L10)**. I could not verify its precise behaviour on this stack
   (the r2.7 docs URL 404s). If it downcasts f32 ops inside the graph, then the notebook's "fp32
   islands" (gamma, GroupNorm, the `logits.float()` loss) are not actually fp32, which would both
   weaken the gamma fix and change the loss numerics. The notebook uses the flag *and* bf16 weights,
   so it is at best redundant. Needs a TPU probe (`get_stablehlo()` + grep for `f32`).
3. **`torch_xla.sync()` vs `xm.mark_step()`**: `torch_xla/torch_xla.py@r2.7` shows
   `sync(wait=False)` = `_xla_step_marker(...)` + `_run_step_closures()` + `_set_all_reduce_token(None)`,
   and the installed version itself deprecates `mark_step` "Use torch_xla.sync instead". The one
   difference I could not verify is the C++ default of `reset_scope` (mark_step passes `True`
   explicitly) and the dropped `XLA_SYNC_WAIT` override — neither is used by this notebook.
4. **B3 end-to-end impact** is proven only at the optimizer-update level; the full-model loss-curve
   difference between bf16 params and fp32 master weights needs a real run (or a CPU harness with the
   real 272 M model, which `cpu-verifier` owns).
5. **The γ > 1 story of the checkpoint**: that the gate drifted above 1 *because* the parallel path is
   scale-invariant is an inference from `train.py --mode parallel` + the observed values; the
   checkpoint's own training log would be needed to confirm it. The overflow itself does not depend on
   that inference.
6. **`xm.rendezvous` / `xm.save` on TPU**: from the r2.7 source, PJRT `rendezvous` is collective-based
   (`xla_rendezvous`, `mark_step()` inside, global-only) and `xm.save` transfers XLA tensors to CPU
   before `torch.save`; both look correct and the all-ranks/master-only pattern in `_save_checkpoint`
   is right, but I cannot execute it on 8 chips. Same for the `MpDeviceLoader` overlap and the
   first-step compile time (the unrolled loop is a real compile-time risk: 2560 chunk bodies).
7. **Kaggle environment specifics**: `/kaggle/input/datasets/ayaka157/...` mount paths (unverifiable
   locally; consistent across this project's notebooks), the exact `transformers<5` minor version
   (4.57.6 is what the checkpoint records and what I tested against), and whether the session
   itself was terminated externally.
8. **`pip install` cell 2** does not pin torch/torch_xla (correct), but a Kaggle image bump that
   changes the torch_xla minor version could change any of the above.

---

## Fix review — `Kaggle/202610011026_fix.ipynb` (sha256 prefix `f8f1a2aff3f03d…`, 78 001 bytes)

Structural claims independently verified: 7 cells, all cell ids and the notebook metadata identical,
**cells 1/2/3/5/6 byte-identical**, only cells 0 (markdown) and 4 changed; cell-4 diff = 10 hunks
(992 → 1020 lines).

### Fix → finding mapping

| # | Edit (fix cell 4) | Addresses | Verdict |
|---|---|---|---|
| 1 | `import re` (L5) | A1 | **fixed** — I re-ran the fixed `_latest_checkpoint` against a dir with `checkpoint-500/1500` → `(1500, …/checkpoint-1500)` |
| 2 | `inv_freq` registered fp32, non-persistent (L98–101) | B2 (frequency half) | **incomplete** — see gap 1 |
| 3 | `_rotations` fp32 positions, sin/cos cast at the end (L122–133) | B2 (position half) | **incomplete** — see gap 1 |
| 4 | gamma fp32 restore covers Parameter *and* buffer, with a counter (L876–882) | F2 / archived §2.5 | **fixed** (the `assert fixed_gates == len(model.blocks)` is a tautology — it cannot fail — but harmless) |
| 5 | `evaluate` raises on a 0-batch loader instead of returning a bf16 NaN (L775–782) | 2026-09-09 item 6 | **behaviour change, acceptable** — see below |
| 6–8 | `xm.mark_step()` → `torch_xla.sync()` (L786, L963, L1003) | the DeprecationWarning in the run log | **fixed** — `torch_xla.sync` exists in r2.7 and is the sanctioned replacement (verified in source: same step-marker + closures + all-reduce-token reset) |
| 9 | `global torch_xla; import torch_xla` in `train_worker` (L793–795) | 2026-09-09 item 2 | **harmless defensive fix** (redundant under the fork launcher, correct if the launcher ever changes) |
| 10 | `build_optimizer(model)` helper (L716–737), used at L891 | D9 / resume robustness | **fixed and semantically identical** — verified param-set identity: groups `[15, 26]`, member-by-member `is`-identity and order, `wd [0.1, 0.0]`, `lr 1.1e-4`, `betas (0.9, 0.95)`, `eps 1e-8`, identical defaults |
| — | cell 0 markdown: `chunkwise` bullet now says "普通 Python chunk loop, **not** scan" (cell 0 L14) | stale doc | **partially fixed** — see gap 4 |

### Fix review: answers to the lead's four questions

**(a) Does edit 5 (raise instead of returning nan) risk breaking a legitimate run?**
It converts a silent degradation into a hard stop on exactly one condition:
`val_rows < world_size * per_device_batch = 8 * 4 = 32` (with `DistributedSampler(drop_last=True)`
plus `DataLoader(drop_last=True)`). The shipped val split has **166 rows ⇒ 5 batches per rank**, so the
branch is unreachable for this dataset, and for any smaller split a nan/`inf` `best_eval_loss`
comparison would have been silently useless anyway. Recommendation: keep the raise, but make the
message actionable (`drop_last=False` or a smaller `per_device_batch`) — as written it does not say
what to change. One nuance: the raise happens before `model.train()`/`mark_step()`, so the exception
propagates out of `evaluate` and kills the run at the first eval step (step 500) — that is the intent.

**(b) Is `build_optimizer` semantically identical to the inline optimizer?** Yes — proven by
constructing both over the same model and comparing groups (see the table above). Consequences: the
param-group *structure* is unchanged, so a checkpoint written by the original notebook resumes
cleanly under the fix, and the "2 groups vs 1" `ValueError` remains only for checkpoints from a
different construction (which the docstring now documents).

**(c) Anything still missing in `_chunkwise_retention` / `_xla_checkpoint` that can kill the TPU
run?** Yes — **B0**, and it is the most important item in this whole audit: the fix does not touch the
gate, the chunkwise state, or the masks, so with `blocks.12.msr.gamma[10] = 1.0117193` the first
forward at 8K still produces `inf`/`nan` (measured on the notebook's own code, scale-robust). A
working run needs either a bounded gate (clamp/re-parameterise, e.g. `gamma.clamp(max=1-1e-4)` at load
or `1-softplus`), or a chunkwise formulation that keeps the same row-scale invariance the weights were
trained under. `_xla_checkpoint` itself is fine: non-tensor args, tuple outputs, RNG stash/fork and
the unused-second-output case all check out (Refuted claims #6), and `gradient_checkpointing = True`
for all 20 blocks is the right call for the unrolled loop. Secondary: the unrolled 128-chunk × 20-block
graph is a plausible trigger for the A2 native abort; if the next run still dies at first-step
compile, the cheapest probe is a `CHUNK_SIZE=256`/shorter-context run to see whether the graph size
is what kills it.

**(d) The cell-0 markdown edit.** Good but incomplete: the `chunkwise`/scan bullet is now accurate
(cell 0 L14), yet the same cell still claims
`**精度策略：** TPU 使用 XLA_USE_BF16=1 + torch.autocast("xla", dtype=torch.bfloat16)` (cell 0 L20),
while the fixed cell 4 has **zero** `torch.autocast` calls (only two comments saying "autocast
removed"). That line describes a strategy the notebook deliberately abandoned; it should be replaced
by the actual manual-MP description (bf16 weights/compute + fp32 islands for gamma/norm/loss) —
otherwise the next reader will reintroduce autocast and re-trigger the historical scan/autocast crash.

### Fix review: regressions

**None found.** Every hunk is either a strict improvement or a behaviour-preserving rewrite; cells
1/2/3/5/6 are byte-identical; the `sync()` swap is the framework's own recommended replacement; the
optimizer helper is provably equivalent; the markdown change cannot affect execution. The only
new failure mode introduced is the intended `evaluate` raise (unreachable for the shipped dataset).

### Fix review: still open after the fix

| Item | Status in `_fix` |
|---|---|
| **B0** gate > 1 ⇒ chunkwise inf/nan at 8K | **not addressed** (top priority; no fix will train until this is solved) |
| **A2** native first-step abort (cause unknown) | not addressed; no instrumentation added to capture the first worker's crash text |
| **B2** residual rotary corruption via `model.to(dtype=bf16)` casting `inv_freq` | **half fixed**: positions are now fp32, frequencies are still bf16 on the device. Measured: fix = `1.953e-03` when `inv_freq` is fp32 (exactly the lead's number) vs `2.000e+00` after `model.to(device, dtype=torch.bfloat16)`. One-line remedy: restore it in the same loop as gamma (`_b.msr.inv_freq.data = _b.msr.inv_freq.data.to(torch.float32)`, or reassign `_b.msr._buffers["inv_freq"]`), or compute it inside `_rotations` instead of registering a float buffer |
| **B3** bf16 master weights + bf16 Adam moments for 271.7 M params | not addressed (deliberate scope, but it means the run's numerics still differ from the recipe that produced the checkpoint) |
| **A3** pruning `ValueError` on a stray `checkpoint-*` dir | not addressed (one-line guard: `p.name.split("-")[-1].isdigit()`) |
| **B4** chunkwise vs parallel mismatch / `generate()` mixing semantics | not addressed (correctly left alone, but the val-loss incomparability with `train.py` should be documented) |
| **B5, B6, B7** dead `new_state` backprop, per-rank gradient clipping, val-mean definition | not addressed (all C-level) |
| cell 0 still claims `torch.autocast` | not addressed (text) |

### Independent opinion on the lead's question (2) — should `_parallel_retention`'s extra
normalisation be fixed?

**No — do not remove it.** Three reasons, all evidence-backed:
1. It is the *reference* behaviour (`retnet_hf/modeling_retnet.py:143`, identical line), and the
   checkpoint's weights were trained under it, so removing it changes the function a trained model is
   evaluated with.
2. It is what makes the two `γ > 1` gates (max 1.0117193) harmless: with the row normalisations the
   output scale is invariant to `γ**Δ` growth. Removing it makes `parallel` fail at 8K for exactly the
   same reason chunkwise does (my measurement: parallel already returns nan at 8K even *with* the
   normalisation, because the fp32 mask overflows before the normalisation can cancel it).
3. It is not on the training path, so it costs nothing today.
What *should* change — in a follow-up, not in this fix — is the chunkwise direction: either bound the
gate (`γ ≤ 1`), or make chunkwise carry the same per-row normalisation so the two modes agree (which
would also make `generate()`'s parallel prefill + recurrent continuation coherent, and would make the
notebook's val loss comparable to `train.py`'s).
