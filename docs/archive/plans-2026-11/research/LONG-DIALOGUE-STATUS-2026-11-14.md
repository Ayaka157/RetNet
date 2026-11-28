# Long-dialogue implementation status

Updated 2026-11-15, Asia/Shanghai. Goal: direct 8k conversational continuity,
then 16k only after the 8k gate passes. Neither length is certified. The released
v21.3-chat demo remains unchanged.

## Current decision

**End this pilot branch: no further training.** The final FP32-core trial fails
content and criterion-retention gates. Necessary full-state backup is complete and independently verified. The provider
shutdown command returned 0 at 11:20:36; subsequent SSH connections closed. Billing remains unverified. See the [pilot report](LONG-DIALOGUE-PILOT-2026-11-15.md)
for results and preventable preflight/scheduling gaps.

The user resumed autonomous execution on the replacement two-GPU instance.
GPT-6 Luna workers execute bounded tasks; root reviews results and controls GPU
launches. Preserve the instance through recoverable failures, avoid charged idle
time, and copy necessary analysis material before shutdown. The original instance
was released by the user after copying its data.

Short-range content gates remain binding: at least 60% held-out semantic success,
at least +25 percentage points over the same base, at least 40% in every skill,
and at least 70% fact/update grounding. Inspect both raw and deduplicated skill
rates. Retain the five-file 2k criterion within +0.05 nat and allow at most two
new clear failures on 20 independent natural-dialogue cases. Frozen rubrics and
identities are in `logs/longdialog/resume_20261115/GATES.md` and adjacent manifests.
Do not advance to longer sequences while content gates fail.

## Offline follow-up

Actual packed-label audit and two CPU training-prompt comparisons are complete:
correct final-answer supervision is present; seed 0/2 -> final 2/2 on the sampled
training prompts. This is evidence of fitting two examples, not held-out success.
The frozen repair/role failures remain. Broader data qualification and real
full-model training/inference-path checks remain pending. No new paid GPU startup
is scheduled. Evidence is in `offline_supervision_audit.json` and
`offline_train_fit_summary.json` under the current raw-evidence directory.

## Verified execution

- `ssh autodl2`: replacement instance, project `/root/autodl-tmp/RetNet`;
  two RTX PRO 6000 Blackwell 96GB GPUs. Existing Torch 2.8.0+cu128 environment.
  Selected model/config/runtime hashes match; a whole-disk copy is user-reported,
  not independently verified.
- Real two-rank objective loss/gradient checks and tiny GLA compiler checks pass
  with `TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1`. The legacy default-BF16 compiler
  failure remains evidence; these checks do not certify the entire 0.5B path.
- Actual Linux two-rank HF data-loader probe passes: equal lengths, disjoint rank
  samples, deterministic epoch behavior. Accelerate owns the single sharding step.
- Latest integrated local CPU suite: **440 passed, 1 skipped**; the skip is the
  installed Windows Gloo limitation. Later historical-split tests also pass.
- Objective-balanced dialogue/memory/LM batches, group/tokenizer guards and
  objective-independent criterion evaluation are implemented. Training uses
  FAST_CHUNKWISE; both fused CE switches remain unset. Evaluation is FP32 greedy.

## Data and current results

The immutable V4 512-token learning pack has 513 training rows: 93 dialogue
(51 qualified natural parents plus 42 distinct authored dialogue messages),
100 memory and 320 LM replay. Training contains 439 groups; validation contains
139 groups. Historical training groups are excluded from evaluation. The frozen
development skills have 84 raw cases but only 38 distinct prompts; natural
development has 20 cases from 20 independent/near-duplicate clusters. Authored
procedural results are diagnostics, not population or release estimates. Final
cases have not been used for tuning.

| Candidate | Optimizer updates in stage | Full five-file 2k criterion | Semantic skills |
| --- | ---: | ---: | --- |
| Initial GLA seed | 0 | 2.559538 | 12/84 raw; 5/38 distinct |
| V4, BF16 core, core LR 3e-6 | 128 after the 32-update probe | 2.5699 | 12/84 raw; 5/38 distinct; content gate fails |
| V4, BF16 core, core LR 1e-5 | 512 after the 128-update stage | 2.581140 | 31/84 raw; 18/38 distinct; content gate fails |
| V4, FP32 core / BF16 compute, core LR 1e-5 | 256 after the 512-update stage | 2.700962 | 43/84 raw; 24/38 distinct; content and retention gates fail |

The 128-update candidate has one new natural-dialogue failure versus the seed,
within the retention threshold, but retention alone cannot pass the content gate.
The 512-update candidate also passes the criterion-retention threshold and has
6/20 natural successes versus 3/20 for the seed, with no new paired failures.
Commitments and entity binding improve, but correction and role continuation
remain at zero on this diagnostic. No longer-stage launch follows. An isolated
AdamW8bit probe confirms sub-ULP BF16 updates can vanish. The default-off FP32 core
storage option passes tiny load/autocast/backward/update tests. The 256-update
full-model trial completes, but its criterion delta is +0.141423 (limit +0.05).
Repair and role-boundary success remain zero. This is not proof
that rounding explains every full-model error.

Batch scanning on one GPU found no throughput improvement from per-card batch
12 to 24/48 at length 512. The two-rank B12 runs use about 25.7 GiB per card;
this is observed usage, not an instrumented peak. GPU busy-time utilization is
not a percentage of theoretical FLOPS. DDP replicates the model on each card;
the two memory capacities are not automatically pooled.

## Budget and recovery

Approved total remains **CNY 550**: pilot cumulative 80, 8k cumulative 220,
conditional 16k additional 300, reserve 30. Dual-instance price is CNY 16.72/hour
for both GPUs together. Latest user screenshot reports CNY 540.07 balance;
provider fees/start time have not been independently verified.

The session financial guard used a conservative 08:00 billing anchor, CNY 20 prior
planning bound and CNY 60 session cap. Its scheduled backup notice was 11:10:18; shutdown-request
deadline was **11:30:18 on 2026-11-15 Asia/Shanghai**. These are accounting bounds,
not measured fees. A rolling backup must not create the final shutdown ACK.

Checkpoints32/128 have exact local models and small metadata; their optimizer
states are not local. BF16 checkpoint 512 and final FP32 checkpoint 256 each have
all eight resume-required files locally and independently matched against remote
SHA256s. The raw experiment snapshot verifies 114 files / 7,604,074 bytes; source
and data provenance has 134 files / 57,078,706 bytes. All 11 checked runtime sources
match the remote versions. Environment version inventory is also local.

Shutdown was requested only after those checks: explicit `/bin/bash /usr/bin/shutdown`
returned 0 at 11:20:36, and a subsequent SSH command was closed by the gateway.
No instance/disk release was requested. Actual provider billing remains unverified.
Estimated GPU charge is 55.90 CNY from the conservative 08:00 anchor (51.15 from
observed container start), with a 75.90 CNY cumulative pilot planning bound including
the 20 CNY prior bound. Work on this branch is complete; no further training is planned.

Plan: [PLAN-longdialog-2026-11.md](../PLAN-longdialog-2026-11.md).
Outcome: [LONG-DIALOGUE-PILOT-2026-11-15.md](LONG-DIALOGUE-PILOT-2026-11-15.md).
Raw evidence and shutdown receipt: `logs/longdialog/resume_20261115/`.
Legacy numerical-session evidence: [LONG-DIALOGUE-P0-2026-11-14.md](LONG-DIALOGUE-P0-2026-11-14.md).
