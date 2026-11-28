# Short-foundation pilot: failed continuation gates

Updated 2026-11-15, Asia/Shanghai. Training and evaluation are complete. No 8k or
16k training was launched. Necessary checkpoint/state backup is complete and independently verified.
The provider shutdown command returned 0 at 11:20:36; subsequent SSH connections closed.
Actual provider billing is unverified; no instance release was requested. The released v21.3-chat service is unchanged.

## Decision and measured results

End this pilot branch. The last trial improved several short skills but failed
both content and language-model retention gates. More updates on the same small
pack are not a justified use of the rented instance. This result does not prove
an architectural limit or that a broader, better prepared curriculum cannot work.

All candidates use the same frozen skill development cases and FP32 greedy
evaluation. There are 84 raw IDs but only 38 distinct prompts. Raw, deduplicated
and equally weighted skill rates are descriptive; they are not independent
population estimates. The natural development set has 20 disjoint groups. Final
families and the user's original screenshot conversations were not used for tuning.

| Candidate / stage | Skills raw | Skills distinct | Equal-skill mean | Natural | New paired natural failures | Five-file 2k criterion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial GLA seed | 12/84 | 5/38 | 0.1369 | 3/20 | — | 2.559538 |
| BF16 core, 128 updates | 12/84 | 5/38 | 0.1369 | 2/20 | 1 | 2.5699 |
| BF16 core, 512 additional updates | 31/84 | 18/38 | 0.3690 | 6/20 | 0 | 2.581140 |
| FP32 core / BF16 compute, 256 additional updates | 43/84 | 24/38 | 0.5000 | 4/20 | 2 | 2.700962 |

The criterion uses all 4,454,400 tokens across five held-out files. The final
delta is **+0.141423 nat**, beyond the frozen +0.05 limit. Its distinct skill
success is 63.2%, but raw success is 51.2%, and repair / role-boundary success
remain 0/4 each; conditional role-play is 0/2. It therefore fails the short gate
regardless of the aggregation choice. Intent is 4/4, entity/location 4/8,
commitment 12/12 and unknown information 4/4. Borderline semantic decisions and
raw outputs are retained, including awkward or truncated answers.

## Training and data identity

The 32-update initial probe used per-card batch 3, length 512. The V4 stages used
two ranks, per-card batch 12, global batch 24, accumulation 1, length 512, chunk
128, eager FAST_CHUNKWISE, frozen gamma and AdamW8bit. Core / gate learning rates
were 3e-6 / 1e-4 for 128 updates and 1e-5 / 1e-4 for the later stages. Each stage
after the initial 32-update resume intentionally began a new optimizer. The final
lineage contains 928 updates; these stages have different effective batches.

Frozen V4 training contains 513 rows: 93 dialogue, 100 memory and 320 dense LM
replay. Natural dialogue contributes 51 qualified parents. Authored skill examples
provide limited wording/scene diversity; exact duplicate messages are collapsed
and related parents joined. The held-out pack is disjoint from both current and
historical training groups. An intermediate proposed split that reused former
training parents was rejected before use; its evidence remains diagnostic only.

Baseline model SHA256:
`90b655b2c063d1bb314d9598d22b192582ede8cb41fca3c43c871ef89f086236`.
BF16 stage 512 model SHA256:
`527391c0fcdd8e7e90ac4b5d8d20bdfa694c96db7e3322b99e2ff6fcf31a3aa8`.
Final FP32 model SHA256:
`59e74fe5a26e47ac104d9776a6f58f8f79511304d53a91cdc84aa26f99d3ece0`.
Full-state hashes are recorded in the backup receipts under
`logs/longdialog/resume_20261115/`; only verified receipts establish local recovery.

## Preventable planning and execution gaps

The original preflight tested loss values and gradients but omitted a check that
the actual optimizer can retain an update at the configured learning rate and
parameter dtype. Installed bitsandbytes 0.50.2 passes live BF16 parameters into
its update kernel without an FP32 master parameter. In an isolated 4096-element
test starting at 0.25, 128 updates at 1e-5 or 2e-6 leave BF16 unchanged; FP32 moves
by approximately -0.001280 or -0.000256. This establishes a real rounding risk,
not the cause of every full-model error. The default-off `gla_core_dtype: fp32`
option retains optimizer parameters in FP32 while `precision: bf16` controls
autocast. A real tiny load/forward/backward/update test and the full trial validate
that this path runs; the final failed content/retention results remain binding.

The data preflight emphasized serialization, grouping and leakage checks without
establishing enough independent skill expressions and scenes. Passing those code
checks did not establish curriculum sufficiency. Repeated exposure lowered train
loss without fixing repair or role continuation. Data preparation should have
been completed before renting the full GPU configuration.

Paid time was also spent finishing integration, compiling an unsuitable
max-autotune short probe and waiting between training and grading. The first
compile attempt was stopped after more than five minutes with zero optimizer
updates; evidence was preserved. Later runs used eager execution and automatic
post-training evaluations. Root is responsible for the omitted checks and the
scheduling losses. A detailed plan did not replace those concrete validations.

## Capacity, tests and recovery

At length 512, a one-GPU batch scan found no throughput gain above batch 12; larger
batches used more memory. DDP replicates the model and does not pool two 96GB
memories. Observed two-rank usage was about 25.7 GiB/card for BF16 storage and
28,425MiB (27.8GiB)/card for FP32 storage. These are observations, not instrumented
peaks. GPU busy-time utilization does not establish theoretical FLOPS saturation.

Current integrated local suite: **440 passed, 1 skipped**; the skip is the installed
Windows Gloo limitation. Actual remote two-rank objective and data-loader probes
pass. Tiny compiler checks require explicit emulate-precision-casts; their pass
does not erase the legacy default-BF16 failure or certify long-model behavior.

Models 32/128/512 are reconstructed locally and exact SHA256-verified. Their small
config/trainer/RNG/scheduler state is local; intermediate optimizer states are not
all retained locally. The final FP32 checkpoint 256 and retention-passing BF16 checkpoint 512 each have
all eight required files locally, including model, optimizer, config, two RNG states,
scheduler, trainer state and training arguments. Root independently compared each
file to its remote SHA256. A 114-file raw experiment snapshot and a 134-file
source/data provenance bundle are also local; 11 runtime source hashes match. The provider instance and disk must
not be released. Check current recovery/shutdown status in the
[status page](LONG-DIALOGUE-STATUS-2026-11-14.md).

Raw evidence, frozen gates, semantic grades, objective manifests, source/data
provenance, test results and transport receipts:
`logs/longdialog/resume_20261115/`. Approved financial limits remain pilot 80,
8k 220 and total 550 CNY. Dual-instance price is 16.72 CNY/hour for both GPUs;
actual provider fees are unverified. The provider shutdown command returned 0 at 11:20:36 and subsequent SSH connections closed.
Estimated GPU charge is 55.90 CNY from the conservative 08:00 anchor, or 51.15 CNY
from the observed 08:17:02 container start. Neither is a verified bill. Including
the 20 CNY prior planning bound gives 75.90 CNY, below the 80 CNY pilot cap.
The local shutdown receipt preserves exact timings and uncertainty.

## Offline diagnosis after session closure

A CPU-only audit finds correct shifted final-answer supervision in sampled actual
repair and role-continuation training rows. Full-pack objective counts and
manifest hashes match. No final held-out case contents were inspected.

The preserved seed and final FP32 checkpoint were then queried on two actual
training prompts (rows 89 and 94), with identical FP32 greedy decoding and references
outside the prompt. The seed fails both: it mixes the corrected place with the
revoked place, and merely promises to continue the story. The final model exactly
reproduces both correct authored training answers. These two checks establish
that those examples were learned, while frozen held-out repair/role results remain
zero. They support investigating expression/scene generalization; they do not
establish the sole failure mechanism or success on a population. CPU runs took
18.87s (final) and 13.94s (seed), including model loading and identity hashing.
No GPU, SSH, service change or paid compute was used for this diagnosis.

Raw evidence: `offline_supervision_audit.json`, `offline_train_fit_cases.jsonl`,
`offline_train_fit_{base,final}.items.jsonl` and `offline_train_fit_summary.json`
under `logs/longdialog/resume_20261115/`. The next execution sequence is in the
[existing plan](../PLAN-longdialog-2026-11.md); replacement-pack readiness and a new
paid session have not been established.
