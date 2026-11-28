# Long-dialogue training implementation plan

> For agentic workers: execute the independent preparation tasks with subagent-driven-development, followed by independent review and root integration. Do not dispatch the GPU run before the preparation gates pass.

**Goal:** Train and evaluate direct 8k conversational coherence, then extend to 16k only after the 8k gate passes.

**Architecture:** Preserve the existing RetNet/HF runner and chat format. Add conversation-preserving preprocessing, independently normalized dialogue/memory/LM objectives, and free-generation conversational memory evaluation. Keep the released demo unchanged until a separate release decision.

**Tech stack:** Project AI Python on Windows for CPU data preparation/tests; existing remote Python/Torch stack for GPU training; numpy, tokenizers, torch, existing HF Trainer.

**Spec:** `docs/research/LONG-DIALOGUE-RECOMMENDATION-2026-11-13.md`.

**Execution status (2026-11-22).** Seven dual-GPU 2k post-training stages
completed, followed by local continuations for dialogue, grounded choice
and paired 2k distance training.
The best cloud checkpoint passes the language criterion. Direct 4k and 8k
evaluation is now available. Behavioral recovery and paid length scaling
remain gated.
See the [current progress record](research/LONG-DIALOGUE-PROGRESS.md) for the
latest capability, backup and rental status. The [legacy short pilot
report](research/LONG-DIALOGUE-PILOT-2026-11-15.md) retains earlier measurements.

**Current behavioural revision:** `docs/research/CHAT-CONVERSATIONS-REVIEW-2026-11-14.md`. The short curriculum must cover open multi-turn intent, speaker/entity binding, commitments and repair, in addition to structured fact questions. This is a reviewed-plan amendment, not an executed training configuration or a service change.

## Immediate follow-up

The 2026-11-21 continuation ran on `autodl-gpu` with two RTX PRO 6000 cards.
The clone had 18 GiB available on the data disk at login. The source
instance's system disk was at 96%. Evicting the generated Inductor FX graph cache
freed 4,619,964,416 bytes and reduced usage to 81%. The project data disk had
749,948,928 bytes free at the same check. The local FP32 step-256 and BF16 step-512
checkpoint files were reverified against the source SHA256 receipts.

The local RTX 3070 rehearsal verified parameter movement and checkpoint recovery.
At 259 tokens, FP32 chunkwise and recurrent logits differed by at most 2.4e-5
with identical top-1 predictions. In the matched four-update recovery check, the
model weights, scheduler and RNG files were byte-identical. The optimizer
archive bytes differed. These checks used Windows Torch 2.10 and one GPU.

The 32-case exploratory control identified concrete targets for the next
comparison. Role continuation passed 8/8 with the original role assignment and
1/8 after swapping the characters. Repair passed 8/8 on the short prompts and
4/8 with an inserted turn pair. Failures occurred when the new wording and
the inserted exchange were combined. The small set shares four scenario groups.
Raw outputs and both agreeing semantic reviews are in
`logs/longdialog/local_rehearsal_20261115/`. The CPU comparison on the proposed
step-512 starting checkpoint passed 8/8 with the familiar repair query and 0/8
with the alternate query. Role continuation passed 8/8 with the original
assignment and 2/8 after swapping actors. The 32 cases are exploratory.

The comparison prepared by `scripts/longdialog/build_binding_trial.py` has two
537-row packs and 505 identical training rows. The control repeats the four
existing examples for each targeted skill. The candidate fills the same slots
with 32 authored examples spanning eight scene groups, paired actor assignments,
paired corrections and intervening turns. Both have identical objective
slots and validation arrays. All 32 final answers are present under the intended
loss codes, and there are zero exact prompt overlaps with the 58 distinct
current development prompts. Supervised token totals differ and are recorded in
`data_cache/longdialog/binding_trial_20261121/comparison.json`. The staging
archive under `logs/longdialog/binding_trial_20261121/` contains both input
packs and task files. All 19 payload hashes match.

The paired task files use the same retention-passing BF16 step-512 input,
fresh optimizers with FP32 core storage and BF16 autocast, one GPU, the same
seed, and 256 updates. Launch follows read-only verification of the new
endpoint, runtime, pack and checkpoint hashes, output disk capacity, and
remaining pilot allowance. Compare both arms on the same exploratory and
frozen development prompts. A candidate needs better repair and role results
than the matched control to support this data change. Advancing sequence
length still requires the existing frozen content and retention gates.

Both arms completed 256 updates and all four evaluations. The control and
candidate scored 2.579740 and 2.580920 on the five-file criterion, respectively,
within +0.05 nat of the original GLA seed (2.559538). The targeted review uses
unique full prompts where the frozen bank contains duplicates.

| Target | Control | Candidate |
| --- | ---: | ---: |
| Alternate repair wording, exploratory | 0/8 | 3/8 |
| Familiar repair wording, exploratory | 8/8 | 6/8 |
| Swapped actor assignment, exploratory | 1/8 | 1/8 |
| Corrected location, frozen repair development | 0/4 | 2/4 |
| Role boundary, frozen development | 0/4 | 0/4 |

Two additional candidate outputs state the right place in the alternate repair
condition but attribute the correction to the wrong speaker. The authored data
helped on several repairs while reducing success on familiar phrasing. It did
not resolve the binding failure. Both arms fail the frozen role gate, so this
comparison ends at 512 tokens. Raw outputs for all skills and natural dialogue
are archived, with fresh semantic scoring focused on the two tested skills.
Artifacts and hashes are in `logs/longdialog/binding_trial_20261121/`.

A CPU check of four training prompts from two actor-swap pairs found three
correct outputs. The candidate reproduced the trained action text but chose
the potter when the illustrator was assigned to the assistant. The role
failure is present on at least one seen prompt as well as the development
set. A next role experiment should measure actor choice separately from
continuation quality and include matched scenes where either character can
plausibly take the action. Four training prompts are a narrow fit check.

Both model files and five companion state files per arm were copied to the
workstation and matched the remote SHA256 receipts. Both optimizer files are
preserved on the clone's data disk. The SSH outage during the first download
was recovered before the final transfer. The shutdown request returned zero
at 21:24:50 Asia/Shanghai, and follow-up SSH was refused. The session cost
estimate from the conservative billing anchor is CNY 13.26. The cumulative
pilot estimate is CNY 89.16 against the updated CNY 90 ceiling. Actual billing
is unverified. The 8k goal remains open, with 16k conditional on its result.

The current local follow-up ran three 128-update arms on the RTX 3070 from
the same candidate checkpoint, with matching seed, optimization, replay and
validation. The sequence length was 128. Every arm shared 32 open
continuation rows, 16 complete memory replay rows and 64 LM replay rows.
The 32 comparison rows used explicit actor confirmation, more open
continuations with two names, or open continuations with a name and a title.
All three checkpoints reached step 128 and were evaluated in FP32.

On 32 new prompts with two names, the first generated name matched the
assigned actor on 20 for the starting model, 26 after actor confirmation
training and 29 after continuation training. In the continuation arm, five
of eight scenes were correct across both assignments and both word orders.
Several replies still copied an action from a different scene after naming
the right actor.

On 32 new prompts with a name and a title, the continuation and mixed-label
arms each named the correct actor first on 18 prompts. With the title
assigned to the assistant, the mixed arm moves from 3/16 to 5/16. With the
name assigned to the assistant, it moves from 15/16 to 13/16. Neither arm
cleared all assignment and word-order variants in any of the eight scenes.

| Frozen development target | Start | Actor confirmation | Continuation | Mixed labels |
| --- | ---: | ---: | ---: | ---: |
| Keeps role and advances scene | 0/4 | 0/4 | 0/4 | 1/4 |
| States the corrected place | 2/4 | 2/4 | 2/4 | 1/4 |

The five-file criterion sample contains 81,920 tokens. Loss changes relative
to the starting checkpoint were +0.0560, +0.0585 and +0.0383 nat. The full
criterion and other frozen skill gates remain outstanding for these local
arms. The role result alone keeps all three below the existing short-stage
gate. The next role data comparison should independently vary the initiating
event while preserving the actor assignment, alongside replay that retains
the short correction behavior. This separates event grounding from actor
choice. Evidence, configurations and raw judgments are in
`logs/longdialog/local_role_choice_20261121/`.

The local event comparison used two 128-update arms and 16 paired held-out
assignments. In 7/16 pairs per trained arm, the model assigned higher mean
log probability to the matching action for both events. The starting
checkpoint did so in 9/16 pairs. The arms provide no benefit on this
diagnostic. Their weights remain experiment artifacts. The development
cases and raw comparisons are in `logs/longdialog/local_event_binding_20261121/`.

The short-stage continuation uses 512 tokens on the local RTX 3070. The
pack keeps all 537 rows in the previous qualified mixture, including 51
reviewed natural-dialogue rows, 112 memory rows and 320 LM rows. It adds
64 train-only role and event examples in 16 groups. Original validation
arrays and both frozen development suites match their source hashes. The
384-update run starts from the retention-evaluated V4 candidate rather
than any of the narrow diagnostic weights. The run uses balanced dialogue,
memory and LM batches with coefficients 0.45, 0.25 and 0.30. Configuration,
logs and raw evaluations are under
`logs/longdialog/local_foundation_continuation_20261121/`.

The 512-token run completed all 384 updates on the local card. Semantic
scoring on the frozen skills set gives 53/84 raw IDs and 29/38 unique
prompts. Entity/location is 8/8, commitments are 11/12, and role boundary
is 4/4. Repair remains 0/4 and conditioned role-play is 0/2. Those two
categories prevent progression. The packed-validation loss is 0.678700
and the complete natural generation set is saved. Neither result replaces
the full five-file criterion or the natural semantic retention check.

The gap-focused continuation retains this checkpoint, all 601 training
rows and the unchanged validation pack. It adds 32 latest-fact correction
examples and 24 matched conditional continuations. It runs 192 updates at
the lower core learning rate of 1.5e-6. The full frozen skill and natural
generation suites and a fixed 81,920-token criterion sample are recorded
under `logs/longdialog/local_foundation_gaps_20261121/`. Two prior local
event arms and the 384-update foundation have byte-identical root exports
and checkpoint model files. Their duplicates are hard linked after SHA256
checks. Treat these paths as immutable and use a new output directory for
any subsequent training.

The gap-focused continuation completed 192 updates, bringing the two
512-token foundation stages to 576 updates. Repair rises from 0/4 to 2/4
unique frozen prompts, role boundary remains 4/4 and entity/location
remains 8/8. Intent, commitment and unknown-fact results retreat. The raw
skill total stays at 53/84 and the deduplicated total moves from 29/38 to
28/38. Conditioned role-play stays 0/2. Both responses restate the rule
instead of continuing the scene under the current condition.

On the same fixed 81,920-token 2k criterion sample, the starting model,
384-update checkpoint and 192-update follow-up score 2.452544, 2.458474
and 2.461616 nat, respectively. Both stages have complete raw generations
for the frozen short skill and natural development sets. The frozen
conditioned role-play result blocks the next length stage. Full natural
semantic retention and the full 4.45M-token criterion remain open.

Local analysis and resume files for both checkpoints are indexed by SHA256
in `logs/longdialog/local_foundation_gaps_20261121/summary.json`.
Both 512-token stages ran on the local RTX 3070.

### Local 2k continuation from the original GLA seed

The direct mixed-length continuation completed 256 updates on the local RTX
3070 in 320 seconds. Its longest training row has 2,047 valid positions. The
pack retains short dialogue, memory and LM replay, re-encodes 21 reviewed
dialogues with more of their history, and adds 120 procedural long rows and 32
authored state-to-action rows. Each update keeps all three objectives. Running
rows separately, offloading saved activations for long rows and evaluating
ordinary cross-entropy only at supervised positions resolved the local OOMs.
The model, optimizer, scheduler and RNG files are saved and SHA256-verified.

On 34 frozen procedural development prompts in two families, mechanical
content matches rise from 0 to 6 with the full 1,917–1,950-token history,
from 0 to 4 with up to 512 recent tokens, and from 12 to 22 when the key
evidence is presented directly. In the full-history arm, the candidate correctly retrieves
two known facts and reports four unspecified values as unknown. Neither model
answers both variants of any of the nine paired groups with differing known
values. The same two short conditioned continuations still fail to apply the
satisfied condition. These results establish a limited gain under unchanged
architecture, with a remaining full-history gap. The 8k stage remains gated.
See `logs/longdialog/local_mixed_2k_20261121/summary.json` for item-level findings
and checkpoint identity.

### Dual-GPU 2k post-training and retention

The AutoDL RTX PRO 6000 pair completed 2,496 updates and sampled 120,203,843
non-padding tokens on the original GLA lineage. Core weights and gates were
stored in FP32 with BF16 autocast and unfused cross-entropy. The two-rank NCCL
objective preflight passed.

| Stage | Updates | Batch per GPU | Non-padding token/s | Full 2k content matches | Five-file language loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original GLA seed | — | — | — | 0/34 | 2.559538 |
| Initial cloud mixture | 256 | 6 | 10,517 | 8/34 | 2.576758 |
| Expanded replay and structured state mixture | 384 | 24 | 20,820 | 8/34 | 2.554360 |
| Correction and missing-value mixture | 320 | 24 | 20,225 | 4/34 | 2.555654 |
| Matched fact and missing-value groups | 384 | 24 | 29,079 | 8/34 | 2.552910 |
| Native task dialogue | 384 | 24 | 23,899 | 8/34 | 2.553797 |
| Extended native task dialogue | 384 | 24 | 27,324 | 12/34 | 2.553788 |
| Matched conditional actions | 384 | 24 | 24,283 | 9/34 | 2.553914 |

The extended native stage raises same-source long matches from 17/30 to 25/30
and updated facts from 2/10 to 7/10. The same-source near set scores 28/30.
The final action stage drops to 23/30 long and 27/30 near. Both short frozen
conditioned actions still fail semantic review. The best general and final
checkpoints both pass zero of nine differing-value pairs. The 30 same-source
long examples extend held-out CrossWOZ histories with authored turns. The
34 general 2k cases are also procedural. A single-reviewer natural comparison
finds 15 clear failures over 20 prompts, versus 17 for the original seed.
Both checkpoints clearly pass two cases. The evidence supports partial recovery.
The 8k behavior gate remains open.

Relocating the original evidence to the end of the same roughly 2k prompt
changes matches from 2/18 to 9/18 on the 320-step model. The same short query
and other messages are retained. This development comparison supports a
distance/interference gap.

Trimming each grouped objective to its own maximum non-padding length
preserved loss and gradients in a two-rank CPU comparison. The 16-update
GPU timing on the same grounding pack, starting model and batch reduced
steady step time from 2.78 s to 1.92 s. The last four stages used trimming.
Reproduction, the seven-stage metric summary and backup receipts are under
`logs/longdialog/remote_mixed_2k_20261121/`.

The subsequent local continuation adds 3,548 KdConv dialogues and 4,095
speaker-recall targets while retaining all 17,358 previous rows. It finishes
512 updates after recovery from the step-256 checkpoint. Exact held-out source
value matches improve from 7/36 to 12/36, with reviewed normalized matches
moving from 11/35 to 13/35. General 2k reaches 9/34 and same-source extended
CrossWOZ reaches 24/30. The two conditioned actions still fail, and the natural
set still has 15 clear failures. The earlier extended native checkpoint
remains the candidate for continued recovery.

The local final-reply follow-up stage retains the same replay and adds 32
reviewed Anthropic helpfulness parents. It completes 384 updates. Its general
2k score is 9/34, with 24/30 on extended CrossWOZ and zero successful
conditioned actions. On 20 frozen natural prompts it produces one clear
pass and 16 clear failures. The existing v21.3 reference produces two clear
passes and 18 clear failures on the same prompts. The extended native
checkpoint remains preferred.

### Grounded choice and paired distance

Local training uses explicitly visible CrossWOZ database attributes and
opposite choices under matched follow-up conditions. The 512-update local
grounding stage improves short correct choices from 16/78 to 37/78. In 37
of 39 disjoint pairs the same choice appears under both conditions.

The 256-update distance stage trains both opposite examples in the same
update while retaining dialogue, language and alternating memory replay.
It raises complete 2k catalog matches from 0/32 to 7/32, compared with
0/32 on the recent-512 window. Neither version answers both conditions
correctly in any of the 16 far pairs. General 2k is 12/34, with one of nine
opposite-value pairs and 22/30 same-source extended matches. Conditioned
actions remain 0/2. The new weights are retained as a controlled candidate.

An additional 256 local updates use a supervised two-option loss at the
first option-specific token. General 2k increases to 15/34, with one of nine
opposite-value pairs. The controlled long catalog score stays at the same
7/32 exact matches and zero complete pairs. Both conditions remain at 0/16
under restricted next-token scoring at 2k, 4k and 8k. A check on 24 actual
training pairs gives zero correct pairs after supervision. The five-file
retention sample is +0.000620 nat over the cloud reference on 81,920 tokens.
The remaining behavioral gaps gate paid 4k/8k training.

### Long-context preparation and baseline

Two validated Chinese CrossWOZ-derived training packs retain the prior
17,358 rows and add 1,600 nested examples per length. The 4k prompts contain
3,956–4,085 tokens and the 8k prompts contain 8,052–8,186. The new rows use
explicit session markers and supervised final answers. Held-out
parents are excluded. They use controlled combinations of source dialogues.

The frozen external LongMemEval adaptation evaluates 40 shared questions
at 4k and 8k, along with recent-2k and evidence-only arms. The direct FP32
baseline returns 3/36 signals at 4k and 0/36 at 8k, matching the count of
each recent-2k control. Evidence-only signals are 5/36 with contextual
false positives. Four open preference cases have zero clear full-history
passes. Final acceptance also requires long natural-dialogue behavior and
language retention.

## Offline diagnosis and paid-session preparation

No paid GPU startup is scheduled. The failed pilot remains a failed branch; the
original financial and behavioural gates are unchanged.

1. Audit the actual packed repair and role-continuation training rows, including
   shifted target tokens. Query the preserved final checkpoint on those same
   training prompts using CPU FP32. This is a pipeline/fit diagnostic, not held-out
   success. Do not attribute the failure chiefly to data diversity before these
   checks distinguish failure to fit from failure to generalize.
2. Check a real 0.5B example through the training and inference paths. Record the
   actual supervised span, precision, loss/prediction differences and parameter
   changes. Tiny-model tests alone cannot establish full-model equivalence. Keep
   production optimizer/CUDA-specific checks explicitly pending until measured.
3. Prepare one frozen replacement pack only after the diagnosis. Report distinct
   parent conversations, independent skill expressions/scenes and supervised token
   counts; review references and preserve historical/final split boundaries.
   More template copies do not establish sufficient coverage. Freeze the comparison
   and stopping rule before the next training result.
4. Prepare and dry-run the complete launch -> training -> evaluation -> backup
   sequence locally. Estimate the whole session from measured training, evaluation
   and transfer rates, including backup time. Stage large inputs before GPU billing.
   During the paid session, require a first real optimizer update and recorded
   parameter movement within five minutes. Root launches and makes decisions;
   Luna workers audit data or poll. Recoverable failures affect the job first;
   shutdown still requires substantive inability/excessive time/cost and verified
   necessary backups, consistent with the user's scarce-card constraint.
5. Start with a bounded short training comparison. Advance to 1k/2k and then 8k
   only after the existing content and retention gates pass. Schedule no 16k funds
   before 8k passes. Preserve the existing phase caps; failed work does not authorize
   transferring later-stage funds into additional pilot attempts.

Completed offline diagnostics: actual packed repair/role examples have correctly
shifted final-answer supervision. CPU FP32 inference on two active training rows
(rows 89 and 94) changes from 0/2 semantic successes in the seed to 2/2 exact training
reference answers in the final checkpoint. This establishes fitting of those two
examples only; frozen held-out failures remain. Evidence:
`logs/longdialog/resume_20261115/offline_supervision_audit.json` and
`offline_train_fit_summary.json` in that directory. Real full-model training/path
parity, broader curriculum qualification and replacement-pack readiness remain
unproven; no new paid launch is scheduled.

## Authorization and global constraints

- Resumed by the user on 2026-11-15: use GPT-6 Luna workers for execution/polling, with root supervision and plan adjustment. Keep the rented GPU instance through recoverable failures; stop at substantive inability to continue, excessive time/cost, plan completion or equivalent. Copy necessary logs, checkpoints and analysis material before shutdown. Existing financial and 8k-before-16k gates still apply. User-provided balance screenshot shows CNY 568.74; this does not increase the CNY 550 cap.
- User approved **CNY 550 total additional compute**, with **8k passing before 16k** (2026-11-13).
- Phase caps are cumulative: preparation/probe CNY 80; complete 8k CNY 220; reserve CNY 30; 16k up to CNY 300, total never above CNY 550. Do not spend later-phase funds after a failed gate.
- Mainline is `E:\Workspaces\RetNet` on `main`, as explicitly required by project instructions. Work in place, preserve pre-existing changes, do not checkout/reset/clean/commit, and do not create another canonical source tree.
- `archive/` is read-only evidence. Code lives in canonical `scripts/`, `retnet_hf/`, `tests/` paths.
- Local Python: `C:\Tools\Miniconda3\envs\AI\python.exe`. Do not install packages or use other shared environments.
- Do not stop or modify the running 8077 demo. Local work is CPU-only unless separately scheduled without impacting serving.
- Training uses `RETNET_FAST_CHUNKWISE=1`; both fused CE switches stay unset. Tests run without these training flags.
- No paid teacher API, publication, new hardware rental, or unrelated architecture rewrite is implied by this compute authorization.
- Record actual instance start/stop times and fees, not just training runtime. Current dual-instance price is CNY 16.72/hour; an instance hour already includes both GPUs.
- Follow TDD for loss/data/evaluation behavior. Reviewers inspect real behavior, not source-text assertions.

## Task 1: Conversation-preserving data tooling

**Owner files:** create `scripts/longdialog/data.py`, `scripts/longdialog/__init__.py`, `scripts/longdialog/prepare.py`, `tests/test_longdialog_data.py`. No model/evaluator changes in this task.

**Input contract:** normalized JSONL `{id, group_id, source, messages:[{role,content}], objective:"dialogue"|"memory"}`. Additional metadata is allowed. Original parent conversation identity and translated/prefix duplicates share a group. Messages may originate from WildChat, ShareGPT, or the saved audit samples.

**Output contract:** packed numpy `train.ids.npy` / `train.wcode.npy` (or val equivalents), exactly `seq_len+1` columns, with sidecar row metadata including source/group IDs, split, valid positions, assistant turns and objective. Codes: 0 pad, 1 dialogue assistant, 2 prompt, 3 dense LM replay, 4 memory-target assistant. For memory examples only the final assistant answer has code 4; previous turns are context code 2. No mixing unrelated conversations into one row.

- [ ] Write failing tests catching unrelated-conversation concatenation, lost parent split identity, answer/evidence removal by truncation, and wrong shifted masks.
- [ ] Normalize original complete conversations. Choose train/dev/eval by stable group hash before producing prefixes/windows; a parent never appears in multiple splits.
- [ ] Pack on assistant-turn boundaries. Default overlong behavior may retain a **prefix starting at the original beginning** and ending on a complete assistant turn; reject if even the first pair cannot fit. For memory examples, reject overlength rather than dropping either the evidence or final query/answer.
- [ ] Avoid adding synthetic EOS at an arbitrary token cut. Do not apply the former first-pair/96-token reply filter.
- [ ] CLI: accept input JSONL and explicit output directory, sequence length and split seed. Refuse nonempty output unless an explicit overwrite option is passed. Record tokenizer digest and input hashes.
- [ ] Run data tests with the project interpreter and hand-check a tiny exported pack.

## Task 2: Opt-in objective-normalized loss

**Owner files:** create `retnet_hf/objective_loss.py`, `tests/test_objective_loss.py`; targeted edits to `retnet_hf/modeling_retnet.py` only for config persistence and loss dispatch.

**Interface:** `objective_normalized_ce(logits, labels, wcodes, objective_weights, *, chunk_tokens=...) -> scalar tensor`, with public helper(s) if needed for testable sufficient statistics. Weight keys `dialogue`, `memory`, `lm`; codes 1,4,3 respectively. Code 2 is context-only in this opt-in objective. Validate negative/nonfinite weights and unexpected codes. Add `objective_loss_weights=None` to model config; default None preserves legacy weighted CE exactly.

- [ ] Write failing tests with hand-derived logits showing that adding prompt/pad tokens does not dilute answer loss, changing LM token count does not rescale dialogue/memory coefficients, and loss gradients remain correct.
- [ ] Compute each component as its own token mean, then combine with the explicit coefficients. If a component is globally absent, contribute zero without NaN; do not silently redistribute its coefficient.
- [ ] Make counts/sums correct across DDP ranks with unequal objective counts. If the implementation exposes global normalization, test it with a real two-process CPU gloo case or independently checked rank sufficient statistics; do not claim DDP correctness from a single-rank mean.
- [ ] Preserve mixed bf16/fp32 numerical behavior, avoid a full-vocabulary fp32 copy for the entire long batch where feasible, and keep the unsafe fused CE out of the new path.
- [ ] Run meaningful loss tests and existing forward/loss tests; document any compile/distributed limitation that must be resolved in the real P0.

## Task 3: Free-generation long-conversation evaluation

**Owner files:** create `scripts/longdialog/eval.py`, `scripts/longdialog/build_eval.py`, `tests/test_longdialog_eval.py`. Do not edit data/model/training files.

**Input contract:** JSONL cases with unique `id`, `group_id`, complete `messages` ending in a user query, and rubric `{required:[...], forbidden:[...], alternatives:[...]}` for automatically checkable facts. Include metadata for scenario, evidence distance and target length. Training data and final evaluation cases remain disjoint.

**Output contract:** item-level generations, raw full-vocabulary predictions, prompt token counts, input arm, content checks, stopping/truncation, model identity/hash and decoding parameters. Arms: full history, last-2k on turn boundaries, and oracle evidence. Output paired group-cluster bootstrap CIs preserving sampling multiplicity. Do not append gold answers to the prompt or restrict decoding to candidate digits.

- [ ] Write tests catching teacher forcing, inconsistent token budgets across arms, duplicate-group leakage and incorrect cluster resampling.
- [ ] Build deterministic Chinese development/final scenarios for facts, explicit updates, constraints, topic restoration and unknown information, with matched counterfactual histories. Derive distractor dialogue from structured natural topics rather than concatenating independent SFT samples. Store evidence indexes and expected state.
- [ ] Make fixtures vary by independent fact values, templates, scenario names and group IDs; labels remain auditable. Seed separation is necessary but template/family separation is also required for final tests.
- [ ] Model loading uses canonical RetNet with exact gate/gamma precision consistent with serving. Evaluation is a separate CLI; never bind the production port or alter its model.
- [ ] Default CLI provides an explicit CPU path and refuses an accidental paid/GPU run without a passed model/device choice. Unit tests do not load the 0.5B model.
- [ ] Run the evaluation tests and hand-check generated cases. Fixed-template synthetic cases are development diagnostics, not the entire release suite.

## Task 4: Root integration, inventory and remote readiness

**Owner files:** this plan, `docs/research/LONG-DIALOGUE-RECOMMENDATION-2026-11-13.md`, `tasks/longdialog_budget.json`, `logs/longdialog/` manifests and integration records; new training JSON configs after Tasks 1–3 establish actual interfaces.

- [ ] Record budget approval and phase caps; check canonical SSH aliases read-only without starting a GPU instance or changing provider settings.
- [ ] Download/read enough original raw conversation data to estimate qualified 4k/8k/16k inventory, avoiding whole-corpus duplication. Pin source revisions and group duplicates across WildChat variants. Keep initial source transfers bounded and report measured bytes/qualified yield.
- [ ] Review Tasks 1–3 independently, integrate objective codes and tokenizer metadata, run a tiny CPU training/export smoke on a miniature model, and check legacy compatibility.
- [ ] Build dev/final evaluation manifests and a training pilot pack only from qualified complete conversations plus disjoint controlled memory examples and concurrent replay. Report unique parent and valid supervised token counts.
- [ ] Take baseline measurements on v21.3-chat and the fetched 8k GLA candidate using a separate execution path; no production service changes.
- [ ] Freeze pilot gates before training results: baseline/oracle diagnosis, meaningful far-memory improvement and short-chat/criterion retention. A single synthetic benchmark or a stopping-only suite is insufficient for release.
- [ ] P0 GPU probe and actual paid training only after local preparation and remote identity/capacity checks pass. Use the existing environment, no unreviewed install. Implement meter/hard stop and preserve passing gate checkpoints outside rotation.
- [ ] Record negative results, costs, learned limitations and next decision. Only proceed to 16k when the preregistered 8k gate passes.

## Task 5: Structured short-memory curriculum (evidence-driven prerequisite)

The first three CPU oracle probes used only 39–45 prompt tokens. The seed failed the destination question and gave semantically problematic update/constraint answers even when their required keywords appeared. These are three diagnostic examples, not a rate estimate. They justify checking short-range grounding before paying for long sequences.

**Owner files:** `scripts/longdialog/build_memory.py`, `tests/test_longdialog_memory.py`.

- [ ] Build deterministic, explicitly template-generated memory trajectories with programmatic state truth for identity, destination, budget, date, preference, explicit updates and unknown information. Vary facts, fact order, query and supporting messages. Do not call an external teacher API.
- [ ] Emit normalized training records ending with a natural assistant reference and `objective: memory`, plus audit metadata (initial/final state, state transitions, query key, evidence indices, template family and split). Use the Task 1 packer to retain all evidence; reject overlength.
- [ ] Split train/dev/final template pools and value/entity pools, using parent group IDs shared by counterfactual variants. Derive correct answers from state transitions rather than from a repeated textual gold target.
- [ ] Use complete, varied planning/learning/chat-topic turns for distance curriculum. Mark all examples as procedural diagnostics/targeted supervision, not natural high-quality dialogue or the sole release benchmark.
- [ ] Add meaningful tests for latest-update correctness, unchanged-field retention, insufficient-information answers, deterministic generation and split/group separation. Run on project CPU only.
- [ ] Prepare a bounded 2k debug/pilot-ready structured pack with measured valid token and unique-parent counts. Training still requires simultaneous dialogue/LM replay and the existing real DDP/Inductor/P0 gates. This task does not authorize answer-only bulk training.

## Task 6: Conversation skills before distance scaling (short pilot implemented; gates failed)

The user's two screenshot conversations show short-range intent drift, invented names, confused referents, unsupported commitment reversals, failure to accept corrections, assistant-generated user lines and an empty reply. They also show useful local language and fantasy continuation. These are qualitative cases, not a population benchmark; screenshot checkpoint and decoding settings are unverified.

- [ ] Expand the 256/512 -> 1k/2k foundation stage to coherent open multi-turn dialogue. Cover speech acts, current user intent, speaker/entity map, scene/location, assistant commitments and appropriate concrete initiative. Do not use the later long-stage mixture as an already frozen foundation recipe.
- [ ] Keep clearly conditioned role-play as a valid task. Grade consistency with established characters and user corrections while allowing invited creative scene additions; do not apply nonfiction hallucination criteria indiscriminately to fiction.
- [ ] Add audited repair trajectories with varied wording/entities: a mistaken assistant context, explicit user correction, then a correct continuation. Do not supervise the mistaken response as a good target. Preserve dialogue and LM replay alongside targeted state/repair answers.
- [ ] Keep both original user conversations and their literal corrective answers out of training; group derived evaluation cases by original parent. Training analogues must vary actual content/templates, not just IDs.
- [ ] Evaluate relevant answers, grounded names/pronouns, correction uptake, commitment consistency, assistant/user role boundaries, language continuity and warranted nonempty replies. Open responses require semantic review with multiple valid continuations; do not reuse substring-only fact checks as the sole judge.
- [ ] Compare teacher-provided coherent histories with model-generated interaction histories, then increase distraction/distance only after short evidence-visible cases improve. Budget remains inside the approved pilot; no new paid run is started by this amendment.

## Task 7: Faithful history delivery for long-dialogue evaluation (not implemented; service unchanged)

Current source limits both anonymous and authenticated conversation histories to eight complete pairs before token budgeting. Screenshot prompt lengths plateau/decrease, consistent with sliding history but not proof of the exact historic request. A model cannot use evidence the interface never sends; this is separate from short-range errors within the visible recent history.

- [ ] Design history selection by actual context minus output reserve, preserving the system and complete turns. Inspect the frontend slice, backend anonymous limit and authenticated store retrieval together; changing only one will not establish 8k/16k delivery.
- [ ] Record model/hash, system/decoding settings, actual prompt IDs/count, earliest retained turn and dropped-turn counts in exported evaluation evidence. Compare direct-model and interface inputs before attributing failures to memory.
- [ ] Check role-marker leakage from raw text/token replay, including whitespace/colon variants, before changing stops. Boundary suppression is a product guard, not proof of a learned model skill.
- [ ] Isolate decoding confounds: deterministic decoding with repetition/ngram penalties disabled versus the recorded UI settings, with identical retained history. The source's prompt-inclusive ngram restriction is a possible factor, not a proven screenshot cause.
- [ ] Verify more-than-eight-turn retention and token-budget clipping with meaningful tests before any deployment. Do not alter or restart the running 8077 demo as part of this review; service work is not implemented by this document.

## Execution notes

User approval of the written recommendation and CNY 550 conditional budget supplies authorization for this phased execution; do not ask again for routine reversible preparation. If remote startup/availability requires user interaction, finish independent local work before requesting the specific missing action. Agent roles may work concurrently only on the disjoint owner files above; reviews occur before integration.
