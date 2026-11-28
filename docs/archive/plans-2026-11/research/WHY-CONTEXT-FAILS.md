> **SUPERSEDED (2026-11-13).** This was the preliminary note. The authoritative, corrected analysis is
> the bilingual technical report in docs/papers/ (EN-US and ZH-CN PDFs) and docs/latex/reports/longctx_v3/.
> Key corrections made there: the answer-only run was template/length-locked exact retrieval, not
> answer-format bias (its null arm was at chance); the two-arm gate has no CI and is not formally evaluable;
> RetNet has 128-token intra-chunk attention and a content-addressed fixed state, so “no attention” and
> “context-blind” are wrong; the slope flattened by 0.033 with overlapping CIs; and the executed run was
> LM-only, so it cannot establish an architecture/scale limit.

# Why context extensions keep failing — RetNet-0.5B evidence review

Status: research synthesis, 2026-11-13. Source of truth: measured local archives, the 2026-11-13
GLA-S run, and the earlier 16k/retrieval records. This document separates **proven measurements** from
**hypotheses**.

![8k evidence](figures/why-context-fails.png)

## 0. One-paragraph answer

The project has been extending **sequence length**, while the user-facing target is **effective
context**: the ability to retrieve and use information from thousands of tokens back. RetNet-0.5B has
no attention over the context; all long-range information must pass through a fixed-size per-head
recurrent state and a per-head scalar decay. Long-document LM training lowers within-document loss by
adapting to the prose domain, but it does not create a reward for selecting distant tokens. A GLA-S
gate can make the decay input-dependent, but it is still one scalar per head per token — it can change
how fast state is forgotten, not which past tokens are addressed. The 2026-11-13 run confirmed the
pattern quantitatively: **2k improved −0.0317 nat, 8k long-tail improved −0.2784 nat, and the paired
two-arm context gain did not improve at all (−0.0041)**. The model learned the domain, not the task.

## 1. What was measured

All comparisons are the same held-out eval slice, same windows, same evaluator; no cherry-picking.

| run | data / method | 2k criterion Δ | 8k long-tail Δ | 8k two-arm gain | retrieval |
|---|---|---:|---:|---:|---|
| v21.2 16k | 0.852 B tokens @16k, scalar γ calibrated, unfrozen | +0.0639 | −0.690 @16k | +0.0418 → **+0.0407** | needle 0.0978 vs null 0.1024 |
| retrieval pilot | 1,500 steps needle SFT, same template | small | — | — | 0.1402 vs null 0.1343, item_acc 0 |
| answer-only 16k | 14k answer-only needle steps | collapse 4.56/6.65 | — | **−0.150 / −0.106** | needle 1.0, null Δ≈+0.88 |
| C1 step 0 | top-1/layer γ→0.99975, before training | +0.0192 | **+0.0404** | **−0.0405** | — |
| GLA-S 7k interim | 8k mix, frozen γ, input gates + core | −0.0293 | −0.2726 | −0.0020 | — |
| **GLA-S final** | 12k steps + 1k 2k repair | **−0.0317** | **−0.2784** | **−0.0041** | **0.1206 vs null 0.1011, item_acc 0** |

The final GLA-S checkpoint is `lm8k_gla_chat` (remote experiment artifact; the instance is shut down).
The seed is v21.3-chat, criterion **2.591362**, 8k long-tail **3.243222**, two-arm **+0.049144**.
The final checkpoint is **2.559693 / 2.964826 / +0.045053**.

### 1.1 The 8k by-position gain is a level shift

Bucket deltas from seed to final are **−0.308, −0.285, −0.284, −0.269, −0.272, −0.272, −0.283,
−0.274**. Every position improved by roughly the same amount; the curve did not become flatter at
long positions. This is domain adaptation to the long-document prose, exactly the pattern measured in
v21.2 at 16k. It is not evidence that tokens at 4k–8k are being used conditionally.

### 1.2 The two-arm gap did not change; both arms moved together

At 8k, the evaluator compares:

- **arm A**: the last 512 tokens scored with only their local 512-token context;
- **arm B**: the same last 256 labels scored with the **full 8k** context.

Seed: arm A **3.301393**, arm B **3.252249**, gap **+0.049144**.
Final: arm A **3.028281**, arm B **2.983228**, gap **+0.045053**.

Both arms improved by ≈0.273 nat. The model became better at predicting prose, but the benefit of
having the first 7.7k tokens did not increase. The point estimate is slightly negative; the gate
required +0.02. A formal CI was not computed (80 windows), so the honest claim is **no measurable
improvement**, not a precisely estimated zero.

### 1.3 The retrieval diagnostic is local copying

Final 8k needle digit accuracy by depth (120 items per depth; null arm is the identical haystack with
the needle removed):

| depth | needle | null | Δ | item accuracy |
|---|---:|---:|---:|---:|
| 0.1 | 0.0967 | 0.1000 | −0.0033 | 0 |
| 0.5 | 0.1117 | 0.1017 | +0.0100 | 0 |
| 0.9 | **0.1533** | 0.1017 | +0.0517 | 0 |
| pooled | **0.1206** | 0.1011 | +0.0195 | **0** |

Only the near-the-end needle (depth 0.9) is slightly above its null; the far needle is at chance and
`item_acc` is zero everywhere. This is consistent with the earlier distance benchmark: 0.95 digit
accuracy within 128 tokens, 0.21 at 512–1k, chance after ~1–2k, identical before and after 16k
training. The long-context runs added no retrieval skill.

## 2. Seven layers of failure

### Layer 1 — The target was defined as length, not ability

"Context extension" was operationalised as training at a larger `seq_len` and lowering a
within-document by-position loss. That target is achievable by domain adaptation alone. The project
now has three independent runs where the long-tail loss moved a lot and the functional two-arm
metric did not: v21.2 16k, the 8k GLA run, and the 8k scalar control that was never trained because
its step-0 two-arm was already worse.

This is not a measurement accident; it is the **wrong dependent variable** for the user-facing goal.
A model can improve long-tail CE by getting better at wiki/Gutenberg prose while ignoring the prefix.

### Layer 2 — RetNet's memory is fixed-size and content-blind

The retention recurrence is, per head,

```
S_t = γ S_{t-1} + k_t v_t^T
o_t = q_t^T S_t
```

The state `S` is `[key_dim, value_dim] = [64, 128]` per head. With 20 layers × 22 heads = 440 heads,
that is ≈3.6 M state values — under 1 % of the 504 M parameters. All tokens in the context compete for
that fixed state; there is no softmax attention that can look up a token by content. The model can
learn key→value associations in principle, but retrieval capacity is limited by the state and by the
learned binding, not by the nominal sequence length.

The GLA-S extension changes the scalar γ to `exp(min(W2(W1 x_t)+b, 0))`: **input-dependent decay**,
but still one scalar per head per token. It can decide to forget faster or slower based on the current
token; it cannot decide *which* previous token to read. It is a better forgetting policy, not a
content-addressable memory. The 229,240 gate parameters (0.045 % of the model) cannot add an
attention mechanism.

This is the same structural point made in the state-space-model literature: fixed-state recurrent
models have a finite copy/state-tracking capacity, and Transformers remain better at copying and
retrieval as distance/state demands grow ([Repeat After Me](https://arxiv.org/abs/2402.01032),
[The Illusion of State in State-Space Models](https://arxiv.org/abs/2404.08819)). The RetNet paper
itself defines the decay as the long-range mechanism
([RetNet](https://arxiv.org/abs/2307.08691)); GLA adds input-dependent gates but remains a linear
attention with the same state bottleneck ([GLA](https://arxiv.org/abs/2312.06635)).

### Layer 3 — The decay path is necessary but not sufficient; it can even hurt

v21.3 has **0/440 heads with w(8k)≥0.1**; its max γ is 0.99869657 (half-life 531 tokens). Calibrating
20 heads to γ=0.99975 gives w(8k)=0.129, so a path exists. But at step 0:

- 2k criterion **+0.0192** (acceptable cost);
- 8k long-tail **+0.0404** (worse);
- 8k two-arm **−0.0405** (worse).

The weights were trained for a short horizon; opening a long gate adds noise until the weights adapt.
Training recovered the long-tail, but the two-arm gap stayed at the seed level. Freezing γ prevents the
v21.2 collapse (max γ 0.99995→0.99958), but freezing only **preserves** a path; it does not create the
**binding** or the incentive to use it.

### Layer 4 — The LM objective rewards local prediction, not distant retrieval

Within-document next-token prediction on prose is mostly predictable from the last tens/hundreds of
tokens. A far token usually adds little conditional information; worse, an unadapted long state adds
noise. In v21.2 the plain-LM gradient pulled **all 19 calibrated heads down** and left no 16k path;
restoring the calibrated γ after training changed the 16k long-tail by only ≈0.009 nat and left
retrieval at chance. The optimizer's preferred horizon was ≈1.2–1.6k tokens, not 16k.

The 8k run removed the collapse by freezing γ and added GLA gates, but the objective was still
plain LM (70 % long docs, 20 % pretrain, 10 % chat). There is no query, no answer span, no
multi-needle selection, and no loss term that rewards using a token 5k positions back. The model
therefore learned the domain and the local style; it had no reason to learn long-range selection.

### Layer 5 — The data does not contain a long-range task

The 8k mix is 100,000 rows × 8,193, of which 70 % are within-document literature windows. The raw
long-doc pool is **274.0 M real tokens / 41,734 rows / 13,966 documents**, but it is ordinary
Wikimedia/Gutenberg prose. Its long-range dependencies are sparse and mostly stylistic. The mix has
no retrieval/QA rows, no held-out-template supervision, and no counterfactual where the correct next
token depends on a distant fact.

The GLA run trained 12,000 steps × 65,536 tokens = **0.786 B tokens**, 0.96 epoch of the mix and
≈1.7 passes over the sampled 8k long rows (≈2 passes over the unique 274 M-token pool). That is enough
to adapt the prose distribution, but it is **4.3 % of the 18.39 B-token lifetime** and only
≈1.6 tokens/parameter for the long-context stage. It is far from the 20k–50k retrieval-supervised
steps (1.3–3.3 B tokens) that the earlier review estimated as the minimum honest attempt.

### Layer 6 — The evaluation is a proxy and is underpowered at the decisive point

- **Long-tail by-position** is a teacher-forced CE on natural documents. It measures the level and
  local slope of loss; it cannot distinguish domain adaptation from context use. The 8k run proved
  this: a −0.278 long-tail move with every bucket improving uniformly while two-arm stayed flat.
- **Two-arm** is the closest functional metric here, but it is a narrow 8k-window test with 80 windows
  and no reported CI in this run. The docs estimate its noise at 0.01–0.02; the required gain +0.02 is
  borderline. A fail is still a fail under the pre-registered gate, but it should not be described as
  a precise zero.
- **Needle** is a fixed-template diagnostic; the final pooled 0.1206 vs null 0.1011, item_acc 0, and
  only depth-0.9 above null. The earlier answer-only run reached needle 1.0 with null Δ≈+0.88 while
  destroying LM — a textbook case of format/answer bias. Any retrieval claim needs held-out templates,
  a null arm, item_acc, and paired CIs; the project still does not have that pack at 8k.
- **Chat gate** (18 prompts, stopping/length) is a separate objective; passing it says nothing about
  context. It is also underpowered for identity/relevance quality.

The process is therefore vulnerable to **metric substitution**: optimize a loss-like quantity, declare
the length extension a success, and only later discover the ability was not learned. The 8k result
correctly refused to release because the two-arm gate failed; the deeper problem is that the earlier
gates were not designed to see this distinction.

### Layer 7 — Experimental design changes too many variables at once

The sequence of runs varied data domain (wiki/Gutenberg vs pretrain/chat), decay (calibrated,
unfrozen, frozen, GLA), sequence length (16k vs 8k), token budget, and evaluation. None of the
runs is a controlled factorial test of **architecture × objective × scale**. Consequently:

- when long-tail improved, there is no arm separating domain adaptation from context use;
- when retrieval failed, there is no arm separating "no path" from "no binding" from "not enough
  tokens" from "template overfit";
- the runs stop at the first proxy gate, so the next run repeats the same confound.

The v21.2 γ-revert control and the retrieval pilot are the right kind of ablation; the 8k run lacked
an equivalent **retrieval-supervised** arm. That is why the project cannot yet say whether 0.5B is
capacity-limited or merely under-trained.

## 3. Why each attempted fix failed

| attempt | what it changed | what happened | why |
|---|---|---|---|
| Calibrate γ | opens 8k path in 20 heads | step-0 two-arm **−0.0405**, long-tail +0.0404 | weights not adapted; path adds noise |
| Freeze γ | prevents v21.2 collapse | path preserved; two-arm still flat | preservation is not learning |
| Long-document LM | domain adaptation at 8k | long-tail −0.278, two-arm −0.004 | no long-range objective, locally predictable text |
| GLA-S gates | input-dependent decay | same long-tail/two-arm pattern | scalar decay is not content-addressed retrieval |
| Needle SFT (1.5k) | fixed-template answers | 0.1402 vs null 0.1343, item 0 | too little data; format bias |
| Answer-only 16k | forces answer format | needle 1.0, 2k collapse, two-arm negative | objective gaming, not context |
| Longer sequence (16k) | 0.852 B @16k | long-tail −0.690, needle chance, two-arm flat | same; longer context amplifies the same non-use |

The repeated pattern is not an unexplained implementation bug. The implementation issues found along
the way (frozen-γ loading, GLA callbacks, fp32 gates, CRLF scripts) were real and were fixed; they do
not explain why every functional metric stays flat.

## 4. What would change the conclusion

These are falsifiable tests, not another full training run:

1. **Held-out-template retrieval supervision, mixed with LM.**
   - 12 training templates, 3 disjoint eval templates; single/multi-needle, distractors, span-QA.
   - 20k–50k steps @8k (1.3–3.3 B tokens), mixed loss; never answer-only.
   - Gate: held-out `item_acc ≥0.10`, null-arm Δ≥+0.05; two-arm gain with a document-cluster CI
     excluding zero; 2k Δ≤+0.03; chat gate.
   - If held-in template accuracy rises while held-out `item_acc` stays 0, the architecture/scale is
     the binding constraint, not the data volume.

2. **Architecture control at the same tokens.** Compare frozen-C1 linear RetNet vs a hybrid with a
   small sliding-window softmax attention (or a content-based retrieval head) on the same data. If the
   hybrid learns held-out retrieval and the linear model does not, the fixed-state bottleneck is causal
   at this scale. This is the cleanest scientific test and should precede more 16k/32k spending.

3. **Scale control.** Run the same retrieval-supervised recipe at a larger width/depth or with a much
   larger token budget. If retrieval emerges only with scale, the 0.5B/18.4 B lifetime model is the
   floor; if it still fails at 4× tokens with a long path, the objective/architecture is wrong.

4. **Power the functional metric.** Increase 8k two-arm windows to ≥200 documents, pre-register a
   paired document-cluster CI, and require the lower CI bound >0 for a claim. The current +0.02 point
   gate on 80 windows is too easy to fail by noise and too easy to pass by a small domain shift.

5. **Label the deliverable honestly.** The 8k GLA checkpoint is a **long-document adaptation** result:
   2k improved, chat gate passed, long-tail improved, effective context did not. It should not be
   called an 8k chat model.

## 5. Practical recommendation

- Do **not** run another plain-LM 8k/16k extension; the result is predictable: long-tail down,
  two-arm flat.
- Do **not** run answer-only needle training; it destroys 2k.
- The next paid experiment should be a **small, held-out-template retrieval + LM mixture** with an
  architecture control and a pre-registered functional gate. If it cannot move `item_acc` above zero,
  stop and report the architecture/scale limit; use RAG for document QA rather than pretending the
  model has in-model 8k retrieval.
- Keep v21.3-chat as the served model. The 8k checkpoint is an experiment artifact.

## References

- Retentive Network: A Successor to Transformer for Large Language Models —
  [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- Gated Linear Attention Transformers with Hardware-Efficient Training —
  [arXiv:2312.06635](https://arxiv.org/abs/2312.06635)
- Repeat After Me: Transformers are Better than State Space Models at Copying —
  [arXiv:2402.01032](https://arxiv.org/abs/2402.01032)
- The Illusion of State in State-Space Models —
  [arXiv:2404.08819](https://arxiv.org/abs/2404.08819)
- Lost in the Middle: How Language Models Use Long Contexts —
  [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)

## 6. Feasibility verdict

**As currently framed — a functional, in-model 8k context for the 0.5B RetNet within the ¥88.12 session (≈¥64.7 already spent,
≈¥23.4 left) — this is not realistic.** The evidence is not a single failed run:
three independent approaches (scalar frozen γ, GLA-S input-dependent decay, answer-only/needle
supervision) all leave the paired two-arm and/or item-level retrieval metric at or below seed. The
architecture compresses the past into a fixed 3.6 M-value state; the only decay control is per-head and
not content-addressed; the LM data contains no reward for distant retrieval; and the functional
evaluation has only 80 two-arm windows and no held-out-template 8k retrieval pack. More LM-only
training will predictably reproduce the same long-tail-only result.

There is a real, already measured deliverable: **8k long-document adaptation** — 2k quality improved
by 0.0317 nat, 8k long-tail by 0.2784 nat, and the chat stopping/length gate passed. That is worth
labelling and perhaps releasing as a long-document variant, but it is not functional 8k context.

A functional attempt is a different project: held-out-template retrieval+LM mixture (20k–50k steps,
1.3–3.3 B tokens), an architecture control (hybrid sliding-window softmax attention or a content-based
memory), and a pre-registered item_acc/null-arm/two-arm-CI gate. Its success is uncertain; at this
scale and budget I would not promise it. RAG is the realistic product answer for long documents.

**Recommendation:** stop spending on in-model 8k extension; keep v21.3-chat; decide whether the
long-document variant is useful; if research continues, fund the controlled retrieval/architecture
pilot rather than another LM run.
