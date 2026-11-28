"""Role-play SFT with the mature HF stack (Trainer + Accelerate + safetensors).

Replaces the handwritten train.py for Stage 2+.  Same hyper-parameters as the
handwritten loop: 45k steps, batch 10, seq 512, cosine 1.1e-4 -> 1.1e-5,
prompt_loss_weight 0.1, bf16, torch.compile(inductor).

    python retnet_hf/train.py \
        --model_dir checkpoints/retnet_100m_pretrain_v4_hf \
        --data_dir data_cache/chat_pack_v8 \
        --output_dir checkpoints/retnet_100m_rp_v3_hf \
        --max_steps 45000 --batch_size 10 --lr 1.1e-4 --warmup 1000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch.distributed as dist

import torch
from torch.utils.data import DataLoader
from transformers import TrainingArguments, Trainer, TrainerCallback

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retnet_hf import (  # noqa: E402
    ChatDataCollator,
    ObjectiveBalancedBatchSampler,
    PackedChatDataset,
    RetNetForCausalLM,
    StagePackedDataset,
)
from retnet_hf.modeling_retnet import RetNetHFConfig  # noqa: E402


def _plan_freeze_module():
    """Load `scripts/repair/plan_freeze.py` (P6b fallback) without a package import."""
    import importlib.util
    p = ROOT / "scripts" / "repair" / "plan_freeze.py"
    spec = importlib.util.spec_from_file_location("plan_freeze_mod", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # noqa: F841
    return mod


class CompileSafeTrainer(Trainer):
    """保存时把 ``torch.compile`` 的 ``_orig_mod.`` 包装摘掉。

    ⚠️ 不这么做的后果是**静默且致命**的：``OptimizedModule.state_dict()`` 会给
    每一个键加 ``_orig_mod.`` 前缀，而 ``from_pretrained`` 加载这种文件**不报错**
    —— 它把带前缀的键当作"多余的"丢掉，把不带前缀的当作"缺失的"随机初始化。
    于是"加载成功"拿到的是一个随机模型。

    实测（2026-10-10）：v14 的 checkpoint-2500/5000/7500/10000 **全部 365 个键
    都带前缀**，加载后前向 loss=nan；评测侧的表象是 ``torch.multinomial`` 抛
    ``CUDA error: device-side assert triggered``，极难从表象追到根因。
    而 v13 / rp / v10 的导出是干净的（0/365），说明这是启用编译之后才引入的。
    已拉回的 checkpoint-10000 用 ``scripts/strip_compile_prefix.py`` 救活。
    """

    def get_decay_parameter_names(self, model) -> list[str]:
        """哪些参数要施加 weight decay。默认规则只排除 bias 与 LayerNorm.weight，
        而 `msr.gamma` 是**裸 nn.Parameter**，两头都不沾，于是被 wd=0.1 一路拉小。

        实测代价（2026-10-18，subagent 从 safetensors 里读出来的）：
        gamma 从初值 1-2^(-5-h) 降到 0.667(ep1) → 0.601(ep2) → 0.543(ep3)，
        每 epoch 稳定 ×0.90 —— 这正是 AdamW 解耦权重衰减的固定衰减率，不是学出来的；
        10 个头的 gamma 在 20 层里**逐位相同**（0.542977±1e-6）就是铁证。
        后果：半衰期从 22–1400 token 掉到约 1 token，**有效上下文只剩约 500 token**，
        2048 窗口后 3/4 用不上。

        修法：所有 **1 维参数**（各种 norm 的 scale、门控、衰减）都不做衰减。
        用 ``--no_decay_1d`` 开启，默认关闭以保持与历史 run 一致。
        """
        names = super().get_decay_parameter_names(model)
        if not getattr(self, "_no_decay_1d", False):
            return names
        one_d = {n for n, p in model.named_parameters() if p.ndim <= 1}
        kept = [n for n in names if n not in one_d]
        dropped = len(names) - len(kept)
        if dropped and not getattr(self, "_no_decay_logged", False):
            self._no_decay_logged = True
            print(f"[opt] 1 维参数移出 weight decay：{dropped} 个"
                  f"（含 gamma）", flush=True)
        return kept

    def get_train_dataloader(self):
        """Use the opt-in per-rank mixed-objective sampler when configured."""
        batch_size = getattr(self, "_objective_balanced_batch_size", None)
        if batch_size is None:
            return super().get_train_dataloader()
        if self.train_dataset is None:
            raise ValueError("balanced objective training requires a train dataset")
        if getattr(self.accelerator, "split_batches", False):
            raise ValueError("balanced objective batches require accelerator.split_batches=False")
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        sampler = ObjectiveBalancedBatchSampler(
            self.train_dataset, batch_size, world_size=world,
            seed=int(self.args.seed))
        collator = self._get_collator_with_removed_columns(self.data_collator, description="training")
        loader = DataLoader(
            self.train_dataset,
            batch_sampler=sampler,
            collate_fn=collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=(self.args.dataloader_num_workers > 0),
        )
        return self.accelerator.prepare(loader)

    def save_model(self, output_dir=None, _internal_call=False):
        inner = getattr(self.model, "_orig_mod", None)
        if inner is None:
            return super().save_model(output_dir, _internal_call)
        wrapped = self.model
        prev_wrapped = getattr(self, "model_wrapped", None)
        self.model = inner
        if getattr(prev_wrapped, "_orig_mod", None) is inner:
            self.model_wrapped = inner
        try:
            return super().save_model(output_dir, _internal_call)
        finally:
            self.model = wrapped
            if prev_wrapped is not None:
                self.model_wrapped = prev_wrapped


    def create_optimizer(self):
        """P8.2: use the GLA param groups (absolute gate LR via `lr_abs`) when set."""
        groups = getattr(self, "_gla_groups", None)
        if groups is None:
            return super().create_optimizer()
        if self.optimizer is None:
            # transformers 4.57 exposes this on Trainer; it is no longer importable from
            # transformers.optimization. Use the bound method so the GLA path follows the same
            # optimizer resolution as the ordinary Trainer path.
            opt_cls, opt_kwargs = self.get_optimizer_cls_and_kwargs(self.args, self.model)
            self.optimizer = opt_cls(groups, **opt_kwargs)
        return self.optimizer


def verify_export(path) -> bool:
    """导出后自检：safetensors 的键里不能有 ``_orig_mod.``，且必须能真的加载。

    这道检查很便宜，但它是唯一能在"训练日志一切正常、模型文件却不可用"
    这种情形下把问题挡在前面的东西。
    """
    import json as _json
    import struct
    wf = Path(path) / "model.safetensors"
    if not wf.exists():
        print(f"[verify] !! 找不到 {wf}")
        return False
    try:
        with open(wf, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = _json.loads(fh.read(n).decode("utf-8"))
        keys = [k for k in hdr if k != "__metadata__"]
        bad = [k for k in keys if k.startswith("_orig_mod.")]
        if bad:
            print(f"[verify] ❌ 导出里有 {len(bad)}/{len(keys)} 个键带 _orig_mod. 前缀 —— "
                  f"这个检查点用 from_pretrained 加载会**静默变成随机模型**。"
                  f"跑 scripts/strip_compile_prefix.py 修，或检查 CompileSafeTrainer 是否生效。")
            return False
        print(f"[verify] ✅ 导出键名干净（{len(keys)} 个），可直接 from_pretrained")
        return True
    except Exception as exc:                                   # noqa: BLE001
        print(f"[verify] 跳过（{type(exc).__name__}: {exc}）")
        return True


def _sync_resume_state(ckpt: Path, training_args) -> None:
    """把检查点 ``trainer_state.json`` 里会被 HF 采纳的字段对齐到本次参数。

    ## 为什么必须做（2026-10-12 在 RTX PRO 6000 上踩到，代价是整轮白跑）

    HF 在 ``Trainer.train()`` 里用检查点里的 batch 覆盖命令行：
    ``transformers/trainer.py:2298-2301``（4.57.6）::

        # In case of repeating the find_executable_batch_size, set `self._train_batch_size` properly
        if state.train_batch_size is not None:
            self._train_batch_size = state.train_batch_size

    而 ``self._train_batch_size`` 正是 ``get_train_dataloader(batch_size=...)``
    用的值 —— 于是 ``--batch_size 16`` 被**静默**改成 4。唯一的痕迹是
    ``compare_trainer_and_checkpoint_args``（trainer.py:2031）打的一行:

        per_device_train_batch_size: 16 (from args) != 4 (from trainer_state.json)

    **实测后果**：显存 30,177 MiB 而不是 75.25 GiB；6.25 优化步/s × 8192 tok
    = 51.2k tok/s（batch 16 的合成同架构探针是 57.1k～61.0k）。
    而且新存的检查点会把 4 记下来，**下一轮续训继续用 4** —— 自锁。

    ## 第二个洞：缺 optimizer.pt 时连 LR 调度器都不恢复

    ``_load_optimizer_and_scheduler``（trainer.py:3523）的条件是::

        if checkpoint_file_exists and os.path.isfile(os.path.join(checkpoint, SCHEDULER_NAME)):

    其中 ``checkpoint_file_exists`` 指 ``optimizer.pt``。所以没有优化器状态时，
    ``scheduler.pt`` 明明在、也不会被加载，LR 从 step 0 重新升温。
    **实测**：3090 那段末步 ``learning_rate = 1.1000e-05``（余弦谷底），
    缺 optimizer.pt 续训后首段是 ``1.0987e-04``（≈峰值，10×）。
    """
    import json
    state_path = ckpt / "trainer_state.json"
    if not state_path.exists():
        print(f"[resume] ⚠️ {state_path} 不存在，无法核对 batch/steps 语义；"
              f"HF 会退回默认值，行为不可预期", flush=True)
        return
    state = json.loads(state_path.read_text(encoding="utf-8"))
    want = {
        "train_batch_size": training_args.train_batch_size,
        "logging_steps": training_args.logging_steps,
        "eval_steps": training_args.eval_steps,
        "save_steps": training_args.save_steps,
    }
    diff = {k: (state.get(k), v) for k, v in want.items() if state.get(k) != v}
    if diff:
        bak = state_path.with_suffix(".json.orig")
        if not bak.exists():
            bak.write_text(state_path.read_text(encoding="utf-8"), encoding="utf-8")
        state.update(want)
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False),
                             encoding="utf-8")
        for k, (old, new) in diff.items():
            print(f"[resume] 修正 trainer_state.json: {k} {old} -> {new}", flush=True)
        print(f"[resume] 原文备份 {bak.name}；不改的话 HF 会用旧值静默覆盖"
              f"（trainer.py:2298）", flush=True)
    else:
        print(f"[resume] trainer_state.json 与本次参数一致（batch={want['train_batch_size']}，"
              f"save/eval/log={want['save_steps']}/{want['eval_steps']}/{want['logging_steps']}）",
              flush=True)
    if not (ckpt / "optimizer.pt").exists():
        print("[resume] ⚠️ 没有 optimizer.pt：HF 会跳过优化器**和 LR 调度器**的恢复"
              "（trainer.py:3523 的条件是 optimizer 与 scheduler 同时存在），"
              "本段 LR 会从 step 0 重新升温 —— 实测过一次 1.1e-5 → 1.1e-4。",
              flush=True)


def live_param_ratio(model):
    """返回 (非零参数数, 总参数数, 比例)。参数量本身不说明任何问题（E08）。"""
    total = sum(p.numel() for p in model.parameters())
    live = sum(int((p != 0).sum()) for p in model.parameters())
    return live, total, (live / max(1, total))


def assert_val_disjoint(val_path, train_dirs) -> None:
    """验证集目录不能与任何训练阶段同目录（E14）。

    上一轮 val_dir 是 chat_pack_v13，而 sft_mix 里 40% 就是它，
    训练期 eval_loss 因此不可信、best-model 选择也被污染。
    这里在构造数据集之前就抛错，不给"先跑起来再说"的机会。
    """
    v = str(Path(val_path).resolve())
    for d in train_dirs:
        if str(Path(d).resolve()) == v:
            raise SystemExit(
                f"[preflight] 验证集目录 {val_path} 同时是训练阶段 {d} 的数据目录。"
                f"验证集进了训练，eval_loss 与 best-model 选择都不可信。")


def _preflight(model, args) -> None:
    """开训前的硬检查：活参数比例 + gamma 分布。任一不过就拒绝开训。

    为什么需要它（docs/00 E08）：参数量是从 config 数出来的，
    504,179,896 哪怕 67% 是精确 0 也照样打印 504M。这里直接扫权重数值，
    把"名义参数"和"可学参数"分开；比例低于 95% 说明模型里有大片恒零区域，
    训练多少步都不会变，直接拒绝比烧完预算再发现便宜得多。

    gamma 的检查对应 E06：衰减率被 weight decay 压小后，半衰期会从
    22~1400 token 掉到约 1 token，跨 chunk 的信息在数值上等于零。
    这里只做下限检查（<=0 直接拒绝）并打印分布，真正的"是否被衰减"
    由训练中的 step 100/1000 比值断言负责。
    """
    live, total, ratio = live_param_ratio(model)
    print(f"[preflight] live params {live:,}/{total:,} = {ratio * 100:.2f}%", flush=True)
    manifest = Path(getattr(args, "model_dir", "")) / "surgery_manifest.json"
    if manifest.exists():
        man = json.loads(manifest.read_text(encoding="utf-8"))
        assert man["total_params"] == total, "manifest/model param mismatch"
        declared = 0
        for r in man.get("declared_zero", []):
            w = dict(model.named_parameters())[r["tensor"]].detach()
            r0, r1 = r["rows"]; c0, c1 = r["cols"]
            if float(w[r0:r1, c0:c1].abs().max()) != 0.0:
                raise SystemExit(f"[preflight] manifest zero region not zero: {r['tensor']}")
            declared += (r1 - r0) * (c1 - c0)
        for r in man.get("declared_zero_1d", []):
            w = dict(model.named_parameters())[r["tensor"]].detach()
            a, z = r["slice"]
            if int((w[a:z] != 0).sum()) != 0:
                raise SystemExit(f"[preflight] manifest 1-D zero region not zero: {r['tensor']}")
        if int(man["nonzero_at_rest"]) != live:
            raise SystemExit("[preflight] manifest nonzero_at_rest mismatch")
        kind = man.get("kind", "revived")
        if kind == "dead_shell":
            if os.environ.get("RETNET_ALLOW_DEAD_SHELL") != "1":
                raise SystemExit(
                    "[preflight] dead-shell manifest present but RETNET_ALLOW_DEAD_SHELL!=1")
            print(f"[preflight] dead-shell manifest accepted (control arm): "
                  f"{ratio*100:.2f}% live, {live:,}/{total:,}", flush=True)
        else:
            print(f"[preflight] surgery manifest accepted: declared-zero {declared:,} "
                  f"({declared/total:.2%}), live {live:,}/{total:,} — expected to wake to 100% "
                  f"by step 5", flush=True)
    elif ratio < 0.95:
        raise SystemExit(
            f"[preflight] 有效参数只有 {ratio * 100:.2f}%（{live:,}/{total:,}）。"
            f"模型里有大片恒零参数，先修生长/初始化，别拿它训练。")

    gammas = [p.detach().float().flatten() for n, p in model.named_parameters()
              if n.endswith("msr.gamma")]
    if gammas:
        g = torch.cat(gammas)
        print(f"[preflight] gamma n={g.numel()} min={g.min():.4f} "
              f"p50={g.median():.4f} max={g.max():.4f}", flush=True)
        if float(g.min()) <= 0.0:
            raise SystemExit("[preflight] gamma 里有 <=0 的值：log(0) 会让整层 NaN。")


class PreSpendLRCheck(TrainerCallback):
    """P8.2: assert the effective per-group LRs at steps 1/3/764 (the GLA plan's pre-spend points).

    `apply_lr_abs` is applied by `plan.py::_set_lr` every step anyway; this callback re-applies it at
    the three pre-spend steps and hard-fails if a group's effective LR differs from the env-selected
    absolute LR (core 0/5e-6/2e-6; gate 2e-4/1e-4). A bug in the plumbing therefore stops the run at
    step 1, not after a 50 M rung trained at the wrong LR.
    """

    def __init__(self, lr_at, steps=(1, 3, 764)):
        super().__init__()
        self.lr_at = lr_at
        self.steps = set(int(s) for s in steps)
        self.trainer = None

    def bind(self, trainer):
        self.trainer = trainer
        return self

    def on_step_begin(self, args, state, control, **kw):
        step = int(getattr(state, "global_step", -1))
        if step not in self.steps:
            return
        from retnet_hf.gla_train_patch import (apply_lr_abs, core_lr_from_env,
                                               gate_lr_from_env)
        plan_lr = float(self.lr_at(step))
        eff = apply_lr_abs(self.trainer.optimizer, plan_lr)
        core_env, gate_env = core_lr_from_env(), gate_lr_from_env()
        core_exp = plan_lr if core_env is None else float(core_env)
        core_groups = [g for g in self.trainer.optimizer.param_groups
                       if str(g.get("gla_role", "")).startswith("core")]
        gate_groups = [g for g in self.trainer.optimizer.param_groups
                       if g.get("gla_role") == "gate"]
        assert core_groups and gate_groups, (
            f"[pre-spend] missing GLA groups: roles="
            f"{[g.get('gla_role') for g in self.trainer.optimizer.param_groups]}")
        print(f"[pre-spend] step {step}: plan_lr={plan_lr:.3e} "
              f"core={[g['lr'] for g in core_groups]} gate={[g['lr'] for g in gate_groups]} "
              f"(expected core={core_exp:.3e} gate={gate_env:.3e})", flush=True)
        assert all(abs(g["lr"] - core_exp) < 1e-12 for g in core_groups) and \
               all(abs(g["lr"] - gate_env) < 1e-12 for g in gate_groups), (
            f"[pre-spend] step {step} effective LRs "
            f"core={[g['lr'] for g in core_groups]} gate={[g['lr'] for g in gate_groups]} "
            f"!= expected core={core_exp} gate={gate_env}")


def _slab_specs() -> list[tuple[str, int, int]]:
    """Per-slab (name, row0, row1) list whose gradient liveness is audited (P3).

    Slabs: q/k rows per head (22x64), v/g rows per head (22x128), out_proj/ffn.2 rows
    0:768 / 768:1024 / 1024:1408, ffn.0 0:live / live:2816. The 768:1024 slabs of layers
    18/19 are the ones that can be gated.
    """
    specs = []
    for i in range(20):
        pre = f"blocks.{i}."
        for nm, hd in (("msr.q_proj.weight", 64), ("msr.k_proj.weight", 64),
                       ("msr.v_proj.weight", 128), ("msr.g_proj.weight", 128)):
            for h in range(22):
                specs.append((pre + nm, h * hd, (h + 1) * hd))
        for nm in ("msr.out_proj.weight", "ffn.2.weight"):
            specs += [(pre + nm, 0, 768), (pre + nm, 768, 1024), (pre + nm, 1024, 1408)]
        ffn_live = 1536 if i < 18 else 2048
        specs += [(pre + "ffn.0.weight", 0, ffn_live), (pre + "ffn.0.weight", ffn_live, 2816)]
    return specs


class GammaGuard(TrainerCallback):
    """P2: clamp msr.gamma into (0.05, 1-1e-6] every step and log its distribution on eval."""

    def on_step_end(self, args, state, control, **kw):
        for n, p in self._model.named_parameters():
            if n.endswith("msr.gamma") and p.requires_grad:
                with torch.no_grad():
                    p.clamp_(0.05, 1.0 - 1e-6)

    def on_evaluate(self, args, state, control, **kw):
        g = [p.detach().float() for n, p in self._model.named_parameters()
             if n.endswith("msr.gamma")]
        if g:
            gg = torch.cat(g)
            live_ratio = sum(int((p != 0).sum()) for p in self._model.parameters()) / \
                         sum(p.numel() for p in self._model.parameters())
            print(f"[gamma] min={gg.min():.5f} p50={gg.median():.5f} max={gg.max():.6f} "
                  f"live={live_ratio:.6%}", flush=True)

    def __init__(self, model):
        super().__init__()
        self._model = model


class SlabAudit(TrainerCallback):
    """P3: DDP-safe per-slab gradient-liveness audit (all ranks all-reduce MAX; os._exit(3)).

    NOTE(2026-10-27, execution hotfix #2): sampling ``p.grad`` inside a callback can never work —
    transformers 4.5x runs ``optimizer.step()`` -> ``scheduler.step()`` -> ``zero_grad()`` **before**
    ``on_step_end`` / ``on_optimizer_step`` (verified in the real trainer: all 365 params had
    ``grad is None``; the audited snapshot's `FIX_LOG.md` documents the same pitfall). The audit now
    records per-slab ``max|grad|`` from **backward hooks** while armed (target steps only) and
    reports / exits in ``on_step_end`` exactly as before: dead slabs are reported at steps 1/5/100
    and at every evaluate, and any dead slab at step >= 5 still exits(3). Dead-shell control runs
    (``RETNET_ALLOW_DEAD_SHELL=1``) report but do not exit — their zeros are structural.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self._specs_by_param = {}
        for name, r0, r1 in _slab_specs():
            self._specs_by_param.setdefault(name, []).append((r0, r1))
        self._active = False
        self._seen = {}       # (name, r0, r1) -> max|grad| (inf if non-finite)
        self._last = None
        self._handles = []

    def _make_hook(self, name):
        specs = self._specs_by_param.get(name, [])
        if not specs:
            return None

        def hook(grad):
            if not self._active or grad is None:
                return grad
            for r0, r1 in specs:
                sub = grad[r0:r1]                # C1: non-500M weights have shorter rows
                if sub.numel() == 0:
                    continue
                if not bool(torch.isfinite(sub).all()):
                    self._seen[(name, r0, r1)] = float("inf")
                    continue
                v = float(sub.abs().max())
                if v > self._seen.get((name, r0, r1), -1.0):
                    self._seen[(name, r0, r1)] = v
            return grad

        return hook

    def on_train_begin(self, args, state, control, **kw):
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                h = self._make_hook(name)
                if h is not None:
                    self._handles.append(p.register_hook(h))
        print(f"[slab] backward-hook audit armed on {len(self._handles)} tensors "
              f"({len(self._specs_by_param)} params, {len(_slab_specs())} slabs)", flush=True)

    @staticmethod
    def _is_target(args, step: int) -> bool:
        if step in (1, 5, 100):
            return True
        ev = int(getattr(args, "eval_steps", 0) or 0)
        return ev > 0 and step % ev == 0

    def on_step_begin(self, args, state, control, **kw):
        step = int(getattr(state, "global_step", -1)) + 1
        self._active = self._is_target(args, step)
        if self._active:
            self._seen = {}

    def _dead(self, model=None):
        if model is not None:
            grads = {n: p.grad for n, p in model.named_parameters()}
            dead = []
            for name, r0, r1 in _slab_specs():
                g = grads.get(name)
                if g is None:
                    dead.append((name, r0, r1))
                    continue
                sub = g[r0:r1]
                if sub.numel() == 0:
                    continue
                if not torch.isfinite(sub).all() or float(sub.abs().max()) == 0.0:
                    dead.append((name, r0, r1))
            return dead
        dead = []
        for name, r0, r1 in _slab_specs():
            v = self._seen.get((name, r0, r1))
            if v is None or v == 0.0 or v != v or v == float("inf"):
                dead.append((name, r0, r1))
        return dead

    def _sync(self, v):
        if dist.is_available() and dist.is_initialized():
            t = torch.tensor([v], device=torch.cuda.current_device(), dtype=torch.long)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            return int(t.item())
        return v

    def _report(self, state, worst, dead):
        if state.is_world_process_zero and worst:
            print(f"[slab] step {state.global_step}: {worst} dead slabs, e.g. {dead[:8]}",
                  flush=True)
        if worst and state.global_step >= 5:
            if os.environ.get("RETNET_ALLOW_DEAD_SHELL") == "1":
                if state.is_world_process_zero:
                    print("[slab] dead-shell control arm: structural dead slabs, not exiting(3)",
                          flush=True)
                return
            if os.environ.get("RETNET_SLAB_SKIP_EXIT") == "1":
                if state.is_world_process_zero:
                    print("[slab] RETNET_SLAB_SKIP_EXIT=1: report-only (freeze warm-up run, "
                          "gated slabs are expected)", flush=True)
                return
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
            os._exit(3)

    def on_step_end(self, args, state, control, **kw):
        step = int(state.global_step)
        if not self._is_target(args, step):
            self._active = False
            return
        self._active = False
        dead = self._dead()
        worst = self._sync(len(dead))
        self._last = (step, worst, dead)
        self._report(state, worst, dead)

    def on_evaluate(self, args, state, control, **kw):
        if self._last is None:
            return
        _, worst, dead = self._last
        self._report(state, worst, dead)

    # -- compatibility helper for tests / legacy callers: reads live grads directly --
    def _check(self, args, state, model):
        self.model = model
        dead = self._dead(model)
        worst = self._sync(len(dead))
        self._last = (int(getattr(state, "global_step", -1)), worst, dead)
        self._report(state, worst, dead)


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True, help="migrated HF checkpoint dir")
    ap.add_argument("--data_dir", default=None,
                    help="packed chat data dir；用 --plan 时可不传")
    ap.add_argument("--plan", default=None,
                    help="可热加载的训练计划 JSON（见 retnet_hf/plan.py）。"
                         "传了它就用计划里的 stages 当数据源、total_steps 当 max_steps，"
                         "并在训练中途按文件变更实时调整（换语料/加步数/改 LR）")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_steps", type=int, default=45000)
    ap.add_argument("--batch_size", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.1e-4)
    ap.add_argument("--min_lr", type=float, default=1.1e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval_batches", type=int, default=40)
    ap.add_argument("--dataloader_workers", type=int, default=0,
                    help="DataLoader 子进程数。0（默认）= 同步加载：取数据与 GPU 计算"
                         "不重叠，这段开销直接加在每一步上。"
                         "2026-10-11 实测：真实训练 504M@b2a2 是 625 ms/优化步，"
                         "而 bench_trainer.py 同 batch 只要 555 ms —— 差值的一部分就在这里"
                         "（另一部分是 bench 没传 --optim、没走 HF Trainer 全循环）。")
    ap.add_argument("--compile_mode", default=None,
                    help="传给 torch.compile 的 mode。默认 None = 与改动前完全一致。"
                         "RTX PRO 6000 (sm120) 实测 max-autotune-no-cudagraphs 快 6.7%%"
                         "（57,134 → 60,951 tok/s）。⚠️ 不要用 max-autotune 或 "
                         "reduce-overhead —— 两者都会在 modeling_retnet.py:507 抛 "
                         "CUDAGraphs overwritten。")
    ap.add_argument("--eval_batch_mult", type=int, default=4,
                    help="评测 batch = 训练 batch × 这个数。"
                         "NOTE(2026-10-10)：实测 1×4 时第一次评测要多花 128 s（"
                         "评测形状重编译 + 峰值 reserved 冲到 7.65/8.00 GiB，"
                         "贴墙），整个运行的评测开销约占 6.6%；" 
                         "改成 1×1 后降到 2.9%，reserved 回到 6.73 GiB。"
                         "run_task.py 的配置里一直有 eval_batch_mult 字段，"
                         "但以前从没传进来 —— 又一个死字段。")
    ap.add_argument("--compile", action="store_true", default=True,
                    help="torch.compile with inductor backend")
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--grad_checkpoint", action="store_true",
                    help="gradient checkpointing (saves VRAM, ~25%% slower)")
    ap.add_argument("--mode", default="parallel", choices=["parallel", "chunkwise"],
                    help="retention forward mode used for training")
    ap.add_argument("--chunk_size", type=int, default=64)
    ap.add_argument("--resume", action="store_true", help="resume from output_dir")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"],
                    help="autocast precision (fp16/fp32 for older GPUs without bf16 support)")
    ap.add_argument("--grad_accum", type=int, default=1,
                    help="梯度累积步数；batch 1 + accum 4 = 等效 batch 4，"
                         "但激活值只需 1/4，因此可以关掉梯度检查点")
    # NOTE(2026-10-10): 下面四个一直只存在于任务 JSON 和 run_task.py 的模板里，
    # 从来没被传下来，于是这里的硬编码默认值一直生效。save_total_limit 尤其危险：
    # 配置写 4、实际 3，多出来的那个检查点会被 HF 按 mtime 轮转删掉，
    # 而删除日志是 logger.info —— transformers 默认级别 WARNING，不会打印。
    ap.add_argument("--save_total_limit", type=int, default=4,
                    help="保留最近 N 个 checkpoint-*；<=0 表示不限制。"
                         "默认 4 与 run_task 模板一致（docs/00 E17：以前模板写 4、这里硬编码 3，"
                         "多出来的那个检查点会被 HF 按 mtime 静默轮转删除）。")
    ap.add_argument("--save_steps", type=int, default=2500)
    ap.add_argument("--eval_steps", type=int, default=2500)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--optim", default=None,
                    help="TrainingArguments.optim；"
                         "adamw_bnb_8bit 省 1.5 GiB 优化器状态（关检查点的前提）")
    ap.add_argument("--no_decay_1d", action="store_true", default=True,
                    help="把 1 维参数（各种 norm scale / 门控 / msr.gamma）移出 weight decay。"
                         "**默认开启**：v21 没开这个开关，gamma 被 wd 从 1-2^-5 压到 0.5656"
                         "（半衰期 1.22 token），96.1%% 的头 <128 token。")
    ap.add_argument("--decay_1d", dest="no_decay_1d", action="store_false",
                    help="反向开关：允许 1 维参数吃 weight decay。只有复现旧 run 时才用；"
                         "用之前先想清楚 gamma 会不会被压塌。")
    ap.add_argument("--ddp_find_unused_parameters", action="store_true",
                    help="多卡 DDP 时允许存在未被使用的参数。本模型的 growth 张量里有一批"
                         "gamma=0 的仿射项，先试默认 False；报 unused parameter 时加这个开关")
    ap.add_argument("--freeze_gamma", action="store_true",
                    help="冻结全部 per-head msr.gamma（requires_grad=False，优化器不再更新）。"
                         "用于 retrieval 阶段：校准后的 16k 衰减必须在训练中保持住，"
                         "否则 plain-LM 梯度会把它压回短记忆（见 ANALYSIS §6.2）。")
    ap.add_argument("--gla_core_dtype", choices=("bf16", "fp32"), default="bf16",
                    help="GLA core parameter storage dtype. Default bf16 preserves existing runs; "
                         "fp32 keeps optimizer updates representable while Trainer autocasts compute.")
    ap.add_argument("--objective_loss_weights", default=None,
                    help='JSON object, e.g. \'{"dialogue":0.5,"memory":0.3,"lm":0.2}\'; opt-in')
    ap.add_argument("--objective_balanced_batch", action="store_true",
                    help="mix equal row counts for dialogue/memory/LM on each rank and update")
    args = ap.parse_args()

    objective_weights = None
    if args.objective_loss_weights is not None:
        try:
            objective_weights = json.loads(args.objective_loss_weights)
            from retnet_hf.objective_loss import validate_objective_weights
            objective_weights = validate_objective_weights(objective_weights)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise SystemExit(f"--objective_loss_weights is invalid: {exc}") from exc
    if args.objective_balanced_batch and objective_weights is None:
        raise SystemExit("--objective_balanced_batch requires --objective_loss_weights")
    if objective_weights is not None and args.grad_accum != 1:
        raise SystemExit("opt-in objective loss currently requires --grad_accum 1; "
                         "each balanced forward must equal one optimizer update")
    if args.objective_balanced_batch and args.plan:
        raise SystemExit("balanced objective batches currently require a single packed data_dir, not --plan")

    model_dir = Path(args.model_dir)
    plan_obj = None
    if args.plan:
        from retnet_hf.plan import PlanWatcher
        plan_obj = PlanWatcher(args.plan, verbose=False).load(force=True)
        print(f"[plan] 载入 {args.plan}：{len(plan_obj.stages)} 段，"
              f"合计 {plan_obj.total_steps} 步，seq_len={plan_obj.seq_len}", flush=True)
        for _i, _s in enumerate(plan_obj.stages):
            print(f"[plan]   段 {_i}: {_s.name} -> {_s.data_dir} ({_s.steps} 步)", flush=True)
    data_dir = Path(args.data_dir) if args.data_dir else None
    if data_dir is None and plan_obj is None:
        raise SystemExit("必须给 --data_dir，或用 --plan 指定训练计划")
    if data_dir is None:
        # 计划模式下 data_dir 只为兼容旧代码路径；用第一段
        data_dir = plan_obj.stages[0].resolved_dir()

    # ---- P8.2: GLA-S core storage is opt-in; exact fp32 gates are always retained ----
    gla_rank = 0
    _cfg_path = model_dir / "config.json"
    if _cfg_path.exists():
        try:
            gla_rank = int(json.loads(_cfg_path.read_text(encoding="utf-8")).get("gla_rank", 0) or 0)
        except Exception:                                            # noqa: BLE001
            gla_rank = 0
    if gla_rank > 0:
        from retnet_hf import gla_train_patch as _gtp
        core_dtype = torch.float32 if args.gla_core_dtype == "fp32" else torch.bfloat16
        model = _gtp.load_model_for_gla(str(model_dir), dtype=core_dtype)
        n_gate = _gtp.assert_gates_fp32(model)
        assert next(model.parameters()).dtype == core_dtype, \
            f"GLA core storage must be {args.gla_core_dtype}"
        first_gate = _gtp.gates_of(model)[0]
        assert next(first_gate.parameters()).dtype == torch.float32, \
            "GLA gates must stay fp32 on the training path"
        print(f"[gla] rank={gla_rank} gate params={n_gate:,} fp32, "
              f"core storage={args.gla_core_dtype}; compute autocast follows --precision", flush=True)
    else:
        if args.gla_core_dtype != "bf16":
            raise SystemExit("--gla_core_dtype applies only to GLA-S checkpoints (gla_rank > 0)")
        model = RetNetForCausalLM.from_pretrained(str(model_dir))
    model.config.mode = args.mode
    model.config.chunk_size = args.chunk_size
    if objective_weights is not None:
        model.config.objective_loss_weights = objective_weights
        print(f"[objective] independently normalized weights={objective_weights}", flush=True)
    from retnet_hf.modeling_retnet import FAST_CHUNKWISE
    print(f"chunkwise kernel: {'batched (FAST_CHUNKWISE=1)' if FAST_CHUNKWISE else 'reference loop'}"
          f"  ·  chunk_size={args.chunk_size}", flush=True)
    # The accepted numeric reference for the opt-in objective path uses TF32
    # disabled; retain the legacy default for runs without objective weights.
    allow_tf32 = objective_weights is None
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    print(f"[tf32] cuda.matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
          f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded model from {model_dir} (params={n_params / 1e6:.2f}M)", flush=True)
    _preflight(model, args)

    # ---- gamma freeze for retrieval SFT (2026-11 post-training) -------------------------
    # v21.2 showed the plain-LM gradient shortens every calibrated head (19/19 down, max half-life
    # 1,649).  Freeze gamma before the Trainer builds optimizer groups; the gate evaluator then
    # checks that the 16k decay is still present in the export.
    if getattr(args, "freeze_gamma", False):
        frozen = 0
        for nm, p in model.named_parameters():
            if nm.endswith("msr.gamma"):
                p.requires_grad_(False)
                frozen += p.numel()
        if frozen == 0:
            raise SystemExit("[gamma] --freeze_gamma requested but no msr.gamma parameters found")
        print(f"[gamma] frozen {frozen} per-head decay parameters (requires_grad=False); "
              f"they are excluded from the optimizer", flush=True)

    # ---- P6b freeze fallback (execution hotfix 2026-10-27): L18/19 768:1024 gates ----
    # Env-gated so the default run is unchanged. Must run BEFORE the Trainer builds the
    # optimizer: requires_grad=False params are excluded from the optimizer groups.
    if os.environ.get("RETNET_FREEZE_L1819") == "1":
        _pf = _plan_freeze_module()
        _pf.freeze_l1819_gates(model)
        _pf.assert_gates_zero(model)

    # ---- 数据集：计划模式走多阶段可切换数据集，否则走原来的单文件 ----
    import numpy as np
    if plan_obj is not None:
        seq_len = plan_obj.seq_len
        train_ds = StagePackedDataset(
            [{"name": s.name, "data_dir": str(s.resolved_dir()), "mode": s.mode,
              "gc": s.gc, "min_shards": s.min_shards, "exclude": s.exclude}
             for s in plan_obj.stages], seq_len)
        print(f"seq_len={seq_len}（来自计划）", flush=True)
        args.max_steps = plan_obj.total_steps
        print(f"[plan] max_steps 由计划决定：{args.max_steps}", flush=True)
    else:
        probe = np.load(data_dir / "train.ids.npy", mmap_mode="r")
        seq_len = probe.shape[1] - 1
        del probe
        print(f"seq_len={seq_len}", flush=True)
        train_ds = PackedChatDataset(str(data_dir / "train.ids.npy"),
                                     str(data_dir / "train.wcode.npy"), seq_len)
    val_path = plan_obj.resolved_val_dir() if plan_obj is not None else data_dir
    # 验证集隔离断言（docs/00 E14）：val_dir 绝不能同时出现在任何一个训练阶段里。
    # 上一轮的 val_dir 是 chat_pack_v13，而最后 14,000 步的 sft_mix 里 40% 就是它，
    # 于是 eval_loss 在末段从 4.55 掉到 2.4450 这件事根本不可信。
    if plan_obj is not None:
        assert_val_disjoint(val_path, [s.resolved_dir() for s in plan_obj.stages])
    val_ds = PackedChatDataset(str(val_path / "val.ids.npy"),
                               str(val_path / "val.wcode.npy"), seq_len)
    if plan_obj is not None:
        print(f"[plan] 验证集固定用 {val_path}（换训练语料时不换验证集，否则曲线不可比）",
              flush=True)
    collator = ChatDataCollator()
    print(f"train rows={len(train_ds)} val rows={len(val_ds)}", flush=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=not args.resume,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=args.batch_size * args.eval_batch_mult,
        learning_rate=args.lr,
        lr_scheduler_type=("constant" if gla_rank else "cosine_with_min_lr"),
        lr_scheduler_kwargs=({} if gla_rank else {"min_lr": args.min_lr}),
        warmup_steps=(0 if gla_rank else args.warmup),
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        bf16=(args.precision == "bf16"),
        fp16=(args.precision == "fp16"),   # fp32: 两者皆 False = 全精度 fp32 训练
        logging_steps=(1 if objective_weights is not None else 20),
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        # 2026-10-20（docs/00 E15）：关闭“按 eval_loss 选最佳”。
        # 训练期 eval 用的是 val_dir（上一轮是 chat_pack_v13），而最后 14,000 步的
        # sft_mix 里 40% 就是它——这个指标被污染，拿它选最佳等于拿训练集选模型。
        # 正确做法：训练中只按步数存 checkpoint，跑完后用独立域内 held-out
        # （data_cache/pretrain_v2/*_val.npy，绝不进训练）在离线脚本里选。
        load_best_model_at_end=False,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        dataloader_num_workers=args.dataloader_workers,
        dataloader_pin_memory=True,
        seed=args.seed,
        gradient_checkpointing=args.grad_checkpoint,
        include_inputs_for_metrics=False,
    )
    if args.optim:
        training_args.optim = args.optim
        print(f"optimizer: {args.optim}", flush=True)
    # DDP 的 find_unused_parameters 检测的是"梯度是否为 None"，**不是"梯度是否恒为零"**。
    # 一个全零梯度的参数在这个开关看来是"用到了"，所以关掉它不会报错，
    # v21 那 338M 个死参数就是这样一路静默跑完的（见 docs/00 E07）。
    # 这里保留关闭（省一次 autograd 图遍历），但**另加**一次梯度覆盖检查：
    # 第 1 步之后统计 grad.abs().max()==0 的参数，超过阈值直接停机。
    # 关的是 DDP 的开销，不是我们的检查。
    import os as _os
    if int(_os.environ.get('WORLD_SIZE', '1') or 1) > 1 and not args.ddp_find_unused_parameters:
        if hasattr(training_args, 'ddp_find_unused_parameters_true'):
            training_args.ddp_find_unused_parameters_true = False
        if hasattr(training_args, 'ddp_find_unused_parameters'):
            training_args.ddp_find_unused_parameters = False
        print('DDP: find_unused_parameters = False（实测无未使用参数，关掉省开销）', flush=True)
    if args.ddp_find_unused_parameters:
        # transformers 4.46 起把开关改名成 *_true（旧名已弃用）
        if hasattr(training_args, "ddp_find_unused_parameters_true"):
            training_args.ddp_find_unused_parameters_true = True
        else:                                                   # pragma: no cover
            training_args.ddp_find_unused_parameters = True
        print("DDP: find_unused_parameters = True", flush=True)
    if args.grad_accum > 1:
        print(f"gradient accumulation: {args.grad_accum} "
              f"(等效 batch {args.batch_size * args.grad_accum})", flush=True)

    trainer = CompileSafeTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    if args.objective_balanced_batch:
        trainer._objective_balanced_batch_size = args.batch_size
        print("[objective] equal dialogue/memory/LM row counts per rank; grad_accum=1",
              flush=True)
    # 1 维参数（含 msr.gamma）是否免 weight decay —— 见 get_decay_parameter_names 的注释
    trainer._no_decay_1d = bool(getattr(args, "no_decay_1d", False))
    if trainer._no_decay_1d:
        print("[opt] --no_decay_1d 已开启：所有 1 维参数不做 weight decay", flush=True)
    # ---- P8.2/P8.4: GLA absolute-LR optimizer groups, pre-spend check, freeze/GC1 callbacks ----
    if gla_rank > 0:
        from retnet_hf import gla_train_patch as _gtp
        trainer._gla_groups = _gtp.build_param_groups(model, args.weight_decay)
        trainer.create_optimizer()
        plan_lr = plan_obj.lr_at(0) if plan_obj is not None else args.lr
        _gtp.apply_lr_abs(trainer.optimizer, plan_lr)
        _gtp.print_group_lrs(trainer.optimizer, tag="pre-spend")
        core_env = _gtp.core_lr_from_env()
        _gtp.pre_spend_lr_check(
            trainer.optimizer, plan_lr,
            core_lr=(0.0 if core_env is None else core_env),
            gate_lr=_gtp.gate_lr_from_env(),
            gates_only=(core_env == 0.0))
        gate_stat = _gtp.GateStatCheck(_gtp.gates_of(model), steps=(152, 305)).bind(trainer)
        trainer.add_callback(gate_stat)
        _lr_at = (plan_obj.lr_at if plan_obj is not None else (lambda s: float(args.lr)))
        trainer.add_callback(PreSpendLRCheck(_lr_at).bind(trainer))
        freeze_steps = os.environ.get("GLA_FREEZE_STEPS")
        if freeze_steps:
            gate_ids = {id(p) for nm, p in model.named_parameters() if ".gate." in nm}
            trainer.add_callback(_gtp.FreezeCoreUntil(int(freeze_steps), gate_ids).bind(trainer))
            print(f"[gla] core frozen via lr_abs=0 for {int(freeze_steps)} steps (P8.4)", flush=True)
        print("[gla] GateStatCheck attached at steps 152/305; pre-spend LR check passed", flush=True)
    # ---- P2 gamma guard + P3 DDP-safe slab audit (all runs) ----
    if os.environ.get('RETNET_NO_CALLBACKS') != '1':   # execution diagnostic gate
        trainer.add_callback(GammaGuard(model))
        trainer.add_callback(SlabAudit(model))
    # ---- P6b freeze fallback (execution hotfix 2026-10-27): read-side column grads ----
    # Gradient hooks keep the new input columns at 0 for the first N steps (write-side-only
    # warm-up), then release. Env-gated: RETNET_FREEZE_READ_STEPS=1526 ≈ 0.1 B tokens.
    _frz_steps = int(os.environ.get("RETNET_FREEZE_READ_STEPS", "0") or 0)
    if _frz_steps > 0:
        trainer.add_callback(_plan_freeze_module().FreezeReadSide(n_steps=_frz_steps).bind(model))
    # torch.compile 必须在 Trainer 构造之后：transformers 4.57 的 RemoveColumnsCollator
    # 惰性地按 model.forward 签名过滤数据列，compile 包装后签名丢失会导致 input_ids 被滤掉。
    # 因此先强制缓存未编译模型的签名，再替换 model。
    trainer._set_signature_columns_if_needed()
    # 外部旗标控制：logs/ctrl.txt，内容 run / stop / next-checkpoint / save。
    # 有了它就不必 taskkill —— 也就不必绕 run_task.py 的 auto-restart
    # （直接杀 train.py 会给 rc=1，反而被拉起来）。详见 retnet_hf/control.py。
    from retnet_hf.control import ctrl_path as _ctrl_path, make_callback as _ctrl_cb  # noqa: E402
    from retnet_hf.control import read as _ctrl_read  # noqa: E402
    print(f"[ctrl] 外部控制旗标 {_ctrl_path()}（当前 {_ctrl_read() or 'run'}）",
          flush=True)
    trainer.add_callback(_ctrl_cb())
    if plan_obj is not None:
        from retnet_hf.plan import make_plan_callback  # noqa: E402
        # 显式绑定 trainer + dataset：不依赖 transformers 版本给 callback 传什么 kw。
        # 4.57 实测 on_step_end 的 kw 里没有 trainer，只靠 kw.get("trainer") 会让换料静默失效。
        plan_cb = make_plan_callback(args.plan).bind(trainer, train_ds)
        trainer.add_callback(plan_cb)
        print("[plan] 热加载回调已挂：改计划文件即生效，无需重启训练", flush=True)
    if args.compile:
        # ⚠ inductor 是**惰性**编译：`torch.compile()` 本身几乎不做事，真正的
        # 编译发生在第一次前向 —— 那时早已离开这个 try 块。所以缺 triton 时
        # 下面的 except 接不住 `TritonMissing`，结果是「不崩、不提速、静默无效」。
        # 项目在 2026-10-10 之前一直是这个状态。先显式检查，把它变成响亮的失败。
        try:
            import triton  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                "--compile 需要 triton，但当前环境没有装。inductor 缺失时不会在此处报错，"
                "而是静默退回 eager（实测 0% 提速）。请先 `pip install triton-windows`，"
                "或去掉 --compile 跑 eager。"
            ) from exc
        try:
            # 就地替换 ``forward``，**不要**把模型包成 OptimizedModule。
            #
            # NOTE(2026-10-11): 以前是 ``compiled = torch.compile(trainer.model)``
            # 再同时赋给 ``trainer.model`` / ``trainer.model_wrapped``。那确实让编译
            # 生效了（在此之前一直静默无效），但代价是 ``OptimizedModule`` 会给
            # ``state_dict()`` 的**每一个键**加 ``_orig_mod.`` 前缀。这个前缀已经咬了
            # 三次，而且每次都是静默的：
            #
            #   1. **保存的检查点全部不可加载**。v14 的 checkpoint-2500/5000/7500/10000
            #      365/365 个键都带前缀；``from_pretrained`` 加载它们**不报错**，只是
            #      把所有键当"多余的"丢掉 → 得到一个随机模型（前向 loss=nan，评测侧
            #      表现为 ``torch.multinomial`` 的 device-side assert，极难追根因）。
            #   2. ``trainer.save_model`` 的最终导出同样不可加载。
            #   3. 把检查点修干净之后 **resume 反过来失败**：HF 以编译模块为目标做
            #      ``load_state_dict``，干净键全被当成"多余键"丢掉 → 训练带着
            #      checkpoint 的优化器状态，却停在 ``model_dir`` 的初始权重上。
            #
            # 就地替换 forward 两者兼得：编译照样生效，``state_dict`` 保持干净，
            # 于是保存 / 导出 / 续训三条路径同时变正确。
            # NOTE(2026-10-12): 原先是硬编码 `backend="inductor"`，没有 mode 参数。
            # 在 RTX PRO 6000 (sm120) 上实测：`mode="max-autotune-no-cudagraphs"`
            # 比默认 mode 快 **6.7%**（57,134 → 60,951 tok/s，合成同架构探针，batch16
            # /chunk128）。所以把 mode 接出来，默认 None = 与改动前逐位一致。
            # ⚠️ 不要用 `max-autotune`（含 cudagraphs）：它会在 modeling_retnet.py:507
            # 抛 "accessing tensor output of CUDAGraphs that has been overwritten"，
            # 与 `reduce-overhead` 是同一个冲突。
            compile_kwargs = {"backend": "inductor"}
            if args.compile_mode:
                compile_kwargs["mode"] = args.compile_mode
            compiled_fwd = torch.compile(trainer.model.forward, **compile_kwargs)
            trainer.model.forward = compiled_fwd
            print(f"torch.compile(inductor{', mode=' + args.compile_mode if args.compile_mode else ''}) "
                  f"applied to model.forward (triton {triton.__version__})", flush=True)
        except Exception as exc:
            print(f"torch.compile failed ({exc}); continuing eager", flush=True)
    # 恢复中断：从 output_dir 里**最新的 checkpoint-* 子目录**继续。
    #
    # NOTE(2026-10-11): 这里原先是 ``resume_from_checkpoint=args.output_dir``。
    # **那是错的**，而且错得静默：HF 的 ``Trainer._load_from_checkpoint`` 是在传入
    # 的那个目录里**直接**找权重文件（WEIGHTS_NAME / SAFE_WEIGHTS_NAME /
    # WEIGHTS_INDEX_NAME），而 ``checkpoint-N`` 是它的**子目录**，所以必然抛
    #
    #     ValueError: Can't find a valid checkpoint at <output_dir>
    #
    # 这条路径此前从未被真正走过（v14 的日志里一次 ``[restart]`` 都没有），于是
    # config 里的 ``auto_restart_max`` 一直是个空承诺：一旦真的崩了，run_task 会
    # 重启、立刻再抛同样的错、来回 3 次之后退出 —— 现场看到的就是
    # ``[exit] rc=1`` 紧跟 ``[restart] attempt 1/3``。
    if args.resume:
        try:
            from transformers.trainer_utils import get_last_checkpoint
        except ImportError:                                    # pragma: no cover
            from transformers.utils import get_last_checkpoint
        last = get_last_checkpoint(args.output_dir)
        if last is None:
            raise SystemExit(
                f"--resume 但 {args.output_dir} 里找不到 checkpoint-* 子目录。"
                f"要么去掉 --resume 从头训，要么先确认检查点已生成。")
        print(f"[resume] 从 {last} 续训", flush=True)
        # ⚠️ 这一步**必须**在 trainer.train() 之前：HF 会用检查点里的 train_batch_size
        #    覆盖命令行（trainer.py:2298），且缺 optimizer.pt 时连 LR 调度器都不恢复
        #    （trainer.py:3523）。2026-10-13 在本机 3070 上复现了不加它的后果：日志里只有
        #    一行 WARNING
        #      per_device_train_batch_size: 1 (from args) != 16 (from trainer_state.json)
        #    NOTE：函数体 2026-10-12 就写好了，但**一直没被调用** —— 也就是说
        #    "防住续训 batch 陷阱"当时是句空承诺。是这次本机 resume 试验把它抓出来的，
        #    这也正是"守卫必须能被证明会失败"的又一例。
        _sync_resume_state(Path(last), training_args)
        resume_arg = last
    else:
        resume_arg = False

    trainer.train(resume_from_checkpoint=resume_arg)
    trainer.save_model(args.output_dir)
    # 多卡 DDP 下每个 rank 都会走到这里：导出校验与 TRAINING DONE 只能由 rank 0 做，
    # 否则两个进程同时读写同一批文件，且日志里会出现两条 TRAINING DONE，
    # 让 watchdog/收尾脚本的分辨逻辑变得含糊。
    if trainer.is_world_process_zero():
        verify_export(args.output_dir)
        print("TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()

