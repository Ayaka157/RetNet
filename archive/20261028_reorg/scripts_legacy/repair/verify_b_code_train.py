"""Reviewer B coding audit: P0/P2/P3/SlabAudit/plan.py LR + task/plan JSON validation.

CPU only, no GPU, no cloud.  Each check prints PASS/FAIL and the script exits 1 with a list if
anything fails.  Intended for the applied tree (clean commit f378a1d + P0/P2/P3/P8 patches).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

fails: list[str] = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(f"{name} {detail}".strip())


# ------------------------------------------------------------------ tiny model helpers
def tiny_model(gla_rank=0, use_gla=None):
    if use_gla is None:
        use_gla = gla_rank > 0
    from retnet_hf import RetNetForCausalLM, RetNetHFConfig
    cfg = RetNetHFConfig(vocab_size=256, d_model=64, num_layers=2, num_heads=2, value_dim=128,
                         ffn_dim=128, dropout=0.0, tie_weights=False, use_gla=gla_rank > 0,
                         use_swiglu=False, use_growth_ln=False, gla_rank=gla_rank,
                         gla_groups=1, gla_layers="all")
    cfg.mode = "chunkwise"
    cfg.chunk_size = 64
    torch.manual_seed(1234)
    return RetNetForCausalLM(cfg).eval()


def zero_region(m, name, rows, cols):
    d = dict(m.named_parameters())
    with torch.no_grad():
        d[name][rows[0]:rows[1], cols[0]:cols[1]] = 0.0


def test_preflight():
    from retnet_hf.train import _preflight, live_param_ratio
    m = tiny_model()
    live0, total, ratio0 = live_param_ratio(m)
    with tempfile.TemporaryDirectory() as td:
        # a) all-live checkpoint accepted without manifest
        try:
            _preflight(m, SimpleNamespace(model_dir=td))
            check("preflight: normal checkpoint accepted without manifest", True)
        except SystemExit as e:
            check("preflight: normal checkpoint accepted without manifest", False, f"-> {e}")
        # b) <95% live without manifest rejected (zero the embedding matrix)
        m2 = tiny_model()
        with torch.no_grad():
            dict(m2.named_parameters())["embedding.weight"].zero_()
        live, total, ratio = live_param_ratio(m2)
        try:
            _preflight(m2, SimpleNamespace(model_dir=str(Path(td) / "nomanifest")))
            check("preflight: sub-95% checkpoint without manifest rejected", False,
                  f"(no exit, ratio={ratio:.3f})")
        except SystemExit as e:
            check("preflight: sub-95% checkpoint without manifest rejected", "有效参数只有" in str(e))
        # c) revived manifest accepted (declared zero block on embedding.weight)
        m3 = tiny_model()
        zero_region(m3, "embedding.weight", (0, 8), (0, 16))
        live3, total3, _ = live_param_ratio(m3)
        man = {"kind": "revived", "total_params": total3, "nonzero_at_rest": live3,
               "declared_zero": [{"tensor": "embedding.weight", "rows": [0, 8], "cols": [0, 16]}]}
        d = Path(td) / "revived"; d.mkdir()
        (d / "surgery_manifest.json").write_text(json.dumps(man), encoding="utf-8")
        try:
            _preflight(m3, SimpleNamespace(model_dir=str(d)))
            check("preflight: revived surgery manifest accepted", True)
        except SystemExit as e:
            check("preflight: revived surgery manifest accepted", False, f"-> {e}")
        # d) dead-shell manifest gated by env
        man2 = dict(man); man2["kind"] = "dead_shell"
        d2 = Path(td) / "dead"; d2.mkdir()
        (d2 / "surgery_manifest.json").write_text(json.dumps(man2), encoding="utf-8")
        os.environ.pop("RETNET_ALLOW_DEAD_SHELL", None)
        try:
            _preflight(m3, SimpleNamespace(model_dir=str(d2)))
            check("preflight: dead-shell without env rejected", False)
        except SystemExit as e:
            check("preflight: dead-shell without env rejected",
                  "RETNET_ALLOW_DEAD_SHELL" in str(e))
        os.environ["RETNET_ALLOW_DEAD_SHELL"] = "1"
        try:
            _preflight(m3, SimpleNamespace(model_dir=str(d2)))
            check("preflight: dead-shell accepted with RETNET_ALLOW_DEAD_SHELL=1", True)
        except SystemExit as e:
            check("preflight: dead-shell accepted with RETNET_ALLOW_DEAD_SHELL=1", False, f"-> {e}")
        os.environ.pop("RETNET_ALLOW_DEAD_SHELL", None)
        # e) nonzero_at_rest mismatch rejected
        man3 = dict(man); man3["nonzero_at_rest"] = live3 + 1
        d3 = Path(td) / "bad"; d3.mkdir()
        (d3 / "surgery_manifest.json").write_text(json.dumps(man3), encoding="utf-8")
        try:
            _preflight(m3, SimpleNamespace(model_dir=str(d3)))
            check("preflight: nonzero_at_rest mismatch rejected", False)
        except (SystemExit, AssertionError) as e:
            check("preflight: nonzero_at_rest mismatch rejected", "mismatch" in str(e))
        # f) declared zero region that is not zero rejected
        m4 = tiny_model()
        live4, total4, _ = live_param_ratio(m4)
        man4 = {"kind": "revived", "total_params": total4, "nonzero_at_rest": live4,
                "declared_zero": [{"tensor": "embedding.weight", "rows": [0, 8], "cols": [0, 16]}]}
        d4 = Path(td) / "notzero"; d4.mkdir()
        (d4 / "surgery_manifest.json").write_text(json.dumps(man4), encoding="utf-8")
        try:
            _preflight(m4, SimpleNamespace(model_dir=str(d4)))
            check("preflight: declared-zero region that is not zero rejected", False)
        except SystemExit as e:
            check("preflight: declared-zero region that is not zero rejected",
                  "zero region not zero" in str(e))


def test_gamma_guard():
    from retnet_hf.train import GammaGuard
    m = tiny_model(gla_rank=8)  # use_gla=True -> learnable msr.gamma
    gammas = [p for n, p in m.named_parameters() if n.endswith("msr.gamma")]
    check("gamma: model has msr.gamma params", len(gammas) > 0, f"({len(gammas)})")
    with torch.no_grad():
        gammas[0][0] = 0.001
        gammas[0][1] = 1.0
    cb = GammaGuard(m)
    check("gamma: callback binds model", cb._model is m)
    cb.on_step_end(None, SimpleNamespace(global_step=1), None)
    g0 = gammas[0].detach()
    check("gamma: clamp lower bound", float(g0.min()) >= 0.05, f"(min={float(g0.min()):.5f})")
    check("gamma: clamp upper bound", float(g0.max()) <= 1.0 - 1e-6 + 1e-9,
          f"(max={float(g0.max()):.7f})")
    cb.on_evaluate(None, SimpleNamespace(global_step=1), None)  # must not raise


def test_slab_audit():
    import retnet_hf.train as T
    m = tiny_model()
    ids = torch.randint(1, 256, (1, 64))
    m(input_ids=ids, labels=ids).loss.backward()
    specs = T._slab_specs()
    check("slab: _slab_specs non-empty", len(specs) > 0, f"({len(specs)} slabs)")
    audit = T.SlabAudit(m)
    check("slab: constructor binds model", audit.model is m)
    try:
        dead = audit._dead(m)
        check("slab: _dead returns list on tiny model", isinstance(dead, list),
              f"({len(dead)} dead)")
    except Exception as e:  # noqa: BLE001
        # not a KeyError path: empty slices for non-500M tensor shapes. Execution uses the 500M
        # model where every (name, r0:r1) slice is non-empty; report as robustness finding.
        check("slab: _dead tolerates non-500M shapes (robustness)", False,
              f"-> {type(e).__name__}: {e}")
        dead = []
    check("slab: _sync without dist returns input", audit._sync(7) == 7)
    try:
        audit.on_step_end(None, SimpleNamespace(global_step=1, is_world_process_zero=True), None)
        check("slab: step-1 check runs without KeyError", True)
    except Exception as e:  # noqa: BLE001
        check("slab: step-1 check runs without KeyError", False, f"-> {type(e).__name__}: {e}")
    # DDP-safe path: fake dist object that is initialized (single rank). No real NCCL needed:
    # patch torch.cuda.current_device to CPU-safe by using a monkeypatched tensor creation.
    class _FakeDist:
        ReduceOp = SimpleNamespace(MAX="max")

        @staticmethod
        def is_available():
            return True

        @staticmethod
        def is_initialized():
            return True

        @staticmethod
        def all_reduce(t, op=None):
            return None

        @staticmethod
        def destroy_process_group():
            raise AssertionError("destroy_process_group must not be called on a live path")

    real_dist = T.dist
    real_cuda_dev = torch.cuda.current_device
    T.dist = _FakeDist
    try:
        torch.cuda.current_device = lambda: "cpu"  # allow CPU tensor in the fake path
        v = audit._sync(3)
        check("slab: DDP-safe path all-reduce no KeyError", v == 3, f"(v={v})")
    finally:
        T.dist = real_dist
        torch.cuda.current_device = real_cuda_dev
    # unexpected dead slab at step>=5 -> os._exit(3) (subprocess, so we survive)
    code = (
        "import os, sys, torch\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import retnet_hf.train as T\n"
        "from types import SimpleNamespace\n"
        "class M(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__(); self.p = torch.nn.Parameter(torch.ones(2))\n"
        "m = M(); m.p.grad = torch.ones(2)\n"
        "a = T.SlabAudit(m)\n"
        "a._dead = lambda model: [('x', 0, 1)]\n"
        "a._sync = lambda v: v\n"
        "a.on_step_end(None, SimpleNamespace(global_step=5, is_world_process_zero=True), None)\n"
        "print('should not reach here')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    check("slab: unexpected dead slab at step>=5 -> os._exit(3)", r.returncode == 3,
          f"(rc={r.returncode}, out={r.stdout.strip()[:60]})")


def test_plan_lr():
    from retnet_hf.plan import make_plan_callback, parse_plan
    from retnet_hf.gla_train_patch import build_param_groups, apply_lr_abs
    import torch as _t
    # build a tiny GLA model with gate groups
    m = tiny_model(gla_rank=8)
    groups = build_param_groups(m, 0.1, gate_lr=2e-4, core_lr=0.0)
    class _Trainer:
        def __init__(self, opt):
            self.optimizer = opt
    opt = _t.optim.SGD(groups, lr=1e-3)
    plan_dict = {"plan_version": 1, "seq_len": 2048, "min_free_gb": 30,
                 "stages": [{"name": "gla_r1", "data_dir": "data_cache/repair_anneal",
                             "mode": "flat", "steps": 763, "gc": False, "min_shards": 30}],
                 "lr": {"peak": 5e-6, "min": 5e-6, "warmup": 0},
                 "save_steps": 763, "eval_steps": 763, "val_dir": "data_cache/val_pack"}
    plan = parse_plan(plan_dict)
    check("plan: parse_plan accepts the GLA r1 plan shape", plan.total_steps == 763,
          f"(total={plan.total_steps})")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "plan.json"
        p.write_text(json.dumps(plan_dict), encoding="utf-8")
        cb = make_plan_callback(str(p), verbose=False)
        cb.plan = plan
        tr = _Trainer(opt)
        if hasattr(cb, "bind"):
            cb.bind(tr, None)
        cb._set_lr(tr, SimpleNamespace(global_step=0))
        lrs = [float(g["lr"]) for g in opt.param_groups]
        roles = [g.get("gla_role") for g in opt.param_groups]
        gates = [float(g["lr"]) for g in opt.param_groups
                 if g.get("gla_role") == "gate"]
        cores = [float(g["lr"]) for g in opt.param_groups
                 if g.get("gla_role") in ("core_decay", "core_no_decay")]
        check("plan._set_lr: gate group keeps absolute lr 2e-4", gates == [2e-4],
              f"(gates={gates}, roles={roles})")
        check("plan._set_lr: core groups keep absolute lr 0", cores == [0.0, 0.0],
              f"(core={cores}, roles={roles})")
        check("plan._set_lr: core split preserves --no_decay_1d (1-D wd=0)",
              any(g.get("gla_role") == "core_no_decay" and float(g["weight_decay"]) == 0.0
                  for g in opt.param_groups)
              and any(g.get("gla_role") == "core_decay" and float(g["weight_decay"]) > 0.0
                      for g in opt.param_groups), f"(wd={[g['weight_decay'] for g in opt.param_groups]})")
        # a plain group without lr_abs must track the plan LR exactly
        plain = opt.param_groups + [{"params": [torch.nn.Parameter(torch.zeros(2))]}]
        opt.param_groups = plain
        cb._set_lr(tr, SimpleNamespace(global_step=0))
        check("plan._set_lr: ordinary group == plan LR",
              abs(float(opt.param_groups[-1]["lr"]) - 5e-6) < 1e-15,
              f"(lr={float(opt.param_groups[-1]['lr']):.3e})")


def test_task_jsons():
    import run_task
    from retnet_hf.plan import parse_plan
    tasks = ROOT / "tasks"
    expected = ["repair_v21_r1.json", "repair_v21_r2.json", "repair_p05_rev.json",
                "repair_p05_ctl.json", "plan_repair_r1.json", "plan_repair_r2.json",
                "plan_p05.json", "gla_probe.json", "gla_r1.json", "gla_r2.json", "gla_r3.json",
                "plan_gla_probe.json", "plan_gla_r1.json", "plan_gla_r2.json", "plan_gla_r3.json"]
    missing = [f for f in expected if not (tasks / f).exists()]
    check("tasks: all 15 JSONs present", not missing, f"(missing={missing})")
    loader = None
    for nm in ("load_config", "load_task", "read_config", "_load", "load_cfg"):
        if hasattr(run_task, nm):
            loader = getattr(run_task, nm)
            break
    check("tasks: run_task config loader exists", loader is not None,
          f"(names={[n for n in dir(run_task) if 'load' in n.lower()][:6]})")
    r1 = parse_plan(json.loads((tasks / "plan_repair_r1.json").read_text(encoding="utf-8")))
    r2 = parse_plan(json.loads((tasks / "plan_repair_r2.json").read_text(encoding="utf-8")))
    p5 = parse_plan(json.loads((tasks / "plan_p05.json").read_text(encoding="utf-8")))
    print(f"    plan_repair_r1={r1.total_steps} plan_repair_r2={r2.total_steps} "
          f"plan_p05(per arm)={p5.total_steps}")
    check("tasks: repair plans A+B = 54,000 / C+D = 27,000",
          r1.total_steps == 54_000 and r2.total_steps == 27_000,
          f"({r1.total_steps}, {r2.total_steps})")
    check("tasks: P0.5 per-arm plan = 2,000 (two arms = 4,000)",
          p5.total_steps == 2_000, f"({p5.total_steps})")
    check("tasks: A+B+C+D+2x P0.5 == 85,000",
          r1.total_steps + r2.total_steps + 2 * p5.total_steps == 85_000,
          f"({r1.total_steps + r2.total_steps + 2 * p5.total_steps})")
    # repair rung values vs PLAN §6.4: lr peaks/warmup/save/eval
    check("tasks: R1 lr 1e-4->3.5e-5 warmup 300 / R2 3.5e-5->1e-5 warmup 100",
          abs(r1.lr_peak - 1e-4) < 1e-12 and abs(r1.lr_min - 3.5e-5) < 1e-12 and r1.warmup == 300
          and abs(r2.lr_peak - 3.5e-5) < 1e-12 and abs(r2.lr_min - 1e-5) < 1e-12 and r2.warmup == 100,
          f"(R1 {r1.lr_peak}->{r1.lr_min} w{r1.warmup}; R2 {r2.lr_peak}->{r2.lr_min} w{r2.warmup})")
    check("tasks: save/eval cadence 2000 for repair plans",
          r1.save_steps == 2000 and r1.eval_steps == 2000
          and r2.save_steps == 2000 and r2.eval_steps == 2000,
          f"({r1.save_steps}/{r1.eval_steps}, {r2.save_steps}/{r2.eval_steps})")
    # stage data dirs
    d1 = [st.data_dir for st in r1.stages]
    d2 = [st.data_dir for st in r2.stages]
    check("tasks: R1 stages data repair_main / R2 anneal+chat",
          d1 == ["data_cache/repair_main", "data_cache/repair_main"]
          and d2 == ["data_cache/repair_anneal", "data_cache/chat_pack_v13"], f"({d1}, {d2})")
    # task configs: repair R1/R2 defaults
    for f, exp_resume in (("repair_v21_r1.json", False), ("repair_v21_r2.json", False)):
        d = json.loads((tasks / f).read_text(encoding="utf-8"))
        ok = (d["nproc"] == 2 and d["batch_size"] == 16 and int(d["chunk_size"]) == 128
              and d["precision"] == "bf16" and d["optim"] == "adamw_bnb_8bit"
              and d["compile"] is True and d["resume"] is exp_resume)
        check(f"tasks: {f} matches PLAN §6.4 config", ok, "")
    for f in ("plan_gla_r1.json", "plan_gla_r2.json", "plan_gla_r3.json", "plan_gla_probe.json"):
        d = json.loads((tasks / f).read_text(encoding="utf-8"))
        pl = parse_plan(d)
        exp = 100 if "probe" in f else 763
        check(f"tasks: {f} total_steps == {exp}", pl.total_steps == exp, f"({pl.total_steps})")
    for f in ("gla_r1.json", "gla_r2.json", "gla_r3.json", "gla_probe.json",
              "repair_v21_r1.json", "repair_v21_r2.json", "repair_p05_rev.json",
              "repair_p05_ctl.json"):
        d = json.loads((tasks / f).read_text(encoding="utf-8"))
        if loader is not None:
            try:
                cfg = loader(tasks / f)
                ok = isinstance(cfg, dict) and "model_dir" in cfg and "output_dir" in cfg
            except Exception as e:  # noqa: BLE001
                ok, cfg = False, str(e)
            check(f"tasks: run_task loads {f}", ok, "" if ok else f"-> {cfg}")
        # referenced plan file exists and parses
        pref = d.get("plan")
        if pref:
            pj = (ROOT / pref)
            okp = pj.exists()
            if okp:
                parse_plan(json.loads(pj.read_text(encoding="utf-8")))
            check(f"tasks: {f} -> {pref} parses", okp, "" if okp else "(missing)")
    # key GLA rung values
    r1 = json.loads((tasks / "gla_r1.json").read_text())
    p1 = parse_plan(json.loads((tasks / "plan_gla_r1.json").read_text()))
    check("tasks: gla_r1 763 steps / chunk 128 / bf16",
          p1.total_steps == 763 and int(r1["chunk_size"]) == 128 and r1["precision"] == "bf16",
          f"(steps={p1.total_steps} chunk={r1['chunk_size']} prec={r1['precision']})")
    check("tasks: gla_r1 core_lr=0 gate_lr=2e-4",
          float(r1.get("core_lr", -1)) == 0.0 and abs(float(r1.get("gate_lr", -1)) - 2e-4) < 1e-12,
          f"(core={r1.get('core_lr')} gate={r1.get('gate_lr')})")


def test_repair_checkpoint_regression():
    """gla_rank absent/0 must load the real 504M export identically (no gate params)."""
    from retnet_hf import RetNetForCausalLM
    ck = ROOT / "checkpoints/retnet_500m_v21_export"
    if not (ck / "config.json").exists():
        print("[SKIP] repair checkpoint regression: export not present")
        return
    m = RetNetForCausalLM.from_pretrained(str(ck), dtype=torch.bfloat16)
    n = sum(p.numel() for p in m.parameters())
    ng = sum(1 for k in m.state_dict() if ".gate." in k)
    check("repair: real export loads with 504,179,896 params", n == 504_179_896, f"({n:,})")
    check("repair: real export has no gate params/keys", ng == 0, f"({ng})")


def main():
    print(f"[env] torch={torch.__version__} cuda={torch.cuda.is_available()}")
    test_preflight()
    test_gamma_guard()
    test_slab_audit()
    test_plan_lr()
    test_task_jsons()
    test_repair_checkpoint_regression()
    if fails:
        print(f"\n[CODE-AUDIT] FAIL ({len(fails)}):")
        for f in fails:
            print("  -", f)
        raise SystemExit(1)
    print("\n[CODE-AUDIT] PASS")


if __name__ == "__main__":
    main()
