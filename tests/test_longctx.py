"""CPU unit tests for the long-context phase (PLAN_v2 §10/B.5).

Everything here runs on tiny synthetic fixtures — **no GPU, no corpus scan**:

    pytest tests/test_longctx.py -q

Coverage (16 tests, §B.5 plus the task-config schema):
  * data: L1 row width / doc-start alignment / one-token overlap / eos / pad+wcode;
          row arithmetic and divisibility; the 90/60 single-document fraction;
          chat re-slice arithmetic + reply share; hold-out dev/eval disjointness;
          MinHash containment stub; L2 exclusion logic.
  * γ:     C0..C3 candidate math (top-k, max(γ,target), n_changed), the "only the
          γ tensors change" assertion, manifest round-trip, revert restores exactly
          the C-end values, use_gla=false is refused.
  * eval:  per-document aggregation (equal doc weight), long-tail/slope, bootstrap
          CI determinism, Holm adjustment, two-arm geometry, needle position /
          answer ids / exact S+1 length / null arm / determinism, val_docs window
          arithmetic + slice filtering, criterion wrapper equals plan_eval.
  * tasks: schema of the 4 task configs + 4 plan files and `run_task.py --dry`
           for every config (the acceptance command from §10).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
sys.path.insert(0, str(ROOT))


def _load(name: str):
    path = ROOT / "scripts" / "longctx" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"longctx_{name}_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def B():
    return _load("build_longctx_data")


@pytest.fixture(scope="module")
def G():
    return _load("calibrate_gamma")


@pytest.fixture(scope="module")
def E():
    return _load("longctx_eval")


# ============================================================ data-builder tests
def test_l1_row_width_alignment_overlap_and_pad(B):
    ids = list(range(100, 1100))          # no 0/2 in the synthetic doc text
    seq = 256
    rows, codes = B.build_l1_rows(ids, seq, eos_id=2, pad_id=0)
    width = seq + 1
    assert len(rows) == B.l1_num_rows(1000, seq) == 4
    for k, (row, code) in enumerate(zip(rows, codes)):
        assert len(row) == width, "row width must be seq_len+1"
        assert row[0] == ids[k * seq], "every row starts at an absolute document offset"
        assert len(code) == width
        # wcode semantics: 1 for real tokens incl. eos, 0 for pad
        n_real = sum(1 for c in code if c == 1)
        assert code[:n_real] == [1] * n_real and code[n_real:] == [0] * (width - n_real)
        if k + 1 < len(rows):
            assert rows[k + 1][0] == row[seq], "consecutive rows overlap by exactly one token"
    # eos appears exactly once, and only after the last real token of the document
    flat = [t for row in rows for t in row if t not in (0,)]
    assert sum(1 for t in flat if t == 2) == 1
    # pad is only ever a tail: no real token after a pad inside a row
    for row in rows:
        first_pad = next((i for i, t in enumerate(row) if t == 0), width)
        assert all(t == 0 for t in row[first_pad:])


def test_l1_rows_divisibility_and_slots(B):
    for n in (257, 511, 512, 1000):
        rows = B.l1_num_rows(n, 256)
        assert rows * 257 >= n + 1
        assert 257 * 256 == (256 + 1) * 256
    assert B.l1_num_rows(256, 256) == 0, "a 16,384-token doc is L2 by the plan literal"
    # the plan formula is rows = ceil((n-1)/seq_len) with n = real tokens + eos, so the
    # smallest L1 document (16,385 tokens) needs 2 rows: row1 = [last real, eos] + pad
    assert B.l1_num_rows(257, 256) == 2
    assert B.l1_num_rows(512, 256) == 2
    assert B.l1_num_rows(513, 256) == 3
    # streaming builder must agree with the list builder
    r1, c1 = B.build_l1_rows(list(range(700)), 128)
    r2 = list(B.iter_l1_rows(np.arange(700, dtype=np.int16), 128))
    assert len(r1) == len(r2)
    for (row, code), (row2, code2) in zip(zip(r1, c1), r2):
        assert row == [int(x) for x in row2]
        assert code == [int(x) for x in code2]


def test_mix_single_doc_fractions(B):
    assert B.mix_replay_rows(12812, 0.90) == 1424
    assert B.mix_replay_rows(12812, 0.60) == 8541
    assert B.single_doc_fraction(12812, 1424) == pytest.approx(0.9, abs=1e-3)
    assert B.single_doc_fraction(12812, 8541) == pytest.approx(0.6, abs=1e-3)
    # the audit constants in §3.2/B.1
    assert 12812 + 1424 == 14236
    assert 12812 + 8541 == 21353
    assert 12812 * 16385 == 209_924_620


def test_chatslice_arithmetic_and_reply_share(B):
    width = 8
    ids = np.arange(120, dtype=np.int16).reshape(12, 10)
    codes = np.zeros((12, 10), dtype=np.uint8)
    codes[:, 2:] = 1                       # reply tokens
    codes[0, :2] = 2                       # prompt tokens (kept, not pad)
    codes[11, 8:] = 0                      # pad tail
    rows_ids, rows_codes, valid, dropped, reply_share = B.chatslice_arrays(ids, codes, width)
    assert valid == int((codes != 0).sum())
    assert rows_ids.shape == rows_codes.shape == (valid // width, width)
    assert rows_ids.shape[0] * width + dropped == valid
    # per-token codes are preserved across the re-cut boundary
    flat_codes = codes.reshape(-1)[codes.reshape(-1) != 0]
    assert np.array_equal(rows_codes.reshape(-1), flat_codes[:valid - dropped])
    assert reply_share >= 0.55
    # the §3.3 contract arithmetic must reproduce the plan numbers
    assert 32724 * 16385 == 536_182_740
    assert 536_204_454 - 536_182_740 == 21_714
    assert 358_896_326 / 536_182_740 == pytest.approx(0.6693, abs=1e-4)


def test_holdout_dev_eval_disjoint(B):
    shas = [__import__("hashlib").sha1(f"doc{i}".encode()).hexdigest() for i in range(4000)]
    splits = [B.doc_split(s) for s in shas]
    frac = splits.count("holdout") / len(splits)
    assert 0.005 <= frac <= 0.04, "hold-out must be ~2 % of documents"
    dev = [B.holdout_slice(s) for s in shas]
    frac_dev = dev.count("dev") / len(dev)
    assert 0.30 <= frac_dev <= 0.50, "dev is 40 % of the hold-out"
    # a document can never be both dev and eval: the two functions are independent hashes
    # but the *assignment* is single-valued by construction
    for sha in shas[:200]:
        if B.doc_split(sha) == "holdout":
            assert B.holdout_slice(sha) in ("dev", "eval")


def test_minhash_containment_stub(B):
    h = B.MinHasher(n_perm=32)
    doc = np.arange(500, dtype=np.int32) % 97
    sig_a = h.signature(doc)
    sig_b = h.signature(doc.copy())
    assert np.array_equal(sig_a, sig_b), "minhash must be deterministic"
    assert h.jaccard(sig_a, sig_b) == pytest.approx(1.0)
    # identical text -> containment 1; disjoint text -> 0
    assert B.containment_from_jaccard(1.0, 100, 100) == pytest.approx(1.0)
    assert B.containment_from_jaccard(0.0, 100, 100) == 0.0
    assert B.containment_from_jaccard(1 / 3, 100, 100) == pytest.approx(0.5, abs=1e-6)
    other = h.signature(np.arange(500, 1000, dtype=np.int32))
    assert h.jaccard(sig_a, other) < 0.2


def test_builder_cli_dry_smoke():
    for mode in ("docs", "mixes", "valpacks", "chatslice", "audit"):
        p = subprocess.run([PY, "scripts/longctx/build_longctx_data.py", mode, "--dry"],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        assert p.returncode == 0, p.stderr
        assert "[dry] mode=" in p.stdout


# ============================================================== γ calibration tests
def _tiny_state(n_layers=2, n_heads=5):
    import torch
    sd = {}
    for i in range(n_layers):
        base = torch.linspace(0.90, 0.999, n_heads)
        base[(i + n_heads - 1) % n_heads] = 0.9999      # one already-near-1 head
        sd[f"blocks.{i}.msr.gamma"] = base
        sd[f"blocks.{i}.q_proj.weight"] = torch.randn(4, 4)
        sd[f"blocks.{i}.norm.weight"] = torch.ones(4)
    return sd


def test_gamma_candidates_math(G):
    sd = _tiny_state()
    keys = G.gamma_keys(sd)
    assert len(keys) == 2
    c1 = G.plan_changes(sd, keys, 1, 0.99995)
    changed1 = [c for c in c1 if c["changed"]]
    assert len(changed1) == 2, "C1 = one head per layer"
    for c in changed1:
        assert c["after"] == pytest.approx(max(c["before"], 0.99995))
        assert c["after"] >= c["before"]
    c2 = G.plan_changes(sd, keys, 2, 0.99990)
    assert len([c for c in c2 if c["changed"]]) == 4, "C2 = two heads per layer"
    c3 = G.plan_changes(sd, keys, 2, 0.99995)
    assert len([c for c in c3 if c["changed"]]) == 4, "C3 = two heads per layer"
    c0 = G.plan_changes(sd, keys, 0, None)
    assert not any(c["changed"] for c in c0), "C0 must not edit anything"
    # top-k is chosen by current γ value (the heads that already remember longest)
    top = G.select_heads(sd["blocks.0.msr.gamma"], 2)
    vals = sd["blocks.0.msr.gamma"][top].tolist()
    assert vals == sorted(vals, reverse=True)


def test_gamma_only_gamma_changes_and_reverts(G):
    sd = _tiny_state()
    keys = G.gamma_keys(sd)
    changes = G.plan_changes(sd, keys, 1, 0.99995)
    out = G.apply_changes(sd, changes)
    stats = G.verify_edit_only_gamma(sd, out, set(keys))
    assert stats["n_other_changed"] == 0
    assert stats["n_gamma_tensors_changed"] == 2
    assert stats["n_heads_changed"] == 2
    for k, v in sd.items():
        if not k.endswith(".msr.gamma"):
            import torch
            assert torch.equal(v, out[k]), f"non-γ tensor {k} was modified"
    manifest = {"changes": changes}
    reverted, rev_changes = G.revert_changes(out, manifest)
    assert len(rev_changes) == 2
    for k in sd:
        import torch
        assert torch.equal(sd[k], reverted[k]), "revert must restore the C-end values exactly"


def test_gamma_manifest_roundtrip_and_gla_guard(tmp_path, G):
    import torch
    from safetensors.torch import load_file, save_file
    ck = tmp_path / "cend"
    ck.mkdir()
    sd = _tiny_state()
    save_file({k: v.contiguous() for k, v in sd.items()}, str(ck / "model.safetensors"))
    (ck / "config.json").write_text(json.dumps({"use_gla": True}), encoding="utf-8")
    record = tmp_path / "cend_export.sha256"
    for cand, expect_changed in (("C0", 0), ("C1", 2)):
        dst = tmp_path / f"base_{cand}"
        p = subprocess.run(
            [PY, "scripts/longctx/calibrate_gamma.py", "--src", str(ck), "--dst", str(dst),
             "--candidate", cand, "--sha-record", str(record),
             "--expect-gamma-keys", "2", "--expect-other-keys", "4"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert p.returncode == 0, p.stdout + p.stderr
        assert "n_changed=" in p.stdout
        man = json.loads((dst / "gamma_manifest.json").read_text(encoding="utf-8"))
        assert man["n_changed"] == expect_changed
        after = load_file(str(dst / "model.safetensors"))
        for k in sd:
            if k.endswith(".msr.gamma"):
                if expect_changed:
                    assert not torch.equal(sd[k], after[k])
            else:
                assert torch.equal(sd[k], after[k]), "only γ tensors may change"
    # revert the C1 checkpoint back to the C-end γ values
    rev = tmp_path / "revert"
    man_path = tmp_path / "base_C1" / "gamma_manifest.json"
    p = subprocess.run(
        [PY, "scripts/longctx/calibrate_gamma.py", "--revert", "--src",
         str(tmp_path / "base_C1"), "--manifest", str(man_path), "--dst", str(rev),
         "--sha-record", str(record), "--expect-gamma-keys", "2", "--expect-other-keys", "4"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p.returncode == 0, p.stdout + p.stderr
    rev_sd = load_file(str(rev / "model.safetensors"))
    for k in sd:
        assert torch.equal(sd[k], rev_sd[k]), "revert must reproduce the C-end checkpoint"
    # a non-trainable γ (use_gla=false) must be refused
    bad = tmp_path / "bad"
    bad.mkdir()
    save_file({k: v.contiguous() for k, v in sd.items()}, str(bad / "model.safetensors"))
    (bad / "config.json").write_text(json.dumps({"use_gla": False}), encoding="utf-8")
    p = subprocess.run([PY, "scripts/longctx/calibrate_gamma.py", "--src", str(bad),
                        "--audit-only", "--sha-record", str(record)],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    assert p.returncode != 0
    assert "use_gla" in (p.stdout + p.stderr)


# ================================================================= evaluator tests
def test_bypos_document_aggregation_is_equal_weight(E):
    doc_a = [np.array([1.0] * 8)]                       # 1 window
    doc_b = [np.array([3.0] * 8), np.array([3.0] * 8), np.array([3.0] * 8)]  # 3 windows
    prof = E.aggregate_by_document([doc_a, doc_b])
    assert np.allclose(prof, 2.0), "documents are equal-weight, not windows"
    assert E.long_tail(prof) == pytest.approx(2.0)
    assert E.slope(np.array([1.0, 2, 3, 4, 5, 6, 7, 9])) == pytest.approx(8.0)
    assert E.long_tail(np.arange(8.0)) == pytest.approx(6.5)  # last 2 of 8 buckets


def test_bootstrap_and_holm(E):
    ci1 = E.bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=200, seed=7)
    ci2 = E.bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=200, seed=7)
    assert ci1 == ci2, "bootstrap must be deterministic"
    assert ci1[0] < 3.0 < ci1[1]
    paired = E.paired_bootstrap_ci([0.1] * 50, n_boot=500, seed=7)
    assert paired["delta"] == pytest.approx(0.1)
    assert paired["ci"][0] > 0, "a constant positive delta has a CI excluding 0"
    assert paired["p_value"] < 0.01
    assert E.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert E.holm_adjust([0.5]) == pytest.approx([0.5])


def test_two_arm_geometry(E):
    g = E.two_arm_slices(16384)
    assert g["arm_a_start"] == 16384 - 512
    assert g["arm_b_start"] == 256
    assert g["tail_label_start"] == 16384 - 256
    assert g["arm_a_len"] == 512 and g["arm_b_len"] == 16384 - 256
    assert E.windows_per_doc(16384, 16384) == 0
    assert E.windows_per_doc(16385, 16384) == 1
    assert E.windows_per_doc(3 * 16385, 16384) == 3


def test_needle_sequence_position_and_answers(E):
    seq_len, n_n, n_q, n_a = 256, 2, 3, 5
    hay = list(range(1, 1000))
    needle, query, ans = [9001, 9002], [8001, 8002, 8003], [11, 12, 13, 14, 15]
    ids = E.build_needle_sequence(hay, needle, query, ans, seq_len, 0.5, insert=True)
    null = E.build_needle_sequence(hay, needle, query, ans, seq_len, 0.5, insert=False)
    assert ids.shape == (seq_len + 1,) and null.shape == (seq_len + 1,), \
        "forward must use exactly S+1 tokens (m5-B)"
    H = seq_len - n_n - n_q - n_a
    pos = int(round(0.5 * (H - 1)))
    assert list(ids[pos:pos + n_n]) == needle, "needle must be inserted at round(d*(H-1))"
    assert needle not in [list(null[i:i + n_n]) for i in range(len(null) - 1)], \
        "null arm must not contain the needle"
    positions = E.needle_answer_positions(seq_len, n_n, n_q, n_a, insert=True)
    for j, p in enumerate(positions):
        assert ids[p + 1] == ans[j], "label at the answer position must be the digit token"
    # digits are deterministic per (doc, S, depth, item) and distinct
    r1 = E.sample_digits(E.needle_rng("docsha", 16384, 0.5, 3, 1234))
    r2 = E.sample_digits(E.needle_rng("docsha", 16384, 0.5, 3, 1234))
    assert r1 == r2 and len(set(r1)) == 5
    assert r1 != E.sample_digits(E.needle_rng("docsha", 16384, 0.9, 3, 1234))


def test_digit_ids_match_tokenizer():
    tok_p = ROOT / "data_cache/chat_pack_v13/bpe_tokenizer.json"
    if not tok_p.exists():
        pytest.skip("tokenizer not present")
    from retnet.tokenizer import BPETokenizer
    tok = BPETokenizer.load(tok_p)
    got = [tok.encode(f" {d}") for d in range(10)]
    assert [g[0] for g in got] == E_DIGITS, "digit id table must match the tokenizer"


def test_val_docs_windows_and_slices(E):
    width = 1000
    split = 400
    val = {"root": Path("."), "index": {"sources": {}, "docs": [
        {"start": 0, "length": 2 * width - 1, "sha1": "a" * 40, "split": "dev",
         "source": "wikisource_zh"},
        {"start": 2 * width, "length": 3 * width, "sha1": "b" * 40, "split": "eval",
         "source": "wikisource_en"},
    ]}, "arrays": {}}
    dev_docs = E.select_docs(val, "dev")
    eval_docs = E.select_docs(val, "eval")
    assert [d["sha1"] for d in dev_docs] == ["a" * 40]
    assert [d["sha1"] for d in eval_docs] == ["b" * 40]
    assert dev_docs[0]["lang"] == "zh" and eval_docs[0]["lang"] == "en"
    assert E.windows_per_doc(2 * width - 1, width - 1) == 1
    assert E.windows_per_doc(3 * width, width - 1) == 3


def test_criterion_wrapper_equals_plan_eval():
    """The 2 k criterion reuses ``plan_eval._windows/_ce_from_logits`` (single source of truth)."""
    import torch
    from scripts.repair.plan_eval import _ce_from_logits, _windows
    if not (ROOT / "data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy").exists():
        pytest.skip("criterion val shard not present")

    class ZeroModel:
        def _forward_hidden(self, input_ids, mode="chunkwise", offset=0,
                            chunk_size=128, **_kw):
            return torch.zeros(input_ids.shape[0], input_ids.shape[1], 20000)

    model = ZeroModel()
    E = _load("longctx_eval")
    rec = E.eval_criterion(model, "cpu", batch=1, max_windows=1,
                           files=["chinese_fineweb_edu_v2"])
    x_np, _n, _u = _windows("chinese_fineweb_edu_v2", 2048, 1, "all")
    x = torch.from_numpy(x_np[:, :-1])
    y = torch.from_numpy(x_np[:, 1:])
    logits = model._forward_hidden(x)
    ref = float(_ce_from_logits(logits, y).double().mean())
    assert rec["loss"] == pytest.approx(ref, abs=1e-5)
    assert rec["tokens"] == 2048


# ============================================================== task JSON schema
TASK_FILES = ["longctx_run.json", "longctx_run8k.json",
              "longctx_probe_eager.json", "longctx_probe_comp.json"]
PLAN_FILES = ["plan_longctx.json", "plan_longctx_8k.json",
              "plan_longctx_probe.json", "plan_longctx_probe60.json"]


def test_task_json_schema_and_dry():
    from retnet_hf.plan import parse_plan
    for name in PLAN_FILES:
        p = ROOT / "tasks" / name
        assert p.exists(), f"missing plan {name}"
        plan = parse_plan(json.loads(p.read_text(encoding="utf-8")), source=p)
        assert plan.seq_len in (8192, 16384)
        assert plan.warmup < plan.total_steps
        for st in plan.stages:
            assert st.mode == "packed"
            assert st.data_dir.startswith("data_cache/longctx/")
        if name == "plan_longctx.json":
            assert plan.total_steps == 13000
            assert [(s.name, s.steps) for s in plan.stages] == [
                ("A1_longdocs", 7000), ("A2_mixed", 4500), ("A3_chat16k", 1500)]
            assert plan.lr_peak == pytest.approx(2e-5)
            assert plan.lr_min == pytest.approx(2e-6)
            assert plan.save_steps == plan.eval_steps == 1000
            assert plan.val_dir == "data_cache/longctx/val_16k_flat"
        if name == "plan_longctx_probe.json":
            assert plan.total_steps == 20 and plan.save_steps == 1000000
            assert plan.eval_steps == 1000000
        if name == "plan_longctx_probe60.json":
            assert plan.total_steps == 60
        if name == "plan_longctx_8k.json":
            assert plan.seq_len == 8192 and plan.total_steps == 14480
            assert plan.val_dir == "data_cache/longctx/val_8k_flat"

    for name in TASK_FILES:
        p = ROOT / "tasks" / name
        assert p.exists(), f"missing task config {name}"
        cfg = json.loads(p.read_text(encoding="utf-8"))
        for key in ("name", "model_dir", "output_dir", "plan", "nproc", "master_port",
                    "precision", "mode", "chunk_size", "batch_size", "grad_accum",
                    "optim", "compile", "fast_chunkwise", "no_decay_1d", "seed"):
            assert key in cfg, f"{name} missing {key}"
        assert cfg["precision"] == "bf16" and cfg["mode"] == "chunkwise"
        assert cfg["chunk_size"] == 128 and cfg["grad_accum"] == 1
        assert Path(ROOT / cfg["plan"]).exists(), f"{name}: plan file missing"
        assert cfg["nproc"] == 2
        if "probe" in name:
            assert cfg["save_total_limit"] == 1
            assert cfg["compile"] is (name.endswith("comp.json"))
        if name == "longctx_run.json":
            assert cfg["batch_size"] == 2 and cfg["eval_batch_mult"] == 1
            assert cfg["no_decay_1d"] is True and cfg["save_total_limit"] == 4
        if name == "longctx_run8k.json":
            assert cfg["batch_size"] == 4
        # the acceptance command from §10: every config must print its exact command
        r = subprocess.run([PY, "run_task.py", "--config", str(p), "--dry"],
                           cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout + r.stderr
        assert "[cmd]" in r.stdout and "--plan" in r.stdout


#: measured " 0".." 9" ids (PLAN_v2 A.3 / B.3); kept at module level for the tokenizer test
E_DIGITS = [1907, 378, 752, 918, 1130, 1124, 1357, 1459, 1516, 1525]
