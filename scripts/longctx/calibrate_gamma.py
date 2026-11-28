"""Offline γ (per-head retention decay) calibration — PLAN_v2 §2.2, §4.2, Appendix B.2.

RetNet's only memory is ``γ^Δ``. At the repair C-end export the decay distribution
is short (G1 p50 = 0.9613; a token 16 k back contributes ≈1e-7), so a handful of
heads must be extended **before** 16 k training: one or two heads per layer are
raised to ``γ ≈ 0.9999–0.99995`` while everything else (345 of the 365 tensors) is
byte-identical. The candidate is then *measured* by step-0 2 k cost on the dev
slice (``longctx_eval.py --criterion --dev-slice --gamma-fp32``, §2.2 selection
rule); this script only edits and records.

Candidates (§2.2) — per layer, by *current* γ ranking:

    C0  none (control, byte-identical copy)
    C1  top-1 head -> max(γ, 0.99995)    20 heads, w(16 k) = 0.44  (expected winner)
    C2  top-2 heads -> max(γ, 0.9999)    40 heads, w(16 k) = 0.19
    C3  top-2 heads -> max(γ, 0.99995)   40 heads, w(16 k) = 0.44

Hard invariants asserted on the written checkpoint (B.2):
  * ``config.use_gla == true`` (γ is an ``nn.Parameter``; a buffer is not trainable);
  * exactly 365 keys = 20 ``blocks.*.msr.gamma`` + 345 others;
  * after reload, **only the 20 γ tensors differ**, the other 345 are ``torch.equal``;
  * every changed head is recorded in ``gamma_manifest.json`` (before/after/γ^128,
    ``n_changed`` per layer) so the G4 γ-revert control can undo exactly those heads;
  * the source file's SHA256 matches the G0.3 record (``logs/longctx/cend_export.sha256``)
    when that record exists — a different source export must be refused.

Usage (§4.2/§8.2):

    python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout \\
        --audit-only --out logs/longctx/gamma_audit.json
    python scripts/longctx/calibrate_gamma.py --src checkpoints/retnet_500m_repair_heldout \\
        --dst checkpoints/longctx/base_c1 --candidate C1
    # G4 control: same weights, only the calibrated heads reverted to C-end values
    python scripts/longctx/calibrate_gamma.py --revert --src checkpoints/longctx/run1 \\
        --manifest checkpoints/longctx/base_c1/gamma_manifest.json \\
        --dst checkpoints/longctx/run1_gamma_revert
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
GAMMA_SUFFIX = ".msr.gamma"
EXPECT_GAMMA_KEYS = 20          # one [22] tensor per layer
EXPECT_OTHER_KEYS = 345
EXPECT_TOTAL_KEYS = EXPECT_GAMMA_KEYS + EXPECT_OTHER_KEYS
DEFAULT_SHA_RECORD = "logs/longctx/cend_export.sha256"
CANDIDATES = {
    "C0": {"top_k": 0, "target": None, "note": "none (control)"},
    "C1": {"top_k": 1, "target": 0.99995, "note": "top-1/layer -> max(gamma, 0.99995)"},
    "C2": {"top_k": 2, "target": 0.99990, "note": "top-2/layer -> max(gamma, 0.9999)"},
    "C3": {"top_k": 2, "target": 0.99995, "note": "top-2/layer -> max(gamma, 0.99995)"},
    "C1_8K": {"top_k": 1, "target": 0.99990, "note": "8k plan: top-1/layer -> max(gamma, 0.9999), w(8192)=0.44"},
    "C1_8K_SOFT": {"top_k": 1, "target": 0.99980, "note": "8k plan fallback: top-1/layer -> max(gamma, 0.9998), w(8192)=0.19, lower 2k cost"},
    "C1_8K_SOFT2": {"top_k": 1, "target": 0.99975, "note": "8k plan: top-1/layer -> max(gamma, 0.99975), w(8192)=0.13"},
}


# ------------------------------------------------------------------- io utils
def _log(msg: str) -> None:
    print(msg, flush=True)


def _as_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def load_state_dict(src: Path) -> dict:
    """Load every ``*.safetensors`` file of a checkpoint into one cpu fp32 state dict."""
    from safetensors.torch import load_file
    if not src.exists():
        raise SystemExit(f"[gamma] source checkpoint 不存在: {src}")
    files = sorted(src.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"[gamma] {src} 下没有 *.safetensors")
    sd: dict[str, torch.Tensor] = {}
    for f in files:
        sd.update(load_file(str(f)))
    return {k: v.detach().to(torch.float32).cpu().contiguous() for k, v in sd.items()}


def save_state_dict(sd: dict, dst: Path) -> None:
    from safetensors.torch import save_file
    dst.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(dst / "model.safetensors"))


def load_config(src: Path) -> dict:
    p = src / "config.json"
    if not p.exists():
        raise SystemExit(f"[gamma] {src} 下没有 config.json")
    return json.loads(p.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest().upper()


def checkpoint_sha256(src: Path) -> str:
    """SHA256 of ``model.safetensors`` (the weight file, the thing training consumes)."""
    w = src / "model.safetensors"
    if not w.exists():
        raise SystemExit(f"[gamma] {src} 下没有 model.safetensors")
    return file_sha256(w)


def check_source_record(src: Path, record: Path, write: bool = False) -> str:
    """Enforce the G0.3 export record: refuse a source whose weights changed (B.2)."""
    sha = checkpoint_sha256(src)
    if write:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(sha + "\n", encoding="utf-8")
        _log(f"[gamma] wrote source record {record}: {sha}")
        return sha
    if record.exists():
        want = record.read_text(encoding="utf-8").strip().split()[0].upper()
        if want != sha:
            raise SystemExit(
                f"[gamma] REFUSED: source SHA256 {sha} != record {want} ({record}). "
                f"这条记录在 G0.3 写下；换了 C-end export 就必须重新记录")
        _log(f"[gamma] source SHA256 matches record {record}")
    else:
        _log(f"[gamma] WARNING source record {record} absent — proceeding with {sha[:16]}…")
    return sha


# --------------------------------------------------------------- candidate math
def gamma_keys(sd: dict) -> list[str]:
    keys = sorted(k for k in sd if k.endswith(GAMMA_SUFFIX))
    if not keys:
        raise SystemExit(f"[gamma] state_dict 里没有 *{GAMMA_SUFFIX}")
    heads = int(sd[keys[0]].numel())
    for k in keys:
        if int(sd[k].numel()) != heads:
            raise SystemExit(f"[gamma] {k} 头数 {sd[k].numel()} != {keys[0]} 头数 {heads}")
    return keys


def select_heads(row: torch.Tensor, top_k: int) -> list[int]:
    """Top-``k`` head indices by current γ (descending; ties -> lower index).

    The plan's intent is "extend the heads that already remember longest", so the
    ranking is on the value itself, not on a reward signal (§2.2).
    """
    if top_k <= 0:
        return []
    g = row.detach().to(torch.float64).flatten()
    order = sorted(range(g.numel()), key=lambda i: (-float(g[i]), i))
    return order[:int(top_k)]


def plan_changes(sd: dict, keys: list[str], top_k: int, target: float | None) -> list[dict]:
    """Enumerate the exact head-level edits of a candidate (before/after/γ^128)."""
    changes = []
    for layer, key in enumerate(keys):
        row = sd[key]
        for h in select_heads(row, top_k):
            before = float(row[h])
            after = max(before, float(target)) if target is not None else before
            changes.append({"layer": layer, "key": key, "head": int(h),
                            "before": before, "after": after,
                            "gamma_pow_128_before": before ** 128,
                            "gamma_pow_128_after": after ** 128,
                            "changed": after != before})
    return changes


def apply_changes(sd: dict, changes: list[dict]) -> dict:
    out = {k: v.clone() for k, v in sd.items()}
    for c in changes:
        if c["changed"]:
            out[c["key"]][c["head"]] = float(c["after"])
    return out


def n_changed_per_layer(changes: list[dict]) -> dict[int, int]:
    per: dict[int, int] = {}
    for c in changes:
        per[c["layer"]] = per.get(c["layer"], 0) + int(bool(c["changed"]))
    return per


def verify_edit_only_gamma(before: dict, after: dict, expected_keys: set[str]) -> dict:
    """Assert the edit is *exactly* the γ tensors and nothing else (B.2/M1-B)."""
    if set(before) != set(after):
        missing = set(before) ^ set(after)
        raise SystemExit(f"[gamma] key set changed: {sorted(missing)[:8]}")
    gamma_tensors = sorted(k for k in before if k.endswith(GAMMA_SUFFIX))
    other = sorted(set(before) - set(gamma_tensors))
    changed_other = [k for k in other if not torch.equal(before[k], after[k])]
    if changed_other:
        raise SystemExit(f"[gamma] REFUSED: {len(changed_other)} non-γ tensors changed: "
                         f"{changed_other[:5]}")
    if set(gamma_tensors) != set(expected_keys):
        raise SystemExit(f"[gamma] γ tensor set mismatch")
    changed_gamma = [k for k in gamma_tensors if not torch.equal(before[k], after[k])]
    n_head_changed = 0
    for k in gamma_tensors:
        n_head_changed += int((before[k] != after[k]).sum())
    return {"n_gamma_tensors": len(gamma_tensors), "n_other_tensors": len(other),
            "n_other_changed": 0, "n_gamma_tensors_changed": len(changed_gamma),
            "n_heads_changed": n_head_changed}


def revert_changes(sd: dict, manifest: dict) -> tuple[dict, list[dict]]:
    """Undo exactly the calibrated heads (G4 control, §8.2(g)/B.2)."""
    out = {k: v.clone() for k, v in sd.items()}
    changes = []
    for c in manifest.get("changes", []):
        if not c.get("changed"):
            continue
        key, head = c["key"], int(c["head"])
        if key not in out:
            raise SystemExit(f"[gamma] revert: {key} 不在 checkpoint 里")
        before = float(out[key][head])
        out[key][head] = float(c["before"])
        changes.append({"layer": c["layer"], "key": key, "head": head,
                        "reverted_from": before, "reverted_to": float(c["before"])})
    return out, changes


# --------------------------------------------------------------------- reports
def gamma_table(sd: dict, keys: list[str]) -> list[dict]:
    rows = []
    for layer, key in enumerate(keys):
        g = sd[key].detach().to(torch.float64).flatten()
        top2 = select_heads(sd[key], 2)
        rows.append({
            "layer": layer, "key": key, "heads": int(g.numel()),
            "min": float(g.min()), "p50": float(g.median()), "max": float(g.max()),
            "ge_0.999": int((g >= 0.999).sum()),
            "ge_0.9999": int((g >= 0.9999).sum()),
            "ge_0.99995": int((g >= 0.99995).sum()),
            "top1_head": top2[0] if top2 else None,
            "top1_gamma": float(g[top2[0]]) if top2 else None,
            "top2_head": top2[1] if len(top2) > 1 else None,
            "top2_gamma": float(g[top2[1]]) if len(top2) > 1 else None,
        })
    return rows


def print_table(rows: list[dict]) -> None:
    _log(f"{'layer':>5} {'heads':>5} {'min':>8} {'p50':>8} {'max':>9} "
         f"{'>=.999':>7} {'>=.9999':>8} {'top1(h,g)':>18} {'top2(h,g)':>18}")
    for r in rows:
        t1 = (f"{r['top1_head']} {r['top1_gamma']:.6f}" if r["top1_head"] is not None else "-")
        t2 = (f"{r['top2_head']} {r['top2_gamma']:.6f}" if r["top2_head"] is not None else "-")
        _log(f"{r['layer']:>5} {r['heads']:>5} {r['min']:>8.4f} {r['p50']:>8.4f} "
             f"{r['max']:>9.6f} {r['ge_0.999']:>7} {r['ge_0.9999']:>8} {t1:>18} {t2:>18}")


def _assert_expected_keys(sd: dict, expect_gamma: int, expect_other: int) -> None:
    keys = gamma_keys(sd)
    other = [k for k in sd if not k.endswith(GAMMA_SUFFIX)]
    if len(keys) != expect_gamma or len(other) != expect_other:
        raise SystemExit(
            f"[gamma] key-count mismatch: {len(sd)} keys = {len(keys)} γ + {len(other)} other; "
            f"expected {expect_gamma + expect_other} = {expect_gamma} γ + {expect_other} other "
            f"(override with --expect-gamma-keys/--expect-other-keys for tiny fixtures)")
    n_orig = [k for k in sd if "_orig_mod." in k]
    if n_orig:
        raise SystemExit(f"[gamma] REFUSED: {len(n_orig)} _orig_mod. keys in the export")


def _assert_use_gla(src: Path) -> None:
    cfg = load_config(src)
    if not cfg.get("use_gla"):
        raise SystemExit(f"[gamma] REFUSED: {src}/config.json use_gla={cfg.get('use_gla')!r} — "
                         f"γ is a buffer, an offline edit would not be trainable (§8.0)")


# ----------------------------------------------------------------------- main
def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                        # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="source checkpoint dir (C-end export)")
    ap.add_argument("--dst", default="", help="output checkpoint dir (candidate / revert)")
    ap.add_argument("--candidate", default="", choices=["", *CANDIDATES],
                    help="C0/C1/C2/C3 (§2.2)")
    ap.add_argument("--audit-only", action="store_true",
                    help="read-only audit of the C-end γ distribution; writes --out JSON")
    ap.add_argument("--revert", action="store_true",
                    help="G4 control: revert only the calibrated heads to their before values")
    ap.add_argument("--manifest", default="",
                    help="gamma_manifest.json for --revert (default: <src>/gamma_manifest.json)")
    ap.add_argument("--out", default="", help="--audit-only JSON output path")
    ap.add_argument("--sha-record", default=DEFAULT_SHA_RECORD,
                    help="G0.3 export SHA256 record (default logs/longctx/cend_export.sha256)")
    ap.add_argument("--write-sha-record", action="store_true",
                    help="write the source record instead of checking it")
    ap.add_argument("--expect-gamma-keys", type=int, default=EXPECT_GAMMA_KEYS)
    ap.add_argument("--expect-other-keys", type=int, default=EXPECT_OTHER_KEYS)
    ap.add_argument("--dry-run", action="store_true", help="compute + verify, write no checkpoint")
    args = ap.parse_args(argv)
    if not (args.audit_only or args.candidate or args.revert):
        ap.error("需要 --audit-only、--candidate C0..C3 或 --revert 之一")

    src = _as_path(args.src)
    record = _as_path(args.sha_record)
    _assert_use_gla(src)
    src_sha = check_source_record(src, record, write=args.write_src_record
                                  if hasattr(args, "write_src_record") else args.write_sha_record)
    sd = load_state_dict(src)
    keys = gamma_keys(sd)
    _assert_expected_keys(sd, args.expect_gamma_keys, args.expect_other_keys)
    rows = gamma_table(sd, keys)
    _log(f"[gamma] src={src} keys={len(sd)} gamma_tensors={len(keys)} "
         f"use_gla=true sha256={src_sha[:16]}…")

    if args.audit_only:
        print_table(rows)
        cand = {}
        for name, spec in CANDIDATES.items():
            ch = plan_changes(sd, keys, spec["top_k"], spec["target"])
            cand[name] = {"heads": sum(1 for c in ch if c["changed"]),
                          "n_changed": sum(1 for c in ch if c["changed"]),
                          "note": spec["note"],
                          "changes": ch}
        allg = torch.cat([sd[k].flatten().to(torch.float64) for k in keys])
        rec = {
            "src": str(src), "source_sha256": src_sha, "use_gla": True,
            "n_keys": len(sd), "n_gamma_tensors": len(keys),
            "n_other_tensors": len(sd) - len(keys),
            "gamma": {"min": float(allg.min()), "p25": float(allg.quantile(0.25)),
                      "p50": float(allg.median()), "p95": float(allg.quantile(0.95)),
                      "max": float(allg.max()),
                      "ge_0.9": int((allg >= 0.9).sum()),
                      "ge_0.98": int((allg >= 0.98).sum()),
                      "ge_0.99": int((allg >= 0.99).sum()),
                      "ge_0.999": int((allg >= 0.999).sum()),
                      "ge_0.9999": int((allg >= 0.9999).sum()),
                      "ge_0.99995": int((allg >= 0.99995).sum()),
                      "total_heads": int(allg.numel())},
            "per_layer": rows,
            "candidates": {k: {"heads": v["heads"], "n_changed": v["n_changed"],
                               "note": v["note"]} for k, v in cand.items()},
            "n_changed": 0,
        }
        if args.out:
            out_path = _as_path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            _log(f"[gamma] audit -> {out_path}")
        _log(f"[gamma] n_changed=0 (audit-only) heads={len(allg)} "
             f">=0.9999: {rec['gamma']['ge_0.9999']}  >=0.99995: {rec['gamma']['ge_0.99995']}")
        return 0

    if args.revert:
        man_path = _as_path(args.manifest) if args.manifest else (src / "gamma_manifest.json")
        if not man_path.exists():
            raise SystemExit(f"[gamma] --revert 需要 manifest: {man_path} 不存在")
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        out_sd, changes = revert_changes(sd, manifest)
        if not changes:
            raise SystemExit("[gamma] manifest 里没有可 revert 的 head（n_changed=0）")
        # verify: only γ changed, and each reverted value == manifest 'before'
        n_gamma = len(keys)
        stats = {"n_gamma_tensors": n_gamma,
                 "n_other_changed": sum(1 for k in sd
                                        if not k.endswith(GAMMA_SUFFIX)
                                        and not torch.equal(sd[k], out_sd[k]))}
        if stats["n_other_changed"]:
            raise SystemExit(f"[gamma] REFUSED: revert touched {stats['n_other_changed']} non-γ tensors")
        for c in changes:
            assert float(out_sd[c["key"]][c["head"]]) == c["reverted_to"]
        _log(f"[gamma] revert: {len(changes)} heads on {len({c['layer'] for c in changes})} layers")
        for c in changes:
            _log(f"[gamma]   layer {c['layer']:>2} head {c['head']:>2}  "
                 f"{c['reverted_from']:.8f} -> {c['reverted_to']:.8f}")
        if not args.dry_run:
            dst = _as_path(args.dst) if args.dst else None
            if dst is None:
                raise SystemExit("[gamma] --revert 需要 --dst")
            save_state_dict(out_sd, dst)
            (dst / "config.json").write_text(
                (src / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            rev = {"src": str(src), "dst": str(dst), "source_sha256": src_sha,
                   "manifest": str(man_path), "n_changed": len(changes),
                   "changes": changes, "n_gamma_tensors": n_gamma,
                   "n_other_changed": 0,
                   "purpose": "G4 γ-revert control: same weights, calibrated heads reverted"}
            (dst / "gamma_revert_manifest.json").write_text(
                json.dumps(rev, indent=2, ensure_ascii=False), encoding="utf-8")
            _log(f"[gamma] n_changed={len(changes)} -> {dst}")
        return 0

    # ---- candidate edit ---------------------------------------------------
    spec = CANDIDATES[args.candidate]
    changes = plan_changes(sd, keys, spec["top_k"], spec["target"])
    out_sd = apply_changes(sd, changes)
    per_layer = n_changed_per_layer(changes)
    n_changed = sum(per_layer.values())
    if args.candidate == "C0":
        _log("[gamma] C0: control, no head is edited (byte-identical copy)")
    print_table([{**r, "n_changed": per_layer.get(r["layer"], 0)}
                 for r in rows])
    _log(f"[gamma] {args.candidate}: {spec['note']} n_changed={n_changed} "
         f"target={spec['target']}")
    dst = _as_path(args.dst) if args.dst else None
    stats = None
    if dst is not None and not args.dry_run:
        save_state_dict(out_sd, dst)
        (dst / "config.json").write_text(
            (src / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
        reloaded = load_state_dict(dst)
        stats = verify_edit_only_gamma(sd, reloaded, set(keys))
        if stats["n_gamma_tensors"] != args.expect_gamma_keys:
            raise SystemExit("[gamma] γ tensor count changed on reload")
        manifest = {
            "src": str(src), "dst": str(dst), "source_sha256": src_sha,
            "candidate": args.candidate, "note": spec["note"],
            "top_k": spec["top_k"], "target": spec["target"],
            "use_gla": True,
            "n_keys": len(sd), "n_gamma_tensors": len(keys),
            "n_other_tensors": len(sd) - len(keys),
            "n_changed": n_changed,
            "n_changed_per_layer": {str(k): v for k, v in sorted(per_layer.items())},
            "only_gamma_changed": True,
            "n_other_changed": 0,
            "verify": stats,
            "changes": changes,
            "per_layer_after": [{**r, "n_changed": per_layer.get(r["layer"], 0)}
                                for r in rows],
        }
        (dst / "gamma_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        _log(f"[gamma] wrote {dst} (model.safetensors/config.json/gamma_manifest.json) "
             f"verified: only {stats['n_gamma_tensors']} γ tensors differ, "
             f"{stats['n_other_tensors']} others torch.equal")
    else:
        stats = verify_edit_only_gamma(sd, out_sd, set(keys))
        _log(f"[gamma] dry-run verified in memory: n_heads_changed={stats['n_heads_changed']} "
             f"n_other_changed=0")
    _log(f"[gamma] {args.candidate}: n_changed={n_changed} per_layer={dict(sorted(per_layer.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
