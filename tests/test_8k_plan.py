"""CPU-only tests for the 8k safe-route gate and plan wiring."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.longctx8k.gate_8k import bypos, two_arm  # noqa: E402


def _rec(tag: str, long_tail: float, arm: float) -> dict:
    return {"tag": tag, "bypos": {"8192": {"long_tail": long_tail}},
            "two_arm": {"8192": {"delta_marginal_long": arm}}}


def test_gate_8k_passes_seed_relative():
    seed = _rec("seed", 2.8, 0.010)
    cur = _rec("cur", 2.55, 0.035)
    assert bypos(cur) - bypos(seed) <= -0.15
    assert two_arm(cur) - two_arm(seed) >= 0.02


def test_gate_8k_rejects_long_tail_only():
    seed = _rec("seed", 2.8, 0.010)
    cur = _rec("cur", 2.60, 0.011)   # long-tail −0.20 but arm gain +0.001
    assert bypos(cur) - bypos(seed) <= -0.15
    assert two_arm(cur) - two_arm(seed) < 0.02


def test_8k_configs_wire_data_and_freeze():
    lm = json.loads((ROOT / "tasks/post_8k_lm.json").read_text(encoding="utf-8"))
    plan = json.loads((ROOT / "tasks/plan_8k_safe.json").read_text(encoding="utf-8"))
    repair = json.loads((ROOT / "tasks/post_8k_repair.json").read_text(encoding="utf-8"))
    assert lm["freeze_gamma"] and repair["freeze_gamma"]
    assert plan["seq_len"] == 8192 and plan["stages"][0]["data_dir"] == "data_cache/8k/mix8k"
    assert lm["model_dir"].endswith("base_8k_c1_99975")
    assert lm["batch_size"] == 4 and lm["nproc"] == 2
    assert repair["plan"].endswith("plan_8k_repair.json")
    # dry-run the two executable configs
    for c in ("tasks/post_8k_lm.json", "tasks/post_8k_repair.json", "tasks/post_8k_probe.json"):
        r = subprocess.run([sys.executable, "run_task.py", "--config", c, "--dry"],
                           cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
        assert r.returncode == 0, (c, r.stderr[-1000:])


def test_8k_data_pack_metadata():
    meta = json.loads((ROOT / "data_cache/8k/mix8k/meta.json").read_text(encoding="utf-8"))
    assert meta["rows"] == 100_000 and meta["width"] == 8193
    assert meta["mix"] == {"longdocs_8k": 70_000, "pretrain_8k": 20_000, "chat_8k": 10_000}
