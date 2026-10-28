"""Reviewer A coding audit — gla_rank=0 repair path must be identical to clean f378a1d.

Runs the clean `retnet_hf` package (extracted from git HEAD=f378a1d into a temp dir) and the patched
working tree in two subprocesses, both loading `checkpoints/retnet_500m_v21_export` in fp32 on CPU,
forwarding the same real token ids with mode=parallel and mode=chunkwise, and compares logits
bit-for-bit. Also compares a hash of the state_dict so "same weights" is verified, not assumed.

No GPU, no cloud. Writes only a temp dir outside the repo.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CKPT = ROOT / "checkpoints" / "retnet_500m_v21_export"
VAL = ROOT / "data_cache" / "pretrain_v2" / "chinese_fineweb_edu_v2_val.npy"
CLEAN_FILES = ["__init__.py", "modeling_retnet.py", "retention_fast.py", "plan.py", "train.py",
               "data.py", "control.py", "fused_ce.py", "train_accelerate.py"]

RUNNER = r'''
import hashlib, sys
import numpy as np
import torch
torch.set_num_threads(1)
import retnet_hf
from retnet_hf import RetNetForCausalLM

mode, outpath, idspath, tag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
ids = torch.from_numpy(np.load(idspath)).long()[None, :]
m = RetNetForCausalLM.from_pretrained(r"__CKPT__", dtype=torch.float32)
m.eval()
m.config.mode = mode
m.config.chunk_size = 128
with torch.inference_mode():
    logits = m(input_ids=ids).logits
np.save(outpath, logits.numpy())
h = hashlib.sha256()
for k, v in sorted(m.state_dict().items()):
    h.update(k.encode())
    h.update(np.ascontiguousarray(v.detach().cpu().float().numpy()).tobytes())
print(tag, "logits_sum", float(logits.double().sum()), "sd_sha256", h.hexdigest(),
      "package", retnet_hf.__file__, flush=True)
'''


def extract_clean(dst: Path) -> None:
    (dst / "retnet_hf").mkdir(parents=True, exist_ok=True)
    for f in CLEAN_FILES:
        r = subprocess.run(["git", "show", f"HEAD:retnet_hf/{f}"], cwd=str(ROOT),
                           capture_output=True, check=True)
        (dst / "retnet_hf" / f).write_bytes(r.stdout)


def main() -> int:
    import numpy as np
    tmp = Path(tempfile.mkdtemp(prefix="clean_f378a1d_"))
    clean = tmp / "clean"
    extract_clean(clean)
    arr = np.asarray(np.load(VAL, mmap_mode="r")[:2048], dtype=np.int64)
    idspath = tmp / "ids.npy"
    np.save(idspath, arr)
    runner = RUNNER.replace("__CKPT__", str(CKPT))
    ok = True
    for mode in ("parallel", "chunkwise"):
        outs = {}
        for tag, cwd, pp in (("clean", clean, str(clean)), ("patched", ROOT, str(ROOT))):
            out = tmp / f"{mode}_{tag}.npy"
            import os as _os
            env = dict(_os.environ)
            env["PYTHONPATH"] = pp
            env["RETNET_FAST_CHUNKWISE"] = "1"
            r = subprocess.run([sys.executable, "-c", runner, mode, str(out), str(idspath), tag],
                               cwd=str(cwd), capture_output=True, text=True, env=env, timeout=900)
            print(f"[{mode}/{tag}] rc={r.returncode} {r.stdout.strip()[:400]}")
            if r.returncode != 0:
                print(f"[{mode}/{tag}] STDERR: {r.stderr[-1500:]}")
                ok = False
                continue
            outs[tag] = np.load(out)
            outs[tag + "_line"] = r.stdout.strip()
        if "clean" in outs and "patched" in outs:
            a, b = outs["clean"], outs["patched"]
            same = a.shape == b.shape and np.array_equal(a, b)
            md = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.shape == b.shape else float("nan")
            sd_clean = [w for w in outs["clean_line"].split() if w.startswith("sd_sha256")]
            sd_p = [w for w in outs["patched_line"].split() if w.startswith("sd_sha256")]
            sd_same = sd_clean == sd_p
            print(f"[{mode}] bit-identical={same} max|dlogits|={md:.3e} state_dict_identical={sd_same}")
            ok = ok and same and sd_same
        else:
            ok = False
    print("IDENTITY_RESULT", json.dumps({"pass": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    raise SystemExit(main())
