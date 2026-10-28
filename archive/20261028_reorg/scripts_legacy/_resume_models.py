#!/usr/bin/env python3
"""Resume the three model downloads from machine A using `ssh tail -c` (append to partial file).

The partial files were produced by interrupted sequential scp runs, so their bytes are a valid prefix.
After resuming we verify MD5; on mismatch we fall back to a full scp re-download.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "archive", "20261028_recover")
DEST = os.path.join(BASE, "downloaded")
LOG = os.path.join(BASE, "resume_models.log")
MANIFEST = os.path.join(BASE, "models_manifest.json")
HOST = "root@connect.westd.seetacloud.com"
PORT = "10769"
lock = threading.Lock()

JOBS = [
    {"remote": "/root/autodl-tmp/RetNet/checkpoints/retnet_500m_v15b_ep4/model.safetensors",
     "local": "A/checkpoints/retnet_500m_v15b_ep4/model.safetensors",
     "size": 2016755680, "md5": "ac38b2d2943db2151dc7c58ebf53a23d"},
    {"remote": "/root/autodl-tmp/B_payload/checkpoints/retnet_500m_v22_init/model.safetensors",
     "local": "B/checkpoints/retnet_500m_v22_init/model.safetensors",
     "size": 2016755648, "md5": "ed925769bfff1c00a96cbd5bf9830cf7"},
    {"remote": "/root/autodl-tmp/B_payload/checkpoints/retnet_500m_v21/checkpoint-159857/model.safetensors",
     "local": "B/checkpoints/retnet_500m_v21/checkpoint-159857/model.safetensors",
     "size": 2016755680, "md5": "2c2803b31e4f468a9a19927ec698da77"},
]


def log(msg: str) -> None:
    with lock:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def full_scp(remote: str, local: str) -> bool:
    p = subprocess.run(["scp", "-P", PORT, "-o", "BatchMode=yes", "-c", "aes128-gcm@openssh.com", f"{HOST}:{remote}", local],
                       capture_output=True, text=True)
    return p.returncode == 0


def fetch(job: dict) -> dict:
    local = os.path.join(DEST, job["local"])
    os.makedirs(os.path.dirname(local), exist_ok=True)
    rec = {"remote": job["remote"], "local": local, "size": job["size"], "md5_expected": job["md5"]}
    cur = os.path.getsize(local) if os.path.exists(local) else 0
    log(f"[{os.path.basename(local)}] partial {cur/1e6:.1f}/{job['size']/1e6:.1f} MB")
    t0 = time.time()
    if cur < job["size"]:
        cmd = ["ssh", "-p", PORT, "-o", "BatchMode=yes", "-c", "aes128-gcm@openssh.com", HOST,
               f"tail -c +{cur + 1} '{job['remote']}'"]
        with open(local, "ab") as out:
            p = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE)
        if p.returncode != 0:
            log(f"[{os.path.basename(local)}] tail resume failed rc={p.returncode}: {p.stderr[-200:]}")
    # verify; full re-download on mismatch
    good = os.path.getsize(local) == job["size"] and md5(local) == job["md5"]
    if not good:
        log(f"[{os.path.basename(local)}] resume mismatch -> full scp")
        full_scp(job["remote"], local)
        good = md5(local) == job["md5"]
    rec["seconds"] = round(time.time() - t0, 1)
    rec["local_md5"] = md5(local) if os.path.exists(local) else ""
    rec["status"] = "ok" if good else "bad"
    rate = (os.path.getsize(local) - cur) / 1e6 / max(rec["seconds"], 1e-6)
    log(f"[{rec['status']}] {os.path.basename(local)} {os.path.getsize(local)/1e6:.1f} MB "
        f"in {rec['seconds']}s ({rate:.2f} MB/s)")
    return rec


def main():
    log(f"resume plan: {len(JOBS)} models, "
        f"{sum(j['size'] - (os.path.getsize(os.path.join(DEST, j['local'])) if os.path.exists(os.path.join(DEST, j['local'])) else 0) for j in JOBS)/1e6:.0f} MB remaining")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(fetch, j) for j in JOBS]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    ok = sum(1 for r in results if r["status"] == "ok")
    json.dump({"jobs": results}, open(MANIFEST, "w"), indent=1)
    log(f"DONE {ok}/{len(results)} models ok")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

